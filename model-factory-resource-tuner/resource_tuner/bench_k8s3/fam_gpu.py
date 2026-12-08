"""GPU families (single device, random-init, torch unless noted).

The design (r4 §3) lists six: ``grpo_lm`` (rollout_kv), ``alloc_fragment``,
``diffusion_infer``, ``gnn_sampling``, ``xgboost_cuda``, ``league_snapshots``; reserves
``dqn_gpu_buffer``, ``clip_contrastive``. ``grpo_lm`` is the reference implementation.

Sizing (r3 M12): about 85% of runs should fit a T4 (<= 14 GiB) and at most ~10% climb to a single
L40S (<= 40 GiB); runs at >= 95% of the device are dropped downstream (``fills_device``), so a
generator resamples its knobs above a cap (``kit.resample`` with the family's ``estimate``).
Weights are built on the device; the host stays under 10 GiB (the T4 pod has 13Gi and the harness
kills a host tree past 11 GiB). Where attention's kernel decides memory, the backend is pinned in
the code (``sdpa_kernel``), so a run measured on a T4 and on an L40S runs the same kernel.

``grpo_lm`` (rollout_kv): GRPO on a random-init decoder. Each step samples ``group`` completions
for each of ``batch`` prompts with a key/value cache allocated up front (layers x 2 x rows x
(prompt + new) x d), scores them with a synthetic reward, and takes a policy-gradient step on the
group-normalized advantages: logits over the vocabulary for the completion window only, or for
the whole sequence (then sliced); an optional frozen reference copy of the policy on the device for
the KL term; AdamW state; fp16 autocast or fp32. Attention runs the memory-efficient kernel (math
as a fallback on CPU) or the math kernel (quadratic scores, saved for backward).

``alloc_fragment`` (allocator_fragmentation): a random-init transformer encoder trained (or run) on
variable-length batches whose lengths come from the input (skewed: mostly short, a few near the
maximum). The caching allocator keeps every freed block size it has seen, so reserved memory (what
NVML sees) climbs above allocated with the number of distinct shapes: batches in input order (a
new padded length every step), sorted ascending (each batch a little larger than the last), or
length-bucketed (sorted, cut, shuffled); padding to a multiple; ``torch.cuda.empty_cache`` every k
steps; ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` as a preamble (set before torch loads).
Size: d x layers x batch x max length, vocabulary logits.

``diffusion_infer`` (attention_resolution): denoising with a random-init three-level UNet (self-
attention from a chosen level down and in the middle) on input latents, optional classifier-free
guidance (doubles the rows), then optionally a VAE-style decoder to RGB at 8x the latent side (whole
batch or one image at a time). The top level's attention has side^2 tokens: the math kernel
materializes rows x heads x tokens^2 fp32 scores, slicing (``chunk`` queries at a time, math kernel)
cuts it to chunk x tokens, the memory-efficient kernel to linear. fp16 or fp32 weights.

``gnn_sampling`` (fanout_explosion): GraphSAGE mini-batch training on a power-law edge list
(Parquet; Zipf-skewed sources, so a few hub ids hold most edges), pure torch: an undirected CSR, per
hop sample ``fanout`` neighbors per frontier node with replacement (or every neighbor at the first
hop), optional de-duplication of each frontier (``torch.unique``), gather node features, aggregate
messages with ``index_add_``. Memory is the sampled tree (seeds x the fanout product, de-duplicated
or not) x hidden, plus the CSR (when sampling on the GPU) and the feature table (when it lives on the
GPU).

``xgboost_cuda`` (ellpack): xgboost ``device="cuda"``, ``hist``: the training matrix as a
``DMatrix`` or a ``QuantileDMatrix`` from the whole frame, or a ``QuantileDMatrix`` streamed from
the Parquet file's record batches (``DataIter``). The device holds the ELLPACK matrix
(rows x features x bits per symbol, bits from features x ``max_bin``), gradient pairs and
predictions per class, and per-node histograms (nodes x features x bins).

``league_snapshots`` (snapshot_pool): self-play policy training against a league of earlier
snapshots of the policy (an MLP). The pool fills to ``capacity`` snapshots over a pass (one every
``steps // capacity`` steps), each step plays ``opponents`` sampled snapshots; the snapshots stay on
the device, or are offloaded to (pinned) host memory and copied in when sampled; fp32 or fp16
copies.

Reserves: ``dqn_gpu_buffer`` (buffer_placement: a DQN replay buffer preallocated on the device or in
pinned host memory; frames or vectors, next observation stored or indexed) and ``clip_contrastive``
(pairwise_logits: a two-tower contrastive step whose B x B logits are the peak; plain or
gradient-cache micro-batching of the towers).

No family uses bf16 (a T4 has none): mixed precision is fp16 (+ ``GradScaler`` when training) on
both devices, so a T4 run and an L40S run execute the same arithmetic. Each body runs on the CPU
when no GPU is present (``device = "cuda" if torch.cuda.is_available() else "cpu"``), which is how
the smoke tests execute them. Each ``estimate`` is an analytic device-memory model (GiB at 1x);
generators also reject knob draws whose pass would run long on a T4 (``_T4_*`` throughputs) or whose
host memory at 2x would pass ~9 GiB.
"""

from __future__ import annotations

import math
from random import Random

from .kit import Family, array, budget, col, gib, log_uniform, resample, table

#: Rough sustained T4 throughput (FLOP/s) and host-to-device bandwidth (B/s), for pass lengths.
_T4_FP16, _T4_FP32, _PCIE = 15e12, 5e12, 6e9
#: Generators keep one pass (the unit the budget loop repeats) under this on a T4, at 2x size.
_PASS_S = 18.0
#: Host memory ceiling at 2x (the T4 pod has 13Gi; the harness kills a tree past 11 GiB).
_HOST_GIB = 9.0

_GRPO_HELPERS = '''class Block(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ln1, self.ln2 = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d)
        self.qkv, self.proj = torch.nn.Linear(d, 3 * d), torch.nn.Linear(d, d)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(d, 4 * d), torch.nn.GELU(), torch.nn.Linear(4 * d, d))
        self.h = max(1, d // 64)

    def forward(self, x, cache=None, t=0):
        b, s, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, s, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        if cache is not None:
            cache[0][:, :, t : t + s], cache[1][:, :, t : t + s] = k, v
            k, v = cache[0][:, :, : t + s], cache[1][:, :, : t + s]
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=s > 1)
        x = x + self.proj(a.transpose(1, 2).reshape(b, s, d))
        return x + self.mlp(self.ln2(x))


class TinyLM(torch.nn.Module):
    def __init__(self, vocab, d, layers):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, d)
        self.blocks = torch.nn.ModuleList(Block(d) for _ in range(layers))
        self.ln = torch.nn.LayerNorm(d)
        self.head = torch.nn.Linear(d, vocab, bias=False)

    def forward(self, ids, caches=None, t=0):
        x = self.emb(ids)
        for i, blk in enumerate(self.blocks):
            x = blk(x, None if caches is None else caches[i], t)
        return self.ln(x)


def rollout(model, prompts, new, dtype):
    """Sample `new` tokens per row; keys and values for every position allocated up front."""
    b, p = prompts.shape
    d, h = model.emb.embedding_dim, model.blocks[0].h
    caches = [(torch.empty(b, h, p + new, d // h, device=prompts.device, dtype=dtype),
               torch.empty(b, h, p + new, d // h, device=prompts.device, dtype=dtype)) for _ in model.blocks]
    seq = torch.empty(b, p + new, dtype=torch.long, device=prompts.device)
    seq[:, :p] = prompts
    x = model(prompts, caches, 0)
    for t in range(p, p + new):
        probs = torch.softmax(model.head(x[:, -1]).float(), dim=-1)
        seq[:, t] = torch.multinomial(probs, 1).squeeze(1)
        x = model(seq[:, t : t + 1], caches, t)
    return seq'''


def _grpo_estimate(k: dict) -> float:
    d, layers, vocab = k["d"], k["layers"], k["vocab"]
    rows, length, new = k["batch"] * k["group"], k["prompt"] + k["new"], k["new"]
    b = 2 if k["amp"] else 4
    params = layers * 12 * d * d + 2 * vocab * d
    state = params * 16 + (params * 4 if k["ref"] == "copy" else 0)
    kv = layers * 2 * rows * length * d * b
    window = length if k["logits"] == "full" else new
    logits = rows * window * vocab * (b + 8) * (2 if k["ref"] == "copy" else 1)
    acts = layers * rows * length * d * 18 * b
    heads = max(1, d // 64)
    attn = layers * rows * heads * length * length * b * 2 if k["attn"] == "math" else 0
    return gib(state + kv + logits + acts + attn) + 0.6


def _grpo_draw(rng: Random) -> dict:
    return {"d": rng.choice([256, 512, 768, 1024]), "layers": rng.choice([4, 6, 8, 12]),
            "vocab": rng.choice([8192, 32000, 50257]), "prompt": rng.choice([64, 128, 256]),
            "new": rng.choice([64, 128, 256]), "batch": rng.choice([2, 4, 8]), "group": rng.choice([4, 8, 16]),
            "ref": rng.choice(["copy", "copy", "none"]), "logits": rng.choice(["completion", "full"]),
            "attn": rng.choice(["efficient", "efficient", "math"]), "amp": rng.random() < 0.7}


def _grpo_lm(rng: Random) -> dict:
    k = resample(rng, _grpo_draw, _grpo_estimate, cap_gib=30.0)
    n = int(log_uniform(rng, 500, 5000))
    backends = ("[SDPBackend.MATH]" if k["attn"] == "math"
                else "[SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]")
    head, ref_head = (("logits = policy.head(h[:, -NEW:])", "ref_logits = ref.head(hr[:, -NEW:])")
                      if k["logits"] == "completion" else
                      ("logits = policy.head(h)[:, -NEW:]", "ref_logits = ref.head(hr)[:, -NEW:]"))
    body = [budget(rng, gpu=True),
            'device = "cuda" if torch.cuda.is_available() else "cpu"',
            f'AMP = {k["amp"]} and device == "cuda"',
            'scaler = torch.amp.GradScaler("cuda", enabled=AMP)',
            "DTYPE = torch.float16 if AMP else torch.float32",
            f'VOCAB, D, LAYERS, NEW = {k["vocab"]}, {k["d"]}, {k["layers"]}, {k["new"]}',
            f'BATCH, GROUP = {k["batch"]}, {k["group"]}',
            f"BACKENDS = {backends}",
            "prompts = torch.from_numpy(np.load(prompts_path).astype(np.int64))",
            "policy = TinyLM(VOCAB, D, LAYERS).to(device)"]
    if k["ref"] == "copy":
        body.append("ref = copy.deepcopy(policy).eval().requires_grad_(False)")
    body += ["opt = torch.optim.AdamW(policy.parameters(), lr=1e-5)",
             "t0 = time.monotonic()", "steps = 0",
             "while time.monotonic() - t0 < TIME_BUDGET_S:",
             "    i = (steps * BATCH) % max(1, len(prompts) - BATCH)",
             "    xb = prompts[i : i + BATCH].to(device).repeat_interleave(GROUP, dim=0)",
             "    with torch.inference_mode(), sdpa_kernel(BACKENDS), torch.autocast(device_type=device, "
             "dtype=torch.float16, enabled=AMP):",
             "        seq = rollout(policy, xb, NEW, DTYPE)",
             "    seq = seq.clone()  # out of inference mode, so autograd can use it",
             "    reward = (seq[:, -NEW:] % 7 == 0).float().mean(dim=1).view(-1, GROUP)",
             "    adv = ((reward - reward.mean(1, keepdim=True)) / (reward.std(1, keepdim=True) + 1e-4)).reshape(-1, 1)",
             "    target = seq[:, -NEW:, None]",
             "    with sdpa_kernel(BACKENDS), torch.autocast(device_type=device, dtype=torch.float16, enabled=AMP):",
             "        h = policy(seq[:, :-1])",
             f"        {head}",
             "        logp = torch.log_softmax(logits.float(), dim=-1).gather(-1, target).squeeze(-1)",
             "        loss = -(adv * logp).mean()"]
    if k["ref"] == "copy":
        body += ["        with torch.no_grad():", "            hr = ref(seq[:, :-1])", f"            {ref_head}",
                 "            ref_logp = torch.log_softmax(ref_logits.float(), dim=-1).gather(-1, target).squeeze(-1)",
                 "        loss = loss + 0.04 * (logp - ref_logp).mean()"]
    body += ["    opt.zero_grad(set_to_none=True)", "    scaler.scale(loss).backward()", "    scaler.step(opt)",
             "    scaler.update()", "    steps += 1", 'return {"steps": steps}']
    imports = ("import copy\nimport os\nimport time\nimport numpy as np\nimport torch\n"
               "from torch.nn.attention import SDPBackend, sdpa_kernel")
    return {"imports": imports, "helpers": _GRPO_HELPERS, "body": "\n".join(body),
            "inputs": [{**array("prompts", [n, k["prompt"]], "int32"), "high": k["vocab"]}],
            "knobs": {**k, "n_prompts": n}}


# ── shared ──────────────────────────────────────────────────────────────


def _odd(x: float) -> int:
    """An input's leading size, odd so it never equals a (power-of-two) literal in the code."""
    return int(x) | 1


def _head(rng: Random) -> list[str]:
    return [budget(rng, gpu=True), 'device = "cuda" if torch.cuda.is_available() else "cpu"', "torch.manual_seed(0)"]


def _amp(amp: bool) -> list[str]:
    return [f'AMP = {amp} and device == "cuda"', 'scaler = torch.amp.GradScaler("cuda", enabled=AMP)']


def _draw_until(rng: Random, draw, ok, tries: int = 500) -> dict:
    """Knobs from `draw` until `ok` (time / host constraints; memory is ``kit.resample``'s)."""
    k = draw(rng)
    for _ in range(tries):
        if ok(k):
            return k
        k = draw(rng)
    return k


_BACKENDS = {"math": "[SDPBackend.MATH]", "efficient": "[SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]"}


# ── alloc_fragment ──────────────────────────────────────────────────────

_ENCODER_HELPERS = '''class Layer(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        self.ln1, self.ln2 = torch.nn.LayerNorm(d), torch.nn.LayerNorm(d)
        self.qkv, self.proj = torch.nn.Linear(d, 3 * d), torch.nn.Linear(d, d)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(d, 4 * d), torch.nn.GELU(), torch.nn.Linear(4 * d, d))
        self.h = max(1, d // 64)

    def forward(self, x):
        b, s, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(b, s, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(a.transpose(1, 2).reshape(b, s, d))
        return x + self.mlp(self.ln2(x))


class Encoder(torch.nn.Module):
    def __init__(self, vocab, d, layers, out):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, d)
        self.layers = torch.nn.ModuleList(Layer(d) for _ in range(layers))
        self.ln = torch.nn.LayerNorm(d)
        self.head = torch.nn.Linear(d, out)

    def forward(self, ids):
        x = self.emb(ids)
        for layer in self.layers:
            x = layer(x)
        return self.head(self.ln(x))


def batches(lengths, size, order):
    """Batches of sequence lengths: in input order, sorted ascending, or length-bucketed (sorted,
    cut into batches, batches shuffled)."""
    if order != "input":
        lengths = np.sort(lengths, kind="stable")
    out = [lengths[i : i + size] for i in range(0, len(lengths), size)]
    if order == "bucketed":
        out = [out[j] for j in np.random.default_rng(0).permutation(len(out))]
    return out'''


def _frag_factor(k: dict) -> float:
    """Reserved / allocated for the transient part (the caching allocator's split blocks)."""
    f = {"input": 1.45, "ascending": 1.6, "bucketed": 1.2}[k["order"]]
    if k["pad"] >= 64:
        f = 1 + (f - 1) * 0.5
    if k["empty_every"] == 1:
        f = 1 + (f - 1) * 0.3
    elif k["empty_every"]:
        f = 1 + (f - 1) * 0.7
    if k["expandable"]:
        f = 1 + (f - 1) * 0.15
    return f


def _frag_parts(k: dict) -> tuple[float, float, float]:
    """(params, padded length, mean padded length) of an alloc_fragment draw."""
    d, layers, vocab = k["d"], k["layers"], k["vocab"]
    params = layers * 12 * d * d + (max(vocab, 1024) + max(vocab, 1)) * d
    top = -(-k["max_len"] // k["pad"]) * k["pad"]
    mean = top * (0.9 if k["order"] == "input" else 0.45)
    return params, top, mean


def _frag_estimate(k: dict) -> float:
    d, layers, rows, train = k["d"], k["layers"], k["batch"], k["train"]
    b = 2 if k["amp"] else 4
    params, top, _ = _frag_parts(k)
    state = params * (16 if train else 4) + (params * 2 if k["amp"] else 0)
    heads, out = max(1, d // 64), max(k["vocab"], 1)
    if train:
        acts = layers * rows * top * d * (18 * b if k["amp"] else 34)
        attn = layers * rows * heads * top * top * 4 * 3 if k["attn"] == "math" else 0
        logits = rows * top * out * (b + 12)
    else:
        acts = rows * top * d * b * 8
        attn = rows * heads * top * top * 4 * 2 if k["attn"] == "math" else 0
        logits = rows * top * out * (b + 4)
    return gib(state + _frag_factor(k) * (acts + attn + logits)) + 0.5


def _frag_step_s(k: dict) -> float:
    params, _, mean = _frag_parts(k)
    tokens = k["batch"] * mean
    flops = (6 if k["train"] else 2) * tokens * (params + k["layers"] * 2 * mean * k["d"])
    return flops / (_T4_FP16 if k["amp"] else _T4_FP32)


def _frag_draw(rng: Random) -> dict:
    max_len = rng.choice([256, 512, 1024, 2048])
    return {"d": rng.choice([256, 512, 768, 1024]), "layers": rng.choice([2, 4, 6, 8]),
            "vocab": rng.choice([0, 0, 8192, 32000]), "max_len": max_len,
            "batch": rng.choice([b for b in (8, 16, 32, 64) if b * max_len <= 32768]),
            "order": rng.choice(["input", "input", "ascending", "bucketed"]), "pad": rng.choice([1, 1, 8, 64]),
            "empty_every": rng.choice([0, 0, 1, 16]), "expandable": rng.random() < 0.35,
            "amp": rng.random() < 0.6, "attn": rng.choice(["efficient", "math"]), "train": rng.random() < 0.75}


def _alloc_fragment(rng: Random) -> dict:
    k = resample(rng, lambda r: _draw_until(r, _frag_draw, lambda x: _frag_step_s(x) < 0.6), _frag_estimate,
                 cap_gib=30.0)
    # ~4 s passes on a T4 at 1x (>= 24 batches, so every pass sees many shapes)
    steps = max(24, min(400, int(4.0 / _frag_step_s(k))))
    n = _odd(steps * k["batch"] * rng.uniform(0.8, 1.25))
    vocab_in, out = max(k["vocab"], 1024), max(k["vocab"], 1)
    preamble = ('import os\nos.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"'
                if k["expandable"] else "")
    body = [*_head(rng), *_amp(k["amp"]),
            f'D, LAYERS, BATCH, MAX_LEN, PAD = {k["d"]}, {k["layers"]}, {k["batch"]}, {k["max_len"]}, {k["pad"]}',
            f"BACKENDS = {_BACKENDS[k['attn']]}",
            "raw = np.load(lengths_path).astype(np.float64)",
            "lengths = (16 + (raw / MAX_LEN) ** 2 * (MAX_LEN - 16)).astype(np.int64)  # mostly short, a few long",
            f"model = Encoder({vocab_in}, D, LAYERS, {out}).to(device)"]
    if k["train"]:
        body.append("opt = torch.optim.AdamW(model.parameters(), lr=1e-4)")
    else:
        body.append("model.eval()")
    body += ["t0 = time.monotonic()", "steps = 0", "passes = 0", "score = 0.0",
             "while time.monotonic() - t0 < TIME_BUDGET_S:",
             f'    for i, b in enumerate(batches(lengths, BATCH, "{k["order"]}")):',
             "        L = -(-int(b.max()) // PAD) * PAD",
             f"        ids = torch.randint(0, {vocab_in}, (len(b), L), device=device)"]
    loss = (f"loss = torch.nn.functional.cross_entropy(logits.float().view(-1, {out}), ids.view(-1))"
            if k["vocab"] else "loss = logits.float().pow(2).mean()")
    if k["train"]:
        body += [("        with sdpa_kernel(BACKENDS), torch.autocast(device_type=device, dtype=torch.float16, "
                  "enabled=AMP):"),
                 "            logits = model(ids)",
                 f"            {loss}",
                 "        opt.zero_grad(set_to_none=True)", "        scaler.scale(loss).backward()",
                 "        scaler.step(opt)", "        scaler.update()"]
    else:
        body += [("        with torch.inference_mode(), sdpa_kernel(BACKENDS), torch.autocast(device_type=device, "
                  "dtype=torch.float16, enabled=AMP):"),
                 "            logits = model(ids)",
                 f"            {loss}",
                 "        score += float(loss)"]
    if k["empty_every"]:
        body += [f"        if (i + 1) % {k['empty_every']} == 0:", "            torch.cuda.empty_cache()"]
    body += ["        steps += 1",
             "        if time.monotonic() - t0 > TIME_BUDGET_S:", "            break",
             "    passes += 1", 'return {"steps": steps, "passes": passes}']
    imports = ("import os\nimport time\nimport numpy as np\nimport torch\n"
               "from torch.nn.attention import SDPBackend, sdpa_kernel")
    return {"imports": imports, "helpers": _ENCODER_HELPERS, "preamble": preamble, "body": "\n".join(body),
            "inputs": [{**array("lengths", [n], "int32"), "high": k["max_len"]}],
            "knobs": {**k, "n_lengths": n}}


# ── diffusion_infer ─────────────────────────────────────────────────────

_UNET_HELPERS = '''def attention(q, k, v, chunk):
    """Scaled dot-product attention over every query at once, or `chunk` queries at a time."""
    if not chunk:
        return torch.nn.functional.scaled_dot_product_attention(q, k, v)
    return torch.cat([torch.nn.functional.scaled_dot_product_attention(q[:, :, i : i + chunk], k, v)
                      for i in range(0, q.shape[2], chunk)], dim=2)


class Res(torch.nn.Module):
    def __init__(self, cin, cout, temb):
        super().__init__()
        self.n1, self.n2 = torch.nn.GroupNorm(8, cin), torch.nn.GroupNorm(8, cout)
        self.c1, self.c2 = torch.nn.Conv2d(cin, cout, 3, padding=1), torch.nn.Conv2d(cout, cout, 3, padding=1)
        self.t = torch.nn.Linear(temb, cout)
        self.skip = torch.nn.Conv2d(cin, cout, 1) if cin != cout else torch.nn.Identity()

    def forward(self, x, t):
        h = self.c1(torch.nn.functional.silu(self.n1(x))) + self.t(t)[:, :, None, None]
        h = self.c2(torch.nn.functional.silu(self.n2(h)))
        return self.skip(x) + h


class SelfAttention(torch.nn.Module):
    def __init__(self, c, heads, chunk):
        super().__init__()
        self.norm = torch.nn.GroupNorm(8, c)
        self.qkv, self.out = torch.nn.Conv2d(c, 3 * c, 1), torch.nn.Conv2d(c, c, 1)
        self.h, self.chunk = heads, chunk

    def forward(self, x):
        b, c, hh, ww = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, 3, self.h, c // self.h, hh * ww).transpose(3, 4).unbind(1)
        a = attention(q, k, v, self.chunk)  # (b, heads, tokens, c // heads)
        return x + self.out(a.transpose(2, 3).reshape(b, c, hh, ww))


class UNet(torch.nn.Module):
    """Three levels (c, 2c, 4c channels; side, side/2, side/4), self-attention (`heads` heads)
    from level `attn_from` down and in the middle block, skip connections across."""

    def __init__(self, c, attn_from, heads, chunk):
        super().__init__()
        chs, t = [c, 2 * c, 4 * c], 4 * c
        self.c = c
        self.temb = torch.nn.Sequential(torch.nn.Linear(c, t), torch.nn.SiLU(), torch.nn.Linear(t, t))
        self.cond = torch.nn.Embedding(2, t)  # 0 unconditional, 1 conditional
        self.inp = torch.nn.Conv2d(4, c, 3, padding=1)
        self.down, self.attn_d, self.pool = torch.nn.ModuleList(), torch.nn.ModuleList(), torch.nn.ModuleList()
        cin = c
        for lvl, ch in enumerate(chs):
            self.down.append(Res(cin, ch, t))
            self.attn_d.append(SelfAttention(ch, heads, chunk) if lvl >= attn_from else torch.nn.Identity())
            self.pool.append(torch.nn.Conv2d(ch, ch, 3, stride=2, padding=1) if lvl < 2 else torch.nn.Identity())
            cin = ch
        self.mid1, self.mid_attn, self.mid2 = Res(cin, cin, t), SelfAttention(cin, heads, chunk), Res(cin, cin, t)
        self.up, self.attn_u = torch.nn.ModuleList(), torch.nn.ModuleList()
        for lvl in reversed(range(3)):
            self.up.append(Res(cin + chs[lvl], chs[lvl], t))
            self.attn_u.append(SelfAttention(chs[lvl], heads, chunk) if lvl >= attn_from else torch.nn.Identity())
            cin = chs[lvl]
        self.out = torch.nn.Sequential(torch.nn.GroupNorm(8, c), torch.nn.SiLU(), torch.nn.Conv2d(c, 4, 3, padding=1))

    def forward(self, x, t, cond):
        f = torch.exp(-math.log(10000) * torch.arange(self.c // 2, device=x.device) / (self.c // 2))
        e = t[:, None].float() * f[None]
        temb = self.temb(torch.cat([e.sin(), e.cos()], dim=1).to(x.dtype)) + self.cond(cond)
        h, skips = self.inp(x), []
        for res, attn, pool in zip(self.down, self.attn_d, self.pool):
            h = attn(res(h, temb))
            skips.append(h)
            h = pool(h)
        h = self.mid2(self.mid_attn(self.mid1(h, temb)), temb)
        for i, (res, attn) in enumerate(zip(self.up, self.attn_u)):
            if i:
                h = torch.nn.functional.interpolate(h, scale_factor=2.0, mode="nearest")
            h = attn(res(torch.cat([h, skips.pop()], dim=1), temb))
        return self.out(h)


class Decoder(torch.nn.Module):
    """VAE-style decoder: 4-channel latents to RGB at 8x the side."""

    def __init__(self, c):
        super().__init__()
        self.inp = torch.nn.Conv2d(4, c, 3, padding=1)
        self.norms = torch.nn.ModuleList(torch.nn.GroupNorm(8, c) for _ in range(3))
        self.convs = torch.nn.ModuleList(torch.nn.Conv2d(c, c, 3, padding=1) for _ in range(3))
        self.out = torch.nn.Conv2d(c, 3, 3, padding=1)

    def forward(self, z):
        h = self.inp(z)
        for norm, conv in zip(self.norms, self.convs):
            h = conv(torch.nn.functional.interpolate(torch.nn.functional.silu(norm(h)), scale_factor=2.0))
        return self.out(h)'''


def _diff_attn_layers(k: dict) -> list[tuple[int, int, int]]:
    """(tokens, channels, count) of each attention resolution in the UNet."""
    side, c = k["side"], k["c"]
    out = [((side >> lvl) ** 2, c << lvl, 2) for lvl in range(k["attn_from"], 3)]
    out.append(((side >> 2) ** 2, 4 * c, 1))  # middle block
    return out


def _diff_estimate(k: dict) -> float:
    c, side, b = k["c"], k["side"], 2 if k["half"] else 4
    rows = k["batch"] * (2 if k["cfg"] else 1)
    dec = k["dec"] if k["decoder"] != "none" else 0
    weights = (1750 * c * c + 40 * dec * dec) * b
    maps = rows * side * side * c * b * 8  # the top level's skips and working maps, plus the levels below
    attn = 0.0
    for tokens, ch, _ in _diff_attn_layers(k):
        heads = k["heads"]
        qkv = rows * tokens * ch * b * 5
        if k["attn"] == "efficient":
            scores = rows * heads * tokens * 4 * 2
        else:
            q = min(tokens, k["chunk"]) if k["attn"] == "sliced" else tokens
            scores = rows * heads * q * tokens * (10 if k["half"] else 8)
        attn = max(attn, qkv + scores)
    dec_rows = k["batch"] if k["decoder"] == "full" else 1
    decode = dec_rows * dec * (8 * side) ** 2 * b * 3.5 if dec else 0.0
    return gib(weights + max(maps + attn, decode + rows * side * side * 4 * b)) + 0.5


def _diff_step_s(k: dict) -> float:
    rows = k["batch"] * (2 if k["cfg"] else 1)
    flops = 450 * k["side"] ** 2 * k["c"] ** 2
    flops += sum(4 * tokens * tokens * ch * n for tokens, ch, n in _diff_attn_layers(k))
    return rows * flops / (_T4_FP16 if k["half"] else _T4_FP32)


def _diff_draw(rng: Random) -> dict:
    attn = rng.choice(["math", "math", "efficient", "sliced", "sliced"])
    return {"side": rng.choice([32, 48, 64, 96, 128]), "c": rng.choice([64, 128, 192, 256]),
            "heads": rng.choice([4, 8]), "batch": rng.choice([1, 2, 4, 8, 16]), "cfg": rng.random() < 0.5, "attn": attn,
            "chunk": rng.choice([256, 1024, 4096]) if attn == "sliced" else 0, "attn_from": rng.choice([0, 0, 1]),
            "half": rng.random() < 0.6, "decoder": rng.choice(["none", "full", "full", "per_image"]),
            "dec": rng.choice([128, 256]), "steps": rng.choice([4, 8, 12, 20])}


def _diffusion_infer(rng: Random) -> dict:
    k = resample(rng, lambda r: _draw_until(r, _diff_draw, lambda x: _diff_step_s(x) < 4.0), _diff_estimate,
                 cap_gib=30.0)
    n = _odd(log_uniform(rng, 64, 400))
    backends = _BACKENDS["efficient" if k["attn"] == "efficient" else "math"]
    body = [*_head(rng),
            'DTYPE = torch.float16 if ' + str(k["half"]) + ' and device == "cuda" else torch.float32',
            f'BATCH, STEPS = {k["batch"]}, {k["steps"]}',
            f"BACKENDS = {backends}",
            "latents = torch.from_numpy(np.load(latents_path))  # (N, 4, side, side)",
            f'unet = UNet({k["c"]}, {k["attn_from"]}, {k["heads"]}, {k["chunk"]}).to(device, DTYPE).eval()']
    if k["decoder"] != "none":
        body.append(f'decoder = Decoder({k["dec"]}).to(device, DTYPE).eval()')
    body += ["t0 = time.monotonic()", "batches = 0", "images = 0",
             "with torch.inference_mode(), sdpa_kernel(BACKENDS):",
             "    while time.monotonic() - t0 < TIME_BUDGET_S:",
             "        i = (batches * BATCH) % max(1, len(latents) - BATCH + 1)",
             "        x = latents[i : i + BATCH].to(device, DTYPE)",
             "        cond = torch.ones(len(x), dtype=torch.long, device=device)",
             "        for s in range(STEPS):",
             "            t = torch.full((len(x),), 999 - s * 999 // STEPS, device=device)"]
    if k["cfg"]:
        body += [("            eps_c, eps_u = unet(torch.cat([x, x]), torch.cat([t, t]), torch.cat([cond, 0 * cond]))"
                  ".chunk(2)"),
                 "            eps = eps_u + 7.5 * (eps_c - eps_u)"]
    else:
        body.append("            eps = unet(x, t, cond)")
    body += ["            x = x - eps / STEPS",
             "            if time.monotonic() - t0 > TIME_BUDGET_S:", "                break"]
    if k["decoder"] == "full":
        body += ["        rgb = decoder(x)", "        images += len(rgb)"]
    elif k["decoder"] == "per_image":
        body += ["        for z in x.split(1):", "            rgb = decoder(z)", "            images += 1"]
    else:
        body.append("        images += len(x)")
    body += ["        batches += 1", 'return {"batches": batches, "images": images}']
    imports = ("import math\nimport os\nimport time\nimport numpy as np\nimport torch\n"
               "from torch.nn.attention import SDPBackend, sdpa_kernel")
    return {"imports": imports, "helpers": _UNET_HELPERS, "body": "\n".join(body),
            "inputs": [array("latents", [n, 4, k["side"], k["side"]], "float32")],
            "knobs": {**k, "n_latents": n}}


# ── gnn_sampling ────────────────────────────────────────────────────────

_GNN_HELPERS = '''def csr(src, dst):
    """Undirected CSR over the edge list: row pointers and neighbor ids grouped by node."""
    n = int(max(src.max(), dst.max())) + 1
    row, col = torch.cat([src, dst]), torch.cat([dst, src])
    col = col[torch.argsort(row)]
    rowptr = torch.zeros(n + 1, dtype=torch.long)
    rowptr[1:] = torch.cumsum(torch.bincount(row, minlength=n), 0)
    return rowptr, col


def sample(rowptr, col, nodes, fanout, dedup):
    """One hop: the next frontier, and for each sampled edge its slot in `nodes` and its index in
    the next frontier. `fanout` neighbors per node with replacement, or every neighbor (-1)."""
    start, deg = rowptr[nodes], rowptr[nodes + 1] - rowptr[nodes]
    if fanout < 0:
        slot = torch.repeat_interleave(torch.arange(len(nodes), device=nodes.device), deg)
        first = torch.repeat_interleave(start - (torch.cumsum(deg, 0) - deg), deg)
        nbr = col[first + torch.arange(len(slot), device=nodes.device)]
    else:
        slot = torch.arange(len(nodes), device=nodes.device).repeat_interleave(fanout)
        pick = start[:, None] + (torch.rand(len(nodes), fanout, device=nodes.device) * deg[:, None]).long()
        nbr = torch.where(deg[:, None] > 0, col[pick.clamp(max=len(col) - 1)], nodes[:, None]).reshape(-1)
    if dedup:
        nxt, inv = torch.unique(nbr, return_inverse=True)
    else:
        nxt, inv = nbr, torch.arange(len(nbr), device=nbr.device)
    return nxt, slot, inv


class Sage(torch.nn.Module):
    def __init__(self, feat, hidden, layers):
        super().__init__()
        self.inp = torch.nn.Linear(feat, hidden)
        self.self_w = torch.nn.ModuleList(torch.nn.Linear(hidden, hidden) for _ in range(layers))
        self.nbr_w = torch.nn.ModuleList(torch.nn.Linear(hidden, hidden) for _ in range(layers))
        self.out = torch.nn.Linear(hidden, 1)

    def forward(self, xs, hops):
        """xs[l]: features of frontier l (0 = seeds); hops[l] = (slot, inv) from frontier l to l + 1."""
        h = self.inp(xs[-1])
        for l in reversed(range(len(hops))):
            slot, inv = hops[l]
            n = len(xs[l])
            agg = torch.zeros(n, h.shape[1], device=h.device, dtype=h.dtype).index_add_(0, slot, h[inv])
            cnt = torch.bincount(slot, minlength=n).clamp(min=1)[:, None]
            h = torch.relu(self.self_w[l](self.inp(xs[l])) + self.nbr_w[l](agg / cnt))
        return self.out(h)'''


def _gnn_counts(k: dict, f: float = 1.0) -> tuple[list[float], list[float], float]:
    """(frontier sizes, sampled edges per hop, edges) at size factor `f`."""
    nodes, edges = k["nodes"], k["edges"] * f
    n, e = [float(k["batch"])], []
    for fo in k["fanouts"]:
        m = n[-1] * (2 * edges / nodes if fo < 0 else fo)
        e.append(m)
        n.append(nodes * (1 - math.exp(-m / nodes)) if k["dedup"] else m)
    return n, e, edges


def _gnn_device(k: dict, f: float = 1.0) -> float:
    n, e, edges = _gnn_counts(k, f)
    feat, hid, nodes = k["feat"], k["hidden"], k["nodes"]
    out = 0.0
    if k["sample_on"] == "gpu":
        out += (nodes + 1) * 8 + 2 * edges * 8 + max(e) * (28 + (24 if k["dedup"] else 0))
    if k["feats_on"] == "gpu":
        out += nodes * feat * 4
    out += sum(n) * feat * 4 + sum(n) * hid * 4 * 3  # gathered features, projections (saved)
    out += sum(e) * (hid * 4 * 2 + 16)  # messages and their gradient, edge indices
    out += sum(n[:-1]) * hid * 4 * 4  # aggregates, self terms
    return out * 1.15


def _gnn_estimate(k: dict) -> float:
    return gib(_gnn_device(k)) + 0.5


def _gnn_host(k: dict, f: float = 2.0) -> float:
    n, e, edges = _gnn_counts(k, f)
    out = edges * 8 * 2 * 4 + k["nodes"] * 8  # the edge list, both directions, the sort
    if k["sample_on"] == "cpu":
        out += max(e) * (52 if k["dedup"] else 28)
    if k["feats_on"] == "cpu":
        out += k["nodes"] * k["feat"] * 4 + sum(n) * k["feat"] * 4
    return gib(out) + 1.0


def _gnn_step_s(k: dict, f: float = 2.0) -> float:
    n, e, _ = _gnn_counts(k, f)
    s = sum(e) * k["hidden"] * 4 * 6 / 2e11 + 6 * sum(n) * k["hidden"] * (k["feat"] + 3 * k["hidden"]) / _T4_FP32
    if k["sample_on"] == "cpu":
        s += sum(e) * (6e-8 if k["dedup"] else 2e-8)
    if k["feats_on"] == "cpu":
        s += sum(n) * k["feat"] * 4 * (1 / _PCIE + 1 / 4e9)
    return s


def _gnn_draw(rng: Random) -> dict:
    nodes = rng.choice([200_000, 500_000, 1_000_000, 2_000_000])
    layers = rng.choice([2, 2, 3])
    fanouts = sorted((rng.choice([5, 10, 15, 25]) for _ in range(layers)), reverse=True)
    if rng.random() < 0.15:
        fanouts[0] = -1
    return {"nodes": nodes, "edges": _odd(nodes * rng.choice([2, 4, 8]) * rng.uniform(0.8, 1.25)),
            "zipf": rng.choice([1.2, 1.5, 2.0]), "fanouts": fanouts, "batch": rng.choice([256, 512, 1024, 2048, 4096]),
            "feat": rng.choice([64, 128, 256, 512]), "hidden": rng.choice([128, 256, 512]),
            "dedup": rng.random() < 0.5, "sample_on": rng.choice(["cpu", "gpu"]),
            "feats_on": rng.choice(["cpu", "gpu"])}


def _gnn_sampling(rng: Random) -> dict:
    ok = (lambda x: _gnn_host(x) <= _HOST_GIB and _gnn_step_s(x) < 3.0)
    k = resample(rng, lambda r: _draw_until(r, _gnn_draw, ok), lambda x: gib(_gnn_device(x, 2.0)) + 0.5,
                 cap_gib=36.0)
    sampler = "torch.device(device)" if k["sample_on"] == "gpu" else 'torch.device("cpu")'
    feats_on = "torch.device(device)" if k["feats_on"] == "gpu" else 'torch.device("cpu")'
    body = [*_head(rng),
            (f'FANOUTS, BATCH, FEAT, HIDDEN, DEDUP = {k["fanouts"]}, {k["batch"]}, {k["feat"]}, {k["hidden"]}, '
             f'{k["dedup"]}'),
            f"SAMPLER, FEATS_ON = {sampler}, {feats_on}",
            'edges = pd.read_parquet(edges_path, columns=["src", "dst"])',
            'src, dst = (torch.from_numpy(edges[name].to_numpy()) for name in ("src", "dst"))',
            "del edges",
            "rowptr, col = csr(src, dst)",
            "del src, dst",
            "rowptr, col = rowptr.to(SAMPLER), col.to(SAMPLER)",
            "n_nodes = len(rowptr) - 1",
            "feats = torch.randn(n_nodes, FEAT, device=FEATS_ON)  # node features",
            "model = Sage(FEAT, HIDDEN, len(FANOUTS)).to(device)",
            "opt = torch.optim.Adam(model.parameters(), lr=1e-3)",
            "order = torch.randperm(n_nodes, device=SAMPLER)",
            "t0 = time.monotonic()", "steps = 0",
            "while time.monotonic() - t0 < TIME_BUDGET_S:",
            "    i = (steps * BATCH) % max(1, n_nodes - BATCH)",
            "    frontier, hops = [order[i : i + BATCH]], []",
            "    for fanout in FANOUTS:",
            "        nxt, slot, inv = sample(rowptr, col, frontier[-1], fanout, DEDUP)",
            "        frontier.append(nxt)",
            "        hops.append((slot.to(device), inv.to(device)))",
            "    xs = [feats[f.to(FEATS_ON)].to(device, non_blocking=True) for f in frontier]",
            "    out = model(xs, hops)",
            "    loss = torch.nn.functional.mse_loss(out.squeeze(1), torch.zeros(len(out), device=device))",
            "    opt.zero_grad(set_to_none=True)", "    loss.backward()", "    opt.step()", "    steps += 1",
            'return {"steps": steps}']
    cols = [col("src", "i64", dist="zipf", a=k["zipf"], distinct=k["nodes"]), col("dst", "i64", distinct=k["nodes"])]
    return {"imports": "import os\nimport time\nimport pandas as pd\nimport torch", "helpers": _GNN_HELPERS,
            "body": "\n".join(body), "inputs": [table("edges", "parquet", k["edges"], cols)], "knobs": k}


# ── xgboost_cuda ────────────────────────────────────────────────────────

_XGB_ITER = '''class Batches(xgb.DataIter):
    """The Parquet file's record batches, one at a time."""

    def __init__(self, path, rows, label):
        self.file, self.rows, self.label, self.it = pq.ParquetFile(path), rows, label, None
        super().__init__()

    def next(self, input_data):
        if self.it is None:
            self.it = self.file.iter_batches(batch_size=self.rows)
        batch = next(self.it, None)
        if batch is None:
            return False
        df = batch.to_pandas()
        input_data(data=df.drop(columns="label").to_numpy(dtype=np.float32), label=self.label(df["label"].to_numpy()))
        return True

    def reset(self):
        self.it = None'''

_XGB_LABELS = {"reg:squarederror": "y", "binary:logistic": "(y > 0).astype(np.float32)",
               "multi:softprob": "(np.abs(y) * 3).astype(np.int32) % NUM_CLASS"}


def _xgb_parts(k: dict, f: float = 1.0) -> dict:
    rows = k["rows"] * f
    cells = rows * k["n_feat"]
    classes = k["classes"] if k["objective"] == "multi:softprob" else 1
    bits = math.ceil(math.log2(k["n_feat"] * k["max_bin"] + 1))
    return {"rows": rows, "cells": cells, "classes": classes, "ellpack": cells * bits / 8}


def _xgb_device(k: dict, f: float = 1.0) -> float:
    p = _xgb_parts(k, f)
    rows, cells, classes, ellpack = p["rows"], p["cells"], p["classes"], p["ellpack"]
    build = {"dmatrix": cells * 8, "quantile": cells * 4 * 0.5, "quantile_iter": k["batch_rows"] * k["n_feat"] * 8}
    # per-node gradient histograms (16-byte pairs); the GPU updater stops caching past 2^28 entries
    hist = min(2 ** k["depth"] * k["n_feat"] * k["max_bin"], 2**28) * 16
    train = rows * classes * (8 + 8) + rows * 8 + hist
    if k["subsample"] < 1:
        train += ellpack * k["subsample"]
    return ellpack + max(build[k["mode"]], train) + 0.45 * 2**30


def _xgb_estimate(k: dict) -> float:
    return gib(_xgb_device(k))


def _xgb_host(k: dict, f: float = 2.0) -> float:
    p = _xgb_parts(k, f)
    if k["mode"] == "quantile_iter":
        return gib(k["batch_rows"] * k["n_feat"] * 16 + p["cells"] * 2) + 1.0
    index = 8 if k["mode"] == "dmatrix" else 2
    return gib(p["cells"] * (4 + 4 + 4 + index)) + 1.0


def _xgb_pass_s(k: dict, f: float = 2.0) -> float:
    p = _xgb_parts(k, f)
    return k["rounds"] * p["classes"] * (p["cells"] * k["depth"] / 1.5e10 + 0.01)


def _xgb_draw(rng: Random) -> dict:
    mode = rng.choice(["dmatrix", "quantile", "quantile_iter"])
    return {"rows": _odd(log_uniform(rng, 3e5, 6e6)), "n_feat": rng.choice([16, 32, 64, 128]), "mode": mode,
            "max_bin": rng.choice([64, 256, 1024, 4096]), "depth": rng.choice([6, 8, 10, 12]),
            "rounds": rng.choice([20, 50, 100]), "objective": rng.choice(list(_XGB_LABELS)),
            "classes": rng.choice([4, 8]), "subsample": rng.choice([1.0, 1.0, 0.5]),
            "sampling": rng.choice(["uniform", "gradient_based"]), "policy": rng.choice(["depthwise", "lossguide"]),
            "batch_rows": rng.choice([65536, 262144]), "codec": rng.choice(["snappy", "zstd", "none"])}


def _xgboost_cuda(rng: Random) -> dict:
    def ok(x):
        cap = 3e8 if x["mode"] == "quantile_iter" else 1.2e8
        return x["rows"] * x["n_feat"] <= cap and _xgb_host(x) <= _HOST_GIB and _xgb_pass_s(x) <= _PASS_S

    k = resample(rng, lambda r: _draw_until(r, _xgb_draw, ok), lambda x: gib(_xgb_device(x, 2.0)), cap_gib=36.0)
    params = (f'{{"device": "cuda", "tree_method": "hist", "max_depth": {k["depth"]}, "max_bin": {k["max_bin"]}, '
              f'"grow_policy": "{k["policy"]}", "objective": "{k["objective"]}"')
    if k["policy"] == "lossguide":
        params += f', "max_leaves": {2 ** k["depth"]}'
    if k["objective"] == "multi:softprob":
        params += ', "num_class": NUM_CLASS'
    if k["subsample"] < 1:
        params += f', "subsample": {k["subsample"]}, "sampling_method": "{k["sampling"]}"'
    params += "}"
    body = [budget(rng, gpu=True), f'NUM_CLASS = {k["classes"]}']
    label = _XGB_LABELS[k["objective"]]
    if k["mode"] == "quantile_iter":
        body += [(f"dtrain = xgb.QuantileDMatrix(Batches(train_path, {k['batch_rows']}, lambda y: {label}), "
                  f"max_bin={k['max_bin']})")]
    else:
        body += ["df = pd.read_parquet(train_path)",
                 'X = df.drop(columns="label").to_numpy(dtype=np.float32)',
                 'y = df["label"].to_numpy()', *([f"y = {label}"] if label != "y" else []), "del df",
                 "dtrain = xgb.DMatrix(X, label=y)" if k["mode"] == "dmatrix"
                 else f"dtrain = xgb.QuantileDMatrix(X, label=y, max_bin={k['max_bin']})"]
    body += [f"params = {params}", "t0 = time.monotonic()", "passes = 0",
             "while time.monotonic() - t0 < TIME_BUDGET_S:",
             f"    booster = xgb.train(params, dtrain, num_boost_round={k['rounds']})",
             "    booster = None", "    passes += 1", 'return {"passes": passes}']
    cols = [col(f"f{i}", "f32") for i in range(k["n_feat"])] + [col("label", "f32")]
    imports = "import os\nimport time\nimport numpy as np\nimport pandas as pd\nimport xgboost as xgb"
    out = {"body": "\n".join(body), "inputs": [table("train", "parquet", k["rows"], cols, codec=k["codec"])],
           "knobs": k}
    if k["mode"] == "quantile_iter":
        out.update(imports=imports + "\nimport pyarrow.parquet as pq", helpers=_XGB_ITER)
    else:
        out["imports"] = imports
    return out


# ── league_snapshots ────────────────────────────────────────────────────


def _league_params(k: dict) -> float:
    return k["obs"] * k["width"] + (k["depth"] - 1) * k["width"] ** 2 + k["width"] * k["actions"]


def _league_estimate(k: dict) -> float:
    p = _league_params(k)
    snap = p * (2 if k["snap_half"] else 4)
    state = p * 16 + p * 4 + (p * 2 if k["amp"] else 0)  # policy + Adam, the opponent skeleton, fp16 casts
    pool = k["capacity"] * snap if k["pool_on"] == "device" else snap
    acts = k["batch"] * k["width"] * k["depth"] * 4 * 4
    return gib(state + pool + p * 4 + acts) + 0.5


def _league_host(k: dict) -> float:
    p = _league_params(k)
    pool = k["capacity"] * p * (2 if k["snap_half"] else 4) if k["pool_on"] == "host" else 0
    return gib(pool + k["steps"] * 2 * k["batch"] * k["obs"] * 4) + 1.0


def _league_pass_s(k: dict, f: float = 2.0) -> float:
    p = _league_params(k)
    steps = k["steps"] * f
    flops = (6 + 2 * k["opponents"]) * k["batch"] * p
    s = flops / (_T4_FP16 if k["amp"] else _T4_FP32)
    if k["pool_on"] == "host":
        s += k["opponents"] * p * (2 if k["snap_half"] else 4) / _PCIE
    return steps * (s + p * 16 * 2 / 3e11 + 0.004) + k["capacity"] * p * 4 / _PCIE


def _league_draw(rng: Random) -> dict:
    capacity = rng.choice([4, 8, 16, 32, 64])
    return {"obs": rng.choice([32, 128, 512]), "width": rng.choice([1024, 2048, 4096, 4096]),
            "depth": rng.choice([2, 4, 6, 8]), "actions": rng.choice([8, 64, 512]), "capacity": capacity,
            "opponents": rng.choice([1, 2, 4, 8]), "batch": rng.choice([64, 256, 1024]),
            "pool_on": rng.choice(["device", "device", "host"]), "snap_half": rng.random() < 0.35,
            "amp": rng.random() < 0.5, "steps": capacity * rng.choice([1, 2])}


def _league_snapshots(rng: Random) -> dict:
    ok = (lambda x: _league_host(x) <= _HOST_GIB - 3 and _league_pass_s(x) <= _PASS_S)
    k = resample(rng, lambda r: _draw_until(r, _league_draw, ok), _league_estimate, cap_gib=30.0)
    n = _odd(k["steps"] * k["batch"] * rng.uniform(1.0, 1.2))
    copy_ = "v.detach().clone()" if k["pool_on"] == "device" else 'v.detach().to("cpu", copy=True)'
    if k["snap_half"]:
        copy_ += ".half()"
    if k["pool_on"] == "host":
        copy_ = f"stash({copy_})"
    stash = f"{{name: {copy_} for name, v in policy.state_dict().items()}}"
    load = ("snap" if k["pool_on"] == "device" else "{name: v.to(device, non_blocking=True) for name, v in snap.items()}")
    if k["snap_half"]:
        load = "{name: v.to(device, non_blocking=True).float() for name, v in snap.items()}"
    body = [*_head(rng), *_amp(k["amp"]),
            f'WIDTH, DEPTH, ACTIONS = {k["width"]}, {k["depth"]}, {k["actions"]}',
            f'CAPACITY, OPPONENTS, BATCH = {k["capacity"]}, {k["opponents"]}, {k["batch"]}',
            'PIN = device == "cuda"',
            "obs = torch.from_numpy(np.load(obs_path))  # (N, obs_dim) observations",
            "",
            "def mlp():",
            "    layers = [torch.nn.Linear(obs.shape[1], WIDTH), torch.nn.ReLU()]",
            "    for _ in range(DEPTH - 1):",
            "        layers += [torch.nn.Linear(WIDTH, WIDTH), torch.nn.ReLU()]",
            "    return torch.nn.Sequential(*layers[:-1], torch.nn.Linear(WIDTH, ACTIONS))",
            "",
            "def stash(t):",
            "    return t.pin_memory() if PIN else t",
            "",
            "policy = mlp().to(device)",
            "opponent = mlp().to(device).requires_grad_(False)  # the snapshots' module",
            "opt = torch.optim.AdamW(policy.parameters(), lr=1e-4)",
            "STEPS = max(1, len(obs) // BATCH)",
            "EVERY = max(1, STEPS // CAPACITY)",
            "gen = torch.Generator().manual_seed(0)",
            "t0 = time.monotonic()", "passes = 0",
            "while time.monotonic() - t0 < TIME_BUDGET_S:",
            "    pool = []  # the league: snapshots of earlier policies",
            "    for step in range(STEPS):",
            "        xb = obs[step * BATCH : (step + 1) * BATCH].to(device, non_blocking=True)",
            "        with torch.autocast(device_type=device, dtype=torch.float16, enabled=AMP):",
            "            dist = torch.distributions.Categorical(logits=policy(xb).float())",
            "        act = dist.sample()",
            "        reward = torch.zeros(len(xb), device=device)",
            "        if pool:",
            "            picks = torch.randint(len(pool), (OPPONENTS,), generator=gen).tolist()",
            "            with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.float16, enabled=AMP):",
            "                for j in picks:",
            "                    snap = pool[j]",
            f"                    params = {load}",
            "                    reply = torch.func.functional_call(opponent, params, (xb,)).argmax(-1)",
            "                    reward += (reply % 2 == act % 2).float()",
            "        adv = (reward - reward.mean()) / (reward.std() + 1e-4)",
            "        loss = -(dist.log_prob(act) * adv).mean()",
            "        opt.zero_grad(set_to_none=True)", "        scaler.scale(loss).backward()",
            "        scaler.step(opt)", "        scaler.update()",
            "        if step % EVERY == EVERY - 1 and len(pool) < CAPACITY:",
            f"            pool.append({stash})",
            "    passes += 1", "pool = None", 'return {"passes": passes}']
    imports = "import os\nimport time\nimport numpy as np\nimport torch"
    return {"imports": imports, "body": "\n".join(body),
            "inputs": [array("obs", [n, k["obs"]], "float32")], "knobs": {**k, "n_obs": n}}


# ── dqn_gpu_buffer (reserve) ────────────────────────────────────────────

_FRAME = (4, 84, 84)


def _dqn_obs_bytes(k: dict) -> int:
    return math.prod(_FRAME) if k["obs"] == "frames" else k["vec"] * 4


def _dqn_estimate(k: dict) -> float:
    per = _dqn_obs_bytes(k) * (2 if k["store_next"] else 1) + 13
    buf = k["capacity"] * per if k["buffer_on"] == "device" else 0
    net = (1.7e6 if k["obs"] == "frames" else 2 * k["vec"] * 512 + 512 * 512) * 4 * 5
    acts = k["batch"] * (_dqn_obs_bytes(k) * 4 * 3 + (32 * 20 * 20 * 4 * 4 if k["obs"] == "frames" else 0))
    staging = k["chunk"] * _dqn_obs_bytes(k) * 2
    return gib(buf + net + acts + staging) + 0.5


def _dqn_host(k: dict) -> float:
    per = _dqn_obs_bytes(k) * (2 if k["store_next"] else 1) + 13
    buf = k["capacity"] * per if k["buffer_on"] == "host" else 0
    return gib(buf + k["n"] * 2 * _dqn_obs_bytes(k)) + 1.0


def _dqn_draw(rng: Random) -> dict:
    obs = rng.choice(["frames", "frames", "vector"])
    return {"obs": obs, "vec": rng.choice([64, 256, 1024]),
            "capacity": rng.choice([50_000, 100_000, 200_000, 400_000, 800_000, 1_000_000]),
            "store_next": rng.random() < 0.5, "buffer_on": rng.choice(["device", "host"]),
            "batch": rng.choice([32, 128, 512]), "chunk": rng.choice([4, 32, 128]),
            "n": _odd(log_uniform(rng, 2000, 8000) * (1 if obs == "frames" else 4))}


def _dqn_gpu_buffer(rng: Random) -> dict:
    k = resample(rng, lambda r: _draw_until(r, _dqn_draw, lambda x: _dqn_host(x) <= _HOST_GIB - 2),
                 _dqn_estimate, cap_gib=30.0)
    frames = k["obs"] == "frames"
    net = ("torch.nn.Sequential(torch.nn.Conv2d(4, 32, 8, stride=4), torch.nn.ReLU(), "
           "torch.nn.Conv2d(32, 64, 4, stride=2), torch.nn.ReLU(), torch.nn.Conv2d(64, 64, 3), torch.nn.ReLU(), "
           "torch.nn.Flatten(), torch.nn.Linear(3136, 512), torch.nn.ReLU(), torch.nn.Linear(512, ACTIONS))"
           if frames else
           "torch.nn.Sequential(torch.nn.Linear(obs.shape[1], 512), torch.nn.ReLU(), torch.nn.Linear(512, 512), "
           "torch.nn.ReLU(), torch.nn.Linear(512, ACTIONS))")
    scale = ".float() / 255" if frames else ""
    buffer_on = "device" if k["buffer_on"] == "device" else '"cpu"'
    body = [*_head(rng),
            f'CAPACITY, BATCH, CHUNK, ACTIONS = {k["capacity"]}, {k["batch"]}, {k["chunk"]}, 18',
            f"BUFFER_ON = {buffer_on}",
            'PIN = BUFFER_ON == "cpu" and device == "cuda"',
            f"obs = torch.from_numpy(np.load(obs_path))  # {'(N, 4, 84, 84) uint8 frames' if frames else '(N, d)'}",
            "obs_buf = torch.zeros((CAPACITY, *obs.shape[1:]), dtype=obs.dtype, device=BUFFER_ON, pin_memory=PIN)"]
    if k["store_next"]:
        body.append("next_buf = torch.zeros((CAPACITY, *obs.shape[1:]), dtype=obs.dtype, device=BUFFER_ON, "
                    "pin_memory=PIN)")
    body += ["act_buf = torch.zeros(CAPACITY, dtype=torch.long, device=BUFFER_ON)",
             "rew_buf = torch.zeros(CAPACITY, device=BUFFER_ON)",
             "done_buf = torch.zeros(CAPACITY, device=BUFFER_ON)",
             f"q = {net}.to(device)",
             "target = copy.deepcopy(q)",
             "opt = torch.optim.Adam(q.parameters(), lr=1e-4)",
             "ptr, size = 0, 0",
             "t0 = time.monotonic()", "steps = 0",
             "while time.monotonic() - t0 < TIME_BUDGET_S:",
             "    for i in range(0, len(obs) - 1, CHUNK):",
             "        j = torch.arange(i, min(i + CHUNK, len(obs) - 1))",
             "        slots = (ptr + torch.arange(len(j))) % CAPACITY",
             "        obs_buf[slots.to(BUFFER_ON)] = obs[j].to(BUFFER_ON)"]
    if k["store_next"]:
        body.append("        next_buf[slots.to(BUFFER_ON)] = obs[j + 1].to(BUFFER_ON)")
    body += ["        act_buf[slots.to(BUFFER_ON)] = (j % ACTIONS).to(BUFFER_ON)",
             "        rew_buf[slots.to(BUFFER_ON)] = (j % 7 == 0).float().to(BUFFER_ON)",
             "        done_buf[slots.to(BUFFER_ON)] = (j % 500 == 499).float().to(BUFFER_ON)",
             "        ptr, size = (ptr + len(j)) % CAPACITY, min(CAPACITY, size + len(j))",
             "        k = torch.randint(0, max(1, size - 1), (BATCH,), device=BUFFER_ON)",
             f"        o = obs_buf[k].to(device, non_blocking=True){scale}",
             (f"        o2 = next_buf[k].to(device, non_blocking=True){scale}" if k["store_next"] else
              f"        o2 = obs_buf[(k + 1) % CAPACITY].to(device, non_blocking=True){scale}"),
             "        a = act_buf[k].to(device)[:, None]",
             "        r, d = rew_buf[k].to(device), done_buf[k].to(device)",
             "        with torch.no_grad():",
             "            y = r + 0.99 * target(o2).max(1).values * (1 - d)",
             "        loss = torch.nn.functional.smooth_l1_loss(q(o).gather(1, a).squeeze(1), y)",
             "        opt.zero_grad(set_to_none=True)", "        loss.backward()", "        opt.step()",
             "        steps += 1",
             "        if steps % 1000 == 0:", "            target.load_state_dict(q.state_dict())",
             'return {"steps": steps}']
    spec = (array("obs", [k["n"], *_FRAME], "uint8") if frames else array("obs", [k["n"], k["vec"]], "float32"))
    return {"imports": "import copy\nimport os\nimport time\nimport numpy as np\nimport torch",
            "body": "\n".join(body), "inputs": [spec], "knobs": k}


# ── clip_contrastive (reserve) ──────────────────────────────────────────

_CLIP_VOCAB = 49408
_CLIP_HELPERS = '''class TextTower(torch.nn.Module):
    def __init__(self, vocab, width, dim):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, width)
        self.mlp = torch.nn.Sequential(torch.nn.Linear(width, width), torch.nn.GELU(), torch.nn.Linear(width, dim))

    def forward(self, ids):
        return self.mlp(self.emb(ids).mean(dim=1))


def clip_loss(zi, zt, scale, labels):
    zi, zt = torch.nn.functional.normalize(zi, dim=1), torch.nn.functional.normalize(zt, dim=1)
    logits = (scale.exp() * zi @ zt.T).float()  # (B, B)
    return (torch.nn.functional.cross_entropy(logits, labels) + torch.nn.functional.cross_entropy(logits.T, labels)) / 2'''


def _clip_params(k: dict) -> tuple[float, float]:
    w, d = k["width"], k["dim"]
    dense = 3072 * w + w * w + w * d + w * w + w * d
    return dense, dense + _CLIP_VOCAB * w


def _clip_estimate(k: dict) -> float:
    b, w = k["batch"], k["width"]
    _, p = _clip_params(k)
    state = p * 16 + (p * 2 if k["amp"] else 0)
    rows = k["micro"] if k["gradcache"] else b
    towers = rows * (3072 * 4 * 2 + w * 4 * 6 + k["seq"] * w * 4 * 2)
    logits = b * b * (4 * 5 + (2 if k["amp"] else 0))
    embeds = b * k["dim"] * 4 * 6
    return gib(state + towers + logits + embeds) + 0.5


def _clip_step_s(k: dict) -> float:
    dense, _ = _clip_params(k)
    flops = (8 if k["gradcache"] else 6) * k["batch"] * dense + 6 * k["batch"] ** 2 * k["dim"]
    return flops / (_T4_FP16 if k["amp"] else _T4_FP32)


def _clip_draw(rng: Random) -> dict:
    return {"batch": rng.choice([2048, 4096, 8192, 16384, 32768]), "dim": rng.choice([256, 512, 1024]),
            "width": rng.choice([512, 1024, 2048]), "seq": rng.choice([32, 77]), "gradcache": rng.random() < 0.4,
            "micro": rng.choice([512, 1024, 2048]), "amp": rng.random() < 0.6}


def _clip_contrastive(rng: Random) -> dict:
    k = resample(rng, lambda r: _draw_until(r, _clip_draw, lambda x: _clip_step_s(x) < 6.0), _clip_estimate,
                 cap_gib=30.0)
    n = _odd(log_uniform(rng, 2e4, 8e4))
    body = [*_head(rng), *_amp(k["amp"]),
            f'B, DIM, WIDTH, MICRO = {k["batch"]}, {k["dim"]}, {k["width"]}, {k["micro"]}',
            "images = torch.from_numpy(np.load(images_path))  # (N, 3, 32, 32) uint8",
            "tokens = torch.from_numpy(np.load(tokens_path).astype(np.int64))  # (N, seq) token ids",
            ("image_tower = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 32 * 32, WIDTH), "
             "torch.nn.GELU(), torch.nn.Linear(WIDTH, WIDTH), torch.nn.GELU(), torch.nn.Linear(WIDTH, DIM)).to(device)"),
            f"text_tower = TextTower({_CLIP_VOCAB}, WIDTH, DIM).to(device)",
            "scale = torch.nn.Parameter(torch.tensor(2.659, device=device))",
            "opt = torch.optim.AdamW([*image_tower.parameters(), *text_tower.parameters(), scale], lr=1e-4)",
            "labels = torch.arange(B, device=device)",
            "t0 = time.monotonic()", "steps = 0",
            "while time.monotonic() - t0 < TIME_BUDGET_S:",
            "    idx = (torch.arange(B) + steps * B) % len(images)",
            "    xi, xt = images[idx].to(device).float().div_(255), tokens[idx].to(device)",
            "    opt.zero_grad(set_to_none=True)"]
    ac = "torch.autocast(device_type=device, dtype=torch.float16, enabled=AMP)"
    if k["gradcache"]:
        body += ["    with torch.no_grad(), " + ac + ":",
                 "        zi = torch.cat([image_tower(c) for c in xi.split(MICRO)])",
                 "        zt = torch.cat([text_tower(c) for c in xt.split(MICRO)])",
                 "    zi, zt = zi.float().requires_grad_(), zt.float().requires_grad_()",
                 "    with " + ac + ":",
                 "        loss = clip_loss(zi, zt, scale, labels)",
                 "    scaler.scale(loss).backward()  # gradients of the embeddings, then the towers by micro-batch",
                 "    for tower, x, g in ((image_tower, xi, zi.grad), (text_tower, xt, zt.grad)):",
                 "        for c, gc in zip(x.split(MICRO), g.split(MICRO)):",
                 "            with " + ac + ":",
                 "                out = tower(c)",
                 "            out.float().backward(gc)"]
    else:
        body += ["    with " + ac + ":",
                 "        loss = clip_loss(image_tower(xi), text_tower(xt), scale, labels)",
                 "    scaler.scale(loss).backward()"]
    body += ["    scaler.step(opt)", "    scaler.update()", "    steps += 1", 'return {"steps": steps}']
    return {"imports": "import os\nimport time\nimport numpy as np\nimport torch", "helpers": _CLIP_HELPERS,
            "body": "\n".join(body),
            "inputs": [array("images", [n, 3, 32, 32], "uint8"),
                       {**array("tokens", [n, k["seq"]], "int32"), "high": _CLIP_VOCAB}],
            "knobs": {**k, "n_pairs": n}}


_GPU = {"category": "gpu", "process_tree": False, "gpu": True}

FAMILIES: tuple[Family, ...] = (
    Family("grpo_lm", "rollout_kv", _grpo_lm, ("torch", "numpy"), size_range=(0.5, 2.0), category="gpu",
           process_tree=False, novelty="familiar", gpu=True, estimate=_grpo_estimate),
    Family("alloc_fragment", "allocator_fragmentation", _alloc_fragment, ("torch", "numpy"), size_range=(0.5, 2.0),
           novelty="familiar", estimate=_frag_estimate, **_GPU),
    Family("diffusion_infer", "attention_resolution", _diffusion_infer, ("torch", "numpy"), size_range=(0.5, 2.0),
           novelty="familiar", estimate=_diff_estimate, **_GPU),
    Family("gnn_sampling", "fanout_explosion", _gnn_sampling, ("torch", "pandas", "pyarrow"), size_range=(0.5, 2.0),
           novelty="familiar", estimate=_gnn_estimate, **_GPU),
    Family("xgboost_cuda", "ellpack", _xgboost_cuda, ("xgboost", "pandas", "pyarrow"), size_range=(0.5, 2.0),
           novelty="new_library", estimate=_xgb_estimate, **_GPU),
    Family("league_snapshots", "snapshot_pool", _league_snapshots, ("torch", "numpy"), size_range=(0.5, 2.0),
           novelty="familiar", estimate=_league_estimate, **_GPU),
    Family("dqn_gpu_buffer", "buffer_placement", _dqn_gpu_buffer, ("torch", "numpy"), size_range=(0.5, 2.0),
           novelty="familiar", reserve=True, estimate=_dqn_estimate, **_GPU),
    Family("clip_contrastive", "pairwise_logits", _clip_contrastive, ("torch", "numpy"), size_range=(0.5, 2.0),
           novelty="familiar", reserve=True, estimate=_clip_estimate, **_GPU),
)
