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
"""

from __future__ import annotations

from random import Random

from .kit import Family, array, budget, gib, log_uniform, resample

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


FAMILIES: tuple[Family, ...] = (
    Family("grpo_lm", "rollout_kv", _grpo_lm, ("torch", "numpy"), size_range=(0.5, 2.0), category="gpu",
           process_tree=False, novelty="familiar", gpu=True, estimate=_grpo_estimate),
)
