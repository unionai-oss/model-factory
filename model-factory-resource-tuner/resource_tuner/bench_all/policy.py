"""The combined bench's learned policy: one decision model, three heads, two
ways to train it.

**The model** is the benches' Jev-style pointer decision model (an LLM torso
+ LoRA whose LM head is replaced by a head that scores each option *token*
in the prompt against the answer slot), with three decisions instead of
two: memory, CPU, and GPU-or-none. One forward pass gives a distribution
over every axis; no tokens are generated.

**Supervised** (``train_supervised``, the ``jev-pointer`` arm): cross-entropy
on each axis's oracle cell, masked where an axis was not measured (a GPU
task's host memory and cores come with its instance). This is what every
bench's decision arm does: imitate the cheapest-that-fits label, then
decode the calibrated distribution by each bench's decoder.

**RL** (``train_rl``, the ``rl-pointer`` arm): starting from the supervised
model, maximize the *joint* reward directly -- minus the run's regret ratio
under ``scoring.cost``, the same simulator the leaderboard scores with
(OOM retries, CPU throttling replayed against the measured series, CUDA
OOMs up the device ladder, a missing or a needless GPU). GRPO without
generation: for each prompt, K joint actions are sampled from the three
heads (one forward pass), each is scored by the simulator, advantages are
the group-normalized rewards, and the loss is the policy gradient plus a
KL penalty to the supervised policy. What imitation cannot see and RL can:
the axes interact (on a GPU node, memory and CPU are free; on a CPU node,
a GPU is the most expensive mistake there is), and under-asking costs more
than over-asking by an amount the label does not carry.

torch is imported inside functions, as in ``bench.llm_arms``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..bench.llm_arms import (
    TrainConfig,
    _answer_states,
    _autocast,
    _batches,
    _device,
    _load,
    _pad,
    _prompt_ids,
    _scaler,
    _schedule,
    fit_temperature,
    softmax,
)
from . import grid, prompting, scoring

AXES = ("memory", "cpu", "gpu")
SIZES = (grid.N_MEM, grid.N_CPU, grid.N_GPU)


@dataclass
class RLConfig:
    k_samples: int = 16  # joint actions per prompt (one forward pass)
    prompts: int = 6000  # training prompts for the RL phase
    batch_size: int = 8
    grad_accum: int = 2
    lr_lora: float = 3e-5
    lr_head: float = 1e-4
    kl_beta: float = 0.05
    epochs: int = 1
    seed: int = 0


def option_offsets(tok) -> list[list[int]]:
    """Offsets from the last prompt token to each option's last token, per axis."""
    probe = {"task_code": "x = 1", "inputs_desc": "x: npy, 1 KiB, shape=(1,), dtype=uint8", "history_json": "[]"}
    text = tok.apply_chat_template(prompting.messages(probe), tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    spans, n = enc["offset_mapping"], len(enc["input_ids"])
    base = text.rindex("### Options\n")

    def last_token_of(char_end: int) -> int:
        for i, (a, b) in enumerate(spans):
            if a < char_end <= b:
                return i
        raise ValueError(f"no token covers char {char_end}")

    out = []
    for key, options in zip(prompting.KEYS, prompting.OPTIONS):
        pos = text.index(f"{key}: ", base) + len(key) + 2
        offs = []
        for opt in options:
            pos = text.index(opt, pos) + len(opt)
            offs.append(n - 1 - last_token_of(pos))
        out.append(offs)
    return out


def head_module(hidden: int, offsets: list[list[int]], d: int = 256):
    import torch

    class TriPointer(torch.nn.Module):
        """q(answer slot) . k(option token), for each of the three decisions."""

        def __init__(self):
            super().__init__()
            for i, off in enumerate(offsets):
                self.register_buffer(f"off{i}", torch.tensor(off))
            self.norm = torch.nn.LayerNorm(hidden)
            self.q = torch.nn.ModuleList([torch.nn.Linear(hidden, d) for _ in offsets])
            self.k = torch.nn.ModuleList([torch.nn.Linear(hidden, d) for _ in offsets])
            self.scale = d ** -0.5

        def forward(self, H, last):
            b = torch.arange(H.size(0), device=H.device)
            a = self.norm(H[b, last].float())
            out = []
            for i in range(len(self.q)):
                off = getattr(self, f"off{i}")
                opts = self.norm(H[b[:, None], last[:, None] - off[None, :]].float())
                out.append((self.q[i](a)[:, None, :] * self.k[i](opts)).sum(-1) * self.scale)
            return out

    return TriPointer()


def labels(row: dict) -> tuple[int, int, int]:
    """Oracle cells; -1 where the axis is not scored (ignored by the loss)."""
    return int(row["label_mem"]), int(row["label_cpu"]), int(row["label_gpu"])


def _ids(tok, rows, cfg: TrainConfig) -> list[list[int]]:
    return [_prompt_ids(tok, r, cfg.max_len, prompting.SPEC) for r in rows]


def build(cfg: TrainConfig):
    tok, model = _load(cfg, causal=False)
    head = head_module(model.config.hidden_size, option_offsets(tok)).to(_device())
    return tok, model, head


def train_supervised(train: list[dict], cfg: TrainConfig, log=print, passes: list[list[int]] | None = None):
    """``passes``: the row indices of each pass (default: every row, ``cfg.epochs`` times).
    Round 25's G-12 trains on a sample-matched draw, a full pass and a partial one
    (``g_track.sample_matched``), so no row meets its own copy in a length-sorted batch."""
    import torch

    torch.manual_seed(cfg.seed)
    tok, model, head = build(cfg)
    ids = _ids(tok, train, cfg)
    items = [(ids[i], *labels(r)) for i, r in enumerate(train)]
    passes = passes if passes is not None else [list(range(len(items)))] * cfg.epochs
    params = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg.lr_lora},
              {"params": head.parameters(), "lr": cfg.lr_head}]
    opt = torch.optim.AdamW(params, weight_decay=0.0)
    steps = sum(math.ceil(len(p) / cfg.batch_size / cfg.grad_accum) for p in passes)
    sched = _schedule(opt, steps, cfg.warmup_frac)
    rng = np.random.default_rng(cfg.seed)
    scaler = _scaler()
    history, step = [], 0
    model.train()
    for epoch, idx in enumerate(passes):
        running = []
        sub = [items[k] for k in idx]
        for i, batch in enumerate(_batches(sub, cfg.batch_size, key=lambda k: len(sub[k][0]), shuffle_rng=rng)):
            x, mask = _pad([b[0] for b in batch], tok.pad_token_id)
            with _autocast():
                H, last = _answer_states(model, x.to(_device()), mask.to(_device()))
            logits = head(H, last)
            loss = 0.0
            for a, lg in enumerate(logits):
                y = torch.tensor([b[1 + a] for b in batch], device=_device())
                if (y >= 0).any():
                    loss = loss + torch.nn.functional.cross_entropy(lg, y, ignore_index=-1)
            scaler.scale(loss / cfg.grad_accum).backward()
            running.append(float(loss.detach()))
            if (i + 1) % cfg.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], 1.0)
                scaler.step(opt), scaler.update(), sched.step(), opt.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0:
                    log(f"[sup] epoch {epoch} step {step}/{steps} loss {np.mean(running[-40:]):.4f}")
        history.append({"epoch": epoch, "loss": float(np.mean(running))})
    model.eval()
    return tok, model, head, history


def logits(tok, model, head, rows: list[dict], cfg: TrainConfig, batch_size: int = 16) -> list[np.ndarray]:
    import torch

    ids = _ids(tok, rows, cfg)
    out = [np.zeros((len(rows), n), dtype=np.float32) for n in SIZES]
    order = sorted(range(len(rows)), key=lambda k: len(ids[k]))
    with torch.no_grad():
        for s in range(0, len(order), batch_size):
            idx = order[s : s + batch_size]
            x, mask = _pad([ids[k] for k in idx], tok.pad_token_id)
            with _autocast():
                H, last = _answer_states(model, x.to(_device()), mask.to(_device()))
            for a, lg in enumerate(head(H, last)):
                out[a][idx] = lg.float().cpu().numpy()
    return out


def train_rl(tok, model, head, train: list[dict], cfg: TrainConfig, rl: RLConfig, log=print) -> list[dict]:
    """GRPO over the three heads, from the supervised policy, against `scoring.reward`."""
    import torch

    torch.manual_seed(rl.seed)
    rng = np.random.default_rng(rl.seed)
    rows = list(train)
    rng.shuffle(rows)
    rows = rows[: rl.prompts] if rl.prompts else rows
    # the reference policy: the supervised model's distributions, once, before any update
    model.eval()
    ref = [torch.tensor(softmax(z), dtype=torch.float32) for z in logits(tok, model, head, rows, cfg)]
    ids = _ids(tok, rows, cfg)
    items = list(range(len(rows)))
    params = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": rl.lr_lora},
              {"params": head.parameters(), "lr": rl.lr_head}]
    opt = torch.optim.AdamW(params, weight_decay=0.0)
    steps = math.ceil(len(items) / rl.batch_size / rl.grad_accum) * rl.epochs
    sched = _schedule(opt, steps, 0.05)
    scaler = _scaler()
    model.train()
    log_rows, step, window = [], 0, []
    for epoch in range(rl.epochs):
        for i, batch in enumerate(_batches(items, rl.batch_size, key=lambda k: len(ids[k]), shuffle_rng=rng)):
            x, mask = _pad([ids[k] for k in batch], tok.pad_token_id)
            with _autocast():
                H, last = _answer_states(model, x.to(_device()), mask.to(_device()))
            lgs = head(H, last)
            logps = [torch.log_softmax(lg.float(), -1) for lg in lgs]  # (B, n_axis)
            with torch.no_grad():
                acts = [torch.distributions.Categorical(logits=lp).sample((rl.k_samples,)).T for lp in logps]  # (B, K)
            acts_np = [a.cpu().numpy() for a in acts]
            R = np.zeros((len(batch), rl.k_samples), dtype=np.float32)
            for b, k in enumerate(batch):
                r = rows[k]
                for j in range(rl.k_samples):
                    R[b, j] = scoring.reward(r, int(acts_np[0][b, j]), int(acts_np[1][b, j]), int(acts_np[2][b, j]))
            adv = (R - R.mean(1, keepdims=True)) / (R.std(1, keepdims=True) + 1e-3)
            adv_t = torch.tensor(adv, device=_device())
            # a GPU task's memory and CPU do not move its reward: their log-probs are left out
            gpu_task = torch.tensor([rows[k]["source"] == "gpu" for k in batch], device=_device())
            lp_sum = torch.zeros_like(adv_t)
            kl = torch.zeros(len(batch), device=_device())
            for a, lp in enumerate(logps):
                taken = lp.gather(1, acts[a])  # (B, K)
                keep = torch.ones_like(gpu_task, dtype=torch.float32) if a == 2 else (~gpu_task).float()
                lp_sum = lp_sum + taken * keep[:, None]
                p_ref = ref[a][batch].to(_device())
                kl = kl + keep * (lp.exp() * (lp - torch.log(p_ref.clamp_min(1e-8)))).sum(-1)
            loss = -(adv_t * lp_sum).mean() + rl.kl_beta * kl.mean()
            scaler.scale(loss / rl.grad_accum).backward()
            window.append((float(R.mean()), float(kl.mean().detach())))
            if (i + 1) % rl.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], 1.0)
                scaler.step(opt), scaler.update(), sched.step(), opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    w = np.array(window[-20:])
                    entry = {"step": step, "mean_reward": float(w[:, 0].mean()), "kl": float(w[:, 1].mean())}
                    log_rows.append(entry)
                    log(f"[rl] step {step}/{steps} reward {entry['mean_reward']:.3f} kl {entry['kl']:.4f}")
    model.eval()
    return log_rows


# ── round 25, G-1 and G-2: cost-sensitive fine-tuning from the supervised model ──


def rl_prompt_rows(train: list[dict], rl: RLConfig) -> tuple[list[dict], np.random.Generator]:
    """The rows ``train_rl`` trains on, and its generator as it leaves the draw (the
    batch order continues from it): the same prompts and order for G-1/G-2 as for RL."""
    rng = np.random.default_rng(rl.seed)
    rows = list(train)
    rng.shuffle(rows)
    return (rows[: rl.prompts] if rl.prompts else rows), rng


def costsens_target(row: dict) -> tuple[int, int, int]:
    """G-1's target: the cheapest request (``scoring.cheapest_action``, ties to the smaller),
    with ``labels``' mask: -1 on a GPU task's memory and CPU (they come with the instance)."""
    m, c, g = scoring.cheapest_action(row)
    if row["source"] == "gpu":
        return -1, -1, int(g)
    return int(m), int(c), int(g)


def expected_cost(logps, R, cap: float | None = None):
    """G-2: E_p[min(ratio, cap)] per row under the per-axis product distribution,
    sum_{m,c,g} p(m) p(c) p(g) R[m, c, g], with R the ``scoring.reward_tensor`` [B, 17, 16, 18].
    A GPU task's R is constant over memory and CPU, so those heads get no gradient from it."""
    import torch

    pm, pc, pg = (lp.exp() for lp in logps)
    Rc = R if cap is None else torch.clamp(R, max=cap)
    return torch.einsum("bm,bc,bg,bmcg->b", pm, pc, pg, Rc)


def _finetune(tok, model, head, train: list[dict], cfg: TrainConfig, rl: RLConfig, batch_loss, kl_beta: float,
              tag: str, log=print) -> list[dict]:
    """``train_rl``'s loop (prompts, batches, optimizer, schedule, KL to the supervised policy)
    with an exact loss instead of sampled actions: ``batch_loss(rows, logps) -> (loss, stats)``."""
    import torch

    torch.manual_seed(rl.seed)
    rows, rng = rl_prompt_rows(train, rl)
    model.eval()
    ref = ([torch.tensor(softmax(z), dtype=torch.float32) for z in logits(tok, model, head, rows, cfg)]
           if kl_beta > 0 else None)
    ids = _ids(tok, rows, cfg)
    items = list(range(len(rows)))
    params = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": rl.lr_lora},
              {"params": head.parameters(), "lr": rl.lr_head}]
    opt = torch.optim.AdamW(params, weight_decay=0.0)
    steps = math.ceil(len(items) / rl.batch_size / rl.grad_accum) * rl.epochs
    sched = _schedule(opt, steps, 0.05)
    scaler = _scaler()
    model.train()
    log_rows, step, window = [], 0, []
    for epoch in range(rl.epochs):
        for i, batch in enumerate(_batches(items, rl.batch_size, key=lambda k: len(ids[k]), shuffle_rng=rng)):
            x, mask = _pad([ids[k] for k in batch], tok.pad_token_id)
            with _autocast():
                H, last = _answer_states(model, x.to(_device()), mask.to(_device()))
            logps = [torch.log_softmax(lg.float(), -1) for lg in head(H, last)]
            loss, stat = batch_loss([rows[k] for k in batch], logps)
            kl = torch.zeros((), device=_device())
            if ref is not None:
                gpu_task = torch.tensor([rows[k]["source"] == "gpu" for k in batch], device=_device())
                klb = torch.zeros(len(batch), device=_device())
                for a, lp in enumerate(logps):
                    keep = torch.ones_like(gpu_task, dtype=torch.float32) if a == 2 else (~gpu_task).float()
                    p_ref = ref[a][batch].to(_device())
                    klb = klb + keep * (lp.exp() * (lp - torch.log(p_ref.clamp_min(1e-8)))).sum(-1)
                kl = klb.mean()
                loss = loss + kl_beta * kl
            scaler.scale(loss / rl.grad_accum).backward()
            window.append((float(stat), float(kl.detach())))
            if (i + 1) % rl.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], 1.0)
                scaler.step(opt), scaler.update(), sched.step(), opt.zero_grad(set_to_none=True)
                step += 1
                if step % 10 == 0:
                    w = np.array(window[-20:])
                    entry = {"step": step, "objective": float(w[:, 0].mean()), "kl": float(w[:, 1].mean())}
                    log_rows.append(entry)
                    log(f"[{tag}] step {step}/{steps} objective {entry['objective']:.4f} kl {entry['kl']:.4f}")
    model.eval()
    return log_rows


def train_costsens(tok, model, head, train: list[dict], cfg: TrainConfig, rl: RLConfig,
                   targets: dict[str, tuple[int, int, int]] | None = None, log=print) -> list[dict]:
    """G-1: cross-entropy to the cheapest request (``costsens_target``) instead of the label
    cell, from the supervised model, on RL's prompts, steps and learning rates. No KL term:
    it is supervision. ``targets`` (run_id -> cells) can be precomputed; else computed here."""
    import torch

    def batch_loss(rows, logps):
        tg = [targets[r["run_id"]] if targets is not None else costsens_target(r) for r in rows]
        loss = torch.zeros((), device=_device())
        for a, lp in enumerate(logps):
            y = torch.tensor([t[a] for t in tg], device=_device())
            if (y >= 0).any():
                loss = loss + torch.nn.functional.nll_loss(lp, y, ignore_index=-1)
        return loss, loss.detach()

    return _finetune(tok, model, head, train, cfg, rl, batch_loss, 0.0, "costsens", log)


def train_expected_cost(tok, model, head, train: list[dict], cfg: TrainConfig, rl: RLConfig,
                        R: dict[str, np.ndarray], cap: float | None = scoring.REWARD_CAP,
                        weights: dict[str, float] | None = None, log=print) -> list[dict]:
    """G-2: minimize the exact expected cost ratio E_p[min(ratio, cap)] (``expected_cost``)
    with RL's KL to the supervised policy (``rl.kl_beta``), on RL's prompts and steps. ``R``:
    run_id -> ``scoring.reward_tensor`` (precomputed); ``weights``: run_id -> row weight
    (the dollar-weighted variant: the cheapest request's cost, normalized to mean 1)."""
    import torch

    def batch_loss(rows, logps):
        Rt = torch.tensor(np.stack([R[r["run_id"]] for r in rows]), dtype=torch.float32, device=_device())
        e = expected_cost(logps, Rt, cap)
        w = (torch.tensor([weights[r["run_id"]] for r in rows], dtype=torch.float32, device=_device())
             if weights is not None else torch.ones_like(e))
        return (w * e).mean(), e.detach().mean()

    return _finetune(tok, model, head, train, cfg, rl, batch_loss, rl.kl_beta, "expcost", log)


def calibrate(val_logits: list[np.ndarray], val_rows: list[dict]) -> list[float]:
    """One temperature per axis, fit on the val rows where that axis is measured."""
    temps = []
    for a, z in enumerate(val_logits):
        y = np.array([labels(r)[a] for r in val_rows])
        keep = y >= 0
        temps.append(fit_temperature(z[keep], y[keep]) if keep.any() else 1.0)
    return temps


def probs(lgs: list[np.ndarray], temps: list[float]) -> list[np.ndarray]:
    return [softmax(z / t) for z, t in zip(lgs, temps)]


# ── round 25, G-8 and G-9: numeric heads (a mixture density over log2 need) ──

#: G-8: components per axis of the log-normal mixture (a Gaussian mixture over log2 need).
MIX_K = 4
#: Where each axis's log2 need lives (memory MiB, cores, GPU GiB): the mixture means are
#: ``loc + scale * raw``, so the head starts in range on every axis.
NUM_LOC = (11.0, 0.0, 3.0)
NUM_SCALE = (3.0, 2.0, 2.0)
#: G-9: the residual head's ``loc``/``scale`` (log2 need - log2 rule: near 0).
RES_LOC = (0.0, 0.0, 0.0)
RES_SCALE = (1.0, 1.0, 1.0)
#: The smallest component sigma, in doublings (memory cells are half a doubling apart).
SIGMA_MIN = 0.02
NUMERIC_HEADS = ("density", "residual")


def numeric_head_module(hidden: int, k: int = MIX_K, d: int = 256, loc=NUM_LOC, scale=NUM_SCALE):
    """G-8's ``NumericHead``: on the last-token state (the answer slot ``head_module`` reads), a
    ``k``-component Gaussian mixture over log2 need for each axis: [(weight logits, means, sigmas)],
    each [B, k]. With ``loc=RES_LOC, scale=RES_SCALE`` it is G-9's residual head (log2 need minus
    log2 of the rule's request)."""
    import torch

    class NumericHead(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = torch.nn.LayerNorm(hidden)
            self.body = torch.nn.Sequential(torch.nn.Linear(hidden, d), torch.nn.GELU())
            self.out = torch.nn.ModuleList([torch.nn.Linear(d, 3 * k) for _ in loc])
            self.register_buffer("loc", torch.tensor(loc, dtype=torch.float32))
            self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
            with torch.no_grad():  # components start spread over +-1 scale, not on top of each other
                for lin in self.out:
                    lin.bias.zero_()
                    lin.bias[k : 2 * k] = torch.linspace(-1.0, 1.0, k)

        def forward(self, H, last):
            b = torch.arange(H.size(0), device=H.device)
            a = self.body(self.norm(H[b, last].float()))
            out = []
            for i, lin in enumerate(self.out):
                z = lin(a).view(-1, 3, k)
                mu = self.loc[i] + self.scale[i] * z[:, 1]
                sigma = torch.nn.functional.softplus(z[:, 2]) + SIGMA_MIN
                out.append((z[:, 0], mu, sigma))
            return out

    return NumericHead()


def mixture_nll(w_logits, mu, sigma, y):
    """Mean negative log-likelihood of ``y`` [B] (log2 need; NaN = not measured, left out) under
    the mixture [B, k]; 0 when no row of the batch is measured on this axis."""
    import torch

    keep = ~torch.isnan(y)
    if not bool(keep.any()):
        return torch.zeros((), device=y.device)
    yy = y[keep][:, None]
    lw = torch.log_softmax(w_logits[keep].float(), -1)
    s = sigma[keep].float()
    logn = -0.5 * ((yy - mu[keep].float()) / s) ** 2 - torch.log(s) - 0.5 * math.log(2 * math.pi)
    return -torch.logsumexp(lw + logn, -1).mean()


def need_targets(row: dict) -> tuple[float, float, float]:
    """log2 need per axis, NaN where the axis is not measured: a CPU task's memory (``need_mib``,
    the label's quantity) and CPU (``need_cores``, floored at 0.05 as the trees floor it), a GPU
    task's GPU memory peak (floored at 0.1 GiB)."""
    if row["source"] == "gpu":
        return float("nan"), float("nan"), math.log2(max(float(row["peak_gpu_gib"]), 0.1))
    return math.log2(float(row["need_mib"])), math.log2(max(float(row["need_cores"]), 0.05)), float("nan")


def build_numeric(cfg: TrainConfig):
    """``build`` plus the two numeric heads (``density``: G-8; ``residual``: G-9)."""
    tok, model, head = build(cfg)
    return tok, model, head, numeric_heads(model.config.hidden_size).to(_device())


def numeric_heads(hidden: int):
    import torch

    return torch.nn.ModuleDict({"density": numeric_head_module(hidden),
                                "residual": numeric_head_module(hidden, loc=RES_LOC, scale=RES_SCALE)})


def train_numeric(train: list[dict], cfg: TrainConfig, rule_log2: dict[str, tuple[float, float, float]],
                  ce_weight: float = 0.5, log=print):
    """G-8 and G-9 on one torso (``train_supervised``'s recipe, batches and schedule): the loss is
    the density head's NLL of log2 need + the residual head's NLL of (log2 need - ``rule_log2``)
    + ``ce_weight`` x the pointer head's cell cross-entropy (the auxiliary loss; its calibrated
    P(no GPU) is the read-out's GPU decision). ``rule_log2``: run_id -> log2 of the rule's
    request per axis (``g8_g9.rule_log2``)."""
    import torch

    torch.manual_seed(cfg.seed)
    tok, model, head, heads = build_numeric(cfg)
    ids = _ids(tok, train, cfg)
    items = []
    for i, r in enumerate(train):
        y = need_targets(r)
        base = rule_log2[r["run_id"]]
        items.append((ids[i], *labels(r), y, tuple(a - b for a, b in zip(y, base))))
    passes = [list(range(len(items)))] * cfg.epochs
    params = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg.lr_lora},
              {"params": [*head.parameters(), *heads.parameters()], "lr": cfg.lr_head}]
    opt = torch.optim.AdamW(params, weight_decay=0.0)
    steps = sum(math.ceil(len(p) / cfg.batch_size / cfg.grad_accum) for p in passes)
    sched = _schedule(opt, steps, cfg.warmup_frac)
    rng = np.random.default_rng(cfg.seed)
    scaler = _scaler()
    history, step = [], 0
    model.train()
    for epoch, idx in enumerate(passes):
        running = []
        sub = [items[k] for k in idx]
        for i, batch in enumerate(_batches(sub, cfg.batch_size, key=lambda k: len(sub[k][0]), shuffle_rng=rng)):
            x, mask = _pad([b[0] for b in batch], tok.pad_token_id)
            with _autocast():
                H, last = _answer_states(model, x.to(_device()), mask.to(_device()))
            ce = torch.zeros((), device=_device())
            for a, lg in enumerate(head(H, last)):
                y = torch.tensor([b[1 + a] for b in batch], device=_device())
                if (y >= 0).any():
                    ce = ce + torch.nn.functional.cross_entropy(lg, y, ignore_index=-1)
            parts = {"ce": ce}
            for name, col in (("density", 4), ("residual", 5)):
                nll = torch.zeros((), device=_device())
                for a, (wl, mu, sg) in enumerate(heads[name](H, last)):
                    y = torch.tensor([b[col][a] for b in batch], dtype=torch.float32, device=_device())
                    nll = nll + mixture_nll(wl, mu, sg, y)
                parts[name] = nll
            loss = parts["density"] + parts["residual"] + ce_weight * ce
            scaler.scale(loss / cfg.grad_accum).backward()
            running.append([float(loss.detach()), *(float(parts[k].detach()) for k in ("density", "residual", "ce"))])
            if (i + 1) % cfg.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_([p for g in params for p in g["params"]], 1.0)
                scaler.step(opt), scaler.update(), sched.step(), opt.zero_grad(set_to_none=True)
                step += 1
                if step % 20 == 0:
                    m = np.mean(running[-40:], axis=0)
                    log(f"[numeric] epoch {epoch} step {step}/{steps} loss {m[0]:.4f} density {m[1]:.4f} "
                        f"residual {m[2]:.4f} ce {m[3]:.4f}")
                    history.append({"step": step, "loss": float(m[0]), "density": float(m[1]),
                                    "residual": float(m[2]), "ce": float(m[3])})
        history.append({"epoch": epoch, "loss": float(np.mean([r[0] for r in running]))})
    model.eval()
    return tok, model, head, heads, history


def numeric_outputs(tok, model, head, heads, rows: list[dict], cfg: TrainConfig, batch_size: int = 16) -> dict:
    """One forward pass per row: the pointer head's logits (``logits``' layout) and each numeric
    head's mixture per axis, as numpy: {"logits": [3 x [n, size]], "<head>": [3 x (w, mu, sigma)],
    each [n, k]}."""
    import torch

    ids = _ids(tok, rows, cfg)
    n = len(rows)
    out: dict = {"logits": [np.zeros((n, s), dtype=np.float32) for s in SIZES]}
    for name in heads:
        out[name] = [tuple(np.zeros((n, MIX_K), dtype=np.float32) for _ in range(3)) for _ in AXES]
    order = sorted(range(n), key=lambda k: len(ids[k]))
    with torch.no_grad():
        for s in range(0, n, batch_size):
            idx = order[s : s + batch_size]
            x, mask = _pad([ids[k] for k in idx], tok.pad_token_id)
            with _autocast():
                H, last = _answer_states(model, x.to(_device()), mask.to(_device()))
            for a, lg in enumerate(head(H, last)):
                out["logits"][a][idx] = lg.float().cpu().numpy()
            for name in heads:
                for a, trio in enumerate(heads[name](H, last)):
                    for j, t in enumerate(trio):
                        out[name][a][j][idx] = t.float().cpu().numpy()
    return out
