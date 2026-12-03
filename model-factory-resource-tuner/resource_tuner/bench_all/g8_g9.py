"""Round 25, G-8 (a density head, decoded by exact expected cost) and G-9 (a residual on the rule).

**G-8.** The decision model gets a ``NumericHead`` (``policy.numeric_head_module``): a
4-component Gaussian mixture over log2 need per axis (a log-normal mixture over need), on the
same last-token state the pointer head reads, trained by the NLL of log2 need with the cell
cross-entropy as an auxiliary loss. The mixture is integrated exactly over every grid cell
(``mixture_cell_probs``: the cost model's OOM line is the cell edge, so cost is constant in need
within a memory or GPU cell) and the request is argmin_a sum_cells P(cell) T[cell, a], the
per-cell pricing ``offline_decode`` already uses (``joint-syn``: ``scoring.reward_tensor`` at a
synthetic pod inside each cell; ``joint-emp``: the validation pods of that cell). ``gbt-bayes``
is the same decode of the trees' 19-quantile CDF (``gbt-dist``'s cell probabilities).

**G-9.** The request is rule(x) * 2^(s(x) r): ``rule_values`` is rules-sized's request before it
is rounded to a cell, r is predicted (the trees: 19 quantile models of log2 need - log2 rule;
the pointer: a residual ``NumericHead``) and shrunk by s(x) = 1 / (1 + kappa * novelty), with
novelty the kNN distance of ``offline_lofo.knn_dist`` relative to the validation rows' median
(``novelty``). kappa (and the point read-out's quantile levels) are chosen on leave-one-
training-family-out folds (``kappa_folds``) whose evaluation rows are the held-out family's
train and val rows only: no test row and no unseen family enters the choice. At kappa = inf a
novel pod is asked exactly what rules-sized asks (``point`` read-out).

To fit the budget, one torso carries both numeric heads and the pointer head (losses summed,
``policy.train_numeric``), trained from the base model with the k8s-2 recipe (the both-pod-types
model's 27,936 rows, one epoch, 3,072 tokens).

Tasks run in their own environments (``rt-g89``, ``rt-g89-train``): launching them registers no
factory station. ``paper/scripts/g8_g9.py`` launches and tabulates.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time

import flyte
import flyte.io
import numpy as np
from scipy.special import ndtr

from ..bench.common import read_rows
from ..bench.envs import bench_gpu_image, bench_image
from ..bench.llm_arms import TrainConfig, _amp_dtype, _device, config_dict
from ..bench_cpu.features import declared_pools
from ..config import cluster_env_vars
from . import arms, dataset, grid, offline_decode as od, policy, scoring, stations
from . import paper  # noqa: F401  (offline_decode imports it inside a function; the bundler ships static imports)
from .k8s import need_from_peak

#: log2 of each axis's cell upper bounds (a need at or below an edge is in that cell).
EDGES = (np.log2(np.array(grid.MEMORY_GRID_MIB, dtype=float)), np.log2(np.array(grid.CPU_GRID, dtype=float)),
         np.log2(np.array(grid.GPU_MEM_GRID_GIB, dtype=float)))
#: G-9's shrinkage grid; ``inf`` sends every novel pod (novelty > 0) to the rule.
KAPPAS = (0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, math.inf)
#: The point read-out's quantile levels (memory and GPU share one, CPU has its own).
TAUS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
K8S_MAX_LEN = 3072
PER_SOURCE = 5000  # factory.K8S_ARM_KNOBS
EVAL = ("val", "test", "ood")


# ── the rule ────────────────────────────────────────────────────────────


def rule_values(row: dict, knobs: dict) -> tuple[float, float, float, bool]:
    """rules-sized's request before rounding to cells (``arms._sized_one`` with its fitted knobs):
    (memory MiB, cores, GPU GiB, asks for a GPU). ``grid.mem_cell`` / ``cpu_cell`` / ``gpu_cell``
    of these are exactly rules-sized's picks. A task the rule gives no GPU still gets a GPU value
    (the static cell's), so a GPU task has a residual target either way."""
    static = knobs["static"]
    margin, base, slope = knobs["k"]
    h = arms._hist(row)
    static_gpu = grid.gpu_gib(int(static["gpu"]))
    if arms.mentions_cuda(row["task_code"]):
        gpus = [x["peak_gpu_mib"] for x in h if "peak_gpu_mib" in x]
        g = max(gpus) / 1024 * float(static.get("margin_g", 1.0)) if gpus else static_gpu
        return grid.MEMORY_GRID_MIB[int(static["mem"])], grid.CPU_GRID[int(static["cpu"])], g, True
    sizes = json.loads(row.get("input_bytes_json") or "{}")
    total = sum(sizes.values()) or 1
    mems = [(x["peak_mem_mib"], sum((x.get("input_bytes") or {}).values()) or 1) for x in h if "peak_mem_mib" in x]
    plat = dataset.platform_of(row)
    if mems:
        peak, hb = min(mems, key=lambda x: abs(np.log(x[1] / total)))
        m = need_from_peak(peak * total / hb, plat) * margin
    else:
        m = need_from_peak(base + slope * total / 2**20 + arms._staging_mib(row), plat)
    cores = [x.get("peak_cores", x.get("mean_cores", 0.0)) for x in h]
    pools = declared_pools(row["task_code"])
    if cores:
        c = max(cores) * float(static["margin_c"])
    else:
        c = float(max(pools)) if pools else 1.0
    return float(m), float(c), float(static_gpu), False


def rule_cells(row: dict, knobs: dict) -> tuple[int, int, int]:
    m, c, g, gpu = rule_values(row, knobs)
    return grid.mem_cell(m), grid.cpu_cell(c), grid.gpu_cell(g) if gpu else grid.NO_GPU


def rule_log2(row: dict, knobs: dict) -> tuple[float, float, float]:
    """log2 of ``rule_values`` (memory MiB, cores floored at 0.05, GPU GiB floored at 0.1)."""
    m, c, g, _ = rule_values(row, knobs)
    return math.log2(max(m, 1.0)), math.log2(max(c, 0.05)), math.log2(max(g, 0.1))


def residual_targets(row: dict, knobs: dict) -> tuple[float, float, float]:
    """G-9's targets: log2 need - log2 rule per axis (NaN where the axis is not measured)."""
    return tuple(a - b for a, b in zip(policy.need_targets(row), rule_log2(row, knobs)))


# ── mixtures (numpy) ────────────────────────────────────────────────────


def mix_weights(w_logits: np.ndarray) -> np.ndarray:
    z = np.asarray(w_logits, dtype=float)
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def mixture_cdf(x, w, mu, sigma) -> np.ndarray:
    """P(Y <= x) under each row's mixture: ``x`` [n] or [n, m]; ``w`` (weights), ``mu``, ``sigma``
    [n, k]. A component with sigma 0 is a point mass (it counts at x >= mu)."""
    x = np.asarray(x, dtype=float)
    squeeze = x.ndim == 1
    x = x[:, None] if squeeze else x
    mu, sigma = np.asarray(mu, dtype=float)[:, None, :], np.asarray(sigma, dtype=float)[:, None, :]
    d = x[:, :, None] - mu
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = np.where(sigma > 0, ndtr(d / np.where(sigma > 0, sigma, 1.0)), (d >= -1e-9).astype(float))
    out = (np.asarray(w, dtype=float)[:, None, :] * phi).sum(-1)
    return out[:, 0] if squeeze else out


def mixture_cell_probs(w, mu, sigma, edges: np.ndarray, shift=None) -> np.ndarray:
    """P(cell j) [n, len(edges)]: the mixture of log2 need (plus ``shift`` [n], e.g. log2 rule
    for a residual mixture) integrated over each cell, (e_{j-1}, e_j]; the first cell takes the
    lower tail, the last the upper tail (the grid's clamp)."""
    n = len(np.asarray(mu))
    e = np.broadcast_to(np.asarray(edges, dtype=float), (n, len(edges)))
    if shift is not None:
        e = e - np.asarray(shift, dtype=float)[:, None]
    F = mixture_cdf(e, w, mu, sigma)
    F[:, -1] = 1.0
    F = np.maximum.accumulate(np.clip(F, 0.0, 1.0), axis=1)
    return np.diff(np.concatenate([np.zeros((n, 1)), F], 1), axis=1)


def shrink_mixture(w, mu, sigma, s) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mixture of s * R for R ~ the mixture (exact: each component scales), s [n] >= 0."""
    s = np.asarray(s, dtype=float)[:, None]
    return np.asarray(w, dtype=float), np.asarray(mu, dtype=float) * s, np.asarray(sigma, dtype=float) * s


def mixture_quantile(w, mu, sigma, tau: float, iters: int = 60) -> np.ndarray:
    """The tau-quantile of each row's mixture (bisection)."""
    mu, sigma = np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float)
    lo = (mu - 10 * sigma).min(1) - 1e-6
    hi = (mu + 10 * sigma).max(1) + 1e-6
    for _ in range(iters):
        mid = (lo + hi) / 2
        below = mixture_cdf(mid, w, mu, sigma) < tau
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return (lo + hi) / 2


def quantile_cdf(y, qs: np.ndarray, levels) -> np.ndarray:
    """``bench.arms.quantiles_to_cell_probs``' CDF at ``y`` [n] (piecewise linear through the
    predicted quantiles [n, L], tails closed 1.5 doublings out): the trees' PIT."""
    levels = np.asarray(levels, dtype=float)
    out = np.empty(len(qs))
    for i, q in enumerate(np.asarray(qs, dtype=float)):
        q = np.maximum.accumulate(q)
        x = np.concatenate([[q[0] - 1.5], q + np.arange(len(q)) * 1e-6, [q[-1] + 1.5]])
        out[i] = np.interp(y[i], x, np.concatenate([[0.0], levels, [1.0]]))
    return out


def quantile_at(qs: np.ndarray, levels, tau: float) -> np.ndarray:
    """The tau-quantile read off predicted quantiles [n, L] (linear between levels)."""
    levels = np.asarray(levels, dtype=float)
    q = np.maximum.accumulate(np.asarray(qs, dtype=float), axis=1)
    j = int(np.clip(np.searchsorted(levels, tau), 1, len(levels) - 1))
    a = (tau - levels[j - 1]) / (levels[j] - levels[j - 1])
    return q[:, j - 1] + np.clip(a, 0.0, 1.0) * (q[:, j] - q[:, j - 1])


# ── novelty and shrinkage ───────────────────────────────────────────────


def novelty(d: np.ndarray, d_ref: float) -> np.ndarray:
    """kNN distance relative to the validation rows' median: 0 at or below it."""
    return np.maximum(0.0, np.asarray(d, dtype=float) / max(float(d_ref), 1e-9) - 1.0)


def shrinkage(nov: np.ndarray, kappa: float) -> np.ndarray:
    """s = 1 / (1 + kappa * novelty); kappa = inf gives 0 to every pod with novelty > 0."""
    nov = np.asarray(nov, dtype=float)
    if math.isinf(kappa):
        return (nov <= 0).astype(float)
    return 1.0 / (1.0 + kappa * nov)


def kappa_folds(fam: np.ndarray, split: np.ndarray) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """G-9's kappa folds: one per training family h (a family with train rows; no unseen family
    has any), (h, fit = train rows of the other families, ref = their val rows (the novelty
    scale), eval = h's train and val rows). No fold touches a test row or an unseen family."""
    fam, split = np.asarray(fam), np.asarray(split)
    out = []
    for h in sorted(set(fam[split == "train"].tolist())):
        other = fam != h
        out.append((h, other & (split == "train"), other & (split == "val"),
                    (fam == h) & np.isin(split, ("train", "val"))))
    return out


def select(table: dict, keys: list) -> tuple:
    """The key with the lowest pooled mean in ``table`` (key -> (sum, n) over every fold);
    ties to the first key (the lower kappa)."""
    best = None
    for k in keys:
        s, n = table[k]
        v = s / max(n, 1)
        if best is None or v < best[1] - 1e-12:
            best = (k, v)
    return best


# ── a G-9 read-out from (rule, residual, novelty) ───────────────────────


def point_picks(rule: np.ndarray, rule_gpu: np.ndarray, p_gpu_model: np.ndarray, q_mem: np.ndarray,
                q_cpu: np.ndarray, q_gpu: np.ndarray, s: np.ndarray) -> np.ndarray:
    """The point read-out [n, 3]: each axis's cell of rule * 2^(s q) (q: the residual's quantile
    at the chosen level), a GPU iff s P_model(GPU) + (1 - s) [rule asks for one] > 0.5. At s = 0
    this is rules-sized's request exactly. ``rule``: [n, 3] continuous values (MiB, cores, GiB)."""
    s = np.asarray(s, dtype=float)
    v = [rule[:, a] * np.exp2(s * q) for a, q in enumerate((q_mem, q_cpu, q_gpu))]
    m = np.array([grid.mem_cell(x) for x in v[0]])
    c = np.array([grid.cpu_cell(x) for x in v[1]])
    g = np.array([grid.gpu_cell(x) for x in v[2]])
    p_gpu = s * np.asarray(p_gpu_model, dtype=float) + (1 - s) * np.asarray(rule_gpu, dtype=float)
    return np.stack([m, c, np.where(p_gpu > 0.5, g, grid.NO_GPU)], 1)


def gpu_axis(p_none: np.ndarray, cells: np.ndarray) -> np.ndarray:
    """P(gpu choice) [n, 18]: none first, then the GPU cells scaled by P(some GPU)."""
    p_none = np.clip(np.asarray(p_none, dtype=float), 0.0, 1.0)
    return np.concatenate([p_none[:, None], (1 - p_none)[:, None] * cells], 1)


def mixture_probs(mix: list, p_none: np.ndarray, shift: np.ndarray | None = None,
                  s: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(PM, PC, PG) from a numeric head's per-axis mixtures [(w logits, mu, sigma)], optionally a
    residual one (``shift`` [n, 3] = log2 rule) shrunk by ``s`` [n]."""
    out = []
    for a, (wl, mu, sg) in enumerate(mix):
        w = mix_weights(wl)
        if s is not None:
            w, mu, sg = shrink_mixture(w, mu, sg, s)
        out.append(mixture_cell_probs(w, mu, sg, EDGES[a], None if shift is None else shift[:, a]))
    return out[0], out[1], gpu_axis(p_none, out[2])


# ── environments ────────────────────────────────────────────────────────

_ENV = {**cluster_env_vars(), "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
g89_train_env = flyte.TaskEnvironment(
    name="rt-g89-train",
    image=bench_gpu_image,
    resources=flyte.Resources(cpu=3, memory="13Gi", gpu="T4:1", disk="80Gi", shm="auto"),
    env_vars=_ENV,
)
#: Training (27,936 rows at 3,072 tokens) needs an L4 to finish inside 12 h (G-12: 7.8 L4-h).
L4_POD = flyte.Resources(cpu=6, memory="26Gi", gpu="L4:1", disk="80Gi", shm="auto")
g89_env = flyte.TaskEnvironment(
    name="rt-g89",
    image=bench_image,
    resources=flyte.Resources(cpu=2, memory="8Gi"),
    env_vars=cluster_env_vars(),
    depends_on=[g89_train_env],
)


# ── tasks: the numeric model ────────────────────────────────────────────


async def _metas(arm_dirs: list[flyte.io.Dir]) -> list[tuple[flyte.io.Dir, dict]]:
    out = []
    for d in arm_dirs:
        with open(await od._arm_file(d, "meta.json")) as f:
            out.append((d, json.load(f)))
    return out


async def rules_sized_knobs(arm_dirs: list[flyte.io.Dir]) -> dict:
    for _d, meta in await _metas(arm_dirs):
        if meta.get("arm") == "rules-sized":
            return meta["knobs"]
    raise ValueError("no rules-sized arm among the arm directories")


def _log(msg: str) -> None:
    print(msg, flush=True)


@g89_train_env.task(retries=1, report=False, timeout=flyte.Timeout(max_runtime=12 * 3600))
async def g89_train(corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir], seed: int = 1,
                    ce_weight: float = 0.5) -> flyte.io.Dir:
    """The numeric decision model (G-8's density head + G-9's residual head + the pointer head),
    from the base model with the k8s-2 recipe: the jev-pointer arm's rows, 1 epoch, 3,072 tokens."""
    import torch

    rows = await read_rows(corpus)
    knobs = await rules_sized_knobs(arm_dirs)
    train = dataset.balanced(dataset.by_split(rows)["train"], PER_SOURCE)
    cfg = TrainConfig(model_name="Qwen/Qwen3-1.7B", epochs=1, head="pointer", bench="all", max_len=K8S_MAX_LEN,
                      seed=seed)
    base = {r["run_id"]: rule_log2(r, knobs) for r in train}
    t0 = time.time()
    tok, model, head, heads, hist = policy.train_numeric(train, cfg, base, ce_weight=ce_weight, log=_log)
    meta = {"arm": "g8-numeric", "config": config_dict(cfg), "n_train": len(train), "ce_weight": ce_weight,
            "rules_sized_knobs": knobs, "loss": hist, "train_s": time.time() - t0,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
            "by_source": {s: sum(r["source"] == s for r in train) for s in dataset.SOURCES}}
    out = tempfile.mkdtemp(prefix="g89-")
    saved = stations._save(tok, model, head)
    torch.save(heads.state_dict(), os.path.join(saved, "numeric_heads.pt"))
    os.rename(saved, os.path.join(out, "model"))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=float)
    return await flyte.io.Dir.from_local(out)


def save_outputs(path: str, rows: list[dict], outs: dict, temps: list[float]) -> None:
    """``numeric.npz``: run ids, the pointer's calibrated probabilities and each head's mixtures."""
    arrays = {"run_id": np.array([r["run_id"] for r in rows]), "temps": np.array(temps, dtype=float)}
    for a, z in enumerate(outs["logits"]):
        arrays[f"probs{a}"] = policy.softmax(z / temps[a]).astype(np.float32)
    for name in policy.NUMERIC_HEADS:
        for a, trio in enumerate(outs[name]):
            for j, part in enumerate(("w", "mu", "sigma")):
                arrays[f"{name}_{part}{a}"] = np.asarray(trio[j], dtype=np.float32)
    np.savez_compressed(path, **arrays)


def load_outputs(path: str) -> dict:
    z = np.load(path)
    out = {"run_id": [str(x) for x in z["run_id"]], "temps": z["temps"].tolist(),
           "probs": [z[f"probs{a}"] for a in range(3)]}
    for name in policy.NUMERIC_HEADS:
        out[name] = [tuple(z[f"{name}_{p}{a}"] for p in ("w", "mu", "sigma")) for a in range(3)]
    return out


@g89_train_env.task(retries=1, report=False, timeout=flyte.Timeout(max_runtime=12 * 3600))
async def g89_predict(corpus: flyte.io.File, model_dir: flyte.io.Dir) -> flyte.io.Dir:
    """One forward pass over val/test/unseen: the pointer's logits (temperatures fitted on val by
    label NLL, as the stations fit theirs) and both numeric heads' mixtures, as ``numeric.npz``."""
    import torch
    from peft import PeftModel
    from transformers import AutoModel, AutoTokenizer

    local = await model_dir.download()
    with open(os.path.join(local, "meta.json")) as f:
        meta = json.load(f)
    cfg = TrainConfig(**{k: v for k, v in meta["config"].items() if k in TrainConfig.__dataclass_fields__})
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModel.from_pretrained(cfg.model_name, dtype=_amp_dtype(), attn_implementation="sdpa").to(_device())
    model = PeftModel.from_pretrained(base, os.path.join(local, "model")).eval()
    head = policy.head_module(model.config.hidden_size, policy.option_offsets(tok)).to(_device())
    head.load_state_dict(torch.load(os.path.join(local, "model", "decision_head.pt"), map_location=_device()))
    heads = policy.numeric_heads(model.config.hidden_size).to(_device())
    heads.load_state_dict(torch.load(os.path.join(local, "model", "numeric_heads.pt"), map_location=_device()))
    head.eval(), heads.eval()
    rows = await read_rows(corpus)
    splits = dataset.by_split(rows)
    eval_rows = [r for s in EVAL for r in splits[s]]
    t0 = time.time()
    outs = policy.numeric_outputs(tok, model, head, heads, eval_rows, cfg)
    val_idx = [i for i, r in enumerate(eval_rows) if r["split"] == "val"]
    temps = policy.calibrate([z[val_idx] for z in outs["logits"]], [eval_rows[i] for i in val_idx])
    out = tempfile.mkdtemp(prefix="g89p-")
    save_outputs(os.path.join(out, "numeric.npz"), eval_rows, outs, temps)
    meta.update(temperatures=temps, predict_s=time.time() - t0, n_eval=len(eval_rows))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=float)
    return await flyte.io.Dir.from_local(out)


@g89_env.task(report=False)
async def g89_arm(corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir], seed: int = 1, l4: bool = True) -> flyte.io.Dir:
    """Train (L4), then read (T4): the numeric model's output directory."""
    # the trainer is not checkpointed: on-demand (a spot reclaim at hour 7 would cost the whole run)
    trainer = g89_train.override(resources=L4_POD, interruptible=False) if l4 else g89_train.override(interruptible=False)
    model_dir = await trainer(corpus=corpus, arm_dirs=arm_dirs, seed=seed)
    return await g89_predict.override(interruptible=True, retries=2)(corpus=corpus, model_dir=model_dir)
