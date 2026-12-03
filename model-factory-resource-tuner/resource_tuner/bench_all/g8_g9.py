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

from types import SimpleNamespace

from ..bench.arms import DIST_QUANTILES, quantiles_to_cell_probs
from ..bench.common import read_rows
from ..bench.envs import bench_gpu_image, bench_image
from ..bench.llm_arms import TrainConfig, _amp_dtype, _device, config_dict
from ..bench_cpu.features import declared_pools
from ..config import cluster_env_vars
from . import arms, dataset, features, grid, offline_decode as od, offline_lofo, policy, scoring, stations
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
    # T4 is on-demand only: an interruptible T4 pod is INFEASIBLE (no spot T4 nodepool; rt-g8-numeric-s1)
    return await g89_predict.override(interruptible=False, retries=2)(corpus=corpus, model_dir=model_dir)


# ── G-9 trees: the rule's residual, kappa on leave-one-training-family-out folds ──


def cells_of(axis: int, values: np.ndarray) -> np.ndarray:
    """``grid.mem_cell`` / ``cpu_cell`` / ``gpu_cell`` (the last as a gpu index >= 1), vectorized."""
    v = np.asarray(values, dtype=float)
    if axis == 0:
        return np.minimum(np.searchsorted(np.array(grid.MEMORY_GRID_MIB, dtype=float), v, "left"), grid.N_MEM - 1)
    if axis == 1:
        return np.minimum(np.searchsorted(np.array(grid.CPU_GRID, dtype=float) + 1e-9, v, "left"), grid.N_CPU - 1)
    return 1 + np.minimum(np.searchsorted(np.array(grid.GPU_MEM_GRID_GIB, dtype=float) + 1e-9, v, "left"),
                          grid.N_GPU - 2)


def point_cells(rule: np.ndarray, q: list[np.ndarray], s: np.ndarray) -> list[np.ndarray]:
    """Per axis, the cell of rule * 2^(s q) (vectorized ``point_picks`` without the GPU decision)."""
    s = np.asarray(s, dtype=float)
    return [cells_of(a, rule[:, a] * np.exp2(s * q[a])) for a in range(3)]


def gpu_decision(p_gpu_model, rule_gpu, s) -> np.ndarray:
    s = np.asarray(s, dtype=float)
    return s * np.asarray(p_gpu_model, dtype=float) + (1 - s) * np.asarray(rule_gpu, dtype=float) > 0.5


def trees_probs(rule_l2: np.ndarray, rule_gpu: np.ndarray, Q: list[np.ndarray], p_gpu: np.ndarray, s: np.ndarray,
                levels) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """G-9 trees as a distribution: per axis the quantiles of log2 need are log2 rule + s x the residual's
    quantiles (``quantiles_to_cell_probs``); P(no GPU) = s (1 - P_trees(GPU)) + (1 - s) [rule asks none]."""
    levels = np.asarray(levels, dtype=float)
    s = np.asarray(s, dtype=float)
    out = []
    for a in range(3):
        qa = rule_l2[:, a][:, None] + s[:, None] * np.asarray(Q[a])
        out.append(np.stack([quantiles_to_cell_probs(q, levels, EDGES[a]) for q in qa]))
    p_none = s * (1 - np.asarray(p_gpu)) + (1 - s) * (1 - np.asarray(rule_gpu, dtype=float))
    return out[0], out[1], gpu_axis(p_none, out[2])


_ROWS: list[dict] = []


def _feat_chunk(ii: list[int]) -> np.ndarray:
    names = features.feature_names()
    out = np.zeros((len(ii), len(names)))
    for j, i in enumerate(ii):
        f = features.row_features(_ROWS[i])
        out[j] = [f.get(n, 0.0) for n in names]
    return out


def _tensor_chunk(ii: list[int]) -> np.ndarray:
    return np.stack([offline_lofo.ratio_tensor(dict(_ROWS[i]))[0] for i in ii]).astype(np.float32)


def _tensor_chunk_cal(args) -> np.ndarray:
    ii, cal = args
    return np.stack([scoring.reward_tensor(dict(_ROWS[i]), calibration=cal) for i in ii]).astype(np.float32)


def parallel(fn, rows: list[dict], workers: int, chunk: int = 500, extra=None) -> np.ndarray:
    """``fn`` over row-index chunks in forked workers (they read the rows from a module global)."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    global _ROWS
    _ROWS = rows
    chunks = [list(range(s, min(s + chunk, len(rows)))) for s in range(0, len(rows), chunk)]
    args = chunks if extra is None else [(c, extra) for c in chunks]
    if workers <= 1:
        return np.concatenate([fn(c) for c in args])
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as ex:
        return np.concatenate(list(ex.map(fn, args)))


def fit_residual(X: np.ndarray, res: np.ndarray, is_gpu: np.ndarray, fit: np.ndarray, pool) -> dict:
    """``offline_lofo.fit_trees``' 57 quantile models + GPU classifier, on the residual targets."""
    d = tempfile.mkdtemp(prefix="g9-")
    Xf, gf, rf = X[fit].astype(np.float32), is_gpu[fit], res[fit]
    cpu_ok = ~gf & np.isfinite(rf[:, 0]) & np.isfinite(rf[:, 1])
    gpu_ok = gf & np.isfinite(rf[:, 2])
    p_all, p_cpu, p_gpu = (os.path.join(d, f"{k}.npz") for k in ("all", "cpu", "gpu"))
    np.savez(p_all, X=Xf, y=gf)
    np.savez(p_cpu, X=Xf[cpu_ok], y_mem=rf[cpu_ok, 0], y_cpu=rf[cpu_ok, 1])
    np.savez(p_gpu, X=Xf[gpu_ok], y_gpu=rf[gpu_ok, 2])
    jobs = [(p_all, "clf", None)] + [(p_cpu, "mem", q) for q in DIST_QUANTILES] + \
           [(p_cpu, "cpu", q) for q in DIST_QUANTILES] + [(p_gpu, "gpu", q) for q in DIST_QUANTILES]
    state: dict = {"levels": list(DIST_QUANTILES), "mem": {}, "cpu": {}, "gpu": {}}
    for kind, q, model in pool.map(offline_lofo._fit_job, jobs):
        if kind == "clf":
            state["clf"] = model
        else:
            state[kind][q] = model
    for k in ("mem", "cpu", "gpu"):
        state[k] = [state[k][q] for q in DIST_QUANTILES]
    return state


def predict_residual(state: dict, X: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    X = X.astype(np.float32)
    Q = [np.stack([m.predict(X) for m in state[k]], 1) for k in ("mem", "cpu", "gpu")]
    return Q, state["clf"].predict_proba(X)[:, 1]


def knn(X: np.ndarray, index: np.ndarray, query: np.ndarray) -> np.ndarray:
    """``offline_lofo.knn_dist`` (the gate's kNN signal, all features) on a feature matrix."""
    return offline_lofo.knn_dist(SimpleNamespace(X=X), index, query, numeric_only=False)


KAPPA_KEYS = (*KAPPAS, "rule")
#: The novelty scale: this quantile of the reference (val) rows' kNN distance (novelty 0 at or below it).
REF_QS = (0.5, 0.9)
#: Familiar rows per fold (the other families' val rows) in the kappa objective.
FAMILIAR_N = 3000


def combine(tables: dict) -> dict:
    """The kappa objective: the mean ratio of the held-out families' pods (novel) and of the other
    families' val pods (familiar), half each, as (value, 1)."""
    out = {}
    for k in tables["novel"]:
        if k in tables["familiar"]:
            (a, na), (b, nb) = tables["novel"][k], tables["familiar"][k]
            out[k] = (0.5 * a / max(na, 1) + 0.5 * b / max(nb, 1), 1)
    return out


def _s(nov: np.ndarray, kappa) -> np.ndarray:
    return np.zeros(len(nov)) if kappa == "rule" else shrinkage(nov, kappa)


def score_fold(T: np.ndarray, ev: np.ndarray, rule: np.ndarray, rule_l2: np.ndarray, rule_gpu: np.ndarray,
               Q: list[np.ndarray], pg: np.ndarray, nov: np.ndarray, tables, levels) -> dict:
    """Every (kappa, tau_mem, tau_cpu) point read-out's and every kappa's ``joint-emp`` read-out's
    ratio sum over the rows ``ev`` (row positions into ``T``): {key: (sum, n)}."""
    tc, tg = tables
    n = len(ev)
    ar = np.arange(n)
    qt = {(a, t): quantile_at(Q[a], levels, t) for a in range(3) for t in TAUS}
    out: dict = {}
    Tev = T[ev]
    for kappa in KAPPA_KEYS:
        s = _s(nov, kappa)
        gyes = gpu_decision(pg, rule_gpu, s)
        mc = {t: cells_of(0, rule[:, 0] * np.exp2(s * qt[(0, t)])) for t in TAUS}
        cc = {t: cells_of(1, rule[:, 1] * np.exp2(s * qt[(1, t)])) for t in TAUS}
        gc = {t: np.where(gyes, cells_of(2, rule[:, 2] * np.exp2(s * qt[(2, t)])), grid.NO_GPU) for t in TAUS}
        for tm in TAUS:
            for tcpu in TAUS:
                r = Tev[ar, mc[tm], cc[tcpu], gc[tm]].astype(float)
                out[("point", kappa, tm, tcpu)] = (float(r.sum()), n)
        PM, PC, PG = trees_probs(rule_l2, rule_gpu, Q, pg, s, levels)
        pick = od.decode_joint(od.expected_ratio(PM, PC, PG, tc, tg), PG)
        r = Tev[ar, pick[:, 0], pick[:, 1], pick[:, 2]].astype(float)
        out[("bayes", kappa)] = (float(r.sum()), n)
    return out


def g9_trees_run(rows: list[dict], knobs: dict, workers: int = 8, log=_log, max_folds: int = 0) -> dict:
    """G-9 trees end to end on the usable rows: kappa folds (``kappa_folds``) and the final fit
    (every training row), with each eval row's rule, residual quantiles, P(GPU) and novelty."""
    t0 = time.time()
    levels = np.array(DIST_QUANTILES)
    X = parallel(_feat_chunk, rows, workers)
    log(f"features {X.shape} {time.time() - t0:.0f}s")
    T = parallel(_tensor_chunk, rows, workers)
    log(f"tensors {T.shape} {time.time() - t0:.0f}s")
    rv = [rule_values(r, knobs) for r in rows]
    rule = np.array([x[:3] for x in rv], dtype=float)
    rule_gpu = np.array([x[3] for x in rv], dtype=float)
    rule_l2 = np.array([rule_log2(r, knobs) for r in rows])
    res = np.array([residual_targets(r, knobs) for r in rows])
    fam = np.array([offline_lofo.family_of(r) for r in rows])
    split = np.array([r["split"] for r in rows])
    is_gpu = np.array([r["source"] == "gpu" for r in rows])
    tc_syn, tg_syn = od.synthetic_tables()
    pool = offline_lofo.make_pool(workers)
    tables: dict = {"novel": {}, "familiar": {}}
    per_family: dict = {}
    folds = kappa_folds(fam, split)
    if max_folds:
        folds = folds[:max_folds]

    def add(part, sc):
        for k, (s_, n_) in sc.items():
            a = tables[part].setdefault(k, [0.0, 0])
            a[0] += s_
            a[1] += n_

    for fold_i, (h, fit, ref, ev) in enumerate(folds):
        fi, ri, ei = (np.flatnonzero(x) for x in (fit, ref, ev))
        # the familiar half: the other families' val rows (seen families, new tasks), a seeded sample
        fa = np.sort(np.random.default_rng(fold_i).choice(ri, min(FAMILIAR_N, len(ri)), replace=False))
        st = fit_residual(X, res, is_gpu, fi, pool)
        tc, tg, _ = od.empirical_tables(T, rows, list(np.setdiff1d(ri, fa)), tc_syn, tg_syn)
        d = knn(X, fi, np.concatenate([ei, fa, ri]))
        d_ev, d_fa, d_ref = d[: len(ei)], d[len(ei): len(ei) + len(fa)], d[len(ei) + len(fa):]
        line = []
        for part, idx, dd in (("novel", ei, d_ev), ("familiar", fa, d_fa)):
            Q, pg = predict_residual(st, X[idx])
            sc = {}
            for q in REF_QS:
                nov = novelty(dd, float(np.quantile(d_ref, q)))
                for k, v in score_fold(T, idx, rule[idx], rule_l2[idx], rule_gpu[idx], Q, pg, nov, (tc, tg),
                                       levels).items():
                    sc[(k[0], q, *k[1:])] = v
                line.append(f"{part} novel@{q}={np.mean(nov > 0):.2f}")
            add(part, sc)
            if part == "novel":
                per_family[h] = {json.dumps(list(k)): s_ / max(n_, 1) - 1 for k, (s_, n_) in sc.items()
                                 if k[0] == "bayes" or k[3:] in ((0.8, 0.8), (0.9, 0.9))}
                per_family[h]["_n"] = len(ei)
                r0 = sc[("point", 0.5, "rule", 0.5, 0.5)][0] / len(ei) - 1
                b0 = sc[("bayes", 0.5, 0.0)][0] / len(ei) - 1
                line.append(f"rule={r0:.3f} bayes@k0={b0:.3f}")
        log(f"fold {h}: n={len(ei)} familiar={len(fa)} " + " ".join(line) + f" {time.time() - t0:.0f}s")
    table = combine(tables)
    sel_point = select(table, [k for k in table if k[0] == "point"])
    sel_bayes = select(table, [k for k in table if k[0] == "bayes"])
    log(f"selected point {sel_point}, bayes {sel_bayes}")
    # the final model: every training row; novelty against the train index, scaled by the val rows
    tr, va = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")
    evi = np.flatnonzero(np.isin(split, EVAL))
    st = fit_residual(X, res, is_gpu, tr, pool)
    Q, pg = predict_residual(st, X[evi])
    d = knn(X, tr, np.concatenate([evi, va]))
    d_ev, d_va = d[: len(evi)], d[len(evi):]
    pool.shutdown()
    out = {"run_id": np.array([rows[i]["run_id"] for i in evi]), "rule": rule[evi], "rule_gpu": rule_gpu[evi],
           "rule_l2": rule_l2[evi], "res": res[evi], "Q0": Q[0], "Q1": Q[1], "Q2": Q[2], "p_gpu": pg,
           "knn": d_ev, "levels": levels,
           "info": json.dumps({"select_point": [list(sel_point[0]), sel_point[1]],
                               "select_bayes": [list(sel_bayes[0]), sel_bayes[1]],
                               "tables": {part: {json.dumps(list(k)): v for k, v in t.items()}
                                          for part, t in tables.items()},
                               "per_family": per_family, "folds": [h for h, *_ in folds],
                               "ref": {str(q): float(np.quantile(d_va, q)) for q in REF_QS},
                               "s": time.time() - t0}, default=float)}
    for q in REF_QS:
        out[f"novelty_q{q}"] = novelty(d_ev, float(np.quantile(d_va, q)))
    return out


@g89_env.task(report=False)
async def g9_trees(corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir], max_folds: int = 0) -> flyte.io.File:
    """G-9 trees (CPU): ``g9_trees_run`` on the corpus's usable rows, as one npz."""
    import asyncio

    rows = [r for r in await read_rows(corpus) if dataset.usable(r)]
    knobs = await rules_sized_knobs(arm_dirs)
    out = await asyncio.to_thread(g9_trees_run, rows, knobs, os.cpu_count() or 2, _log, max_folds)
    path = os.path.join(tempfile.mkdtemp(prefix="g9t-"), "trees.npz")
    np.savez_compressed(path, **out)
    return await flyte.io.File.from_local(path)


# ── calibration: PIT and 80% coverage ───────────────────────────────────


def pit_summary(pit: np.ndarray) -> dict:
    """n, mean PIT, the share below 0.1 / above 0.9, 80% central coverage, and the KS distance to U(0, 1)."""
    p = np.sort(np.asarray(pit, dtype=float)[np.isfinite(pit)])
    n = len(p)
    if not n:
        return {"n": 0}
    ks = float(np.max(np.maximum(np.arange(1, n + 1) / n - p, p - np.arange(n) / n)))
    return {"n": n, "mean": float(p.mean()), "below10": float((p < 0.1).mean()), "above90": float((p > 0.9).mean()),
            "cov80": float(((p >= 0.1) & (p <= 0.9)).mean()), "ks": ks}


def cell_pit(P: np.ndarray, label: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The randomized PIT of a cell label under cell probabilities: F(label - 1) + U p(label)."""
    P = np.asarray(P, dtype=float)
    P = P / np.maximum(P.sum(1, keepdims=True), 1e-12)
    F = np.cumsum(P, 1)
    lab = np.asarray(label, dtype=int)
    ar = np.arange(len(P))
    below = np.where(lab > 0, F[ar, np.maximum(lab - 1, 0)], 0.0)
    return below + rng.uniform(size=len(P)) * P[ar, lab]


def calibration_table(rows: list[dict], continuous: dict[str, list[np.ndarray]], cells: dict[str, tuple]) -> dict:
    """{model: {axis: {split/platform: pit_summary}}}. ``continuous[model]`` = 3 PIT vectors (NaN
    where the axis is not measured); ``cells[model]`` = (PM, PC, PG) scored by the randomized cell PIT
    (the GPU axis given some GPU, on GPU tasks)."""
    rng = np.random.default_rng(0)
    split = np.array([r["split"] for r in rows])
    plat = np.array([dataset.platform_of(r) for r in rows])
    gpu = np.array([r["source"] == "gpu" for r in rows])
    lab = np.array([[r["label_mem"], r["label_cpu"], r["label_gpu"]] for r in rows], dtype=int)
    pits: dict[str, list[np.ndarray]] = {f"{k}|continuous": v for k, v in continuous.items()}
    for k, (PM, PC, PG) in cells.items():
        pm = np.full(len(rows), np.nan)
        pc, pgv = pm.copy(), pm.copy()
        c = ~gpu
        pm[c] = cell_pit(PM[c], lab[c, 0], rng)
        pc[c] = cell_pit(PC[c], lab[c, 1], rng)
        rest = np.asarray(PG)[gpu, 1:]
        pgv[gpu] = cell_pit(rest, lab[gpu, 2] - 1, rng)
        pits[f"{k}|cell"] = [pm, pc, pgv]
    out: dict = {}
    for k, vs in pits.items():
        for a, v in zip(policy.AXES, vs):
            for sp in EVAL:
                for pl in ("k8s", "flyte", "all"):
                    m = (split == sp) & ((plat == pl) if pl != "all" else True)
                    out.setdefault(k, {}).setdefault(a, {})[f"{sp}/{pl}"] = pit_summary(v[m])
    return out


# ── the evaluation ──────────────────────────────────────────────────────

#: Distributions re-decoded from the stored arms (``gbt-dist`` decoded by expected cost is ``gbt-bayes``).
BASE_VARIANTS = ("jev-pointer", "rl-pointer", "gbt-dist")
STORED = ("jev-pointer", "rl-pointer-argmax", "rules-sized", "pool-jev-pointer", "gate-rl-pointer")


def build_variants(rows: list[dict], num: dict | None, trees: dict, sel_point, sel_bayes) -> tuple[dict, dict, dict]:
    """(probs, picks, continuous PITs) of every G-8 / G-9 variant, aligned to ``rows``.
    ``sel_point`` = (ref quantile, kappa, tau_mem, tau_cpu), ``sel_bayes`` = (ref quantile, kappa),
    both chosen on the trees' kappa folds; the pointer's residual head uses the same choices."""
    n = len(rows)
    ids = [r["run_id"] for r in rows]
    ti = {rid: i for i, rid in enumerate(trees["run_id"])}
    tix = np.array([ti[r] for r in ids])
    rule, rule_gpu, rule_l2 = trees["rule"][tix], trees["rule_gpu"][tix], trees["rule_l2"][tix]
    Q = [trees[f"Q{a}"][tix] for a in range(3)]
    pg = trees["p_gpu"][tix]
    qp, kp, tm, tcpu = sel_point
    qb, kb = sel_bayes
    nov_p, nov_b = trees[f"novelty_q{qp}"][tix], trees[f"novelty_q{qb}"][tix]
    levels = trees["levels"]
    need = np.array([policy.need_targets(r) for r in rows])
    res = need - rule_l2
    probs, picks, cont = {}, {}, {}
    for tag, kappa in (("", kb), ("@k0", 0.0), ("@rule", "rule")):
        probs[f"g9-trees{tag}"] = trees_probs(rule_l2, rule_gpu, Q, pg, _s(nov_b, kappa), levels)
    for tag, (kappa, a, b) in (("", (kp, tm, tcpu)), ("@k0", (0.0, tm, tcpu)), ("@rule", ("rule", tm, tcpu))):
        s = _s(nov_p, kappa)
        cells = point_cells(rule, [quantile_at(Q[0], levels, a), quantile_at(Q[1], levels, b),
                                   quantile_at(Q[2], levels, a)], s)
        picks[f"g9-trees-point{tag}"] = np.stack([cells[0], cells[1],
                                                  np.where(gpu_decision(pg, rule_gpu, s), cells[2], grid.NO_GPU)], 1)
    cont["g9-trees(residual)"] = [quantile_cdf(np.nan_to_num(res[:, a], nan=0.0), Q[a], levels)
                                  for a in range(3)]
    for a in range(3):
        cont["g9-trees(residual)"][a][np.isnan(res[:, a])] = np.nan
    if num is not None:
        ni = {rid: i for i, rid in enumerate(num["run_id"])}
        nix = np.array([ni[r] for r in ids])
        P = [p[nix].astype(float) for p in num["probs"]]
        dens = [tuple(x[nix].astype(float) for x in trio) for trio in num["density"]]
        resid = [tuple(x[nix].astype(float) for x in trio) for trio in num["residual"]]
        p_none = P[2][:, 0]
        probs["g8-ce"] = tuple(P)
        probs["g8-density"] = mixture_probs(dens, p_none)
        p_gpu_model = 1 - p_none
        for tag, kappa in (("", kb), ("@k0", 0.0), ("@rule", "rule")):
            s = _s(nov_b, kappa)
            pn = s * p_none + (1 - s) * (1 - rule_gpu)  # the GPU decision shrinks to the rule's too
            probs[f"g9-ptr{tag}"] = mixture_probs(resid, pn, shift=rule_l2, s=s)
        qr = [mixture_quantile(mix_weights(resid[a][0]), resid[a][1], resid[a][2], t)
              for a, t in ((0, tm), (1, tcpu), (2, tm))]
        for tag, kappa in (("", kp), ("@k0", 0.0)):
            s = _s(nov_p, kappa)
            cells = point_cells(rule, qr, s)
            picks[f"g9-ptr-point{tag}"] = np.stack(
                [cells[0], cells[1], np.where(gpu_decision(p_gpu_model, rule_gpu, s), cells[2], grid.NO_GPU)], 1)
        cont["g8-density"] = [mixture_cdf(np.nan_to_num(need[:, a], nan=0.0), mix_weights(dens[a][0]), dens[a][1],
                                          dens[a][2]) for a in range(3)]
        cont["g9-ptr(residual)"] = [mixture_cdf(np.nan_to_num(res[:, a], nan=0.0), mix_weights(resid[a][0]),
                                                resid[a][1], resid[a][2]) for a in range(3)]
        for k in ("g8-density", "g9-ptr(residual)"):
            for a in range(3):
                cont[k][a][np.isnan(need[:, a])] = np.nan
    assert all(len(p) == n for v in probs.values() for p in v)
    return probs, picks, cont


def _kappa(x):
    return x if x == "rule" else float(x)


def parse_select(info: dict) -> tuple[tuple, tuple]:
    """(ref quantile, kappa, tau_mem, tau_cpu) and (ref quantile, kappa) from ``g9_trees_run``'s info."""
    p, b = info["select_point"][0], info["select_bayes"][0]
    return (float(p[1]), _kappa(p[2]), float(p[3]), float(p[4])), (float(b[1]), _kappa(b[2]))


def eval_run(rows: list[dict], probs: dict, picks: dict, metas: dict, R: dict[str, np.ndarray], variants: list[str],
             stored: list[str]) -> dict:
    """``offline_decode.analyze_seed`` (no O-12 extras) under each cost model in ``R`` (name -> tensors)."""
    first, out = True, {}
    for name, Rt in R.items():
        p = od.analyze_seed(rows, probs, picks, metas, Rt, variants=variants, stored=stored, extras=False)
        if first:
            out = p
            out["cost_model"] = name
            first = False
        else:
            out[name] = {"combos": p["combos"], "stored": p["stored"], "vectors": p["vectors"]}
    return out


@g89_env.task(report=False)
async def g89_eval(corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir], trees: flyte.io.File,
                   numeric: flyte.io.Dir | None = None) -> str:
    """Every G-8 / G-9 variant and comparator, decoded every way, under the default cost model
    (k8s-2, six GPU attempts) and ``rt-k8sval-3``; with PIT / 80% coverage per split. Inline."""
    import asyncio

    import pandas as pd

    rows = [r for r in await read_rows(corpus) if dataset.usable(r) and r["split"] in EVAL]
    ids = {r["run_id"]: i for i, r in enumerate(rows)}
    n = len(rows)
    tz = np.load(await trees.download())
    tr = {k: tz[k] for k in tz.files}
    info = json.loads(str(tr["info"]))
    sel_point, sel_bayes = parse_select(info)
    num, nmeta = None, {}
    if numeric is not None:
        num = load_outputs(await od._arm_file(numeric, "numeric.npz"))
        with open(await od._arm_file(numeric, "meta.json")) as f:
            nmeta = json.load(f)
    probs, picks, cont = build_variants(rows, num, tr, sel_point, sel_bayes)
    metas: dict = {v: {"arm": v} for v in [*probs, *picks]}
    for d in arm_dirs:
        with open(await od._arm_file(d, "meta.json")) as f:
            meta = json.load(f)
        df = pd.read_parquet(await od._arm_file(d, "predictions.parquet"),
                             columns=["variant", "run_id", "mem_idx", "cpu_idx", "gpu_idx", "probs"])
        for v, gr in df.groupby("variant"):
            if v not in BASE_VARIANTS and v not in STORED:
                continue
            arr = np.full((n, 3), -1, dtype=int)
            ii = gr["run_id"].map(ids)
            ok = ii.notna().to_numpy()
            arr[ii[ok].astype(int).to_numpy()] = gr.loc[ok, ["mem_idx", "cpu_idx", "gpu_idx"]].to_numpy(dtype=int)
            if v in STORED:
                picks[v] = arr
            metas[v] = meta
            if v in BASE_VARIANTS:
                P = [np.zeros((n, k)) for k in policy.SIZES]
                for i, js in zip(ii[ok].astype(int), gr.loc[ok, "probs"]):
                    if js:
                        for a, x in zip(P, json.loads(js)):
                            a[i] = x
                probs[v] = tuple(P)
    workers = os.cpu_count() or 2
    R = {"k8s-2": await asyncio.to_thread(parallel, _tensor_chunk_cal, rows, workers, 500, "k8s-2"),
         "rt-k8sval-3": await asyncio.to_thread(parallel, _tensor_chunk_cal, rows, workers, 500, "rt-k8sval-3")}
    variants = list(probs)
    stored = [v for v in picks if (picks[v] >= 0).all()]
    out = await asyncio.to_thread(eval_run, rows, probs, picks, metas, R, variants, stored)
    cells = {k: probs[k] for k in ("jev-pointer", "gbt-dist", "g8-density", "g8-ce", "g9-ptr@k0", "g9-trees@k0")
             if k in probs}
    out["calibration"] = calibration_table(rows, cont, cells)
    out["select"] = {"point": list(sel_point), "bayes": list(sel_bayes)}
    out["trees_info"] = info
    out["numeric_meta"] = {k: nmeta.get(k) for k in ("temperatures", "n_train", "train_s", "predict_s", "gpu",
                                                     "loss", "ce_weight", "rules_sized_knobs")}
    split = np.array([r["split"] for r in rows])
    ti = {rid: i for i, rid in enumerate(tr["run_id"])}
    tix = np.array([ti[r["run_id"]] for r in rows])
    out["novelty"] = {}
    for q in REF_QS:
        nov = tr[f"novelty_q{q}"][tix]
        out["novelty"][str(q)] = {sp: {"share_novel": float((nov[split == sp] > 0).mean()),
                                       "median": float(np.median(nov[split == sp])),
                                       "mean_s_bayes": float(_s(nov[split == sp], sel_bayes[1]).mean()),
                                       "mean_s_point": float(_s(nov[split == sp], sel_point[1]).mean())}
                                  for sp in EVAL}
    return od.encode(out)

