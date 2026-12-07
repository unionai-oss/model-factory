"""Round 25 offline items over the trees and rules (no LM is retrained):

- **O-11, LOFO-33.** Each of the 33 ``source:family`` groups is held out in
  turn. Without it, the trees (``arms.fit_gbt_dist``'s 57 quantile models and
  GPU classifier) are refit, the rules' knobs re-tuned, and every post-hoc
  choice re-made: the trees' no-GPU threshold theta, the read-out (decoded or
  argmax), the trees-only gate's signal and q, the history router, and which
  approach to deploy at all. Then the held-out family is scored against the
  cheapest-request oracle. Two protocols:

  * ``flat`` -- the paper's own protocol minus the family: trees and rules
    fit on the *train* split of the other families, every choice made on
    their *val* split (seen families, new tasks). For a held-out family of the
    paper's 7 unseen ones the fit set is exactly the paper's, so the flat
    unseen folds reproduce the paper's numbers.
  * ``nested`` -- the strict one: every row of the other 32 families (any
    split) is development data. An inner grouped 4-fold CV over those 32
    families gives out-of-family tree predictions on all of them; theta, the
    read-out, the gate and the router are chosen on those; the rules' knobs on
    the 32 families directly; then the trees are refit on all 32 and the
    held-out family is scored. No row of the held-out family enters any fit,
    any tuning set, any kNN index or any gate threshold (``outer_masks``,
    ``inner_groups``; ``tests/test_offline_lofo.py``).

  ``lofo_lm`` is the half that needs the decision models: the stored LM
  distributions (``rt-paper-probs-k2s{1,2,3}``) are genuinely out-of-family
  only on the 7 unseen families, so the LM pools, gates (incl. ``js-seeds``,
  the spread of the three RL seeds) and the router are re-selected there by
  leave-one-of-the-7-out.

- **O-10, compressibility.** Input files get a per-task compression factor,
  log-uniform on [1, 8], with sigma = 0.1 log-normal jitter per run
  (``perturb_rows``), and the Kubernetes twins are re-derived from the
  perturbed Flyte rows (a memory-backed volume stages the *file* bytes). The
  trees and rules are refit and re-tuned; the LMs are not retrained (their
  stored requests are rescored, and their prompts still showed the old bytes).

- **O-20 inputs.** For each model, the first-attempt memory OOM count and the
  regret at every memory-cell shift (``SHIFTS``) and every quantile read-out
  (``LEVELS``), per split, family, source and pod type (``crc_counts``):
  enough to run conformal risk control offline (``crc_lambda``,
  ``paper/scripts/conformal.py``) on validation or on LOFO out-of-family rows.

Everything costs through one ratio tensor per row (``ratio_tensor``: the cost
of every request over the cheapest request's, ``scoring.reward_tensor``), so
re-tuning a knob is an index lookup. Rules picks are precomputed per row for
every knob value (``rules_candidates``) and composed per fold.
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import itertools
import json
import math
import multiprocessing as mp
import os
import tempfile
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import flyte
import flyte.io
import numpy as np

from ..bench import hybrid
from ..bench import scoring as mem_scoring
from ..bench.arms import DIST_QUANTILES, _gbt, quantiles_to_cell_probs
from ..bench.common import read_rows
from ..bench_cpu import scoring as cpu_scoring
from ..bench_gpu import scoring as gpu_scoring
from . import arms, dataset, features, gating, grid, k8s, scoring
from .envs import allbench_env

#: Memory-cell shifts and quantile read-outs the conformal tables cover (O-20).
SHIFTS = tuple(range(-3, 9))
LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999)
INNER_K = 4
#: The trees-only gate: the trees on familiar pods, rules-sized on novel ones.
T_SIGNALS = ("knn", "knn-numeric")
T_QS = tuple(gating.GATE_QS) + (1.0,)
RULES_MC = (1.0, 1.25)  # arms.fit_rules's CPU margins
SENT = {"mem": -1, "cpu": -2, "gpu": -3, "margin_c": 1.0, "margin_g": 1.0}
#: Knobs are tuned on the arms' own objective (``arms._tune``: the label oracle);
#: read-outs, gates, routers and the deployed approach are chosen on the paper's
#: metric (the cheapest-request oracle), as ``analyze.py`` chooses read-outs.
OBJ_KNOBS = "label"
OBJ_SELECT = "cheapest"


def family_of(r: dict) -> str:
    return f"{r['source']}:{r['family']}"


# ── folds ───────────────────────────────────────────────────────────────


def unseen_families(rows: list[dict]) -> list[str]:
    return sorted({family_of(r) for r in rows if r["split"] == "ood"})


def inner_groups(fams: list[str], k: int = INNER_K, seed: int = 0) -> list[list[str]]:
    """The development families in `k` groups, dealt round-robin within each
    source after a seeded shuffle, so every group mixes the three corpora."""
    from random import Random

    groups: list[list[str]] = [[] for _ in range(k)]
    j = 0
    for src in ("mem", "cpu", "gpu"):
        mine = sorted(f for f in fams if f.startswith(src + ":"))
        Random(seed).shuffle(mine)
        for f in mine:
            groups[j % k].append(f)
            j += 1
    other = sorted(f for f in fams if f.split(":")[0] not in ("mem", "cpu", "gpu"))
    for f in other:
        groups[j % k].append(f)
        j += 1
    return [g for g in groups if g]


def outer_masks(fam: np.ndarray, split: np.ndarray, held: str, protocol: str) -> dict[str, np.ndarray]:
    """Row masks for one outer fold: ``fit`` (trees, rules' quantiles), ``tune``
    (knobs and choices), ``eval`` (the held-out family, every split)."""
    out = fam != held
    if protocol == "flat":
        return {"fit": out & (split == "train"), "tune": out & (split == "val"), "eval": fam == held}
    if protocol == "nested":
        return {"fit": out.copy(), "tune": out.copy(), "eval": fam == held}
    raise ValueError(protocol)


def nested_plan(fam: np.ndarray, held: str, k: int = INNER_K, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """The inner folds of one outer fold: (fit mask, out-of-family mask) per
    group of development families. Their out-of-family masks partition the
    development rows; none touches `held`."""
    dev = fam != held
    plan = []
    for g in inner_groups(sorted(set(fam[dev].tolist())), k, seed):
        hold = np.isin(fam, g)
        plan.append((dev & ~hold, dev & hold))
    return plan


# ── one ratio tensor per row ────────────────────────────────────────────


def ratio_tensor(row: dict) -> tuple[np.ndarray, float]:
    """(cost of every request / the cheapest request's cost [N_MEM, N_CPU, N_GPU],
    the cheapest cost / the label request's cost). ``scoring.reward_tensor``
    computes the first through ``min_cost``, which searches 272 requests one
    by one; seeding its cache with any request and reading the minimum off the
    tensor gives the same numbers without the search."""
    a0 = (0, 0, 1) if row["source"] == "gpu" else (0, 0, grid.NO_GPU)
    for k in [k for k in row if k.startswith("_cheapest")]:
        row.pop(k)
    row["_cheapest"] = a0
    c0 = max(scoring.cost(row, *a0).cost, 1e-9)
    V = scoring.reward_tensor(row) * c0
    if row["source"] == "gpu":
        a = (0, 0, int(np.argmin(V[0, 0, :])))
    else:
        m, c = np.unravel_index(int(np.argmin(V[:, :, grid.NO_GPU])), V.shape[:2])
        a = (int(m), int(c), grid.NO_GPU)
    row["_cheapest"] = a
    mn = max(float(V[a]), 1e-9)
    return (V / mn).astype(np.float32), mn / max(scoring.oracle_cost(row), 1e-9)


# ── the prepared corpus ─────────────────────────────────────────────────


def _code_cols() -> np.ndarray:
    return np.array([not n.startswith(gating.CODE_PREFIXES) for n in features.feature_names()])


def rules_candidates(rows: list[dict]) -> dict[str, np.ndarray]:
    """Every rules / rules-sized pick a fold can ask for, per row, from the arms'
    own functions with sentinel static cells (-1 memory, -2 CPU, -3 GPU) that a
    fold replaces with its tuned ones. Each pick's memory depends only on the
    memory margin (or on base and slope, cold), its CPU only on the CPU margin,
    its GPU only on the GPU margin."""
    n, M = len(rows), len(arms.MARGINS)
    B, K = arms.SIZED_BASE_MIB, arms.SIZED_K
    out = {"rules_m": np.zeros((n, M), np.int16), "rules_g": np.zeros((n, M), np.int16),
           "rules_c": np.zeros((n, len(RULES_MC)), np.int16), "sized_warm": np.zeros((n, M), np.int16),
           "sized_cold": np.zeros((n, len(B), len(K)), np.int16)}
    for i, r in enumerate(rows):
        for j, mg in enumerate(arms.MARGINS):
            p = arms._rules_one(r, (mg, 1.0, mg), SENT)
            out["rules_m"][i, j], out["rules_g"][i, j] = p["mem_idx"], p["gpu_idx"]
        for j, mc in enumerate(RULES_MC):
            out["rules_c"][i, j] = arms._rules_one(r, (1.0, mc, 1.0), SENT)["cpu_idx"]
        if arms.mentions_cuda(r["task_code"]):
            continue
        for j, mg in enumerate(arms.MARGINS):
            out["sized_warm"][i, j] = arms._sized_one(r, (mg, B[0], K[0]), SENT)["mem_idx"]
        for a, b in itertools.product(range(len(B)), range(len(K))):
            out["sized_cold"][i, a, b] = arms._sized_one(r, (1.0, B[a], K[b]), SENT)["mem_idx"]
    return out


@dataclass
class Prep:
    rows: list[dict]
    fam: np.ndarray
    split: np.ndarray
    platform: np.ndarray
    source: np.ndarray
    cold: np.ndarray
    cuda: np.ndarray
    hist_mem: np.ndarray
    X: np.ndarray  # float64, feature_names() order
    label_mem: np.ndarray
    need_mib: np.ndarray
    need_cores: np.ndarray
    peak_gpu: np.ndarray
    tpos: np.ndarray  # row -> index into T (-1: no tensor)
    T: np.ndarray
    lf: np.ndarray  # cheapest cost / label cost
    rc: dict = field(default_factory=dict)
    run_index: dict = field(default_factory=dict)

    def idx(self, mask: np.ndarray) -> np.ndarray:
        return np.flatnonzero(mask)


def build_prep(rows: list[dict], tensor_mask=None, log=print) -> Prep:
    """`rows`: usable rows. `tensor_mask(row)`: which rows need a ratio tensor (default all)."""
    t0 = time.time()
    names = features.feature_names()
    X = np.zeros((len(rows), len(names)), dtype=np.float64)
    for i, r in enumerate(rows):
        f = features.row_features(r)
        X[i] = [f.get(n, 0.0) for n in names]
    log(f"features {X.shape} in {time.time() - t0:.0f}s")
    t0 = time.time()
    need_t = [tensor_mask(r) if tensor_mask else True for r in rows]
    tpos = np.full(len(rows), -1, dtype=np.int64)
    T = np.zeros((int(sum(need_t)), grid.N_MEM, grid.N_CPU, grid.N_GPU), dtype=np.float32)
    lf = np.full(len(rows), np.nan)
    j = 0
    for i, r in enumerate(rows):
        if need_t[i]:
            T[j], lf[i] = ratio_tensor(r)
            tpos[i] = j
            j += 1
    log(f"tensors {T.shape} in {time.time() - t0:.0f}s")
    t0 = time.time()
    rc = rules_candidates(rows)
    log(f"rules candidates in {time.time() - t0:.0f}s")

    def hist_mem(r):
        return any("peak_mem_mib" in x for x in json.loads(r.get("history_json") or "[]"))

    return Prep(
        rows=rows, fam=np.array([family_of(r) for r in rows]), split=np.array([r["split"] for r in rows]),
        platform=np.array([dataset.platform_of(r) for r in rows]), source=np.array([r["source"] for r in rows]),
        cold=np.array([not r["n_history"] for r in rows]),
        cuda=np.array([arms.mentions_cuda(r["task_code"]) for r in rows]),
        hist_mem=np.array([hist_mem(r) for r in rows]), X=X,
        label_mem=np.array([int(r["label_mem"]) for r in rows]),
        need_mib=np.array([float(r["need_mib"]) for r in rows]),
        need_cores=np.array([float(r["need_cores"]) for r in rows]),
        peak_gpu=np.array([float(r["peak_gpu_gib"]) for r in rows]),
        tpos=tpos, T=T, lf=lf, rc=rc, run_index={r["run_id"]: i for i, r in enumerate(rows)})


# ── costing picks ───────────────────────────────────────────────────────


def ratios(P: Prep, idx: np.ndarray, m, c, g, obj: str = "cheapest") -> np.ndarray:
    r = P.T[P.tpos[idx], np.asarray(m), np.asarray(c), np.asarray(g)].astype(np.float64)
    return r * P.lf[idx] if obj == "label" else r


def regret(P: Prep, idx: np.ndarray, pick, obj: str = "cheapest") -> float:
    if not len(idx):
        return float("nan")
    return float(ratios(P, idx, *pick, obj=obj).mean()) - 1.0


def _argmin(values: list[float]) -> int:
    """The first minimum, like ``arms._tune``'s ``min``."""
    return int(np.argmin(np.asarray(values)))


# ── static, rules, rules-sized: the arms' fits as index arithmetic ─────


def fit_rules_all(P: Prep, fit: np.ndarray, tune: np.ndarray, obj: str = OBJ_KNOBS) -> dict:
    """``arms.fit_static``, ``fit_rules`` and ``fit_rules_sized`` on fit/tune row indices."""
    Q = arms.QUANTILES
    cpu_fit = fit[P.source[fit] != "gpu"]
    need, cores = P.need_mib[cpu_fit], P.need_cores[cpu_fit]
    n = len(tune)
    cands = list(itertools.product(Q, Q))
    regs = []
    for qm, qc in cands:
        m, c = grid.mem_cell(float(np.quantile(need, qm))), grid.cpu_cell(float(np.quantile(cores, qc)))
        regs.append(regret(P, tune, (np.full(n, m), np.full(n, c), np.zeros(n, int)), obj))
    qm, qc = cands[_argmin(regs)]
    s_m, s_c = grid.mem_cell(float(np.quantile(need, qm))), grid.cpu_cell(float(np.quantile(cores, qc)))
    gpu_fit = fit[P.source[fit] == "gpu"]
    peaks = P.peak_gpu[gpu_fit] if len(gpu_fit) else np.array([8.0])
    cold_gpu = tune[(P.source[tune] == "gpu") & P.cold[tune]]
    cold_gpu = cold_gpu if len(cold_gpu) else tune
    k = len(cold_gpu)
    regs = [regret(P, cold_gpu, (np.full(k, s_m), np.full(k, s_c), np.full(k, grid.gpu_cell(float(np.quantile(peaks, q))))), obj)
            for q in Q]
    qg = Q[_argmin(regs)]
    static = (s_m, s_c, grid.gpu_cell(float(np.quantile(peaks, qg))))
    warm = tune[~P.cold[tune]]
    warm = warm if len(warm) else tune
    kcands = list(itertools.product(range(len(arms.MARGINS)), range(len(RULES_MC)), range(len(arms.MARGINS))))
    kr = kcands[_argmin([regret(P, warm, rules_picks(P, warm, static, k), obj) for k in kcands])]
    st = {"static": static, "q": [qm, qc, qg], "rules_k": kr}
    cold = tune[(P.source[tune] != "gpu") & P.cold[tune]]
    cold = cold if len(cold) else tune
    j1 = arms.MARGINS.index(1.0)
    bcands = list(itertools.product(range(len(arms.SIZED_BASE_MIB)), range(len(arms.SIZED_K))))
    bs = bcands[_argmin([regret(P, cold, sized_picks(P, cold, st, (j1, a, b)), obj) for a, b in bcands])]
    warm = tune[(P.source[tune] != "gpu") & ~P.cold[tune]]
    warm = warm if len(warm) else tune
    mg = _argmin([regret(P, warm, sized_picks(P, warm, st, (j, *bs)), obj) for j in range(len(arms.MARGINS))])
    st["sized_k"] = (mg, *bs)
    st["readable"] = {"static_q": [qm, qc, qg], "rules_margins": [arms.MARGINS[kr[0]], RULES_MC[kr[1]], arms.MARGINS[kr[2]]],
                      "sized": [arms.MARGINS[mg], arms.SIZED_BASE_MIB[bs[0]], arms.SIZED_K[bs[1]]]}
    return st


def _fill(m, c, g, static):
    m = np.where(m == SENT["mem"], static[0], m)
    c = np.where(c == SENT["cpu"], static[1], c)
    g = np.where(g == SENT["gpu"], static[2], g)
    return m.astype(np.int64), c.astype(np.int64), g.astype(np.int64)


def static_picks(P: Prep, idx: np.ndarray, st: dict):
    n = len(idx)
    return np.full(n, st["static"][0]), np.full(n, st["static"][1]), np.zeros(n, np.int64)


def rules_picks(P: Prep, idx: np.ndarray, static, k) -> tuple:
    rc = P.rc
    return _fill(rc["rules_m"][idx, k[0]], rc["rules_c"][idx, k[1]], rc["rules_g"][idx, k[2]], static)


def sized_picks(P: Prep, idx: np.ndarray, st: dict, k=None) -> tuple:
    """``arms._sized_one`` with margin index k[0] (warm) or base/slope indices k[1:] (cold)."""
    k = st["sized_k"] if k is None else k
    rc, kr, static = P.rc, st["rules_k"], st["static"]
    cuda = P.cuda[idx]
    warm_m = rc["sized_warm"][idx, k[0]]
    cold_m = rc["sized_cold"][idx, k[1], k[2]]
    m = np.where(P.hist_mem[idx], warm_m, cold_m)
    c = rc["rules_c"][idx, kr[1]]
    g = np.zeros(len(idx), np.int64)
    # a CUDA task: the rules' GPU at the rules' GPU margin, the static memory and CPU
    m = np.where(cuda, SENT["mem"], m)
    c = np.where(cuda, SENT["cpu"], c)
    g = np.where(cuda, rc["rules_g"][idx, kr[2]], g)
    return _fill(m, c, g, static)


# ── the trees ───────────────────────────────────────────────────────────

_MEM_EDGES = np.log2(np.array(grid.MEMORY_GRID_MIB, dtype=float))
_CPU_EDGES = np.log2(np.array(grid.CPU_GRID, dtype=float))
_GPU_EDGES = np.log2(np.array(grid.GPU_MEM_GRID_GIB, dtype=float))


def _init_worker():
    # one OpenMP thread per worker: HistGradientBoosting's quantile updates are
    # serial Python, so threads inside one fit mostly wait (8 processes x 1
    # thread fit 16 models in 14 s; 1 process x 18 threads takes 22 s per model)
    os.environ["OMP_NUM_THREADS"] = "1"


def _fit_job(args):
    path, kind, q = args
    from threadpoolctl import threadpool_limits

    d = np.load(path)
    with threadpool_limits(1):
        if kind == "clf":
            from sklearn.ensemble import HistGradientBoostingClassifier

            return kind, q, HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=0).fit(
                d["X"], d["y"])
        return kind, q, _gbt(float(q)).fit(d["X"], d[f"y_{kind}"])


def make_pool(workers: int) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=_init_worker)


def fit_trees(P: Prep, fit: np.ndarray, pool: ProcessPoolExecutor) -> dict:
    """``arms.fit_gbt_dist``'s models on rows `fit` (in corpus order), fit in parallel."""
    X = P.X[fit].astype(np.float32)
    gpu = P.source[fit] == "gpu"
    d = tempfile.mkdtemp(prefix="olofo-")
    p_all, p_cpu, p_gpu = (os.path.join(d, f"{k}.npz") for k in ("all", "cpu", "gpu"))
    np.savez(p_all, X=X, y=gpu)
    np.savez(p_cpu, X=X[~gpu], y_mem=np.log2(P.need_mib[fit][~gpu]),
             y_cpu=np.log2(np.maximum(P.need_cores[fit][~gpu], 0.05)))
    np.savez(p_gpu, X=X[gpu], y_gpu=np.log2(np.maximum(P.peak_gpu[fit][gpu], 0.1)))
    jobs = [(p_all, "clf", None)] + [(p_cpu, "mem", q) for q in DIST_QUANTILES] + \
           [(p_cpu, "cpu", q) for q in DIST_QUANTILES] + [(p_gpu, "gpu", q) for q in DIST_QUANTILES]
    state = {"levels": list(DIST_QUANTILES), "mem": {}, "cpu": {}, "gpu": {}}
    for kind, q, model in pool.map(_fit_job, jobs):
        if kind == "clf":
            state["clf"] = model
        else:
            state[kind][q] = model
    for k in ("mem", "cpu", "gpu"):
        state[k] = [state[k][q] for q in DIST_QUANTILES]
    for p in (p_all, p_cpu, p_gpu):
        os.remove(p)
    return state


def tree_probs(state: dict, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``arms.distributions`` as arrays: P(mem cell) [n, 17], P(cpu cell) [n, 16], P(gpu incl. none) [n, 18]."""
    X = X.astype(np.float32)
    levels = np.array(state["levels"])
    p_gpu = state["clf"].predict_proba(X)[:, 1]
    Q = {k: np.stack([m.predict(X) for m in state[k]], axis=1) for k in ("mem", "cpu", "gpu")}
    n = len(X)
    Pm, Pc, Pg = np.zeros((n, grid.N_MEM)), np.zeros((n, grid.N_CPU)), np.zeros((n, grid.N_GPU))
    for i in range(n):
        Pm[i] = quantiles_to_cell_probs(Q["mem"][i], levels, _MEM_EDGES)
        Pc[i] = quantiles_to_cell_probs(Q["cpu"][i], levels, _CPU_EDGES)
        Pg[i, 0] = 1.0 - p_gpu[i]
        Pg[i, 1:] = p_gpu[i] * quantiles_to_cell_probs(Q["gpu"][i], levels, _GPU_EDGES)
    return Pm, Pc, Pg


_MATS: dict = {}


def _mats():
    if not _MATS:
        _MATS["C"] = mem_scoring.default_cost_matrix()
        _MATS["Hc"] = cpu_scoring.hit_matrix()
        _MATS["Hg"] = gpu_scoring.hit_matrix()
    return _MATS


def decode_vec(Pm, Pc, Pg) -> dict:
    """``scoring.decode`` with the bench decoders, for many rows at once: memory
    by expected cost, CPU and GPU by hit probability (ties up); the GPU cell
    given some GPU, and P(no GPU) for the threshold."""
    M = _mats()
    pm = Pm / Pm.sum(1, keepdims=True)
    m = np.argmin(pm @ M["C"].T, axis=1)
    pc = Pc / Pc.sum(1, keepdims=True)
    c = np.argmax(pc @ M["Hc"].T + 1e-6 * np.arange(M["Hc"].shape[0]), axis=1)
    rest = Pg[:, 1:] / np.maximum(Pg[:, 1:].sum(1, keepdims=True), 1e-12)
    rest = rest / rest.sum(1, keepdims=True)
    gd = 1 + np.argmax(rest @ M["Hg"].T + 1e-6 * np.arange(M["Hg"].shape[0]), axis=1)
    return {"m": m, "c": c, "gd": gd, "pnone": Pg[:, 0], "am": (Pm.argmax(1), Pc.argmax(1), Pg.argmax(1)), "Pm": Pm}


def decoded_pick(D: dict, t: float) -> tuple:
    return D["m"], D["c"], np.where(D["pnone"] >= t, grid.NO_GPU, D["gd"])


def take(D: dict, sel: np.ndarray) -> dict:
    """Rows `sel` (positions) of a decode_vec result."""
    return {"m": D["m"][sel], "c": D["c"][sel], "gd": D["gd"][sel], "pnone": D["pnone"][sel],
            "am": tuple(a[sel] for a in D["am"]), "Pm": D["Pm"][sel]}


def cat(Ds: list[dict]) -> dict:
    return {"m": np.concatenate([d["m"] for d in Ds]), "c": np.concatenate([d["c"] for d in Ds]),
            "gd": np.concatenate([d["gd"] for d in Ds]), "pnone": np.concatenate([d["pnone"] for d in Ds]),
            "am": tuple(np.concatenate([d["am"][k] for d in Ds]) for k in range(3)),
            "Pm": np.concatenate([d["Pm"] for d in Ds])}


# ── novelty ─────────────────────────────────────────────────────────────


def knn_dist(P: Prep, index: np.ndarray, query: np.ndarray, numeric_only: bool) -> np.ndarray:
    """``gating.novelty_knn``: mean distance to the 10 nearest `index` rows,
    features standardized on `index` (a feature constant there keeps its unit)."""
    from sklearn.neighbors import NearestNeighbors

    cols = _code_cols() if numeric_only else np.ones(P.X.shape[1], bool)
    Xi = P.X[index][:, cols]
    mu, sd = Xi.mean(0), Xi.std(0)
    sd = np.where(sd > gating.SD_FLOOR, sd, 1.0)
    nn = NearestNeighbors(n_neighbors=gating.KNN_K).fit((Xi - mu) / sd)
    out = np.empty(len(query))
    for s in range(0, len(query), 8192):
        q = query[s:s + 8192]
        dist, _ = nn.kneighbors((P.X[q][:, cols] - mu) / sd)
        out[s:s + 8192] = dist.mean(1)
    return out


def gate_flags(P: Prep, index: np.ndarray, ref: np.ndarray, query: np.ndarray,
               qs=T_QS, signals=T_SIGNALS) -> tuple[dict, dict]:
    """{(signal, q): sent-to-outer flags over `query`}, and the signal values. The
    threshold is the q-quantile of the signal on `ref` (rows of the fit
    families held out of the index: the paper's val)."""
    both = np.concatenate([query, ref])
    flags, vals = {}, {}
    for sig in signals:
        d = knn_dist(P, index, both, sig == "knn-numeric")
        dq, dr = d[:len(query)], d[len(query):]
        vals[sig] = dq
        for q in qs:
            flags[(sig, q)] = dq > float(np.quantile(dr, q))
    return flags, vals


# ── one fold: choose on S, score on E ───────────────────────────────────


def _where(mask, a, b):
    return tuple(np.where(mask, x, y) for x, y in zip(a, b))


SLICE_KEYS = ("all", "k8s", "flyte")


def summarize(P: Prep, idx: np.ndarray, pick) -> dict:
    """slice -> [pods, sum of cost ratios, CPU-node pods, first-attempt memory OOMs]."""
    r = ratios(P, idx, *pick)
    cpu = P.source[idx] != "gpu"
    oom = cpu & (np.asarray(pick[0]) < P.label_mem[idx])
    out = {}

    def add(key, mask):
        if mask.any():
            out[key] = [int(mask.sum()), float(r[mask].sum()), int((mask & cpu).sum()), int((mask & oom).sum())]

    plat, split, cold = P.platform[idx], P.split[idx], P.cold[idx]
    for p in ("all", "k8s", "flyte"):
        pm = np.ones(len(idx), bool) if p == "all" else plat == p
        add(p, pm)
        add(f"{p}/cold", pm & cold)
        add(f"{p}/warm", pm & ~cold)
        for s in ("train", "val", "test", "ood"):
            add(f"{p}/split={s}", pm & (split == s))
    return out


def crc_counts(P: Prep, idx: np.ndarray, pick, Pm: np.ndarray | None = None) -> dict:
    """O-20's tables: for CPU-node pods, per "split|family|source/platform" key,
    [pods, first-attempt OOMs, sum of cost ratios] at every memory shift
    (``SHIFTS``) and, given P(mem cell), every quantile read-out (``LEVELS``)."""
    m0, c, g = (np.asarray(x) for x in pick)
    cpu = P.source[idx] != "gpu"
    keys = np.array([f"{P.split[i]}|{P.fam[i]}|{P.source[i]}/{P.platform[i]}" for i in idx])
    lab = P.label_mem[idx]
    t = P.tpos[idx]
    out: dict = {"shift": {}, "level": {}}
    variants = [("shift", lam, np.clip(m0 + lam, 0, grid.N_MEM - 1)) for lam in SHIFTS]
    if Pm is not None:
        cdf = np.cumsum(Pm / Pm.sum(1, keepdims=True), axis=1)
        for lev in LEVELS:
            variants.append(("level", lev, np.minimum((cdf < lev - 1e-12).sum(1), grid.N_MEM - 1)))
    for kind, lam, m in variants:
        r = P.T[t, m, c, g].astype(np.float64)
        oom = m < lab
        for k in np.unique(keys[cpu]):
            sel = cpu & (keys == k)
            out[kind].setdefault(k, []).append([int(sel.sum()), int(oom[sel].sum()), round(float(r[sel].sum()), 4)])
    return out


def choose_and_score(P: Prep, S: np.ndarray, DS: dict, flags_S: dict, E: np.ndarray, DE: dict, flags_E: dict,
                     st: dict, crc_models=("static", "rules", "rules-sized", "trees", "trees-argmax")) -> dict:
    """Every choice on rows S (out-of-family tree decodes DS, gate flags flags_S),
    applied to the held-out rows E."""
    sel = {}
    # theta, on the arms' objective
    th = list(arms.GPU_THRESHOLDS)
    t = th[_argmin([regret(P, S, decoded_pick(DS, x), OBJ_KNOBS) for x in th])]
    sel["theta"] = t
    picksS = {"static": static_picks(P, S, st), "rules": rules_picks(P, S, st["static"], st["rules_k"]),
              "rules-sized": sized_picks(P, S, st), "trees": decoded_pick(DS, t), "trees-argmax": DS["am"]}
    picksE = {"static": static_picks(P, E, st), "rules": rules_picks(P, E, st["static"], st["rules_k"]),
              "rules-sized": sized_picks(P, E, st), "trees": decoded_pick(DE, t), "trees-argmax": DE["am"]}
    # read-out
    ro = "trees" if regret(P, S, picksS["trees"]) <= regret(P, S, picksS["trees-argmax"]) else "trees-argmax"
    sel["readout"] = ro
    picksS["trees-sel"], picksE["trees-sel"] = picksS[ro], picksE[ro]
    # the trees-only gate: trees-sel on familiar pods, rules-sized on novel ones
    gate_regs = {}
    for key, fl in flags_S.items():
        gate_regs[key] = regret(P, S, _where(fl, picksS["rules-sized"], picksS["trees-sel"]))
    best = min(gate_regs, key=lambda k: (gate_regs[k], -k[1]))
    sel["gate"] = list(best)
    sel["gate_regret_S"] = {f"{k[0]}@{k[1]}": v for k, v in gate_regs.items()}
    sel["gate_sent_S"] = float(flags_S[best].mean())
    sel["gate_sent_E"] = float(flags_E[best].mean())
    for name, key in (("gate-sel", best), ("gate-knn-q95", ("knn", 0.95))):
        picksS[name] = _where(flags_S[key], picksS["rules-sized"], picksS["trees-sel"])
        picksE[name] = _where(flags_E[key], picksE["rules-sized"], picksE["trees-sel"])
    # the history router: rules-sized on pods with history, X on first runs
    for name, x in (("router-trees", "trees-sel"), ("router-gate", "gate-sel")):
        picksS[name] = _where(P.cold[S], picksS[x], picksS["rules-sized"])
        picksE[name] = _where(P.cold[E], picksE[x], picksE["rules-sized"])
    cands = ("static", "rules", "rules-sized", "trees", "trees-argmax", "gate-sel", "router-trees", "router-gate")
    regS = {k: regret(P, S, picksS[k]) for k in picksS}
    chosen = min(cands, key=lambda k: regS[k])
    sel["selected"] = chosen
    picksE["lofo-selected"] = picksE[chosen]
    sel["regret_S"] = regS
    out = {"choices": sel, "arms": {k: summarize(P, E, p) for k, p in picksE.items()}}
    out["crc"] = {k: crc_counts(P, E, picksE[k], DE["Pm"] if k == "trees" else None) for k in crc_models}
    return out


def run_fold(P: Prep, held: str, protocol: str, pool, cache: dict, log=print) -> dict:
    t0 = time.time()
    masks = outer_masks(P.fam, P.split, held, protocol)
    fit, tune, E = (P.idx(masks[k]) for k in ("fit", "tune", "eval"))
    st = fit_rules_all(P, fit, tune)
    if protocol == "flat":
        unseen = bool((P.split[E] == "ood").all())
        key = ("flat", fit.tobytes())
        if key in cache:  # the 7 unseen folds share one fit and one val: the paper's
            rows_q, D, flags = cache[key]
        else:
            state = fit_trees(P, fit, pool)
            rows_q = P.idx(P.split != "train") if unseen else np.union1d(tune, E)
            D = decode_vec(*tree_probs(state, P.X[rows_q]))
            flags, _ = gate_flags(P, fit, tune, rows_q)
            if unseen:
                cache[key] = (rows_q, D, flags)
        sS, sE = np.searchsorted(rows_q, tune), np.searchsorted(rows_q, E)
        out = choose_and_score(P, tune, take(D, sS), {k: v[sS] for k, v in flags.items()},
                               E, take(D, sE), {k: v[sE] for k, v in flags.items()}, st)
    else:
        dev = fit
        parts, order, fl_parts = [], [], []
        for fit_in, hold_in in nested_plan(P.fam, held):
            fi, ho = P.idx(fit_in), P.idx(hold_in)
            state = fit_trees(P, fi, pool)
            parts.append(decode_vec(*tree_probs(state, P.X[ho])))
            f, _ = gate_flags(P, fi[P.split[fi] != "val"], fi[P.split[fi] == "val"], ho)
            fl_parts.append(f)
            order.append(ho)
        order_all = np.concatenate(order)
        perm = np.argsort(order_all)  # back to dev's (sorted) order
        DS = take(cat(parts), perm)
        flags_S = {k: np.concatenate([f[k] for f in fl_parts])[perm] for k in fl_parts[0]}
        assert np.array_equal(order_all[perm], dev)
        state = fit_trees(P, dev, pool)
        DE = decode_vec(*tree_probs(state, P.X[E]))
        flags_E, _ = gate_flags(P, dev[P.split[dev] != "val"], dev[P.split[dev] == "val"], E)
        out = choose_and_score(P, dev, DS, flags_S, E, DE, flags_E, st)
    out["choices"]["rules"] = st["readable"]
    out.update(held=held, protocol=protocol, n_fit=int(len(fit)), n_tune=int(len(tune)), n_eval=int(len(E)),
               seconds=round(time.time() - t0, 1))
    log(f"{protocol} {held}: {out['seconds']}s, selected {out['choices']['selected']}, "
        f"rules-sized {out['arms']['rules-sized']['all'][1] / out['arms']['rules-sized']['all'][0] - 1:.3f}, "
        f"trees {out['arms']['trees']['all'][1] / out['arms']['trees']['all'][0] - 1:.3f}")
    return out


# ── the stored LM distributions ─────────────────────────────────────────

LM_VARIANTS = ("gbt-dist", "jev-pointer", "rl-pointer", "pool-jev-pointer", "pool-rl-pointer")


def read_probs(path: str, P: Prep, variants=LM_VARIANTS) -> dict:
    """variant -> {"idx": prep rows, "pick": (m, c, g), "P": (Pm, Pc, Pg), "threshold": t}."""
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["variant", "run_id", "mem_idx", "cpu_idx", "gpu_idx", "threshold", "probs"],
                      filters=[("variant", "in", list(variants))]).to_pydict()
    out: dict = {}
    for v in variants:
        sel = [i for i, x in enumerate(t["variant"]) if x == v]
        keep = [i for i in sel if t["run_id"][i] in P.run_index]
        idx = np.array([P.run_index[t["run_id"][i]] for i in keep])
        order = np.argsort(idx)
        keep = [keep[k] for k in order]
        idx = idx[order]
        probs = [json.loads(t["probs"][i]) for i in keep]
        out[v] = {"idx": idx,
                  "pick": tuple(np.array([t[c][i] for i in keep], dtype=np.int64) for c in ("mem_idx", "cpu_idx", "gpu_idx")),
                  "P": tuple(np.array([p[k] for p in probs], dtype=np.float64) for k in range(3)),
                  "threshold": float(t["threshold"][keep[0]]) if keep else float("nan")}
    return out


def align(entry: dict, idx: np.ndarray):
    """An entry's pick and probs on prep rows `idx` (all must be present)."""
    pos = np.searchsorted(entry["idx"], idx)
    assert np.array_equal(entry["idx"][pos], idx), "rows missing from the probs export"
    return tuple(x[pos] for x in entry["pick"]), tuple(x[pos] for x in entry["P"])


def log_pool_vec(A, B, w: float):
    """``hybrid.log_pool`` row-wise."""
    p = np.exp(w * np.log(A + 1e-9) + (1 - w) * np.log(B + 1e-9))
    return p / p.sum(1, keepdims=True)


def js_vec(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """``gating.js`` row-wise."""
    p = np.clip(p, 1e-12, None)
    q = np.clip(q, 1e-12, None)
    p, q = p / p.sum(1, keepdims=True), q / q.sum(1, keepdims=True)
    m = (p + q) / 2
    return 0.5 * (p * np.log(p / m)).sum(1) + 0.5 * (q * np.log(q / m)).sum(1)


def disagreement_vec(A: tuple, B: tuple) -> np.ndarray:
    return sum(js_vec(a, b) for a, b in zip(A, B))


def tune_pool(P: Prep, S: np.ndarray, A: tuple, B: tuple, obj: str = OBJ_KNOBS) -> tuple[float, float]:
    """``stations.pool_all``: w and the no-GPU threshold on rows S, ties to the larger w."""
    best = None
    for w in hybrid.POOL_WEIGHTS:
        D = decode_vec(*(log_pool_vec(a, b, w) for a, b in zip(A, B)))
        for t in arms.GPU_THRESHOLDS:
            r = regret(P, S, decoded_pick(D, t), obj)
            if best is None or (r, -w) < (best[0], -best[1]):
                best = (r, w, t)
    return best[1], best[2]


def lm_world(P: Prep, probs: list[dict], st: dict, log=print) -> dict:
    """The decision models on the 7 unseen families, where their stored
    distributions are out-of-family: every choice re-made by leave-one-of-7-out,
    and the O-20 tables of the paper's models on val, test and unseen."""
    ev = P.idx(np.isin(P.split, ("val", "test", "ood")))
    tr, val, ood = P.idx(P.split == "train"), P.idx(P.split == "val"), P.idx(P.split == "ood")
    pos_ev = {i: k for k, i in enumerate(ev)}
    o_pos, v_pos = np.array([pos_ev[i] for i in ood]), np.array([pos_ev[i] for i in val])
    knn = {sig: knn_dist(P, tr, ev, sig == "knn-numeric") for sig in ("knn", "knn-numeric")}
    trees_pick, trees_P = align(probs[0]["gbt-dist"], ev)
    Dtrees = decode_vec(*trees_P)
    base_np = {"static": static_picks(P, ev, st), "rules": rules_picks(P, ev, st["static"], st["rules_k"]),
               "rules-sized": sized_picks(P, ev, st), "trees": trees_pick, "trees-argmax": Dtrees["am"]}
    rl_P = [align(p["rl-pointer"], ev)[1] for p in probs]
    js_seeds = np.mean([disagreement_vec(rl_P[a], rl_P[b]) for a, b in ((0, 1), (0, 2), (1, 2))], axis=0)
    out: dict = {"seeds": {}, "signals": {}}
    fam_ood = P.fam[ood]
    fams = sorted(set(fam_ood.tolist()))
    for s, pr in enumerate(probs, start=1):
        t0 = time.time()
        picks = dict(base_np)
        Ps = {"trees": trees_P}
        for v, name in (("jev-pointer", "jev"), ("rl-pointer", "rl"), ("pool-jev-pointer", "pool-jev"),
                        ("pool-rl-pointer", "pool-rl")):
            pk, pp = align(pr[v], ev)
            picks[name], picks[f"{name}-argmax"], Ps[name] = pk, tuple(x.argmax(1) for x in pp), pp
        js = disagreement_vec(trees_P, Ps["rl"])
        signals = {**knn, "js": js, "js-seeds": js_seeds}
        # the paper's gate, recomputed: pool x RL (argmax) on familiar pods, RL on novel ones
        tau = float(np.quantile(knn["knn"][v_pos], gating.GATE_Q))
        picks["gate"] = _where(knn["knn"] > tau, picks["rl"], picks["pool-rl-argmax"])
        picks["router-gate"] = _where(P.cold[ev], picks["gate"], picks["rules-sized"])
        if s == 1:
            out["signals"] = {k: {"auroc_val_vs_ood": gating.auroc(v[v_pos].tolist(), v[o_pos].tolist()),
                                  "auroc_test_vs_ood": gating.auroc(v[P.split[ev] == "test"].tolist(), v[o_pos].tolist())}
                              for k, v in signals.items()}
        # configurations, costed on unseen
        cfg: dict[str, tuple] = {k: tuple(x[o_pos] for x in v) for k, v in picks.items()}
        for member in ("jev", "rl"):
            for w in hybrid.POOL_WEIGHTS:
                Dp = decode_vec(*(log_pool_vec(a[o_pos], b[o_pos], w) for a, b in zip(trees_P, Ps[member])))
                for t in arms.GPU_THRESHOLDS:
                    cfg[f"pool-{member}|w={w}|t={t}"] = decoded_pick(Dp, t)
                cfg[f"pool-{member}|w={w}|argmax"] = Dp["am"]
        for inner in ("pool-rl-argmax", "pool-jev"):
            for outer in ("rl", "rl-argmax", "rules-sized"):
                for sig, v in signals.items():
                    for q in gating.GATE_QS:
                        fl = v[o_pos] > float(np.quantile(v[v_pos], q))
                        cfg[f"gate|{inner}|{outer}|{sig}|q={q}"] = _where(fl, cfg[outer], cfg[inner])
        for x in ("static", "rules", "trees", "trees-argmax", "jev", "jev-argmax", "rl", "rl-argmax", "pool-jev",
                  "pool-jev-argmax", "pool-rl", "pool-rl-argmax", "gate"):
            cfg[f"router|{x}"] = _where(P.cold[ood], cfg[x], cfg["rules-sized"])
        R = {k: ratios(P, ood, *v) for k, v in cfg.items()}
        groups = {"pool-jev": [k for k in R if k.startswith("pool-jev|")],
                  "pool-rl": [k for k in R if k.startswith("pool-rl|")],
                  "gate": [k for k in R if k.startswith("gate|")],
                  "router": [k for k in R if k.startswith("router|")],
                  "rl-readout": ["rl", "rl-argmax"], "jev-readout": ["jev", "jev-argmax"],
                  "any": list(R)}
        folds = {}
        for f in fams:
            inn, held = fam_ood != f, fam_ood == f
            fo = {"chosen": {}, "arms": {}}
            for gname, keys in groups.items():
                k = min(keys, key=lambda k: R[k][inn].mean())
                fo["chosen"][gname] = k
                fo["arms"][f"lofo-{gname}"] = summarize(P, ood[held], tuple(x[held] for x in cfg[k]))
            for k in ("static", "rules", "rules-sized", "trees", "trees-argmax", "jev", "jev-argmax", "rl", "rl-argmax",
                      "pool-jev", "pool-jev-argmax", "pool-rl", "pool-rl-argmax", "gate", "router-gate"):
                fo["arms"][k] = summarize(P, ood[held], tuple(x[held] for x in cfg[k]))
            folds[f] = fo
        # O-20: the paper's models on val, test and unseen
        crc = {}
        for k in ("jev", "rl", "rl-argmax", "pool-jev", "pool-rl-argmax", "gate", "router-gate"):
            crc[k] = crc_counts(P, ev, picks[k], Ps[k][0] if k in ("jev", "rl", "pool-jev") else None)
        if s == 1:
            for k in ("static", "rules", "rules-sized", "trees", "trees-argmax"):
                crc[k] = crc_counts(P, ev, picks[k], trees_P[0] if k == "trees" else None)
        paper = {k: summarize(P, ev, picks[k]) for k in picks}
        out["seeds"][s] = {"folds": folds, "crc": crc, "paper": paper, "gate_tau": tau,
                           "paper_pool_thresholds": {v: pr[v]["threshold"] for v in pr}}
        log(f"seed {s}: {len(cfg)} configurations, {time.time() - t0:.0f}s")
    return out


# ── O-10: compressibility ───────────────────────────────────────────────

O10_FORMATS = {"parquet": ("parquet",), "all": ("parquet", "csv", "jsonl", "npy"), "none": ()}


def _u(key: str) -> float:
    return (zlib.crc32(key.encode()) & 0xFFFFFFFF) / 2**32


def compress_factor(task_id: str, draw: int) -> float:
    """A task's compression factor, log-uniform on [1, 8]."""
    return math.exp(_u(f"o10:{draw}:{task_id}") * math.log(8.0))


def run_jitter(task_id: str, inputs_desc: str, draw: int, sigma: float = 0.1) -> float:
    """One run's factor on top of its task's: exp(N(0, sigma)), keyed by the run's inputs."""
    rng = np.random.default_rng(zlib.crc32(f"o10j:{draw}:{task_id}:{inputs_desc}".encode()))
    return float(math.exp(sigma * rng.standard_normal()))


def _shrink(sizes: dict, fmt_of: dict, factor: float, formats) -> dict:
    return {k: (max(1, int(round(v / factor))) if fmt_of.get(k) in formats else v) for k, v in sizes.items()}


def perturb_row(row: dict, draw: int, formats) -> dict:
    """A Flyte row whose input files (of `formats`) are compressed by its task's
    factor and its run's jitter -- the files a scheduler sees, history included.
    The workload's memory need does not change."""
    if not formats:
        return dict(row)
    out = dict(row)
    tid = row["task_id"]
    f = compress_factor(tid, draw)
    fmt_of = {s["name"]: s["fmt"] for s in json.loads(row["inputs_json"])}
    sizes = json.loads(row.get("input_bytes_json") or "{}")
    out["input_bytes_json"] = json.dumps(_shrink(sizes, fmt_of, f * run_jitter(tid, row.get("inputs_desc") or "", draw), formats))
    hist = json.loads(row.get("history_json") or "[]")
    for h in hist:
        h["input_bytes"] = _shrink(h.get("input_bytes") or {}, fmt_of,
                                   f * run_jitter(tid, h.get("inputs_desc") or "", draw), formats)
    out["history_json"] = json.dumps(hist)
    for k in [k for k in out if k.startswith("_")]:
        out.pop(k)
    return out


def perturb_rows(all_rows: list[dict], draw: int, variant: str) -> tuple[list[dict], dict]:
    """The corpus with perturbed Flyte rows and re-derived K8s twins; a check that
    re-deriving the unperturbed twins reproduces the stored ones."""
    flyte_rows = [r for r in all_rows if dataset.platform_of(r) == "flyte"]
    stored = {r["run_id"]: r for r in all_rows if dataset.platform_of(r) == "k8s"}
    new = k8s.with_twins([perturb_row(r, draw, O10_FORMATS[variant]) for r in flyte_rows])
    check = {}
    if variant == "none":
        tw = [r for r in new if r.get("platform") == "k8s" and r["run_id"] in stored]
        for col in ("need_mib", "label_mem", "label_cpu", "need_cores", "history_json", "manifest", "task_code", "ok"):
            same = [str(r.get(col)) == str(stored[r["run_id"]].get(col)) or (
                isinstance(r.get(col), float) and abs(r[col] - float(stored[r["run_id"]][col])) < 1e-6 * max(1, abs(r[col])))
                for r in tw]
            check[col] = float(np.mean(same)) if same else float("nan")
        check["n_twins"] = len(tw)
    return new, check


def r2_bytes(rows: list[dict]) -> float:
    """R^2 of log2(need) on log2(input bytes) over Flyte CPU-node train rows (A-M4's diagnostic)."""
    xs, ys = [], []
    for r in rows:
        if r["split"] == "train" and r["source"] != "gpu" and dataset.platform_of(r) == "flyte" and dataset.usable(r):
            xs.append(math.log2(sum(json.loads(r["input_bytes_json"]).values()) or 1))
            ys.append(math.log2(float(r["need_mib"])))
    x, y = np.array(xs), np.array(ys)
    return float(np.corrcoef(x, y)[0, 1] ** 2) if len(x) > 2 else float("nan")


def o10_world(P: Prep, probs: list[dict], pool, log=print) -> dict:
    """The paper's protocol on a (perturbed) corpus: trees and rules fit on train,
    tuned on val; the pools re-tuned on val with the refit trees; the gate
    recomputed. The LMs' stored requests are rescored, not re-predicted."""
    tr, val = P.idx(P.split == "train"), P.idx(P.split == "val")
    ev = P.idx(np.isin(P.split, ("val", "test", "ood")))
    v_pos = np.flatnonzero(P.split[ev] == "val")
    st = fit_rules_all(P, tr, val)
    state = fit_trees(P, tr, pool)
    trees_P = tree_probs(state, P.X[ev])
    D = decode_vec(*trees_P)
    t = arms.GPU_THRESHOLDS[_argmin([regret(P, ev[v_pos], decoded_pick(take(D, v_pos), x), OBJ_KNOBS)
                                     for x in arms.GPU_THRESHOLDS])]
    knn = knn_dist(P, tr, ev, False)
    tau = float(np.quantile(knn[v_pos], gating.GATE_Q))
    base = {"static": static_picks(P, ev, st), "rules": rules_picks(P, ev, st["static"], st["rules_k"]),
            "rules-sized": sized_picks(P, ev, st), "trees": decoded_pick(D, t), "trees-argmax": D["am"]}
    out = {"rules": st["readable"], "theta": t, "gate_tau": tau, "seeds": {}}
    for s, pr in enumerate(probs, start=1):
        picks = dict(base)
        Ps = {}
        for v, name in (("jev-pointer", "jev"), ("rl-pointer", "rl")):
            picks[name], Ps[name] = align(pr[v], ev)
            picks[f"{name}-argmax"] = tuple(x.argmax(1) for x in Ps[name])
        knobs = {}
        for name in ("jev", "rl"):
            vP = tuple(a[v_pos] for a in trees_P), tuple(b[v_pos] for b in Ps[name])
            w, th = tune_pool(P, ev[v_pos], *vP)
            Dp = decode_vec(*(log_pool_vec(a, b, w) for a, b in zip(trees_P, Ps[name])))
            picks[f"pool-{name}"], picks[f"pool-{name}-argmax"] = decoded_pick(Dp, th), Dp["am"]
            knobs[f"pool-{name}"] = {"w": w, "theta": th}
        picks["gate"] = _where(knn > tau, picks["rl"], picks["pool-rl-argmax"])
        picks["router-gate"] = _where(P.cold[ev], picks["gate"], picks["rules-sized"])
        by_fam = {}
        for f in sorted(set(P.fam[ev].tolist())):
            sel = P.fam[ev] == f
            by_fam[f] = {k: summarize(P, ev[sel], tuple(x[sel] for x in p)) for k, p in picks.items()}
        out["seeds"][s] = {"knobs": knobs, "by_family": by_fam}
        log(f"o10 seed {s} done")
    return out


# ── the tasks ───────────────────────────────────────────────────────────

WORKERS = 8
_ENV = dict(interruptible=True, retries=2, timeout=flyte.Timeout(max_runtime=4 * 3600),
            resources=flyte.Resources(cpu=WORKERS, memory="24Gi"))


def _b64(obj) -> str:
    return base64.b64encode(gzip.compress(json.dumps(obj, default=float).encode())).decode()


def _usable(rows: list[dict]) -> list[dict]:
    return [r for r in rows if dataset.usable(r)]


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def lofo_run(rows: list[dict], families: list[str], protocols: list[str], probs1: str | None = None,
             workers: int = WORKERS, log=_log) -> dict:
    P = build_prep(_usable(rows), log=log)
    out = {"families": families, "protocols": protocols, "folds": [], "all_families": sorted(set(P.fam.tolist())),
           "unseen": unseen_families(P.rows)}
    cache: dict = {}
    with make_pool(workers) as pool:
        for protocol in protocols:
            for f in sorted(families, key=lambda f: (f not in out["unseen"], f)):
                out["folds"].append(run_fold(P, f, protocol, pool, cache, log))
        if probs1:  # the flat unseen fit is the paper's: its picks should be the stored gbt-dist ones
            key = next((k for k in cache if k[0] == "flat"), None)
            if key is not None:
                rest, D, _ = cache[key]
                pr = read_probs(probs1, P, ("gbt-dist",))["gbt-dist"]
                pk, _ = align(pr, rest)
                t = pr["threshold"]
                mine = decoded_pick(D, t)
                out["paper_trees_check"] = {"threshold": t, "same_pick": float(np.mean(
                    (mine[0] == pk[0]) & (mine[1] == pk[1]) & (mine[2] == pk[2]))),
                    "same_mem": float(np.mean(mine[0] == pk[0]))}
    return out


@allbench_env.task(report=False)
async def lofo_folds(corpus: flyte.io.File, families: list[str], protocols: list[str],
                     probs1: flyte.io.File | None = None) -> str:
    """O-11: the trees-and-rules LOFO folds for `families`, both protocols; inline gzipped JSON, base64."""
    rows = await read_rows(corpus)
    p1 = await probs1.download() if probs1 is not None else None
    return _b64(await asyncio.to_thread(lofo_run, rows, families, protocols, p1))


@allbench_env.task(report=False)
async def lofo_lm(corpus: flyte.io.File, probs: list[flyte.io.File]) -> str:
    """O-11's decision-model half on the 7 unseen families, and O-20's tables for the paper's models."""
    rows = _usable(await read_rows(corpus))
    paths = [await p.download() for p in probs]

    def run():
        P = build_prep(rows, tensor_mask=lambda r: r["split"] != "train", log=_log)
        st = fit_rules_all(P, P.idx(P.split == "train"), P.idx(P.split == "val"))
        pr = [read_probs(p, P) for p in paths]
        out = lm_world(P, pr, st, _log)
        out["rules"] = st["readable"]
        return out

    return _b64(await asyncio.to_thread(run))


@allbench_env.task(report=False)
async def o10_perturb(corpus: flyte.io.File, probs: list[flyte.io.File], variant: str = "parquet", draw: int = 0) -> str:
    """O-10: refit the trees and rules on a corpus whose input files compress per task; rescore everything."""
    all_rows = await read_rows(corpus)
    paths = [await p.download() for p in probs]

    def run():
        new, check = perturb_rows(all_rows, draw, variant)
        _log(f"perturbed {variant}/{draw}: {len(new)} rows; check {check}")
        rows = _usable(new)
        P = build_prep(rows, tensor_mask=lambda r: r["split"] != "train", log=_log)
        pr = [read_probs(p, P, ("jev-pointer", "rl-pointer")) for p in paths]
        with make_pool(WORKERS) as pool:
            out = o10_world(P, pr, pool, _log)
        out.update(variant=variant, draw=draw, twin_check=check, r2_bytes=r2_bytes(new), r2_bytes_orig=r2_bytes(all_rows),
                   factors={"median": float(np.median([compress_factor(r["task_id"], draw) for r in rows]))})
        return out

    return _b64(await asyncio.to_thread(run))


__all__ = ["lofo_folds", "lofo_lm", "o10_perturb", "outer_masks", "nested_plan", "inner_groups", "crc_counts"]
