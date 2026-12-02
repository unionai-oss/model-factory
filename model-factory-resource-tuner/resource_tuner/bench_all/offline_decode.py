"""Round 25, O-12 and O-18: decoding re-analysis from the stored per-pod distributions.

The stations decode a distribution with three bench decoders that do not implement
the joint cost model (C4): RightSizeMem's GiB-hour matrix at 1 core for memory, and
hit-rate decoders for CPU and GPU. Here every evaluated pod's cost ratio for every
request (``scoring.reward_tensor``: cost / the cheapest request's cost, [17, 16, 18])
is computed once, so any read-out of any stored distribution is scored by lookup.

Decoders (all are functions of the distribution alone; no pod's truth is read):

- ``stations``  the stations' decoder (``scoring.decode`` with the bench decoders), vectorized.
- ``argmax``    the most likely cell per axis.
- ``cost``      per axis, by expected cost: memory by a **dollar** matrix built with
                ``scoring.cost`` at the decoded CPU cell (``mem_dollar_matrices``), CPU by
                ``bench_cpu.scoring.bayes_index``, the GPU cell by ``bench_gpu.scoring.bayes_index``;
                no GPU when P(none) >= theta.
- ``joint-syn`` / ``joint-emp``  the joint request (all 17 x 16 x 18) minimizing the expected cost
                ratio under the three per-axis marginals, **assuming the axes are independent**
                (the stored distributions are per-axis marginals; a CPU task's memory and CPU need
                are correlated in reality). The truth for a CPU task is its (memory cell, CPU cell),
                for a GPU task its GPU cell, with P(CPU task) = P(gpu = none). ``-syn`` prices each
                truth with a synthetic pod at the cell's interior (``synthetic_cpu_row`` /
                ``synthetic_gpu_row``); ``-emp`` with the mean ratio tensor of the validation pods
                whose label is that cell (the 272-cell empirical decoder), synthetic where a cell
                has fewer than ``EMP_MIN`` validation pods. ``@theta``: no GPU iff P(none) >= theta,
                then the joint argmin within that branch; without it the GPU decision is by
                expected cost too.

The pure functions are unit-tested in ``tests/test_offline_decode.py``; the two tasks
(``o12_decode``, ``o12_counterfactual``) read the k8s-2 artifacts in-cluster and return
aggregates and per-pod ratio vectors inline (gzipped JSON, base64), which
``paper/scripts/o12.py`` bootstraps and tabulates locally.
"""

from __future__ import annotations

import base64
import gzip
import json
import math

import numpy as np

from ..bench.scoring import default_cost_matrix as mem_gib_hour_matrix
from ..bench_cpu import scoring as cpu_scoring
from ..bench_gpu import grid as gpu_grid
from ..bench_gpu import scoring as gpu_scoring
from . import grid, scoring

N_ACT = grid.N_MEM * grid.N_CPU * grid.N_GPU
#: The no-GPU thresholds re-tuned on validation (the stations' grid went no lower than 0.3).
THETAS = (0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98)
#: O-12(b): RL temperatures swept from the stored T = 5 distributions.
RL_TEMPS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0)
#: O-12(b): the two-exponent pool p ~ trees^alpha . rl_5^beta (beta = 5 / T').
POOL_ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
POOL_BETAS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0)
#: ``joint-emp``: fewer validation pods than this with a label cell -> the synthetic pod's ratios.
EMP_MIN = 3
#: RL's group size (O-12(c)).
K_SAMPLES = 16
MMAP_TOKEN = 'mmap_mode="r"'
DECODERS = ("stations", "argmax", "cost", "joint-syn", "joint-emp")


# ── the truth a distribution is over ────────────────────────────────────


def mem_interior(j: int) -> float:
    """A need inside memory cell j (RightSizeMem's ``cost_matrix`` convention)."""
    return grid.MEMORY_GRID_MIB[j] * (0.85 if j else 0.5)


def cpu_interior(k: int) -> float:
    c = grid.CPU_GRID
    return (c[k - 1] + c[k]) / 2 if k else c[0] * 0.8


def gpu_interior(i: int) -> float:
    """A GPU memory peak inside GPU cell i (0-based over ``GPU_MEM_GRID_GIB``)."""
    c = grid.GPU_MEM_GRID_GIB
    return (c[i - 1] + c[i]) / 2 if i else c[0] * 0.7


def synthetic_cpu_row(j: int, k: int) -> dict:
    """A CPU task that needs memory cell j and CPU cell k: at its busiest-window peak half
    the time and at half of it the rest (``bench_cpu.scoring.PEAK_SHARE``), OOM at mid-run."""
    peak = cpu_interior(k)
    series = [peak] * 30 + [peak / 2] * 30
    return {"run_id": f"syn-cpu-{j}-{k}", "source": "cpu", "platform": "flyte", "need_mib": mem_interior(j),
            "need_cores": peak, "mean_cores": float(np.mean(series)), "cpu_series_json": json.dumps(series),
            "t_peak_frac": 0.5, "label_mem": j, "label_cpu": k, "label_gpu": grid.NO_GPU,
            "peak_gpu_gib": float("nan"), "sharded": False, "gpu_imbalance": 1.0}


def synthetic_gpu_row(i: int) -> dict:
    peak = gpu_interior(i)
    return {"run_id": f"syn-gpu-{i}", "source": "gpu", "platform": "flyte", "need_mib": float("nan"),
            "need_cores": 1.0, "mean_cores": 1.0, "cpu_series_json": "[]", "t_peak_frac": 0.1,
            "label_mem": -1, "label_cpu": -1, "label_gpu": 1 + gpu_grid.oracle_cell(peak, False, 1.0),
            "peak_gpu_gib": peak, "sharded": False, "gpu_imbalance": 1.0}


def synthetic_tables() -> tuple[np.ndarray, np.ndarray]:
    """(Tc [17*16, N_ACT], Tg [17, N_ACT]): each synthetic truth's ratio for every request."""
    tc = np.stack([scoring.reward_tensor(synthetic_cpu_row(j, k)).ravel()
                   for j in range(grid.N_MEM) for k in range(grid.N_CPU)])
    tg = np.stack([scoring.reward_tensor(synthetic_gpu_row(i)).ravel() for i in range(grid.N_GPU - 1)])
    return tc, tg


def empirical_tables(R: np.ndarray, rows: list[dict], idx: list[int], tc_syn: np.ndarray, tg_syn: np.ndarray,
                     min_n: int = EMP_MIN) -> tuple[np.ndarray, np.ndarray, dict]:
    """The mean ratio tensor of the pods in ``idx`` (validation) by label cell; synthetic below ``min_n``."""
    tc, tg = tc_syn.copy(), tg_syn.copy()
    sc, sg = {}, {}
    for i in idx:
        r = rows[i]
        if r["source"] == "gpu":
            sg.setdefault(int(r["label_gpu"]) - 1, []).append(i)
        else:
            sc.setdefault(int(r["label_mem"]) * grid.N_CPU + int(r["label_cpu"]), []).append(i)
    for t, ii in sc.items():
        if len(ii) >= min_n:
            tc[t] = R[ii].reshape(len(ii), -1).mean(0)
    for t, ii in sg.items():
        if len(ii) >= min_n:
            tg[t] = R[ii].reshape(len(ii), -1).mean(0)
    return tc, tg, {"cpu_cells": sum(len(v) >= min_n for v in sc.values()), "gpu_cells": sum(len(v) >= min_n for v in sg.values())}


def mem_dollar_matrices(tc_syn: np.ndarray) -> np.ndarray:
    """M[c, m, j]: the ratio of asking memory cell m (CPU cell c, no GPU) for a CPU task that
    needs memory cell j and exactly CPU cell c -- ``scoring.cost`` in dollars, by dominant share."""
    T = tc_syn.reshape(grid.N_MEM, grid.N_CPU, grid.N_MEM, grid.N_CPU, grid.N_GPU)  # [j, k, m, c, g]
    M = np.empty((grid.N_CPU, grid.N_MEM, grid.N_MEM))
    for c in range(grid.N_CPU):
        M[c] = T[:, c, :, c, grid.NO_GPU].T  # [m, j]
    return M


# ── the distributions ───────────────────────────────────────────────────


def normalize(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=float)
    return P / np.maximum(P.sum(1, keepdims=True), 1e-12)


def temper(P: np.ndarray, exponent: float) -> np.ndarray:
    """p^exponent, renormalized: from a distribution at temperature T to T / exponent. A cell
    rounded to 0 at 5 decimals stays 0 at any temperature."""
    return normalize(np.power(np.asarray(P, dtype=float), exponent))


def pool2(PA: np.ndarray, PB: np.ndarray, alpha: float, beta: float) -> np.ndarray:
    """p ~ a^alpha . b^beta (``hybrid.log_pool`` with free exponents, the same 1e-9 floor)."""
    return normalize(np.exp(alpha * np.log(np.asarray(PA) + 1e-9) + beta * np.log(np.asarray(PB) + 1e-9)))


# ── decoders, vectorized over pods ──────────────────────────────────────

_HCPU = cpu_scoring.hit_matrix()
_HGPU = gpu_scoring.hit_matrix()
_CC: dict[str, np.ndarray] = {}


def _cpu_cost() -> np.ndarray:
    if "cpu" not in _CC:
        _CC["cpu"] = cpu_scoring.cost_matrix()
    return _CC["cpu"]


def _gpu_cost() -> np.ndarray:
    if "gpu" not in _CC:
        _CC["gpu"] = gpu_scoring.cost_matrix()
    return _CC["gpu"]


def _gpu_rest(PG: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rest = np.asarray(PG, dtype=float)[:, 1:]
    s = rest.sum(1, keepdims=True)
    return rest / np.maximum(s, 1e-12), s[:, 0]


def decode_stations(PM, PC, PG, theta: float) -> np.ndarray:
    """``scoring.decode(..., cpu_decode, bayes_mem_index, gpu_decode)`` for every pod: [N, 3]."""
    m = np.argmin(normalize(PM) @ mem_gib_hour_matrix().T, axis=1)
    c = np.argmax(normalize(PC) @ _HCPU.T + 1e-6 * np.arange(grid.N_CPU), axis=1)
    rest, s = _gpu_rest(PG)
    gc = np.argmax(rest @ _HGPU.T + 1e-6 * np.arange(grid.N_GPU - 1), axis=1)
    gc = np.where(s > 0, gc, 0)  # an all-zero rest: the per-pod decoder's argmax over NaN is 0
    g = np.where(np.asarray(PG)[:, 0] >= theta, grid.NO_GPU, 1 + gc)
    return np.stack([m, c, g], 1)


def decode_argmax(PM, PC, PG) -> np.ndarray:
    return np.stack([np.argmax(PM, 1), np.argmax(PC, 1), np.argmax(PG, 1)], 1)


def decode_cost(PM, PC, PG, theta: float, mem_dollar: np.ndarray) -> np.ndarray:
    """Per-axis Bayes: CPU by bench_cpu's cost matrix, memory by the dollar matrix at that CPU
    cell, the GPU cell by bench_gpu's cost matrix; no GPU when P(none) >= theta."""
    c = np.argmin(normalize(PC) @ _cpu_cost().T, axis=1)
    em = np.einsum("nmj,nj->nm", mem_dollar[c], normalize(PM))
    m = np.argmin(em, axis=1)
    rest, s = _gpu_rest(PG)
    gc = np.argmin(rest @ _gpu_cost().T, axis=1)
    g = np.where(np.asarray(PG)[:, 0] >= theta, grid.NO_GPU, 1 + gc)
    return np.stack([m, c, g], 1)


def expected_ratio(PM, PC, PG, tc: np.ndarray, tg: np.ndarray, chunk: int = 2048) -> np.ndarray:
    """E[ratio] of every request [N, N_ACT] under independent per-axis marginals:
    P(none) . sum_{j,k} P(mem=j) P(cpu=k) Tc[(j,k), a] + sum_g P(gpu=g) Tg[g, a]."""
    PM, PC, PG = normalize(PM), normalize(PC), normalize(PG)
    out = np.empty((len(PM), N_ACT), dtype=np.float32)
    for s in range(0, len(PM), chunk):
        e = slice(s, s + chunk)
        joint = (PM[e][:, :, None] * PC[e][:, None, :]).reshape(-1, grid.N_MEM * grid.N_CPU)
        out[e] = PG[e][:, :1] * (joint @ tc) + PG[e][:, 1:] @ tg
    return out


_G_OF_ACT = np.tile(np.arange(grid.N_GPU), grid.N_MEM * grid.N_CPU)


def decode_joint(E: np.ndarray, PG, theta: float | None = None) -> np.ndarray:
    """The request minimizing ``E``; with ``theta``, no GPU iff P(none) >= theta, then the
    minimum within that branch."""
    if theta is None:
        a = np.argmin(E, axis=1)
    else:
        no = np.where(_G_OF_ACT == grid.NO_GPU)[0]
        yes = np.where(_G_OF_ACT != grid.NO_GPU)[0]
        a = np.where(np.asarray(PG)[:, 0] >= theta, no[np.argmin(E[:, no], 1)], yes[np.argmin(E[:, yes], 1)])
    return np.stack(np.unravel_index(a, (grid.N_MEM, grid.N_CPU, grid.N_GPU)), 1)


# ── scoring by lookup ───────────────────────────────────────────────────


def ratios_of(R: np.ndarray, picks: np.ndarray, idx=None) -> np.ndarray:
    """R[i, m, c, g] for every pod i (or the pods in ``idx``, which ``picks`` is aligned to)."""
    ii = np.arange(len(R)) if idx is None else np.asarray(idx)
    p = np.asarray(picks, dtype=int)
    return R[ii, p[:, 0], p[:, 1], p[:, 2]].astype(float)


def cheapest_cells(R_row: np.ndarray, gpu_task: bool) -> tuple[int, int, int]:
    """``scoring.cheapest_action`` read off one pod's ratio tensor (ties to the smaller request)."""
    if gpu_task:
        return 0, 0, int(np.argmin(R_row[0, 0, :]))
    m, c = np.unravel_index(int(np.argmin(R_row[:, :, grid.NO_GPU])), (grid.N_MEM, grid.N_CPU))
    return int(m), int(c), grid.NO_GPU


def tune_theta(R, PM, PC, PG, val_idx, decode, thetas=THETAS) -> tuple[float, float]:
    """(theta, val mean ratio - 1) minimizing validation regret; ties go to the higher theta
    (fewer GPUs). ``decode(PM, PC, PG, theta)`` returns picks for the given rows."""
    best = None
    for t in thetas:
        reg = float(ratios_of(R, decode(PM[val_idx], PC[val_idx], PG[val_idx], t), val_idx).mean()) - 1
        if best is None or reg < best[1] - 1e-12 or (abs(reg - best[1]) <= 1e-12 and t > best[0]):
            best = (t, reg)
    return best


def substitute(picks: np.ndarray, cheapest: np.ndarray, axis: int) -> np.ndarray:
    """O-18: the picks with one axis (0 memory, 1 CPU, 2 GPU) replaced by the cheapest request's."""
    out = np.array(picks, copy=True)
    out[:, axis] = cheapest[:, axis]
    return out


def contaminated_share(p_gpu: np.ndarray, k: int = K_SAMPLES) -> float:
    """O-12(c): the share of k-sample groups with at least one GPU sampled, per prompt
    1 - (1 - p)^k, averaged over prompts."""
    p = np.clip(np.asarray(p_gpu, dtype=float), 0.0, 1.0)
    return float(np.mean(1.0 - (1.0 - p) ** k))


def gate_routes(gate: np.ndarray, inner: np.ndarray, outer: np.ndarray) -> np.ndarray:
    """Which pods the stored gate sent to its outer member: 1 out, 0 in, -1 ambiguous (both
    members asked the same), -2 neither member's request (an inconsistency)."""
    gi = (gate == inner).all(1)
    go = (gate == outer).all(1)
    return np.where(gi & go, -1, np.where(go, 1, np.where(gi, 0, -2)))


# ── statistics ──────────────────────────────────────────────────────────


def boot(values, clusters, B: int = 2000, seed: int = 0) -> list[float]:
    """mean and 95% CI, resampling clusters (Poisson bootstrap; ``analyze.boot``)."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    keys, inv = np.unique(np.asarray(clusters), return_inverse=True)
    s = np.bincount(inv, weights=values, minlength=len(keys))
    n = np.bincount(inv, minlength=len(keys)).astype(float)
    W = rng.poisson(1.0, size=(B, len(keys)))
    est = (W @ s) / np.maximum(W @ n, 1e-9)
    return [float(values.mean()), float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))]


def task_cluster(run_id: str) -> str:
    """A pod's task (a run, its siblings and its K8s twin share it): ``analyze.cluster``."""
    return run_id.split("@")[0]


def encode(obj) -> str:
    return base64.b64encode(gzip.compress(json.dumps(obj, default=float).encode())).decode()


def decode_payload(s: str):
    return json.loads(gzip.decompress(base64.b64decode(s)))


def vec(x: np.ndarray) -> str:
    """A float vector, compactly (float16 bytes, base64: means of thousands of pods lose nothing), for the inline payload."""
    return base64.b64encode(np.asarray(x, dtype=np.float16).tobytes()).decode()


def unvec(s: str) -> np.ndarray:
    return np.frombuffer(base64.b64decode(s), dtype=np.float16).astype(float)


# ── the in-cluster analysis ─────────────────────────────────────────────

#: Variants re-decoded (all carry ``probs``). Single-platform models are tuned on their platform's
#: validation pods, as the stations tuned them; the adapters on Flyte's (a Flyte-only team has no Job labels).
VARIANTS = ("jev-pointer", "jev-pointer-k8s", "jev-pointer-flyte", "rl-pointer", "gbt-dist", "pool-jev-pointer",
            "pool-rl-pointer", "jev-pointer-flyte-adapt", "jev-pointer-flyte-adapt-prompt")
#: Stored picks scored as the paper reads them (its current read-outs).
STORED = ("static", "rules", "rules-sized", "gbt-dist", "jev-pointer", "jev-pointer-argmax", "jev-pointer-k8s",
          "jev-pointer-flyte", "rl-pointer", "rl-pointer-argmax", "pool-jev-pointer", "pool-jev-pointer-argmax",
          "pool-rl-pointer", "pool-rl-pointer-argmax", "gate-rl-pointer", "jev-pointer-flyte-adapt",
          "jev-pointer-flyte-adapt-prompt")


def tune_platform(variant: str) -> str | None:
    if "-adapt" in variant or variant.endswith("-flyte"):
        return "flyte"
    if variant.endswith("-k8s"):
        return "k8s"
    return None


def _ratio_tensors(rows: list[dict], workers: int = 4) -> np.ndarray:
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    global _WORK_ROWS
    _WORK_ROWS = rows
    chunks = [list(range(s, min(s + 500, len(rows)))) for s in range(0, len(rows), 500)]
    if workers <= 1:
        return np.concatenate([_ratio_chunk(c) for c in chunks]).astype(np.float32)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as ex:
        parts = list(ex.map(_ratio_chunk, chunks))
    return np.concatenate(parts).astype(np.float32)


_WORK_ROWS: list[dict] = []


def _ratio_chunk(ii: list[int]) -> np.ndarray:
    return np.stack([scoring.reward_tensor(dict(_WORK_ROWS[i])) for i in ii]).astype(np.float32)


def analyze_seed(rows: list[dict], probs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
                 picks: dict[str, np.ndarray], metas: dict, R: np.ndarray | None = None,
                 variants=VARIANTS, stored=STORED, extras: bool = True) -> dict:
    """Everything O-12(a)(b)(c) and O-18 need from one seed. ``rows`` are the evaluated pods
    (val, test, ood), ``probs[variant]`` = (PM, PC, PG) aligned to ``rows``, ``picks[variant]``
    the stored requests [N, 3] (-1 where the variant did not answer), ``metas[variant]`` its arm meta.
    ``variants`` / ``stored`` pick what is re-decoded / scored as stored; ``extras=False`` skips
    O-12(b)-(c) and O-18 (round 25's G-track evaluation, ``g_track.g_eval``)."""
    if R is None:
        R = _ratio_tensors(rows)
    N = len(rows)
    split = np.array([r["split"] for r in rows])
    plat = np.array([r.get("platform") or "flyte" for r in rows])
    gpu_task = np.array([r["source"] == "gpu" for r in rows])
    cheapest = np.array([cheapest_cells(R[i], bool(gpu_task[i])) for i in range(N)])
    val_all = np.where(split == "val")[0]
    ev = np.where(split != "val")[0]
    tc_syn, tg_syn = synthetic_tables()
    tc_emp, tg_emp, emp_info = empirical_tables(R, rows, list(val_all), tc_syn, tg_syn)
    mem_dollar = mem_dollar_matrices(tc_syn)
    out: dict = {"n": N, "emp_cells": emp_info, "combos": {}, "vectors": {}, "stored": {}, "o18": {}, "c": {},
                 "temps": {}, "pool2": {}, "gate": {}}

    def val_idx_for(v):
        p = tune_platform(v)
        return val_all if p is None else val_all[plat[val_all] == p]

    def record(name, pk, theta=None, val_idx=None, extra=None):
        r = ratios_of(R, pk)
        vi = val_all if val_idx is None else val_idx
        out["combos"][name] = {"theta": theta, "val_regret": float(r[vi].mean() - 1),
                               "val_regret_all": float(r[val_all].mean() - 1), **(extra or {})}
        out["vectors"][name] = vec(r[ev])
        return r

    decoded: dict[str, dict[str, np.ndarray]] = {}
    for v in variants:
        if v not in probs:
            continue
        PM, PC, PG = probs[v]
        vi = val_idx_for(v)
        th_meta = _meta_theta(v, metas)
        dec = decoded[v] = {}
        dec["stations@meta"] = decode_stations(PM, PC, PG, th_meta)
        if v in picks:
            ok = (picks[v] >= 0).all(1)
            out["combos"].setdefault("_reproduce", {})[v] = float((dec["stations@meta"][ok] == picks[v][ok]).all(1).mean())
        record(f"{v}|stations@meta", dec["stations@meta"], th_meta, vi)
        t, _ = tune_theta(R, PM, PC, PG, vi, decode_stations)
        dec["stations"] = decode_stations(PM, PC, PG, t)
        record(f"{v}|stations", dec["stations"], t, vi)
        dec["argmax"] = decode_argmax(PM, PC, PG)
        record(f"{v}|argmax", dec["argmax"], None, vi)
        t, _ = tune_theta(R, PM, PC, PG, vi, lambda a, b, c, th: decode_cost(a, b, c, th, mem_dollar))
        dec["cost"] = decode_cost(PM, PC, PG, t, mem_dollar)
        record(f"{v}|cost", dec["cost"], t, vi)
        for tag, (tc, tg) in (("joint-syn", (tc_syn, tg_syn)), ("joint-emp", (tc_emp, tg_emp))):
            E = expected_ratio(PM, PC, PG, tc, tg)
            dec[tag] = decode_joint(E, PG)
            record(f"{v}|{tag}", dec[tag], None, vi)
            t, _ = tune_theta(R, PM, PC, PG, vi, lambda a, b, c, th, E=E, vi=vi: decode_joint(E[vi], c, th))
            dec[f"{tag}@theta"] = decode_joint(E, PG, t)
            record(f"{v}|{tag}@theta", dec[f"{tag}@theta"], t, vi)
            del E

    # the paper's current read-outs: the stored picks, scored under this cost model
    for v in stored:
        if v in picks and (picks[v] >= 0).all(1).all():
            r = ratios_of(R, picks[v])
            out["stored"][v] = {"val_regret": float(r[val_all].mean() - 1)}
            out["vectors"][f"{v}|stored"] = vec(r[ev])

    # O-12(b): RL's temperature, swept from the stored T = 5 distributions
    if extras and "rl-pointer" in probs:
        PM, PC, PG = probs["rl-pointer"]
        T0 = metas.get("rl-pointer", {}).get("temperatures", [5.0, 5.0, 5.0])
        for T in RL_TEMPS:
            P = [temper(X, t0 / T) for X, t0 in zip((PM, PC, PG), T0)]
            rec = out["temps"][str(T)] = {}
            for dname, fn in (("stations", decode_stations),
                              ("cost", lambda a, b, c, th: decode_cost(a, b, c, th, mem_dollar))):
                t, reg = tune_theta(R, *P, val_all, fn)
                pk = fn(*P, t)
                rr = ratios_of(R, pk)
                rec[dname] = {"theta": t, "val_regret": reg}
                out["vectors"][f"rl-pointer@T{T}|{dname}"] = vec(rr[ev])
                rec[dname]["picks_key"] = f"rl-pointer@T{T}|{dname}"
                decoded.setdefault(f"rl-pointer@T{T}", {})[dname] = pk
            E = expected_ratio(*P, tc_emp, tg_emp)
            t, reg = tune_theta(R, *P, val_all, lambda a, b, c, th, E=E: decode_joint(E[val_all], c, th))
            pk = decode_joint(E, P[2], t)
            rec["joint-emp@theta"] = {"theta": t, "val_regret": reg}
            out["vectors"][f"rl-pointer@T{T}|joint-emp@theta"] = vec(ratios_of(R, pk)[ev])
            decoded[f"rl-pointer@T{T}"]["joint-emp@theta"] = pk
            del E
        # the gate re-composed: its outer member (RL decoded) at T', where the stored gate went to it
        if all(k in picks for k in ("gate-rl-pointer", "pool-rl-pointer-argmax", "rl-pointer")):
            route = gate_routes(picks["gate-rl-pointer"], picks["pool-rl-pointer-argmax"], picks["rl-pointer"])
            out["gate"]["routes"] = {s: {str(k): int(((route == k) & (split == s)).sum()) for k in (-2, -1, 0, 1)}
                                     for s in ("val", "test", "ood")}
            for T in RL_TEMPS:
                for dname, pk in decoded[f"rl-pointer@T{T}"].items():
                    g_out = np.where((route == 1)[:, None], pk, picks["pool-rl-pointer-argmax"])
                    g_amb = np.where((route >= -1)[:, None] & (route != 0)[:, None], pk, picks["pool-rl-pointer-argmax"])
                    r_out, r_amb = ratios_of(R, g_out), ratios_of(R, g_amb)
                    out["vectors"][f"gate@T{T}|{dname}"] = vec(r_out[ev])
                    # the ambiguous pods (both members asked the same at T = 5) sent out instead: the bound
                    out["gate"][f"T{T}|{dname}|amb-out-minus-in"] = {
                        f"{s}/{p}": float((r_amb - r_out)[(split == s) & (plat == p)].mean())
                        for s in ("test", "ood") for p in ("k8s", "flyte")}
        # two exponents, per-axis pools of the trees and RL (beta = 5 / T')
        if "gbt-dist" in probs:
            A = probs["gbt-dist"]
            best = None
            for al in POOL_ALPHAS:
                for be in POOL_BETAS:
                    P = [pool2(a, b, al, be) for a, b in zip(A, (PM, PC, PG))]
                    for dname, fn in (("stations", decode_stations), ("argmax", None)):
                        if fn is None:
                            pk = decode_argmax(*P)
                            t, reg = None, float(ratios_of(R, pk[val_all], val_all).mean() - 1)
                        else:
                            t, reg = tune_theta(R, *P, val_all, fn)
                        out["pool2"][f"a{al}-b{be}|{dname}"] = {"theta": t, "val_regret": reg}
                        if best is None or reg < best[0]:
                            best = (reg, al, be, dname, t)
            reg, al, be, dname, t = best
            P = [pool2(a, b, al, be) for a, b in zip(A, (PM, PC, PG))]
            pk = decode_argmax(*P) if dname == "argmax" else decode_stations(*P, t)
            out["pool2"]["_best"] = {"alpha": al, "beta": be, "decoder": dname, "theta": t, "val_regret": reg}
            out["vectors"]["pool2-trees-rl|best"] = vec(ratios_of(R, pk)[ev])

    # O-12(c): how often RL's group of 16 would hold a GPU for a CPU task
    if extras and "jev-pointer" in probs:
        PG = probs["jev-pointer"][2]
        cpu_val = val_all[~gpu_task[val_all]]
        tg = metas.get("jev-pointer", {}).get("temperatures", [1.0, 1.0, 1.0])[2]
        for name, P in (("post-temperature", normalize(PG)), ("T=1", temper(PG, tg))):
            p = 1.0 - P[cpu_val, 0]
            out["c"][f"jev-pointer/{name}"] = {"n": int(len(cpu_val)), "mean_p_gpu": float(p.mean()),
                                              "p99_p_gpu": float(np.quantile(p, 0.99)), "max_p_gpu": float(p.max()),
                                              "contaminated": contaminated_share(p),
                                              "naive": float(1 - (1 - p.mean()) ** K_SAMPLES)}
        out["c"]["jev-pointer/T=1"]["temperature"] = tg
    if extras and "rl-pointer" in probs:  # the trained policy, as it samples (T = 1)
        PG = probs["rl-pointer"][2]
        cpu_val = val_all[~gpu_task[val_all]]
        tg = metas.get("rl-pointer", {}).get("temperatures", [5.0, 5.0, 5.0])[2]
        p = 1.0 - temper(PG, tg)[cpu_val, 0]
        out["c"]["rl-pointer/T=1"] = {"n": int(len(cpu_val)), "mean_p_gpu": float(p.mean()),
                                      "contaminated": contaminated_share(p), "temperature": tg}

    # O-18: the adapter's gap to the Job-trained model, one axis at a time
    for a_name in ("jev-pointer-flyte-adapt", "jev-pointer-flyte-adapt-prompt"):
        for ref in ("jev-pointer-k8s",):
            for dname in ("stations@meta", "cost"):
                if not extras or a_name not in decoded or ref not in decoded:
                    continue
                A, K = decoded[a_name][dname], decoded[ref][dname]
                key = f"{a_name}|{ref}|{dname}"
                vecs = {"adapter": ratios_of(R, A), "ref": ratios_of(R, K)}
                for ax, axn in enumerate(("mem", "cpu", "gpu")):
                    vecs[f"adapter-cheapest-{axn}"] = ratios_of(R, substitute(A, cheapest, ax))
                    vecs[f"ref-cheapest-{axn}"] = ratios_of(R, substitute(K, cheapest, ax))
                    vecs[f"adapter-ref-{axn}"] = ratios_of(R, substitute(A, K, ax))
                out["o18"][key] = {k: vec(x[ev]) for k, x in vecs.items()}

    out["rows"] = {"split": split[ev].tolist(), "platform": plat[ev].tolist(),
                   "source": [rows[i]["source"] for i in ev],
                   "cluster": [task_cluster(rows[i]["task_id"]) for i in ev],
                   "family": [f"{rows[i]['source']}:{rows[i]['family']}" for i in ev],
                   "n_history": [int(rows[i]["n_history"]) for i in ev]}
    return out


def _meta_theta(variant: str, metas: dict) -> float:
    from .paper import variant_threshold

    t = variant_threshold(variant, metas.get(variant, {}))
    return 0.5 if t is None else t


# ── O-12(d): the staging counterfactual ─────────────────────────────────


def counterfactual_rows(rows: list[dict], n_per_split: int = 600) -> tuple[list[dict], list[dict]]:
    """The station's renditions and its name-test rows (named and neutral), rebuilt from the corpus."""
    from . import counterfactual, dataset, k8s

    picked = counterfactual.sample_runs(rows, n_per_split)
    rends = counterfactual.renditions(rows, picked)
    by_id = {r["run_id"]: r for r in rows}
    named = [r for p in picked for r in (p, by_id.get(p["run_id"] + k8s.SUFFIX)) if r is not None and dataset.usable(r)]
    return rends, named


def counterfactual_table(rends: list[dict], named: list[dict], picks: dict[str, dict[str, list[int]]]) -> dict:
    """Per rendition and named/neutral pod: its scoring identity and every variant's ratio
    against the cheapest request (``min_cost``) and against the label (``oracle_cost``)."""
    from .counterfactual import NEUTRAL, SEP

    out_rows = []
    for r in rends:
        base, st = r["run_id"].rsplit(SEP, 1)
        out_rows.append({"run_id": r["run_id"], "base": base, "staging": st, "split": r["split"],
                         "family": f"{r['source']}:{r['family']}", "label_mem": int(r["label_mem"]),
                         "mmap": MMAP_TOKEN in (r.get("task_code") or ""), "kind": "rendition"})
    for r in named:
        out_rows.append({"run_id": r["run_id"], "base": r["run_id"], "staging": r.get("staging") or "",
                         "split": r["split"], "family": f"{r['source']}:{r['family']}",
                         "label_mem": int(r["label_mem"]), "mmap": MMAP_TOKEN in (r.get("task_code") or ""),
                         "kind": "named", "platform": r.get("platform") or "flyte"})
    by_id = {r["run_id"]: r for r in [*rends, *named]}
    named_ids = {r["run_id"] for r in named}
    mins = {rid: scoring.min_cost(dict(r)) for rid, r in by_id.items()}
    labs = {rid: scoring.oracle_cost(dict(r)) for rid, r in by_id.items()}
    ratio: dict[str, dict[str, list]] = {}
    for v, p in picks.items():
        rv = ratio[v] = {}
        for rid, r in by_id.items():
            for key in (rid, rid + NEUTRAL):
                if key in p and (key == rid or rid in named_ids):
                    m, c, g = (int(x) for x in p[key][:3])
                    cst = scoring.cost(dict(r), m, c, g).cost
                    rv[key] = [m, cst / max(mins[rid], 1e-9), cst / max(labs[rid], 1e-9)]
    return {"rows": out_rows, "ratio": ratio}


def moved_stats(rows: list[dict], picks_mem: dict[str, int], pairs: tuple[tuple[str, str], ...]) -> dict:
    """``counterfactual.report``'s contrast numbers from a variant's memory picks, plus the
    clusters for intervals: per (base run, pair) whether the label moved, the request moved the
    same way (``moved_direction``), by exactly the label's move (``moved_exact``) or stayed (``unmoved_kept``)."""
    by_base: dict[str, dict[str, dict]] = {}
    for r in rows:
        if r["kind"] == "rendition":
            by_base.setdefault(r["base"], {})[r["staging"]] = r
    rec = {"moved_direction": [], "moved_exact": [], "unmoved_kept": [], "label_moved": [], "over_move": []}
    for base, s in by_base.items():
        for a, b in pairs:
            if a not in s or b not in s or s[a]["run_id"] not in picks_mem or s[b]["run_id"] not in picks_mem:
                continue
            dl = s[b]["label_mem"] - s[a]["label_mem"]
            dp = picks_mem[s[b]["run_id"]] - picks_mem[s[a]["run_id"]]
            rec["label_moved"].append((float(dl != 0), base))
            if dl:
                rec["moved_direction"].append((float(np.sign(dp) == np.sign(dl)), base))
                rec["moved_exact"].append((float(dp == dl), base))
                rec["over_move"].append((float(abs(dp) > abs(dl) and np.sign(dp) == np.sign(dl)), base))
            else:
                rec["unmoved_kept"].append((float(dp == 0), base))
    return rec


def tmpfs_minus_disk(rows: list[dict], ratio: dict[str, list], fetcher: str, col: int = 1) -> list[tuple[float, str]]:
    """Per base run: the tmpfs rendition's ratio minus the disk rendition's, at one fetcher."""
    by_base: dict[str, dict[str, str]] = {}
    for r in rows:
        if r["kind"] == "rendition":
            by_base.setdefault(r["base"], {})[r["staging"]] = r["run_id"]
    out = []
    for base, s in by_base.items():
        a, b = s.get(f"{fetcher}-disk"), s.get(f"{fetcher}-tmpfs")
        if a in ratio and b in ratio:
            out.append((ratio[b][col] - ratio[a][col], base))
    return out


def summarize(rec: list[tuple[float, str]], B: int = 2000) -> dict:
    if not rec:
        return {"n": 0}
    v, c = zip(*rec)
    return {"n": len(v), "est": boot(list(v), list(c), B=B)}


# ── the tasks (read-only; ``paper/scripts/o12.py`` runs them on spot CPU) ──

import flyte  # noqa: E402
import flyte.io  # noqa: E402

from .envs import allbench_env  # noqa: E402


async def _arm_file(d: flyte.io.Dir, name: str) -> str:
    """One file of an arm directory, without downloading the model next to it."""
    return await flyte.io.File.from_existing_remote(f"{d.path.rstrip('/')}/{name}").download()


async def _arm_picks(arm_dirs: list[flyte.io.Dir], ids: dict[str, int], n: int) -> tuple[dict, dict]:
    """variant -> stored requests [n, 3] (-1 where unanswered); variant -> its arm's meta."""
    import pandas as pd

    picks: dict[str, np.ndarray] = {}
    metas: dict[str, dict] = {}
    for d in arm_dirs:
        with open(await _arm_file(d, "meta.json")) as f:
            meta = json.load(f)
        df = pd.read_parquet(await _arm_file(d, "predictions.parquet"),
                             columns=["variant", "run_id", "mem_idx", "cpu_idx", "gpu_idx"])
        for v, g in df.groupby("variant"):
            if v in picks:
                continue
            arr = np.full((n, 3), -1, dtype=int)
            ii = g["run_id"].map(ids)
            ok = ii.notna().to_numpy()
            arr[ii[ok].astype(int).to_numpy()] = g.loc[ok, ["mem_idx", "cpu_idx", "gpu_idx"]].to_numpy(dtype=int)
            picks[v] = arr
            metas[v] = meta
    return picks, metas


@allbench_env.task(report=False)
async def o12_decode(corpus: flyte.io.File, probs: flyte.io.File, arm_dirs: list[flyte.io.Dir]) -> str:
    """O-12(a)(b)(c) and O-18 for one seed: ``analyze_seed`` on the evaluated pods, with the
    distributions from the O-0 probs export and the stored picks from the arm directories."""
    import asyncio

    import pandas as pd

    from ..bench.common import read_rows
    from . import dataset

    rows = [r for r in await read_rows(corpus) if dataset.usable(r) and r["split"] in ("val", "test", "ood")]
    ids = {r["run_id"]: i for i, r in enumerate(rows)}
    df = pd.read_parquet(await probs.download(), columns=["variant", "run_id", "probs"])
    df = df[df["variant"].isin(VARIANTS)]
    P: dict[str, tuple] = {}
    missing = {}
    for v, g in df.groupby("variant"):
        arr = [np.zeros((len(rows), k)) for k in (grid.N_MEM, grid.N_CPU, grid.N_GPU)]
        seen = np.zeros(len(rows), dtype=bool)
        for rid, js in zip(g["run_id"], g["probs"]):
            i = ids.get(rid)
            if i is None:
                continue
            for a, x in zip(arr, json.loads(js)):
                a[i] = x
            seen[i] = True
        missing[v] = int((~seen).sum())
        if seen.all():
            P[v] = tuple(arr)
    picks, metas = await _arm_picks(arm_dirs, ids, len(rows))
    R = await asyncio.to_thread(_ratio_tensors, rows, 4)
    out = await asyncio.to_thread(analyze_seed, rows, P, picks, metas, R)
    out["missing_probs"] = missing
    out["metas"] = {v: {k: m.get(k) for k in ("arm", "temperatures", "gpu_threshold")} for v, m in metas.items()
                    if v in VARIANTS}
    return encode(out)


@allbench_env.task(report=False)
async def o12_counterfactual(corpus: flyte.io.File, cf: flyte.io.File, arm_dirs: list[flyte.io.Dir]) -> str:
    """O-12(d) for one seed: the station's renditions rebuilt from the corpus, every variant's
    stored counterfactual picks plus rules-sized (``arms.predict_rules_sized`` with the
    release's fitted knobs), each scored against the cheapest request and the label."""
    import asyncio

    from ..bench.common import read_rows
    from . import arms
    from .counterfactual import NEUTRAL, neutral

    rows = await read_rows(corpus)
    rends, named = counterfactual_rows(rows)
    with open(await cf.download()) as f:
        station = json.load(f)
    picks = {v: dict(p) for v, p in station["picks"].items()}
    knobs = None
    for d in arm_dirs:
        with open(await _arm_file(d, "meta.json")) as f:
            meta = json.load(f)
        if meta.get("arm") == "rules-sized":
            knobs = meta["knobs"]
    if knobs is not None:
        pr = arms.predict_rules_sized(knobs, [*rends, *named, *[neutral(r) for r in named]])
        picks["rules-sized"] = {rid: [p["mem_idx"], p["cpu_idx"], p["gpu_idx"]] for rid, p in pr.items()}
    station_ids = {r["run_id"] for r in station["rows"]}
    mine = {r["run_id"] for r in [*rends, *named]} | {r["run_id"] + NEUTRAL for r in named}
    station_label = {r["run_id"]: r["label_mem"] for r in station["rows"]}
    check = {"station_rows": len(station_ids), "rebuilt_rows": len(mine), "same_ids": station_ids == mine,
             "label_agree": float(np.mean([station_label[r["run_id"]] == r["label_mem"]
                                           for r in [*rends, *named] if r["run_id"] in station_label])),
             "rules_sized_knobs": knobs}
    table = await asyncio.to_thread(counterfactual_table, rends, named, picks)
    return encode({"check": check, "n_runs": station.get("n_runs"), **table})
