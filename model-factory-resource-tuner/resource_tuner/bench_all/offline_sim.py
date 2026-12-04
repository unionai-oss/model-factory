"""Round 25 offline simulation: the leaderboard re-scored under perturbed cost models.

Work items O-1, O-2, O-3, O-8 and O-9 of the round-25 plan
(``research_log/2026-12-01-round-25-methodology-review.md``). Nothing is retrained: each
approach's stored request per pod is re-priced under a ``Variant`` of the cost model, and
the regret denominator (the cheapest request) is recomputed under the same variant.

- ``Variant`` perturbs one constant of ``scoring.cost`` at a time: the OOM line
  (``need / fail_div``: O-1), the throttle model (O-2), the CPU-axis cost of
  RightSizeMem rows (O-2), the delay and OOM penalties, node pricing, attempt
  overhead and ``t_peak_frac`` (O-3). ``Variant()`` is the default cost model
  exactly (``tests/test_offline_sim.py``).
- ``boundary_table`` reads the rt-k8spod-1 real-pod probe (O-1): one-cell-below
  survival without the bottom-cell runs (V-1), next to the shares the headroom
  and the container cgroup peak predict.
- ``replicate_picks`` turns re-measured runs (rt-k8sval-2) into "predictors" whose
  request is the replicate's own label (O-9, the test-retest noise floor).
- ``osim_run`` is the in-cluster task: it loads a release's corpus and arm
  directories (``paper._arm_tables``), scores every leaderboard approach under every
  variant and exclusion subset, and returns compact tables inline (gzipped JSON, base64).

``scoring`` is not modified; this module re-implements its x2-escalation arithmetic with
the constants as parameters, in the same order of operations.
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import json
from dataclasses import asdict, dataclass, fields

import flyte
import flyte.io
import numpy as np

from ..bench.common import read_rows
from ..bench.grid import dollars_per_hr as _mem_bench_dollars_per_hr
from ..bench_gpu import scoring as gpu_scoring
from . import dataset, grid, k8s, scoring
from .envs import allbench_env
from .paper import _arm_tables

# ── the cost model, with its constants as parameters ────────────────────

#: Node shapes for the packed (dominant-share) price: (vCPU, GiB, $/h on-demand, us-east-1).
#: m6i.xlarge is the default (``bench.grid.NODE_*``); c5.4xlarge is the shape the CPU
#: corpora were measured on (round 20).
NODES = {"m6i": (4.0, 16.0, 0.192), "c5": (16.0, 32.0, 0.68)}
PRICINGS = ("m6i", "c5", "fargate")


@dataclass(frozen=True)
class Variant:
    """One perturbation of ``scoring.cost`` (``Variant()`` is the default model)."""

    name: str = "base"
    oom_penalty: float = scoring.OOM_PENALTY  # oracle costs per retry
    delay_penalty: float = scoring.DELAY_PENALTY  # oracle hourly prices per hour late
    overhead_mult: float = 1.0  # x ATTEMPT_OVERHEAD (CPU node) and x the GPU bench's
    pricing: str = "m6i"  # m6i | c5 (packed, dominant share) | fargate (per-resource linear)
    #: The throttled wall time x this when the limit is below the busiest window
    #: (``need_cores``): an under-the-window limit costs more than the 1 s fluid model says.
    throttle_mult: float = 1.0
    #: The excess wall time (stretch - 1) x this, at every limit (a gentler bound).
    throttle_excess: float = 1.0
    #: The OOM line: a request fails below ``need_mib / fail_div``. 1.05 makes the
    #: label's 5% headroom slack (the container's peak, not the label, is the line).
    fail_div: float = 1.0
    #: RightSizeMem rows: no CPU-axis cost (no throttling, priced by memory only); their
    #: CPU label is a mean, not a busiest window.
    mem_cpu_free: bool = False
    #: RightSizeCPU rows' ``t_peak_frac`` (imputed 0.5 for every row) set to this.
    tpf_cpu: float | None = None
    #: RightSizeMem rows whose ``t_peak_frac`` is the 1.0 fallback (a run too short for
    #: the sampler) set to this; ``osim_run`` resolves a negative value to the median
    #: measured RightSizeMem ``t_peak_frac``.
    tpf_mem_imputed: float | None = None
    #: The GPU ladder's attempt cap (``bench_gpu.scoring.MAX_ATTEMPTS``: 6 since round 25's
    #: F-3, 4 when the paper's numbers were made).
    gpu_max_attempts: int | None = None

    @classmethod
    def from_dict(cls, d: dict) -> Variant:
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def node_rate(mem_mib: float, cores: float, pricing: str = "m6i") -> float:
    """$/h of a CPU-node request under a pricing model; m6i is ``bench.grid.dollars_per_hr``."""
    if pricing == "m6i":
        return _mem_bench_dollars_per_hr(mem_mib, cores)
    if pricing == "fargate":
        return _mem_bench_dollars_per_hr(mem_mib, cores, pricing="fargate")
    n_cpu, n_gib, price = NODES[pricing]
    return price * max(cores / n_cpu, (mem_mib / 1024) / n_gib)


_RATES: dict[tuple[str, bool], np.ndarray] = {}


def rate_matrix(pricing: str, cpu_free: bool = False) -> np.ndarray:
    """[N_MEM, N_CPU] $/h of every CPU-node request (``cpu_free``: cores priced at 0)."""
    k = (pricing, cpu_free)
    if k not in _RATES:
        _RATES[k] = np.array([[node_rate(m, 0.0 if cpu_free else c, pricing) for c in grid.CPU_GRID]
                              for m in grid.MEMORY_GRID_MIB])
    return _RATES[k]


def _cpu_free(row: dict, v: Variant) -> bool:
    return v.mem_cpu_free and row["source"] == "mem"


def stretch_vec(row: dict, v: Variant) -> np.ndarray:
    """[N_CPU] hours per nominal hour at every CPU cell, under the variant's throttle model."""
    st0 = row.get("_st0")
    if st0 is None:
        st0 = row["_st0"] = np.array([scoring.stretch(row, c) for c in grid.CPU_GRID])
    if _cpu_free(row, v):
        return np.ones(grid.N_CPU)
    st = st0.copy()
    if v.throttle_mult != 1.0:
        below = np.array(grid.CPU_GRID) < float(row["need_cores"]) - 1e-9
        st[below] *= v.throttle_mult
    if v.throttle_excess != 1.0:
        st = 1.0 + (st - 1.0) * v.throttle_excess
    return st


def _twin_tpf(flyte_tpf: float, flyte_row: dict, row: dict) -> float:
    """A twin's ``t_peak_frac`` from its Flyte run's (``k8s._twin_cpu``: a boto3 job
    downloads first, so the peak comes later in a longer run)."""
    if (row.get("platform") or "flyte") != "k8s" or not k8s.is_boto3(row.get("staging") or ""):
        return flyte_tpf
    d = k8s.download_s(json.loads(row.get("input_bytes_json") or "{}"))
    wall = float(flyte_row.get("wall_s") or 0.0)
    return (d + flyte_tpf * wall) / max(wall + d, 1e-9)


def row_tpf(row: dict, v: Variant, flyte_row: dict | None = None) -> float:
    """The row's ``t_peak_frac`` under the variant. ``flyte_row``: a twin's Flyte run
    (where the imputation happened); the row itself for a Flyte row."""
    t = float(row["t_peak_frac"])
    f = flyte_row if flyte_row is not None else row
    if row["source"] == "cpu" and v.tpf_cpu is not None:
        return _twin_tpf(float(v.tpf_cpu), f, row)
    if row["source"] == "mem" and v.tpf_mem_imputed is not None and float(f["t_peak_frac"]) >= 1.0 - 1e-12:
        return _twin_tpf(float(v.tpf_mem_imputed), f, row)
    return t


def mem_attempts(row: dict, m: int, fail_div: float = 1.0) -> list[tuple[int, bool]]:
    """``scoring.mem_attempts`` (x2 escalation) with the OOM line at ``need / fail_div``."""
    need = float(row["need_mib"]) / fail_div
    out, mi = [], m
    while len(out) < scoring.MAX_ATTEMPTS:
        mem = grid.MEMORY_GRID_MIB[mi]
        ok = mem >= need
        out.append((mi, ok))
        if ok or mi == grid.N_MEM - 1:
            break
        mi = max(mi + 1, grid.mem_cell(mem * 2.0))
    return out


def _gpu_attempts(row: dict, g: int, cap: int | None) -> list:
    """``scoring.gpu_attempts`` (x2), optionally under another attempt cap."""
    if cap is None or cap == gpu_scoring.MAX_ATTEMPTS:
        return scoring.gpu_attempts(row, g)
    old = gpu_scoring.MAX_ATTEMPTS
    gpu_scoring.MAX_ATTEMPTS = cap
    try:
        return scoring.gpu_attempts(row, g)
    finally:
        gpu_scoring.MAX_ATTEMPTS = old


class RowCosts:
    """Every request's cost for one row under one variant (penalties included), and the
    cheapest request's: a [N_MEM, N_CPU] table for a CPU task's no-GPU requests, a
    [N_GPU] vector for a GPU task (memory and CPU at the bottom cells, as the
    cheapest-request oracle searches them). Other requests go through ``cost``."""

    def __init__(self, row: dict, v: Variant, flyte_row: dict | None = None):
        self.row, self.v = row, v
        self.gpu = row["source"] == "gpu"
        self.tpf = row_tpf(row, v, flyte_row)
        if self.gpu:
            raw, att = zip(*(self._gpu_raw(0, 0, g) for g in range(grid.N_GPU)))
            self.base = self._gpu_raw(0, 0, int(row["label_gpu"]))[0]
            self.vec = np.array([r + v.oom_penalty * self.base * (a - 1) for r, a in zip(raw, att)])
            self.min = float(self.vec.min())
        else:
            self.st = stretch_vec(row, v)
            self.rates = rate_matrix(v.pricing, _cpu_free(row, v))
            raw = np.empty((grid.N_MEM, grid.N_CPU))
            att = np.empty(grid.N_MEM)
            for m in range(grid.N_MEM):
                raw[m], att[m] = self._cpu_raw_row(m, self.rates)
            self.base = float(raw[int(row["label_mem"]), int(row["label_cpu"])])
            self.table = raw + (v.oom_penalty * self.base * (att - 1)[:, None]
                                + v.delay_penalty * self.base * (self.st - 1.0)[None, :])
            self.min = float(self.table.min())

    # the CPU node: memory attempts, each at a rate, stretched by the CPU limit
    def _cpu_raw_row(self, m: int, rates: np.ndarray) -> tuple[np.ndarray, int]:
        oh = scoring.ATTEMPT_OVERHEAD * self.v.overhead_mult
        tpf = max(self.tpf, 0.05)
        tries = mem_attempts(self.row, m, self.v.fail_div)
        cost = np.zeros(grid.N_CPU)
        for mi, ok in tries:
            if ok:
                return cost + rates[mi] * (self.st + oh), len(tries)
            cost = cost + rates[mi] * (self.st * tpf + oh)
        return cost, len(tries)

    def _gpu_raw(self, m: int, c: int, g: int) -> tuple[float, int]:
        oh = gpu_scoring.ATTEMPT_OVERHEAD * self.v.overhead_mult
        tpf = self.tpf
        cost, c2 = 0.0, 0.0
        tries = _gpu_attempts(self.row, g, self.v.gpu_max_attempts)
        for dev, ok in tries:
            if dev is None:
                cost += node_rate(grid.MEMORY_GRID_MIB[m], grid.CPU_GRID[c], self.v.pricing) * scoring.NO_GPU_FAIL_HOURS
                continue
            price = grid.DEVICES[dev].price
            if ok:
                return cost + (c2 + price * (1 + oh)), len(tries)
            c2 += price * (max(tpf, 0.02) + oh)
        return cost + c2, len(tries)

    def cost(self, m: int, c: int, g: int) -> float:
        """One request's cost, penalties included."""
        v = self.v
        if self.gpu:
            if g != grid.NO_GPU:
                return float(self.vec[g])
            raw, att = self._gpu_raw(m, c, g)
            return raw + v.oom_penalty * self.base * (att - 1)
        if g == grid.NO_GPU:
            return float(self.table[m, c])
        # a GPU for a CPU task: every attempt at the GPU instance's price
        rates = np.full((grid.N_MEM, grid.N_CPU), grid.DEVICES[grid.device_of(g)].price)
        raw, att = self._cpu_raw_row(m, rates)
        return float(raw[c] + (v.oom_penalty * self.base * (att - 1) + v.delay_penalty * self.base * (self.st[c] - 1.0)))

    def label_cost(self) -> float:
        """The label request's raw cost, no penalties (``scoring.oracle_cost``: the stations'
        regret denominator, and the penalties' unit)."""
        return self.base


# ── scoring many approaches at once ─────────────────────────────────────

#: The paper's leaderboard (tab:leaderboard): one read-out per approach, chosen on
#: validation under the default cost model (``analyze.py`` ``selected``, seed 1).
LEAD = ("static", "rules", "rules-sized", "zeroshot-27b", "zeroshot-27b-json", "gbt-dist", "jev-pointer",
        "rl-pointer-argmax", "pool-jev-pointer", "pool-rl-pointer-argmax", "gate-rl-pointer")
#: The trained approaches whose best (on unseen) the paper's generalization sentence sets against rules-sized.
TRAINED = ("gbt-dist", "jev-pointer", "rl-pointer-argmax", "pool-jev-pointer", "pool-rl-pointer-argmax",
           "gate-rl-pointer")
#: The label request, scored like an approach (O-2's label-oracle column).
LABEL = "label"


def ratios(rows: list[dict], picks: dict[str, dict], v: Variant, flyte_by_id: dict | None = None,
           approaches=LEAD) -> dict:
    """Per approach, an array aligned with ``rows``: cost / cheapest cost under ``v`` (NaN
    where the approach has no pick); also ``label`` (the label request, penalties
    included), and per row ``_min`` (the cheapest request's cost), ``_label`` (the label's
    raw cost, the stations' denominator) and ``_cost`` (each approach's cost)."""
    flyte_by_id = flyte_by_id or {}
    out = {a: np.full(len(rows), np.nan) for a in (*approaches, LABEL)}
    cost = {a: np.full(len(rows), np.nan) for a in approaches}
    mins, labels = np.empty(len(rows)), np.empty(len(rows))
    for i, r in enumerate(rows):
        rc = RowCosts(r, v, flyte_by_id.get(r.get("twin_of") or ""))
        mins[i], labels[i] = rc.min, rc.label_cost()
        out[LABEL][i] = rc.cost(*scoring.oracle_action(r)) / max(rc.min, 1e-9)
        for a in approaches:
            p = picks.get(a, {}).get(r["run_id"])
            if p is not None:
                cost[a][i] = rc.cost(int(p[0]), int(p[1]), int(p[2]))
                out[a][i] = cost[a][i] / max(rc.min, 1e-9)
    out["_min"], out["_label"], out["_cost"] = mins, labels, cost
    return out


def boot(values, clusters, b: int = 2000, seed: int = 0) -> list[float]:
    """Mean and 95% interval resampling clusters (Poisson bootstrap; ``analyze.boot``)."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return [float("nan")] * 3
    keys, inv = np.unique(np.asarray(clusters), return_inverse=True)
    s = np.bincount(inv, weights=values, minlength=len(keys))
    n = np.bincount(inv, minlength=len(keys)).astype(float)
    w = np.random.default_rng(seed).poisson(1.0, size=(b, len(keys)))
    est = (w @ s) / np.maximum(w @ n, 1e-9)
    return [float(values.mean()), float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))]


def task_cluster(r: dict) -> str:
    return r["task_id"].split("@")[0]


def family_cluster(r: dict) -> str:
    return f"{r['source']}:{r['family']}"


def summarize(rows: list[dict], rat: dict, masks: dict[str, np.ndarray], ci: bool, b: int = 2000,
              approaches=LEAD, trained=TRAINED) -> dict:
    """Per split mask: each approach's regret (mean ratio - 1; with task-clustered and,
    on ``ood``, family-clustered intervals when ``ci``), dollar regret, and the paired
    difference rules-sized minus every trained approach."""
    tc = np.array([task_cluster(r) for r in rows])
    fc = np.array([family_cluster(r) for r in rows])
    out: dict = {"table": {}, "diff": {}, "n": {k: int(m.sum()) for k, m in masks.items()}}

    def stat(x, mask, split):
        ok = mask & ~np.isnan(x)
        if not ok.any():
            return None
        if not ci:
            return {"r": [float(x[ok].mean() - 1)]}
        s = {"r": [y - 1 for y in boot(x[ok], tc[ok], b)], "n": int(ok.sum())}
        if split.startswith("ood"):
            s["fam"] = [y - 1 for y in boot(x[ok], fc[ok], b)]
        return s

    for a in (*approaches, LABEL):
        x = rat[a]
        t = out["table"][a] = {}
        for split, mask in masks.items():
            s = stat(x, mask, split)
            if s is None:
                continue
            if a != LABEL:
                ok = mask & ~np.isnan(x)
                s["dollar"] = float(np.nansum(rat["_cost"][a][ok]) / rat["_min"][ok].sum() - 1)
            t[split] = s
    base = rat["rules-sized"]
    for a in trained:
        if a not in rat:
            continue
        d = out["diff"][f"rules-sized - {a}"] = {}
        for split, mask in masks.items():
            s = stat(base - rat[a] + 1.0, mask, split)  # +1: ``stat`` reports mean - 1
            if s is not None:
                d[split] = s
    return out


def by_corpus(rows: list[dict], rat: dict, split_masks: dict[str, np.ndarray], approaches=LEAD) -> dict:
    """O-2's label-oracle column: per approach, split and corpus, regret against the
    cheapest request and against the label request."""
    src = np.array([r["source"] for r in rows])
    out = {}
    for a in (*approaches, LABEL):
        t = out[a] = {}
        for split, mask in split_masks.items():
            for s in ("mem", "cpu", "gpu"):
                ok = mask & (src == s) & ~np.isnan(rat[a])
                if not ok.any():
                    continue
                vs_label = rat[a][ok] * rat["_min"][ok] / np.maximum(rat["_label"][ok], 1e-9)
                t[f"{split}/{s}"] = {"n": int(ok.sum()), "cheapest": float(rat[a][ok].mean() - 1),
                                     "label": float(vs_label.mean() - 1)}
    return out


def kendall_tau(a: list[float], b: list[float]) -> float:
    """Kendall's tau-b of two score lists over the same items."""
    n, conc, disc, ta, tb = len(a), 0, 0, 0, 0
    for i in range(n):
        for j in range(i + 1, n):
            da, db = np.sign(a[i] - a[j]), np.sign(b[i] - b[j])
            if da == 0 and db == 0:
                continue
            if da == 0:
                ta += 1
            elif db == 0:
                tb += 1
            elif da == db:
                conc += 1
            else:
                disc += 1
    den = np.sqrt((conc + disc + ta) * (conc + disc + tb))
    return float((conc - disc) / den) if den else float("nan")


# ── O-8: exclusion subsets ──────────────────────────────────────────────

#: GPU devices whose labels are modelled, never measured: L4 (from single-L40S peaks) and 4xL4
#: (through the sharding model) (A-M9).
MODELLED_GPU = ("L4", "4xL4")


def is_mmap(row: dict, flyte_row: dict | None = None) -> bool:
    """An ``image_batch`` or ``numpy_linalg`` run that memory-maps its input (A-M6)."""
    code = (flyte_row or row).get("task_code") or row.get("task_code") or ""
    return row.get("family") in ("image_batch", "numpy_linalg") and "mmap_mode" in code


def modelled_gpu_label(row: dict) -> bool:
    return row["source"] == "gpu" and grid.DEVICES[grid.device_of(int(row["label_gpu"]))].name in MODELLED_GPU


def exclusions(rows: list[dict], flyte_by_id: dict) -> dict[str, np.ndarray]:
    """Masks of the rows each O-8 sensitivity keeps."""
    fr = [flyte_by_id.get(r.get("twin_of") or "") for r in rows]
    mm = np.array([is_mmap(r, f) for r, f in zip(rows, fr)])
    fam_mm = np.array([r.get("family") in ("image_batch", "numpy_linalg") for r in rows])
    pool = np.array([r.get("family") == "process_pool" for r in rows])
    gpu = np.array([modelled_gpu_label(r) for r in rows])
    return {"no_mmap": ~mm, "no_mmap_families": ~fam_mm, "no_process_pool": ~pool, "no_modelled_gpu": ~gpu,
            "no_all3": ~(mm | pool | gpu)}


# ── O-1: the real-pod boundary probe (rt-k8spod-1) ──────────────────────


def _pod_outcome(x: dict) -> str:
    """ran | oom | other (a pod that never ran its workload: scheduling, eviction)."""
    if x.get("status") == "done":
        j = x.get("job") or {}
        if j.get("rc") == 0 and not (j.get("events") or {}).get("oom_kill"):
            return "ran"
        return "oom" if (j.get("events") or {}).get("oom_kill") or j.get("rc") in (137, -9) else "other"
    if x.get("status") == "killed" or "OOMKilled" in (x.get("error") or ""):
        return "oom"
    return "other"


def _cg_peak_mib(measure: dict, staging: str, field: str = "anon_shmem") -> float:
    """The job container's peak (anon + shmem) under the generous limit, plus what an
    init container left on a tmpfs (charged to the init container, counted by the pod)."""
    j = measure.get("job") or {}
    peak = float((j.get("peak") or {}).get(field, 0)) / 2**20 if field != "memory_peak" else float(j.get("memory_peak", 0)) / 2**20
    if k8s.is_tmpfs(staging) and not k8s.is_boto3(staging):
        peak += float((measure.get("init") or {}).get("shmem", 0)) / 2**20
    return peak


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if not n:
        return [float("nan")] * 3
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [p, float(c - h), float(c + h)]


def boundary_table(meta: dict, results: list[dict]) -> dict:
    """O-1: one-cell-below survival on the runs that have a cell below (V-1), per staging,
    next to the share of those runs the cgroup peak and the label's headroom predict to
    survive; and the label-vs-cgroup cell comparison behind the paper's "a third"."""
    by: dict[str, dict[str, dict]] = {}
    for x in results:
        by.setdefault(x["run_id"], {})[x.get("kind", "flyte")] = x
    recs = []
    for rid, k in by.items():
        lab, bel, mea = k.get("label"), k.get("below"), k.get("measure")
        if lab is None or mea is None:
            continue
        st = lab["staging"]
        cell = grid.MEMORY_GRID_MIB.index(int(lab["limit_mib"]))
        need = float(meta[rid]["twin_label_mib"])
        cg = _cg_peak_mib(mea, st)
        rec = {"run_id": rid, "staging": st, "family": meta[rid]["family"], "cell": cell, "need_mib": need,
               "cg_mib": cg, "cg_total_mib": _cg_peak_mib(mea, st, "memory_peak"),
               # the job container alone: an init container's tmpfs pages are charged to it, not to the job
               "cg_job_mib": float(((mea.get("job") or {}).get("peak") or {}).get("anon_shmem", 0)) / 2**20,
               "label": _pod_outcome(lab), "bottom": bel is None or int(bel["limit_mib"]) >= int(lab["limit_mib"])}
        if not rec["bottom"]:
            lo = grid.MEMORY_GRID_MIB[cell - 1]
            rec.update(below=_pod_outcome(bel), below_mib=lo, cg_fits_below=cg < lo, cg_total_fits_below=rec["cg_total_mib"] < lo,
                       cg_job_fits_below=rec["cg_job_mib"] < lo,
                       headroom_fits_below=need / scoring.LABEL_HEADROOM < lo)
        # the label's cell against the cell the cgroup peak (with and without the 5% headroom) needs
        rec["cg_cell"] = grid.mem_cell(cg * 1.05)
        rec["cg_cell_raw"] = grid.mem_cell(cg)
        recs.append(rec)

    def agg(rs: list[dict]) -> dict:
        nb = [r for r in rs if not r["bottom"]]
        ran_b = [r for r in nb if r["below"] != "other"]
        surv = sum(r["below"] == "ran" for r in ran_b)
        out = {"n": len(rs), "bottom": sum(r["bottom"] for r in rs), "non_bottom": len(nb),
               "below_ran_or_oom": len(ran_b), "below_other": len(nb) - len(ran_b),
               "survival": wilson(surv, len(ran_b)), "survived": surv,
               "share_cg_fits_below": float(np.mean([r["cg_fits_below"] for r in ran_b])) if ran_b else None,
               "share_cg_total_fits_below": float(np.mean([r["cg_total_fits_below"] for r in ran_b])) if ran_b else None,
               "share_cg_job_fits_below": float(np.mean([r["cg_job_fits_below"] for r in ran_b])) if ran_b else None,
               "share_headroom_band": float(np.mean([r["headroom_fits_below"] for r in ran_b])) if ran_b else None,
               "survived_but_cg_over": sum(r["below"] == "ran" and not r["cg_fits_below"] for r in ran_b),
               "oom_but_cg_fits": sum(r["below"] == "oom" and r["cg_fits_below"] for r in ran_b),
               "label_ok": wilson(sum(r["label"] == "ran" for r in rs if r["label"] != "other"),
                                  sum(r["label"] != "other" for r in rs)),
               "label_cell_over_cg": float(np.mean([r["cell"] > r["cg_cell"] for r in rs])) if rs else None,
               "label_cell_over_cg_nb": float(np.mean([r["cell"] > r["cg_cell"] for r in nb])) if nb else None,
               "label_cell_over_cg_raw_nb": float(np.mean([r["cell"] > r["cg_cell_raw"] for r in nb])) if nb else None,
               "label_cell_under_cg": float(np.mean([r["cell"] < r["cg_cell"] for r in rs])) if rs else None}
        return out

    stagings = sorted({r["staging"] for r in recs})
    fams: dict[str, list[dict]] = {}
    for r in recs:
        fams.setdefault(r["family"], []).append(r)
    return {"all": agg(recs), "staging": {s: agg([r for r in recs if r["staging"] == s]) for s in stagings},
            "family": {f: agg(v) for f, v in sorted(fams.items())},
            "source": {s: agg([r for r in recs if r["run_id"].startswith(s + ":")]) for s in ("mem", "cpu")},
            "runs": recs}


# ── O-9: re-measures as predictors (the test-retest noise floor) ────────


def replicate_label_mem(row: dict, peak_mib: float) -> int:
    """The memory cell a replicate's workload peak labels this row with, through the
    corpus's own accounting: ``k8s.flyte_need_mib``, and for a twin ``k8s.twin_need_mib``
    with the twin's staging and input sizes."""
    need = k8s.flyte_need_mib(peak_mib)
    if (row.get("platform") or "flyte") == "k8s":
        need = k8s.twin_need_mib(need, json.loads(row.get("input_bytes_json") or "{}"), row["staging"])
    return grid.mem_cell(need)


def replicate_picks(rows_by_id: dict, reps: list[dict], field: str = "control_own_hwm_mib",
                    floor_mib: float = 0.0) -> dict[str, dict]:
    """O-9: for every re-measured run (``reps``: rt-k8sval-2 records) found in the corpus,
    the Flyte row and its twin (``run_id@k8s``) get the replicate's memory label as their
    request, with the row's own CPU label (the re-measures are memory-only). ``floor_mib``
    applies the corpus instrument's floor (the measuring parent's ~157 MiB, round 22)."""
    out: dict[str, dict] = {"replicate": {}, "corpus_label": {}}
    for x in reps:
        if not x.get("ok") or x.get(field) is None:
            continue
        peak = max(float(x[field]), floor_mib)
        for rid in (x["run_id"], x["run_id"] + k8s.SUFFIX):
            r = rows_by_id.get(rid)
            if r is None or not dataset.usable(r) or r["source"] == "gpu":
                continue
            out["replicate"][rid] = [replicate_label_mem(r, peak), int(r["label_cpu"]), grid.NO_GPU]
            out["corpus_label"][rid] = [int(r["label_mem"]), int(r["label_cpu"]), grid.NO_GPU]
    return out


def noise_floor(rows_by_id: dict, reps: list[dict], v: Variant = Variant()) -> dict:
    """O-9: regret (against the cheapest request) of the replicate's label and of the
    corpus label on the same rows, by platform and split; and how often the cells differ."""
    out = {}
    for name, field, floor in (("own_hwm", "control_own_hwm_mib", 0.0),
                               ("own_hwm_floor157", "control_own_hwm_mib", 157.0),
                               ("job_own_hwm", "job_own_hwm_mib", 0.0)):
        p = replicate_picks(rows_by_id, reps, field, floor)
        ids = sorted(p["replicate"])
        res: dict = {"n_joined": len(ids), "n_reps_ok": sum(1 for x in reps if x.get("ok"))}
        for plat in ("flyte", "k8s"):
            sub = [rows_by_id[i] for i in ids if (rows_by_id[i].get("platform") or "flyte") == plat]
            if not sub:
                continue
            rr, rl, moved = [], [], []
            for r in sub:
                rc = RowCosts(r, v)
                rr.append(rc.cost(*p["replicate"][r["run_id"]]) / rc.min)
                rl.append(rc.cost(*p["corpus_label"][r["run_id"]]) / rc.min)
                moved.append(p["replicate"][r["run_id"]][0] - int(r["label_mem"]))
            rr, rl, moved = np.array(rr), np.array(rl), np.array(moved)
            cl = [task_cluster(r) for r in sub]
            res[plat] = {"n": len(sub), "splits": {s: sum(r["split"] == s for r in sub) for s in dataset.SPLITS},
                         "replicate_regret": [y - 1 for y in boot(rr, cl)],
                         "label_regret": [y - 1 for y in boot(rl, cl)],
                         "replicate_minus_label": boot(rr - rl, cl),
                         "abs_diff": boot(np.abs(rr - rl), cl),
                         "cell_same": float(np.mean(moved == 0)), "cell_down": float(np.mean(moved < 0)),
                         "cell_up": float(np.mean(moved > 0))}
        out[name] = res
    return out


# ── the in-cluster task ─────────────────────────────────────────────────


def _picks_lists(picks: dict[str, dict]) -> dict[str, dict]:
    return {v: {rid: x[:3] for rid, x in by.items()} for v, by in picks.items()}


def simulate(all_rows: list[dict], picks: dict[str, dict], variants: list[Variant], ci: bool,
             reps: list[dict] | None = None, b: int = 2000) -> dict:
    """Everything ``osim_run`` returns, from rows and picks (pure; the task is I/O)."""
    usable = [r for r in all_rows if dataset.usable(r)]
    flyte_by_id = {r["run_id"]: r for r in usable if dataset.platform_of(r) == "flyte"}
    rows = [r for r in usable if dataset.platform_of(r) == "k8s" and r["split"] in ("test", "ood")]
    split = np.array([r["split"] for r in rows])
    masks = {"test": split == "test", "ood": split == "ood"}
    mem_tpf = [float(r["t_peak_frac"]) for r in flyte_by_id.values()
               if r["source"] == "mem" and float(r["t_peak_frac"]) < 1.0 - 1e-12]
    med = float(np.median(mem_tpf)) if mem_tpf else 0.5
    meta = {"n_rows": len(rows), "n_test": int(masks["test"].sum()), "n_ood": int(masks["ood"].sum()),
            "mem_tpf_median_measured": med,
            "mem_tpf_imputed_share": float(np.mean([float(r["t_peak_frac"]) >= 1.0 - 1e-12
                                                     for r in flyte_by_id.values() if r["source"] == "mem"])),
            "approaches": {a: int(sum(1 for r in rows if r["run_id"] in picks.get(a, {}))) for a in LEAD}}
    out: dict = {"meta": meta, "variants": {}, "subsets": {}, "corpus": {}}
    ex = exclusions(rows, flyte_by_id)
    meta["excluded"] = {k: {s: int((~m & masks[s]).sum()) for s in masks} for k, m in ex.items()}
    for v in variants:
        if v.tpf_mem_imputed is not None and v.tpf_mem_imputed < 0:
            v = Variant(**{**asdict(v), "tpf_mem_imputed": med})
        rat = ratios(rows, picks, v, flyte_by_id)
        out["variants"][v.name] = {"variant": asdict(v), **summarize(rows, rat, masks, ci, b)}
        if v.name in ("base", "mem_cpu_free", "thr150"):
            out["corpus"][v.name] = by_corpus(rows, rat, masks)
        if v.name == "base":
            for k, m in ex.items():
                out["subsets"][k] = summarize(rows, rat, {s: masks[s] & m for s in masks}, ci, b)
    if reps:
        out["o9"] = noise_floor({r["run_id"]: r for r in all_rows}, reps)
    return out


#: The settings O-1, O-2 and O-3 ask for (one constant moved at a time).
DEFAULT_VARIANTS = (
    Variant(),
    Variant("gpu_attempts4", gpu_max_attempts=4),  # the cost model the paper's tables were made with
    Variant("fail105", fail_div=1.05),  # O-1
    Variant("thr125", throttle_mult=1.25), Variant("thr150", throttle_mult=1.5),  # O-2
    Variant("thr150_excess", throttle_excess=1.5),
    Variant("mem_cpu_free", mem_cpu_free=True),
    Variant("delay03", delay_penalty=0.3), Variant("delay3", delay_penalty=3.0),  # O-3
    Variant("price_c5", pricing="c5"), Variant("price_fargate", pricing="fargate"),
    Variant("overhead025", overhead_mult=0.25), Variant("overhead4", overhead_mult=4.0),
    Variant("tpf_cpu01", tpf_cpu=0.1), Variant("tpf_cpu05", tpf_cpu=0.5), Variant("tpf_cpu09", tpf_cpu=0.9),
    Variant("tpf_mem_measured", tpf_mem_imputed=-1.0),
)


@allbench_env.task(report=False)
async def osim_run(corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir], variants_json: str = "",
                   ci: bool = True, replicates_json: str = "", n_boot: int = 2000) -> str:
    """O-1/O-2/O-3/O-8/O-9 for one release (one training seed): ``simulate`` on the
    corpus and every arm directory's picks. Returns gzipped JSON, base64."""
    rows = await read_rows(corpus)
    picks: dict[str, dict] = {}
    for d in arm_dirs:
        p, _meta = await _arm_tables(d)
        for v, by_id in p.items():
            picks.setdefault(v, {}).update(by_id)
    picks = _picks_lists(picks)
    variants = ([Variant.from_dict(x) for x in json.loads(variants_json)] if variants_json
                else list(DEFAULT_VARIANTS))
    reps = json.loads(replicates_json) if replicates_json else None
    out = await asyncio.to_thread(simulate, rows, picks, variants, ci, reps, n_boot)
    out["meta"]["variants_in_picks"] = sorted(picks)
    return base64.b64encode(gzip.compress(json.dumps(out, default=float).encode())).decode()
