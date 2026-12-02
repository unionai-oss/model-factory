"""Round 25, C-1 (``rt-k8sval-3``): the simulator against real pods.

The pure parts of the combined real-pod probe (``k8s_probe.k8sval3`` runs it):

- **Sampling** (``stratum_of``, ``stratified_sample``): evaluation Job pods (seed 1, test
  and unseen, CPU nodes), stratified to over-sample the runs the simulator is least sure
  about -- DuckDB, process pools, mmap'd inputs, boto3-tmpfs staging, and runs whose
  cheapest request throttles them -- with inverse-probability weights per (split,
  stratum), so a sample mean can also be read as a population estimate.
- **The escalation controller** (``next_mem_cell``, ``ladder``): the simulator's x2
  policy (``scoring.mem_attempts``) as a controller that sees only outcomes. Fed the
  simulator's own fit rule it reproduces ``scoring.mem_attempts`` exactly
  (``tests/test_sim2real.py``); in the probe it is fed real pods' outcomes.
- **Pricing** (``price_attempts``): realized attempts priced with ``scoring``'s model.
  The simulator's nominal hour becomes the run's measured wall time at a generous
  request (``wall_ref``): an attempt that succeeds after ``w`` seconds costs
  ``rate x (w / wall_ref + ATTEMPT_OVERHEAD)``, one OOM-killed after ``t`` seconds
  ``rate x (t / wall_ref + ATTEMPT_OVERHEAD)``; then ``OOM_PENALTY`` oracle costs per
  retry and ``DELAY_PENALTY`` oracle costs per nominal hour late, as ``scoring.cost``.
- **Analysis helpers**: realized regret against the cheapest realized request of the
  replayed set, rank correlations, throttle-model fits for ``offline_sim.Variant``.

Pure logic: no flyte.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict

import numpy as np

from ..bench.grid import dollars_per_hr
from . import grid, k8s, scoring

# ── what is replayed ────────────────────────────────────────────────────

#: The approaches C-1a replays (offline_sim's names), plus the label and the cheapest request.
APPROACHES = ("rules-sized", "gbt-dist", "pool-jev-pointer", "gate-rl-pointer", "cheapest", "label")
NAMES = {"rules-sized": "rules-sized", "gbt-dist": "trees", "pool-jev-pointer": "pool x decision",
         "gate-rl-pointer": "gate", "cheapest": "cheapest request", "label": "label request"}
TRAINED = ("gbt-dist", "pool-jev-pointer", "gate-rl-pointer")

#: Strata, in priority order: a row belongs to the first that matches.
STRATA = ("duckdb", "process_pool", "mmap", "boto3-tmpfs", "throttle", "other")


def first_requests(row: dict, picks: dict[str, dict], approaches=APPROACHES) -> dict[str, tuple[int, int, int]]:
    """Each approach's first request for ``row``: the stored pick (``picks[approach][run_id]``),
    the cheapest request (``scoring.cheapest_action``) or the label (``scoring.oracle_action``).
    Approaches without a pick for the row are left out."""
    out = {}
    for a in approaches:
        if a == "cheapest":
            out[a] = tuple(int(x) for x in scoring.cheapest_action(row))
        elif a == "label":
            out[a] = tuple(int(x) for x in scoring.oracle_action(row))
        else:
            p = picks.get(a, {}).get(row["run_id"])
            if p is not None:
                out[a] = (int(p[0]), int(p[1]), int(p[2]))
    return out


def throttled_in_sim(row: dict, reqs: dict[str, tuple[int, int, int]]) -> bool:
    """Some replayed request (or the cheapest) sits below the run's busiest window."""
    need = float(row["need_cores"])
    return any(grid.CPU_GRID[c] < need - 1e-9 for _, c, _ in reqs.values())


def stratum_of(row: dict, reqs: dict[str, tuple[int, int, int]], flyte_row: dict | None = None) -> str:
    fam = row.get("family") or ""
    code = (flyte_row or row).get("task_code") or ""
    if "duckdb" in fam:
        return "duckdb"
    if fam == "process_pool":
        return "process_pool"
    if fam in ("image_batch", "numpy_linalg") and "mmap_mode" in code:
        return "mmap"
    if row.get("staging") == "boto3-tmpfs":
        return "boto3-tmpfs"
    if throttled_in_sim(row, reqs):
        return "throttle"
    return "other"


def stratified_sample(rows: list[dict], strata: list[str], quotas: dict[str, int], seed: int = 0,
                      key=lambda r: r["split"]) -> tuple[list[int], dict[int, float]]:
    """Indices of a sample of ``rows`` with ``quotas[stratum]`` rows per stratum, split
    evenly over ``key`` (the split) where both have enough, and each sampled row's
    inverse-probability weight ``N_cell / n_cell`` per (key, stratum) cell. A stratum
    short of its quota gives the rest to ``other``. Deterministic in ``seed``; at most one
    run per task where the cell allows it (runs of one task share code)."""
    rng = random.Random(seed)
    cells: dict[tuple[str, str], list[int]] = defaultdict(list)
    for i, (r, s) in enumerate(zip(rows, strata)):
        cells[(key(r), s)].append(i)
    keys = sorted({k for k, _ in cells})
    quotas = dict(quotas)
    spill = 0
    for s in STRATA:
        have = sum(len(cells.get((k, s), [])) for k in keys)
        if s != "other" and quotas.get(s, 0) > have:
            spill += quotas[s] - have
            quotas[s] = have
    quotas["other"] = quotas.get("other", 0) + spill
    chosen: list[int] = []
    weights: dict[int, float] = {}
    for s in STRATA:
        q = quotas.get(s, 0)
        if not q:
            continue
        avail = {k: cells.get((k, s), []) for k in keys}
        # split the quota evenly over keys, giving what a short key cannot take to the others
        alloc = {k: 0 for k in keys}
        left = q
        while left > 0:
            open_ = [k for k in keys if alloc[k] < len(avail[k])]
            if not open_:
                break
            for k in open_:
                if left <= 0:
                    break
                alloc[k] += 1
                left -= 1
        for k in keys:
            pool = sorted(avail[k], key=lambda i: rows[i]["run_id"])
            rng.shuffle(pool)
            # one run per task first, then the rest
            seen, first, rest = set(), [], []
            for i in pool:
                t = rows[i].get("task_id")
                (rest if t in seen else first).append(i)
                seen.add(t)
            pick = (first + rest)[: alloc[k]]
            for i in pick:
                weights[i] = len(avail[k]) / max(len(pick), 1)
            chosen += pick
    return sorted(chosen), weights


# ── the escalation controller ───────────────────────────────────────────


def next_mem_cell(mi: int, escalation: str = "x2") -> int | None:
    """The memory cell the controller resubmits at after an OOM at cell ``mi``
    (``scoring.mem_attempts``'s rule): x2 the memory, at least one cell up; None at the top."""
    if mi >= grid.N_MEM - 1:
        return None
    factor = {"x2": 2.0, "x1.5": 1.5, "x4": 4.0}[escalation]
    return max(mi + 1, grid.mem_cell(grid.MEMORY_GRID_MIB[mi] * factor))


def ladder(m: int, fits, max_attempts: int = scoring.MAX_ATTEMPTS, escalation: str = "x2") -> list[tuple[int, bool]]:
    """The controller's attempts from memory cell ``m``: [(cell, ok)], ``fits(cell)`` the
    outcome of a pod at that cell. Stops at the first success, the top cell or the cap."""
    out, mi = [], m
    while mi is not None and len(out) < max_attempts:
        ok = bool(fits(mi))
        out.append((mi, ok))
        if ok:
            break
        mi = next_mem_cell(mi, escalation)
    return out


def next_attempt(attempts: list[tuple[int, bool]], max_attempts: int = scoring.MAX_ATTEMPTS) -> int | None:
    """The cell the controller asks for next given the attempts so far, or None when done."""
    if not attempts:
        raise ValueError("next_attempt: no first attempt")
    mi, ok = attempts[-1]
    if ok or len(attempts) >= max_attempts:
        return None
    return next_mem_cell(mi)


# ── pricing realized attempts ───────────────────────────────────────────


def attempt_rate(m: int, c: int, g: int) -> float:
    """$/h of one attempt at request (m, c, g) on its node, as ``scoring._cpu_task`` prices it."""
    if g != grid.NO_GPU:
        return grid.DEVICES[grid.device_of(g)].price
    return dollars_per_hr(grid.MEMORY_GRID_MIB[m], grid.CPU_GRID[c])


def price_attempts(attempts: list[dict], c: int, g: int, wall_ref_s: float, base: float,
                   clamp: bool = True) -> dict:
    """Realized cost of one approach's attempt sequence.

    ``attempts``: [{"m": cell, "ok": bool, "t_s": seconds the attempt ran (to success or
    to the kill)}], in order. ``base``: the penalty unit (the label's realized raw cost,
    ``realized_base``). The stretch of the successful attempt is ``t_s / wall_ref_s``
    (clamped at >= 1 when ``clamp``: a run cannot finish ahead of its unthrottled self;
    test-retest noise would otherwise price below the oracle). A sequence that runs out of
    attempts is charged no delay (the simulator charges the stretch it would have had)."""
    oh = scoring.ATTEMPT_OVERHEAD
    cost, st = 0.0, 1.0
    for a in attempts:
        h = float(a["t_s"]) / max(wall_ref_s, 1e-9)
        if a["ok"]:
            st = max(h, 1.0) if clamp else h
            cost += attempt_rate(int(a["m"]), c, g) * (st + oh)
        else:
            cost += attempt_rate(int(a["m"]), c, g) * (h + oh)
    n = len(attempts)
    failed = not attempts or not attempts[-1]["ok"]
    cost += scoring.OOM_PENALTY * base * (n - 1) + scoring.DELAY_PENALTY * base * (st - 1.0)
    return {"cost": cost, "attempts": n, "failed": failed, "stretch": st, "first_ok": n == 1 and not failed}


def realized_base(label_attempts: list[dict], c: int, wall_ref_s: float, clamp: bool = True) -> float:
    """The penalty unit: the label request's raw cost (its successful attempt, no penalties),
    as ``scoring.oracle_cost``; NaN when the label never succeeded."""
    ok = [a for a in label_attempts if a["ok"]]
    if not ok:
        return float("nan")
    a = ok[-1]
    h = float(a["t_s"]) / max(wall_ref_s, 1e-9)
    st = max(h, 1.0) if clamp else h
    return attempt_rate(int(a["m"]), c, grid.NO_GPU) * (st + scoring.ATTEMPT_OVERHEAD)


def sim_record(row: dict, action: tuple[int, int, int]) -> dict:
    """The simulator's view of one request: cost, attempts, stretch and the memory ladder."""
    m, c, g = action
    o = scoring.cost(row, m, c, g)
    return {"cost": o.cost, "attempts": o.attempts, "failed": o.failed, "stretch": o.slowdown,
            "ladder": [list(x) for x in scoring.mem_attempts(row, m)] if row["source"] != "gpu" else []}


# ── outcomes of measured containers ─────────────────────────────────────

_APP_OOM = ("MemoryError", "Out of Memory", "OutOfMemory", "std::bad_alloc", "Cannot allocate memory",
            "out of memory")


def classify(res: dict) -> str:
    """ok | oom (killed in the job) | stage-oom (killed while staging inputs) | app-oom
    (the process raised an out-of-memory error) | error | lost (no result)."""
    st = res.get("status")
    if st == "done":
        if res.get("rc") == 0:
            return "ok"
        err = res.get("stderr") or ""
        if any(s in err for s in _APP_OOM):
            return "app-oom"
        if res.get("rc") in (-9, 137):
            return "oom"
        return "error"
    if st == "killed":
        return "stage-oom" if res.get("phase") == "stage" else "oom"
    return "lost"


def is_mem_failure(outcome: str) -> bool:
    return outcome in ("oom", "stage-oom", "app-oom")


# ── analysis helpers ────────────────────────────────────────────────────


def rankdata(x) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(len(x), dtype=float)
    # average ties
    vals = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and vals[j + 1] == vals[i]:
            j += 1
        if j > i:
            ranks[order[i: j + 1]] = (i + j) / 2.0
        i = j + 1
    return ranks


def spearman(a, b) -> float:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return float("nan")
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    return float(np.corrcoef(ra, rb)[0, 1])


def fit_throttle(pred: np.ndarray, meas: np.ndarray, below: np.ndarray) -> dict:
    """Fits of the two throttle knobs ``offline_sim.Variant`` has, to measured stretch:

    - ``throttle_excess`` k: measured - 1 = k (predicted - 1), every limit (least squares
      through the origin on the excess);
    - ``throttle_mult`` k: measured = k x predicted where the limit is below the busiest
      window (``below``), unchanged elsewhere (median of the ratio on the below rows).
    """
    pred, meas, below = np.asarray(pred, float), np.asarray(meas, float), np.asarray(below, bool)
    ok = np.isfinite(pred) & np.isfinite(meas)
    ex_p, ex_m = pred[ok] - 1.0, meas[ok] - 1.0
    k_ex = float((ex_p * ex_m).sum() / max((ex_p * ex_p).sum(), 1e-12))
    b = ok & below
    k_mult = float(np.median(meas[b] / pred[b])) if b.any() else float("nan")

    def err(p):
        return float(np.median(np.abs(np.log(np.maximum(meas[ok], 1e-9) / np.maximum(p, 1e-9)))))

    p_ex = 1.0 + k_ex * (pred[ok] - 1.0)
    p_mult = np.where(below[ok], pred[ok] * (k_mult if np.isfinite(k_mult) else 1.0), pred[ok])
    return {"throttle_excess": k_ex, "throttle_mult": k_mult, "n": int(ok.sum()), "n_below": int(b.sum()),
            "mdae_log_default": err(pred[ok]), "mdae_log_excess": err(p_ex), "mdae_log_mult": err(p_mult)}


def cpu_label_from_series(series: list[float], source: str, wall_s: float, cpu_s: float) -> float:
    """A replicate's CPU need, as the corpus labels it: the busiest 15 s window of the 1 s
    series (RightSizeCPU) or the mean cores (RightSizeMem)."""
    from ..bench_cpu.grid import peak_window

    if source == "cpu" and series:
        return float(peak_window(series))
    return float(cpu_s / max(wall_s, 1e-9))


def replicate_row(row: dict, rep: dict) -> dict:
    """``row`` with its memory and CPU need replaced by one real-pod re-measure's (``rep``:
    ``own_hwm_mib`` of the job, ``tmpfs_mib`` staged, ``series`` 1 s cores, ``wall_s``,
    ``cpu_s``): the twin's accounting (``k8s.need_from_peak``) applied to the replicate."""
    out = {k: v for k, v in row.items() if not k.startswith("_")}
    need = k8s.need_from_peak(float(rep["own_hwm_mib"]) + float(rep.get("tmpfs_mib") or 0.0), "k8s")
    out["need_mib"] = need
    out["label_mem"] = grid.mem_cell(need)
    cores = cpu_label_from_series(rep.get("series") or [], row["source"], float(rep["wall_s"]), float(rep["cpu_s"]))
    out["need_cores"] = cores
    out["label_cpu"] = grid.cpu_cell(cores)
    if row["source"] == "cpu" and rep.get("series"):
        out["cpu_series_json"] = json.dumps(rep["series"])
        out["mean_cores"] = float(np.mean(rep["series"]))
    else:
        out["mean_cores"] = cores
    return out
