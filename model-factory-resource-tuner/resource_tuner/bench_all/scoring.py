"""One cost model for the joint request: dollars to get a run to SUCCEEDED.

Each axis fails the way it fails on its own bench, all in one simulation:

- **memory** below the need: OOM-killed after ``t_peak_frac`` of the run,
  retried at double the memory (RightSizeMem's ``simulate_run``);
- **CPU** below the need: the run is throttled and finishes late -- each
  second at u cores takes max(1, u / limit) seconds, replayed against the
  measured per-second series where there is one (RightSizeCPU), or against
  the mean where there is not (RightSizeMem rows);
- **GPU** too small: a CUDA OOM after ``t_peak_frac``, retried on the next
  device up (RightSizeGPU's ``simulate``); **no GPU for a GPU task**: it
  fails at start (no CUDA device) and the platform retries it on a T4;
  **a GPU for a CPU task**: it runs, on a GPU node, at the GPU node's price.

A pod is priced by its dominant share of an m6i.xlarge (RightSizeMem's
"packed" model); a pod with a GPU at the GPU instance's on-demand price
(host memory and cores come with it). Every retry adds ``OOM_PENALTY`` x
the oracle's cost (the delay), and every hour late ``DELAY_PENALTY`` x the
oracle's hourly price, as on the benches.

The **oracle** asks for each measured axis's label cell (and no GPU for a
CPU task). ``regret`` is per run: cost / oracle cost - 1, averaged over
runs -- every run counts once, whether it costs $0.01 or $2 -- and the RL
arm's reward is exactly its negative.

Pure logic: no flyte, no torch.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import numpy as np

from ..bench.grid import LABEL_HEADROOM, dollars_per_hr
from ..bench_cpu.grid import within_margin as cpu_within_margin
from ..bench_cpu.scoring import throttled_seconds
from ..bench_gpu import grid as gpu_grid
from ..bench_gpu import scoring as gpu_scoring
from . import grid
from .k8s import FLYTE_RUNTIME_MIB

ATTEMPT_OVERHEAD = 0.02  # task-hours per attempt: pull, start, read inputs
OOM_PENALTY = 1.0
DELAY_PENALTY = 1.0
MAX_ATTEMPTS = 8
#: A GPU task scheduled without a GPU dies at CUDA init.
NO_GPU_FAIL_HOURS = 0.05
#: Regret ratios are capped here for the RL reward (a GPU asked for a 0.25-core
#: task is ~50x the oracle; the cap keeps one such run from swamping a batch).
REWARD_CAP = 20.0


@dataclass
class Outcome:
    cost: float  # dollars, all attempts, penalties included
    attempts: int
    first_ok: bool  # the first attempt succeeded (no OOM, no CUDA OOM, no missing GPU)
    failed: bool  # ran out of attempts
    slowdown: float  # throttled hours / nominal hours, >= 1


def _series(row: dict) -> np.ndarray:
    s = row.get("_series")
    if s is None:
        s = np.array(json.loads(row.get("cpu_series_json") or "[]"), dtype=float)
        row["_series"] = s
    return s


#: Versioned calibrations of the cost model (round 25). Every function below that takes
#: ``calibration`` defaults to ``"k8s-2"``, the model every result through round 25's
#: offline items used (byte-identical to before the switch existed).
#:
#: - ``k8s-2``: a CPU task OOMs below ``need_mib`` (the measured peak x LABEL_HEADROOM), and a
#:   CPU limit stretches the run by the 1 s fluid model (``bench_cpu.scoring.throttled_seconds``).
#: - ``rt-k8sval-3``: refit on the round-25 real-pod probe (C-1, run rt-k8sval-3-main-2;
#:   ``research_log/2026-12-02-round-25-c1-probe.md``, "Recalibration proposal").
#:
#:   * The OOM line is the container's cgroup anon+shmem peak x 1.05 (the whole pool's for a
#:     process pool), read from the row's ``cg_need_mib`` where it has one, else
#:     ``need_mib / FAIL_DIV`` (C-1b: 80% accurate one and two cells below the label, against
#:     72% at ``need_mib``; the cgroup line is 93% accurate at x1.05, 96% at the raw peak). No
#:     corpus row carries ``cg_need_mib`` (the corpora record VmHWM, not the cgroup), so on the
#:     benchmark the line is ``need_mib / 1.06`` everywhere.
#:   * The throttle excess is scaled per corpus: ``stretch = 1 + k (fluid - 1)``, k =
#:     ``THROTTLE_K[source]`` (C-1c fits: 1.56 RightSizeCPU, 1.10 RightSizeMem; median
#:     |log error| 0.090 / 0.119 against 0.125 for the fluid model). GPU tasks are unchanged.
#:
#:   The label (the oracle request) is unchanged: it is ``need_mib``'s cell, which fits under
#:   both lines unless a row's cgroup line lies above its label (process pools).
CALIBRATIONS = ("k8s-2", "rt-k8sval-3")
DEFAULT_CALIBRATION = "k8s-2"
#: rt-k8sval-3: the OOM line on rows without a cgroup peak, ``need_mib / FAIL_DIV``.
FAIL_DIV = 1.06
#: rt-k8sval-3: the cgroup line's headroom over the container's anon+shmem peak.
CG_HEADROOM = 1.05
#: rt-k8sval-3: the throttle excess multiplier per corpus (``row["source"]``).
THROTTLE_K = {"cpu": 1.56, "mem": 1.10}


def _check_cal(calibration: str) -> None:
    if calibration not in CALIBRATIONS:
        raise ValueError(f"calibration {calibration!r} not in {CALIBRATIONS}")


def _ckey(key: str, calibration: str) -> str:
    """A per-row cache key: the default calibration keeps the historical key."""
    return key if calibration == DEFAULT_CALIBRATION else f"{key}@{calibration}"


def fail_line_mib(row: dict, calibration: str = DEFAULT_CALIBRATION) -> float:
    """The memory below which a CPU task's container is OOM-killed under ``calibration``."""
    _check_cal(calibration)
    need = float(row["need_mib"])
    if calibration == "k8s-2":
        return need
    cg = row.get("cg_need_mib")
    if cg is not None and math.isfinite(float(cg)) and float(cg) > 0:
        return float(cg)
    return need / FAIL_DIV


def throttle_k(row: dict, calibration: str = DEFAULT_CALIBRATION) -> float:
    """The throttle excess multiplier of ``row`` under ``calibration`` (1 under k8s-2)."""
    _check_cal(calibration)
    if calibration == "k8s-2":
        return 1.0
    return THROTTLE_K.get(row.get("source"), 1.0)


def stretch(row: dict, cores: float, calibration: str = DEFAULT_CALIBRATION) -> float:
    """Hours the run takes per nominal hour under a CPU limit of `cores`."""
    s = _series(row)
    if len(s):
        st = throttled_seconds(s, cores) / len(s)
    else:
        st = max(1.0, max(float(row["mean_cores"]), 0.05) / cores)
    if calibration == DEFAULT_CALIBRATION:
        return st
    return 1.0 + throttle_k(row, calibration) * (st - 1.0)


#: How the platform (or a person) resubmits a request that failed (round 25, F-9).
#:
#: - ``x2`` (the default, every result through round 24): a memory OOM retries at double the
#:   memory, a CUDA OOM on the next GPU shape up, and a GPU task given no GPU on a T4.
#: - ``x1.5`` / ``x4``: memory retries at 1.5x / 4x. The GPU ladder's steps are already
#:   1.4-2x apart, so ``x1.5`` climbs it one shape at a time like ``x2``; ``x4`` climbs two.
#: - ``human``: no controller. The Job fails once; someone notices and resubmits it at
#:   the label (the measured need), after ``HUMAN_DELAY`` oracle costs of delay.
#: - ``same``: the Job is resubmitted unchanged once (a retry policy, not a resizer).
ESCALATIONS = ("x2", "x1.5", "x4", "human", "same")
_MEM_FACTOR = {"x2": 2.0, "x1.5": 1.5, "x4": 4.0}
_GPU_STEPS = {"x2": 1, "x1.5": 1, "x4": 2}
#: ``human``: the resubmission's delay, in oracle costs (on top of OOM_PENALTY per retry):
#: about two nominal task-hours for a failed Job to be noticed, diagnosed and resized.
HUMAN_DELAY = 2.0


def _max_attempts(escalation: str, gpu: bool) -> int:
    if escalation in ("human", "same"):
        return 2
    if escalation == "x2":
        return gpu_scoring.MAX_ATTEMPTS if gpu else MAX_ATTEMPTS
    return gpu_scoring.MAX_ATTEMPTS if gpu else grid.N_MEM  # enough to reach the ladder's top


def _check(escalation: str) -> None:
    if escalation not in ESCALATIONS:
        raise ValueError(f"escalation {escalation!r} not in {ESCALATIONS}")


def mem_attempts(row: dict, m: int, escalation: str = "x2",
                 calibration: str = DEFAULT_CALIBRATION) -> list[tuple[int, bool]]:
    """A CPU task's attempts from memory cell `m`: [(memory cell, fits)], the last one
    the success (or the attempt that ran out of retries). A cell fits at or above
    ``fail_line_mib(row, calibration)``."""
    _check(escalation)
    need = fail_line_mib(row, calibration)
    out, mi = [], m
    while len(out) < _max_attempts(escalation, False):
        mem = grid.MEMORY_GRID_MIB[mi]
        ok = mem >= need
        out.append((mi, ok))
        if ok:
            break
        if escalation == "same":
            continue
        if escalation == "human":
            mi = int(row["label_mem"])
            continue
        if mi == grid.N_MEM - 1:
            break
        mi = max(mi + 1, grid.mem_cell(mem * _MEM_FACTOR[escalation]))
    return out


def gpu_attempts(row: dict, g: int, escalation: str = "x2") -> list[tuple[int | None, bool]]:
    """A GPU task's attempts from gpu cell `g`: [(device index or None for no GPU, ok)]."""
    _check(escalation)
    peak = float(row["peak_gpu_gib"])
    sharded, imb = gpu_scoring.run_fit(row)
    out: list[tuple[int | None, bool]] = []
    if g == grid.NO_GPU:
        out.append((None, False))
        if escalation == "same":  # resubmitted without a GPU again
            return out + [(None, False)]
        g = int(row["label_gpu"]) if escalation == "human" else 1  # the platform's retry: a T4
        n_max = 1 if escalation == "human" else _max_attempts(escalation, True)
    else:
        n_max = _max_attempts(escalation, True)
    dev = grid.device_of(g)
    n = 0
    while dev is not None and n < n_max:
        n += 1
        ok = gpu_grid.fits(dev, peak, sharded, imb)
        out.append((dev, ok))
        if ok:
            break
        if escalation == "same":
            continue
        if escalation == "human":
            dev = grid.device_of(int(row["label_gpu"]))
            continue
        for _ in range(_GPU_STEPS[escalation]):
            nxt = gpu_grid.next_device_up(dev)
            if nxt is None:
                break
            dev = nxt
        else:
            continue
        if dev == out[-1][0]:  # already at the top
            break
    return out


def _cpu_task(row: dict, m: int, c: int, g: int, escalation: str = "x2",
              calibration: str = DEFAULT_CALIBRATION) -> tuple[float, int, bool, float]:
    cores = grid.CPU_GRID[c]
    st = stretch(row, cores, calibration)
    gpu_price = grid.DEVICES[grid.device_of(g)].price if g != grid.NO_GPU else None
    tpf = float(row["t_peak_frac"])
    cost = 0.0
    tries = mem_attempts(row, m, escalation, calibration)
    for mi, ok in tries:
        mem = grid.MEMORY_GRID_MIB[mi]
        rate = gpu_price if gpu_price is not None else dollars_per_hr(mem, cores)
        if ok:
            return cost + rate * (st + ATTEMPT_OVERHEAD), len(tries), False, st
        cost += rate * (st * max(tpf, 0.05) + ATTEMPT_OVERHEAD)
    return cost, len(tries), True, st


def _gpu_task(row: dict, m: int, c: int, g: int, escalation: str = "x2",
              calibration: str = DEFAULT_CALIBRATION) -> tuple[float, int, bool, float]:
    """A GPU task's cost (the same under every calibration: C-1 measured CPU nodes only)."""
    tpf = float(row["t_peak_frac"])
    cost, c2 = 0.0, 0.0
    tries = gpu_attempts(row, g, escalation)
    for dev, ok in tries:
        if dev is None:
            cost += dollars_per_hr(grid.MEMORY_GRID_MIB[m], grid.CPU_GRID[c]) * NO_GPU_FAIL_HOURS
            continue
        price = grid.DEVICES[dev].price
        if ok:  # the same arithmetic, in the same order, as bench_gpu.scoring.simulate
            return cost + (c2 + price * (1 + gpu_scoring.ATTEMPT_OVERHEAD)), len(tries), False, 1.0
        c2 += price * (max(tpf, 0.02) + gpu_scoring.ATTEMPT_OVERHEAD)
    return cost + c2, len(tries), True, 1.0


def raw_cost(row: dict, m: int, c: int, g: int, escalation: str = "x2",
             calibration: str = DEFAULT_CALIBRATION) -> Outcome:
    _check_cal(calibration)
    fn = _gpu_task if row["source"] == "gpu" else _cpu_task
    cost, attempts, failed, st = fn(row, m, c, g, escalation, calibration)
    return Outcome(cost, attempts, attempts == 1 and not failed, failed, st)


def oracle_action(row: dict) -> tuple[int, int, int]:
    if row["source"] == "gpu":
        return 0, 0, int(row["label_gpu"])
    return int(row["label_mem"]), int(row["label_cpu"]), grid.NO_GPU


def oracle_cost(row: dict, calibration: str = DEFAULT_CALIBRATION) -> float:
    """The label request's cost (the penalties' unit), under ``calibration``."""
    key = _ckey("_oracle", calibration)
    oc = row.get(key)
    if oc is None:
        oc = raw_cost(row, *oracle_action(row), calibration=calibration).cost
        row[key] = oc
    return oc


def candidate_actions(row: dict) -> list[tuple[int, int, int]]:
    """The requests the cheapest-request oracle searches: every memory x CPU cell
    with no GPU for a CPU task (a GPU node's host memory and cores are not
    modelled, so a GPU is never the right answer for one), and every GPU cell for
    a GPU task (whose memory and CPU come with the instance)."""
    if row["source"] == "gpu":
        return [(0, 0, g) for g in range(grid.N_GPU)]
    return [(m, c, grid.NO_GPU) for m in range(grid.N_MEM) for c in range(grid.N_CPU)]


def cheapest_action(row: dict, escalation: str = "x2",
                    calibration: str = DEFAULT_CALIBRATION) -> tuple[int, int, int]:
    """The request with the lowest ``cost`` (penalties included): round 24's oracle.

    The label is the smallest cell that fits; it is not always the cheapest
    request, because one CPU cell below the busiest window only throttles that
    window. Ties go to the smaller request (memory first, then CPU, then GPU;
    through round 24 they went to the larger, which over-asked the free axis)."""
    key = _ckey("_cheapest" if escalation == "x2" else f"_cheapest:{escalation}", calibration)
    a = row.get(key)
    if a is None:
        best = None
        for act in candidate_actions(row):
            v = cost(row, *act, escalation=escalation, calibration=calibration).cost
            if best is None or v < best[0] - 1e-12 or (abs(v - best[0]) <= 1e-12 and act < best[1]):
                best = (v, act)
        a = row[key] = best[1]
    return a


def min_cost(row: dict, escalation: str = "x2", calibration: str = DEFAULT_CALIBRATION) -> float:
    return cost(row, *cheapest_action(row, escalation, calibration), escalation=escalation,
                calibration=calibration).cost


def cost(row: dict, m: int, c: int, g: int, escalation: str = "x2",
         calibration: str = DEFAULT_CALIBRATION) -> Outcome:
    """The run's cost with the delay penalties: OOM_PENALTY x oracle per
    retry, DELAY_PENALTY x the oracle's hourly price per hour late, and under
    ``human`` escalation HUMAN_DELAY x oracle for the resubmission. The oracle
    (the label's cost) is the same under every escalation: the label fits.
    ``calibration``: the OOM line and the throttle model (``CALIBRATIONS``)."""
    o = raw_cost(row, m, c, g, escalation, calibration)
    base = oracle_cost(row, calibration)
    o.cost += OOM_PENALTY * base * (o.attempts - 1) + DELAY_PENALTY * base * (o.slowdown - 1.0)
    if escalation == "human" and o.attempts > 1:
        o.cost += HUMAN_DELAY * base
    return o


# ── every request at once, and what monitoring sees (round 25) ──────────

_RATE: np.ndarray | None = None


def _cpu_node_rates() -> np.ndarray:
    """dollars_per_hr for every [memory cell, CPU cell]."""
    global _RATE
    if _RATE is None:
        _RATE = np.array([[dollars_per_hr(mem, cores) for cores in grid.CPU_GRID] for mem in grid.MEMORY_GRID_MIB])
    return _RATE


def reward_tensor(row: dict, escalation: str = "x2", calibration: str = DEFAULT_CALIBRATION) -> np.ndarray:
    """cost / the cheapest request's cost (``min_cost``) for every request, shape
    [N_MEM, N_CPU, N_GPU] = [17, 16, 18]: ``cost(row, m, c, g).cost / min_cost(row)``,
    computed per memory cell (CPU task) or per GPU cell (GPU task) and broadcast
    over the other axes. Below 1 only where a request the cheapest-request oracle
    does not search (a GPU for a CPU task) is cheaper."""
    _check_cal(calibration)
    base = oracle_cost(row, calibration)
    rates = _cpu_node_rates()
    out = np.empty((grid.N_MEM, grid.N_CPU, grid.N_GPU))
    if row["source"] == "gpu":
        tpf = float(row["t_peak_frac"])
        for g in range(grid.N_GPU):
            tries = gpu_attempts(row, g, escalation)
            pre, c2, done = 0.0, 0.0, None
            for dev, ok in tries:
                if dev is None:
                    pre = pre + rates * NO_GPU_FAIL_HOURS  # [mem, cpu]: the failed start's node
                    continue
                price = grid.DEVICES[dev].price
                if ok:
                    done = c2 + price * (1 + gpu_scoring.ATTEMPT_OVERHEAD)
                    break
                c2 += price * (max(tpf, 0.02) + gpu_scoring.ATTEMPT_OVERHEAD)
            v = pre + (c2 if done is None else done) + OOM_PENALTY * base * (len(tries) - 1)
            if escalation == "human" and len(tries) > 1:
                v = v + HUMAN_DELAY * base
            out[:, :, g] = v
    else:
        tpf = max(float(row["t_peak_frac"]), 0.05)
        st = np.array([stretch(row, cores, calibration) for cores in grid.CPU_GRID])[:, None]  # [cpu, 1]
        gpu_prices = np.array([grid.DEVICES[grid.device_of(g)].price for g in range(1, grid.N_GPU)])
        for m in range(grid.N_MEM):
            tries = mem_attempts(row, m, escalation, calibration)
            cost_ = np.zeros((grid.N_CPU, grid.N_GPU))
            for mi, ok in tries:
                rate = np.empty((grid.N_CPU, grid.N_GPU))
                rate[:, 0] = rates[mi]
                rate[:, 1:] = gpu_prices
                if ok:
                    cost_ = cost_ + rate * (st + ATTEMPT_OVERHEAD)
                    break
                cost_ = cost_ + rate * (st * tpf + ATTEMPT_OVERHEAD)
            v = cost_ + OOM_PENALTY * base * (len(tries) - 1) + DELAY_PENALTY * base * (st - 1.0)
            if escalation == "human" and len(tries) > 1:
                v = v + HUMAN_DELAY * base
            out[m] = v
    return out / max(min_cost(row, escalation, calibration), 1e-9)


def observe(row: dict, action: tuple[int, int, int], escalation: str = "x2",
            calibration: str = DEFAULT_CALIBRATION) -> dict:
    """What monitoring would record had the run been submitted at ``action``, attempt by
    attempt, in the order ``cost`` charges them (``len(attempts) == cost(...).attempts``):

    - a memory OOM records only that the container was killed at its limit
      (``oom_at_mib``), not the need;
    - a CUDA OOM records the device's capacity (``oom_at_gib``), not the peak;
      a GPU task given no GPU records ``no_gpu``;
    - the attempt that succeeds records the peak, and the CPU it could use:
      the per-second series capped at the limit (``cpu_series``), its mean and
      busiest window capped likewise, and the throttled wall time.

    ``oom`` is whether the first attempt failed, ``failed`` whether every one did.
    ``calibration`` moves the OOM line and the throttled wall time (``CALIBRATIONS``).
    """
    _check_cal(calibration)
    m, c, g = (int(x) for x in action)
    out: list[dict] = []
    record: dict | None = None
    if row["source"] == "gpu":
        for dev, ok in gpu_attempts(row, g, escalation):
            if dev is None:
                out.append({"gpu": None, "outcome": "no_gpu"})
                continue
            d = grid.DEVICES[dev]
            if ok:
                out.append({"gpu": d.name, "outcome": "ok"})
                record = {"peak_gpu_mib": float(row["peak_gpu_gib"]) * 1024, "measured_on": d.name}
            else:
                out.append({"gpu": d.name, "outcome": "cuda_oom", "oom_at_gib": d.capacity_gib})
    else:
        cores = grid.CPU_GRID[c]
        dev_name = None if g == grid.NO_GPU else grid.DEVICES[grid.device_of(g)].name
        for mi, ok in mem_attempts(row, m, escalation, calibration):
            mem = grid.MEMORY_GRID_MIB[mi]
            att = {"memory_mib": mem, "cores": cores, "gpu": dev_name, "outcome": "ok" if ok else "oom"}
            if not ok:
                att["oom_at_mib"] = mem
            out.append(att)
        if out[-1]["outcome"] == "ok":
            need = float(row["need_mib"])
            k8s_row = (row.get("platform") or "flyte") == "k8s"
            peak = need / LABEL_HEADROOM if k8s_row else need / LABEL_HEADROOM - FLYTE_RUNTIME_MIB
            s = _series(row)
            record = {"peak_mem_mib": peak, "peak_cores": min(float(row["need_cores"]), cores),
                      "mean_cores": float(np.minimum(s, cores).mean()) if len(s) else min(float(row["mean_cores"]), cores),
                      "throttled": float(row["need_cores"]) > cores + 1e-9,
                      "wall_s": float(row.get("wall_s") or 0.0) * stretch(row, cores, calibration)}
            if len(s):
                record["cpu_series"] = np.minimum(s, cores).tolist()
    return {"attempts": out, "oom": out[0]["outcome"] != "ok", "failed": out[-1]["outcome"] != "ok",
            "record": record}


def ratio(row: dict, m: int, c: int, g: int) -> float:
    return cost(row, m, c, g).cost / max(oracle_cost(row), 1e-9)


def reward(row: dict, m: int, c: int, g: int) -> float:
    """The RL arm's reward: minus the run's regret ratio (capped)."""
    return -min(ratio(row, m, c, g), REWARD_CAP)


# ── per-axis accuracy, as each bench defines it ─────────────────────────


def mem_right(row: dict, m: int) -> bool:
    """Fits, and at most one ladder step above the cheapest cell that fits."""
    return 0 <= m - int(row["label_mem"]) <= 1


def cpu_right(row: dict, c: int) -> bool:
    return cpu_within_margin(grid.CPU_GRID[c], float(row["need_cores"]))


def gpu_right(row: dict, g: int) -> bool:
    """CPU task: no GPU. GPU task: the device the oracle lands on."""
    if row["source"] != "gpu":
        return g == grid.NO_GPU
    return g != grid.NO_GPU and grid.device_of(g) == grid.device_of(int(row["label_gpu"]))


def score(rows: list[dict], preds: dict[str, dict], oracle: str = "label", escalation: str = "x2",
          calibration: str = DEFAULT_CALIBRATION) -> dict:
    """`preds[run_id]` = {"mem_idx", "cpu_idx", "gpu_idx"}. ``oracle``: ``"label"``
    (the stations' scorecards) or ``"cheapest"`` (the paper's regret, round 24).
    ``escalation``: how a failed request is resubmitted (``ESCALATIONS``).
    ``calibration``: the cost model's OOM line and throttle model (``CALIBRATIONS``)."""
    _check_cal(calibration)

    def denom(r):
        return min_cost(r, escalation, calibration) if oracle == "cheapest" else oracle_cost(r, calibration)
    ratios, costs, ocosts, first, fails = [], [], [], [], []
    m_ok, c_ok, g_ok, all_ok, need_gpu_ok, gpu_waste = [], [], [], [], [], []
    missing = 0
    for r in rows:
        p = preds.get(r["run_id"])
        if p is None:
            missing += 1
            continue
        m, c, g = int(p["mem_idx"]), int(p["cpu_idx"]), int(p["gpu_idx"])
        o = cost(r, m, c, g, escalation, calibration)
        oc = denom(r)
        ratios.append(o.cost / max(oc, 1e-9)), costs.append(o.cost), ocosts.append(oc)
        first.append(o.first_ok), fails.append(o.failed)
        gr = gpu_right(r, g)
        g_ok.append(gr)
        need_gpu_ok.append((g != grid.NO_GPU) == (r["source"] == "gpu"))
        if r["source"] == "gpu":
            all_ok.append(gr)
        else:
            mr, cr = mem_right(r, m), cpu_right(r, c)
            m_ok.append(mr), c_ok.append(cr)
            all_ok.append(mr and cr and gr)
            gpu_waste.append(g != grid.NO_GPU)
    n = len(ratios)
    if not n:
        return {"n": 0, "missing": missing}
    lr = np.log(np.maximum(np.array(ratios), 1e-9))

    def mean(v):
        return float(np.mean(v)) if v else float("nan")

    return {
        "n": n, "missing": missing,
        "regret": float(np.mean(ratios)) - 1.0,
        "geo_regret": float(math.exp(lr.mean())) - 1.0,
        "dollar_regret": float(np.sum(costs) / np.sum(ocosts)) - 1.0,
        "cost_per_1k_runs": 1000 * float(np.mean(costs)),
        "oracle_cost_per_1k_runs": 1000 * float(np.mean(ocosts)),
        "first_attempt_ok": mean(first),
        "fail_rate": mean(fails),
        "all_right": mean(all_ok),
        "mem_right": mean(m_ok),
        "cpu_right": mean(c_ok),
        "gpu_right": mean(g_ok),
        "needs_gpu_right": mean(need_gpu_ok),
        "gpu_for_cpu_task": mean(gpu_waste),
    }


def paired(rows: list[dict], preds: dict[str, dict]) -> dict:
    """Flyte run vs its K8s twin, same workload: does the request move the way
    the need moved? ``mem_shift_direction`` counts every CPU-node pair (both
    unchanged counts as right); ``moved_direction`` only the pairs whose label moved. On memory (CPU-node runs): the twin's label cell minus the
    Flyte run's, against the arm's pick on the twin minus its pick on the run."""
    by_id = {r["run_id"]: r for r in rows}
    same_dir, exact, both_right, gap, moved, kept = [], [], [], [], [], []
    for t in rows:
        f = by_id.get(t.get("twin_of") or "")
        if f is None or t["run_id"] not in preds or f["run_id"] not in preds:
            continue
        pt, pf = preds[t["run_id"]], preds[f["run_id"]]
        gap.append(ratio(t, int(pt["mem_idx"]), int(pt["cpu_idx"]), int(pt["gpu_idx"]))
                   - ratio(f, int(pf["mem_idx"]), int(pf["cpu_idx"]), int(pf["gpu_idx"])))
        if t["source"] == "gpu":
            continue
        dl = int(t["label_mem"]) - int(f["label_mem"])
        dp = int(pt["mem_idx"]) - int(pf["mem_idx"])
        same_dir.append(np.sign(dl) == np.sign(dp))
        exact.append(dl == dp)
        (moved if dl else kept).append(np.sign(dl) == np.sign(dp))
        both_right.append(mem_right(t, int(pt["mem_idx"])) and mem_right(f, int(pf["mem_idx"])))
    if not gap:
        return {"n": 0}
    return {"n": len(gap), "regret_gap": float(np.mean(gap)), "mem_shift_direction": float(np.mean(same_dir)),
            "mem_shift_exact": float(np.mean(exact)), "mem_both_right": float(np.mean(both_right)),
            # split by whether the label moved (round 22, after review): an arm that ignores
            # the platform scores mem_shift_direction = the unmoved share, and 0 on moved pairs
            "label_moved": len(moved) / max(len(same_dir), 1),
            "moved_direction": float(np.mean(moved)) if moved else float("nan"),
            "unmoved_kept": float(np.mean(kept)) if kept else float("nan")}


def score_slices(rows: list[dict], preds: dict[str, dict]) -> dict[str, dict]:
    out = {"all": score(rows, preds)}
    platforms = sorted({r.get("platform") or "flyte" for r in rows})
    for split in ("val", "test", "ood"):
        sub = [r for r in rows if r["split"] == split]
        out[f"split={split}"] = score(sub, preds)
        for src in ("mem", "cpu", "gpu"):
            out[f"{split}/source={src}"] = score([r for r in sub if r["source"] == src], preds)
        if len(platforms) > 1:  # round 22: Flyte rows and their K8s twins
            for p in platforms:
                mine = [r for r in sub if (r.get("platform") or "flyte") == p]
                out[f"{split}/platform={p}"] = score(mine, preds)
                for src in ("mem", "cpu", "gpu"):
                    out[f"{split}/platform={p}/source={src}"] = score([r for r in mine if r["source"] == src], preds)
            out[f"{split}/pairs"] = paired(sub, preds)
            for st in sorted({r.get("staging") for r in sub if r.get("staging")}):
                out[f"{split}/staging={st}"] = score([r for r in sub if r.get("staging") == st and r["source"] != "gpu"],
                                                     preds)
    test = [r for r in rows if r["split"] == "test"]
    for cold in (True, False):
        out[f"test/cold={cold}"] = score([r for r in test if (r["n_history"] == 0) == cold], preds)
    return out


# ── decoding a distribution per axis ────────────────────────────────────


def decode(row_source_probs: tuple, gpu_threshold: float, cpu_decode, mem_decode, gpu_decode) -> tuple[int, int, int]:
    """(P(mem), P(cpu), P(gpu incl. none)) -> one joint request.

    No GPU when P(none) >= `gpu_threshold` (tuned on val: a missing GPU costs
    a failed start; a needless one costs the GPU's price for the whole run).
    Otherwise the GPU cell decoded from P(gpu | some GPU), and memory / CPU
    by their bench's decoders (they are unused on a GPU node, but cost
    nothing to answer)."""
    pm, pc, pg = (np.asarray(x, dtype=float) for x in row_source_probs)
    m, c = mem_decode(pm), cpu_decode(pc)
    if pg[grid.NO_GPU] >= gpu_threshold:
        return m, c, grid.NO_GPU
    rest = pg[1:] / max(pg[1:].sum(), 1e-12)
    return m, c, 1 + gpu_decode(rest)
