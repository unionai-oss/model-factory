"""Round 25 recalibration (``scoring.CALIBRATIONS``: ``k8s-2`` -> ``rt-k8sval-3``).

The leaderboard is re-scored from stored exports (``offline_cost``'s bundles: per-pod
distributions and the rules' candidate tables) under both calibrations; this module holds the
pieces ``offline_cost`` does not already have:

- ``JointEmp``: O-12's ``joint-emp`` read-out (``offline_decode``) on the vectorized engine --
  the joint request minimizing the expected cost ratio under the per-axis marginals, each
  truth cell priced by the mean ratio tensor of the validation pods with that label
  (synthetic below ``offline_decode.EMP_MIN``), under a calibration. It keeps only each
  pod's best no-GPU and best GPU request, so the no-GPU threshold is tuned by lookup and the
  [N, 4,896] expected-ratio matrix is never held whole.
- ``probe_reprice``: the C-1a replay's requests re-priced under a calibration, against the
  realized costs ``paper/scripts/sim2real.py analyze`` wrote (``c1a-pods.csv``).
- ``corpus_columns``: the in-cluster reader that answers "does any corpus row carry a
  container cgroup peak?" (the new OOM line's preferred input).
"""

from __future__ import annotations

import json

import numpy as np

import flyte
import flyte.io

from ..bench.common import read_rows
from . import grid, offline_decode as od, scoring
from .envs import allbench_env

N_ACT = grid.N_MEM * grid.N_CPU * grid.N_GPU
_G_OF_ACT = np.tile(np.arange(grid.N_GPU), grid.N_MEM * grid.N_CPU)
_NO = np.flatnonzero(_G_OF_ACT == grid.NO_GPU)
_YES = np.flatnonzero(_G_OF_ACT != grid.NO_GPU)


# ── joint-emp on stored marginals ───────────────────────────────────────


def ratio_tensors(rows: list[dict], calibration: str) -> np.ndarray:
    """``scoring.reward_tensor`` of every row, [n, 17, 16, 18] float32 (fresh dicts: no cache bleed)."""
    return np.stack([scoring.reward_tensor(dict(r), calibration=calibration) for r in rows]).astype(np.float32)


def synthetic_tables(calibration: str) -> tuple[np.ndarray, np.ndarray]:
    """``offline_decode.synthetic_tables`` under a calibration."""
    tc = np.stack([scoring.reward_tensor(od.synthetic_cpu_row(j, k), calibration=calibration).ravel()
                   for j in range(grid.N_MEM) for k in range(grid.N_CPU)])
    tg = np.stack([scoring.reward_tensor(od.synthetic_gpu_row(i), calibration=calibration).ravel()
                   for i in range(grid.N_GPU - 1)])
    return tc, tg


class JointEmp:
    """The ``joint-emp`` decoder's tables under one calibration, from the validation pods."""

    def __init__(self, val_rows: list[dict], calibration: str, min_n: int = od.EMP_MIN):
        self.calibration = calibration
        tc_syn, tg_syn = synthetic_tables(calibration)
        R = ratio_tensors(val_rows, calibration)
        self.tc, self.tg, self.info = od.empirical_tables(R, val_rows, list(range(len(val_rows))), tc_syn, tg_syn, min_n)
        self.tc = self.tc.astype(np.float32)
        self.tg = self.tg.astype(np.float32)

    def best(self, pm: np.ndarray, pc: np.ndarray, pg: np.ndarray, chunk: int = 1024) -> tuple[np.ndarray, ...]:
        """(best action overall, best no-GPU action, best GPU action), flat indices [n] each."""
        n = len(pm)
        a_all, a_no, a_yes = (np.empty(n, dtype=np.int64) for _ in range(3))
        for s in range(0, n, chunk):
            e = slice(s, s + chunk)
            E = od.expected_ratio(pm[e], pc[e], pg[e], self.tc, self.tg, chunk=chunk)
            a_all[e] = np.argmin(E, axis=1)
            a_no[e] = _NO[np.argmin(E[:, _NO], axis=1)]
            a_yes[e] = _YES[np.argmin(E[:, _YES], axis=1)]
        return a_all, a_no, a_yes


def unflat(a: np.ndarray) -> np.ndarray:
    return np.stack(np.unravel_index(np.asarray(a), (grid.N_MEM, grid.N_CPU, grid.N_GPU)), 1)


def joint_picks(best: tuple[np.ndarray, ...], pnone: np.ndarray, theta: float | None) -> np.ndarray:
    """``offline_decode.decode_joint`` from ``JointEmp.best``: no theta -> the overall argmin."""
    a_all, a_no, a_yes = best
    if theta is None:
        return unflat(a_all)
    return unflat(np.where(np.asarray(pnone) >= theta, a_no, a_yes))


# ── the C-1a probe, re-priced ───────────────────────────────────────────

#: The six replayed requests (``bench_all.sim2real.APPROACHES``).
PROBE_APPROACHES = ("rules-sized", "gbt-dist", "pool-jev-pointer", "gate-rl-pointer", "cheapest", "label")


def probe_reprice(rows: dict[str, dict], requests: dict[str, dict], rids: list[str], calibration: str,
                  cg_need: dict[str, float] | None = None) -> dict[str, dict]:
    """{run_id: {approach: (simulated cost / the cheapest request's, cost / the label's, attempts)}}
    for the probe's replayed requests under ``calibration``; ``cg_need`` attaches each row's
    measured cgroup line (``cg_need_mib``)."""
    out = {}
    for rid in rids:
        row = dict(rows[rid])
        row["sharded"] = bool(row.get("sharded"))
        if cg_need and rid in cg_need:
            row["cg_need_mib"] = cg_need[rid]
        mn = scoring.min_cost(row, calibration=calibration)
        base = scoring.oracle_cost(row, calibration)
        rec = {}
        for a in PROBE_APPROACHES:
            m, c, g = (int(x) for x in requests[rid][a])
            o = scoring.cost(row, m, c, g, calibration=calibration)
            rec[a] = (o.cost / mn, o.cost / base, o.attempts)
        rec["_cheapest"] = scoring.cheapest_action(row, calibration=calibration)
        out[rid] = rec
    return out


# ── does any corpus row carry a cgroup peak? (in-cluster) ───────────────

#: Column-name fragments that would name a container memory measurement other than VmHWM.
MEMORY_HINTS = ("cg", "cgroup", "anon", "shmem", "memory.peak", "hwm", "rss", "peak_mem", "mem_peak", "container")


def corpus_columns(rows: list[dict]) -> dict:
    cols: dict[str, int] = {}
    for r in rows:
        for k, v in r.items():
            if v is not None and not (isinstance(v, float) and v != v):
                cols[k] = cols.get(k, 0) + 1
            else:
                cols.setdefault(k, 0)
    hints = {k: n for k, n in cols.items() if any(h in k.lower() for h in MEMORY_HINTS)}
    by = {}
    for r in rows:
        key = f"{r.get('source')}/{r.get('platform') or 'flyte'}"
        by[key] = by.get(key, 0) + 1
    return {"n_rows": len(rows), "columns": cols, "memory_like": hints, "by_source_platform": by}


@allbench_env.task(report=False)
async def recal_corpus_columns(corpora: list[flyte.io.File]) -> str:
    """Every column of each corpus and how many rows fill it; the memory-like ones apart."""
    out = []
    for f in corpora:
        rows = await read_rows(f)
        out.append({"path": f.path, **corpus_columns(rows)})
    return json.dumps(out, default=str)
