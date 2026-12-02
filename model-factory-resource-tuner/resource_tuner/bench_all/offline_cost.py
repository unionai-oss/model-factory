"""Round 25, offline cost-model analyses (O-13, O-14, O-15, O-16, O-19).

The benchmark's numbers come from one cost model (``scoring.cost``) with constants nobody
varied. This module re-prices every (row, request) under a ``Setting`` of those constants,
fast enough to sweep a few hundred settings over the 28k evaluated pods:

- ``Engine``: the cost of every request on every row under a ``Setting`` -- OOM and delay
  penalties, attempt overhead, the CPU node's shape and price, the escalation policy
  (``scoring.ESCALATIONS``), the memory headroom in the label, a throttle inflation, a
  failure penalty for requests that never succeed, and a no-CPU-limit variant.
  At ``NEUTRAL`` it reproduces ``scoring.cost`` and ``scoring.min_cost`` exactly
  (``tests/test_offline_cost.py``).
- Decoders and re-tuning: the stored per-pod distributions (O-0's ``probs``) re-decoded
  the stations' way (``stations._decode``: the memory Bayes matrix at the setting's OOM
  penalty, CPU and GPU by their hit decoders) or by expected cost under the setting
  (``cost_matrices``); the no-GPU threshold, the pool weight, the RL temperature and the
  rules' margins re-tuned on validation against either oracle.
- ``observe_history``: the history a deployed approach would leave behind (O-14), built
  from ``scoring.observe``.
- In-cluster readers (``ocost_probs``, ``ocost_base``, ``ocost_selfhist``): the laptop has no
  data-plane credentials, so these read the corpus and the probs export and return compact
  arrays inline.

Pure numpy below the task section.
"""

from __future__ import annotations

import base64
import gzip
import io
import json
import math
from dataclasses import dataclass, replace

import numpy as np

import flyte
import flyte.io

from ..bench.common import read_rows
from ..bench.grid import LABEL_HEADROOM
from ..bench.scoring import cost_matrix as gibh_cost_matrix
from ..bench_cpu import scoring as cpu_scoring
from ..bench_gpu import grid as gpu_grid
from ..bench_gpu import scoring as gpu_scoring
from . import arms, dataset, features, gating, grid, k8s, scoring
from .envs import allbench_env

N_MEM, N_CPU, N_GPU = grid.N_MEM, grid.N_CPU, grid.N_GPU
MEM = np.asarray(grid.MEMORY_GRID_MIB, dtype=float)
CORES = np.asarray(grid.CPU_GRID, dtype=float)
GPU_PRICE = np.array([0.0] + [grid.DEVICES[grid.device_of(g)].price for g in range(1, N_GPU)])

# ── the constants a setting varies ───────────────────────────────────────

#: CPU-node shapes a pod is priced on: (kind, cores, GiB, $/h) for a "packed" node, priced by
#: the pod's dominant share (``bench.grid.dollars_per_hr``), or (kind, $/vCPU-h, $/GiB-h) for
#: Fargate's per-resource price. us-east-1 on-demand Linux list prices (AWS EC2 and Fargate
#: pricing pages): m6i.xlarge $0.192/h (4 vCPU, 16 GiB; the benchmark's), c5.xlarge $0.17/h
#: (4 vCPU, 8 GiB; the measurement nodes are c5.4xlarge, the same per-core price), r6i.xlarge
#: $0.252/h (4 vCPU, 32 GiB), Fargate $0.04048/vCPU-h + $0.004445/GB-h (``pricing.py``).
#: GPU instances keep their own prices (``bench_gpu.grid.DEVICES``) under every shape.
SHAPES = {"m6i": ("packed", 4.0, 16.0, 0.192), "c5": ("packed", 4.0, 8.0, 0.170),
          "r6i": ("packed", 4.0, 32.0, 0.252), "fargate": ("linear", 0.04048, 0.004445)}
#: GPU attempt overhead scales with the CPU node's: 0.05 h at the default 0.02 h.
GPU_OVERHEAD_RATIO = gpu_scoring.ATTEMPT_OVERHEAD / scoring.ATTEMPT_OVERHEAD


@dataclass(frozen=True)
class Setting:
    """One point of the cost model's constant space. ``NEUTRAL`` is ``scoring.cost``.

    - ``oom``: retry penalty, oracle costs per extra attempt (``scoring.OOM_PENALTY``);
    - ``delay``: oracle hourly prices per hour late (``scoring.DELAY_PENALTY``);
    - ``overhead``: task-hours per CPU-node attempt (``scoring.ATTEMPT_OVERHEAD``; a GPU
      attempt's is ``GPU_OVERHEAD_RATIO`` times it);
    - ``shape``: the CPU node pods are priced on (``SHAPES``);
    - ``escalation``: how a failed request is resubmitted (``scoring.ESCALATIONS``);
    - ``headroom``: the label's margin over the measured peak (``LABEL_HEADROOM``); a row's
      memory need becomes ``need_mib * headroom / 1.05`` (clamped to the top cell);
    - ``throttle``: inflation of the throttling delay, ``stretch -> 1 + throttle (stretch - 1)``;
    - ``fail_penalty``: a request that never succeeds also pays for a person resubmitting it
      at the label (``base * (1 + oom + scoring.HUMAN_DELAY)``); under ``same`` it otherwise
      pays only its two failed attempts (the round-25 F-9 open decision);
    - ``cpu_nolimit``: no CPU limit -- nothing is throttled (stretch 1), a pod is priced by
      its request (O-16);
    - ``calibration``: ``scoring.CALIBRATIONS`` -- the OOM line (``scoring.fail_line_mib``) and
      the per-corpus throttle excess (``scoring.throttle_k``); ``throttle`` multiplies on top.
    """

    oom: float = scoring.OOM_PENALTY
    delay: float = scoring.DELAY_PENALTY
    overhead: float = scoring.ATTEMPT_OVERHEAD
    shape: str = "m6i"
    escalation: str = "x2"
    headroom: float = LABEL_HEADROOM
    throttle: float = 1.0
    fail_penalty: bool = False
    cpu_nolimit: bool = False
    calibration: str = scoring.DEFAULT_CALIBRATION

    def key(self) -> str:
        return json.dumps(self.__dict__, sort_keys=True)


NEUTRAL = Setting()


def shape_rates(shape: str = "m6i") -> np.ndarray:
    """$/h for every [memory cell, CPU cell] on a CPU node of `shape`."""
    gib = MEM[:, None] / 1024.0
    s = SHAPES[shape]
    if s[0] == "packed":
        _, ncpu, nmem, price = s
        return price * np.maximum(CORES[None, :] / ncpu, gib / nmem)
    _, per_cpu, per_gib = s
    return CORES[None, :] * per_cpu + gib * per_gib


def rate_continuous(mib: np.ndarray, cores: np.ndarray, shape: str = "m6i") -> np.ndarray:
    """``shape_rates`` at arbitrary (memory, cores): the continuous oracle's price (O-16)."""
    gib = np.asarray(mib, dtype=float) / 1024.0
    cores = np.asarray(cores, dtype=float)
    s = SHAPES[shape]
    if s[0] == "packed":
        _, ncpu, nmem, price = s
        return price * np.maximum(cores / ncpu, gib / nmem)
    return cores * s[1] + gib * s[2]


# ── memory attempt paths: scoring.mem_attempts with the need in cell j ───


def mem_path(m: int, j: int, escalation: str, j_label: int | None = None) -> list[tuple[int, bool]]:
    """``scoring.mem_attempts`` for a row whose fail line lies in cell `j`: a cell fits iff it
    is at least `j`, and where a retry lands depends only on the failed cell -- except under
    ``human``, which resubmits at the label `j_label` (`j` by default; below the label only
    under a calibration whose fail line is lower than the need, ``scoring.CALIBRATIONS``)."""
    out: list[tuple[int, bool]] = []
    mi = m
    while len(out) < scoring._max_attempts(escalation, False):
        ok = mi >= j
        out.append((mi, ok))
        if ok:
            break
        if escalation == "same":
            continue
        if escalation == "human":
            mi = j if j_label is None else j_label
            continue
        if mi == N_MEM - 1:
            break
        mi = max(mi + 1, grid.mem_cell(MEM[mi] * scoring._MEM_FACTOR[escalation]))
    return out


_PATHS: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_PATHS2: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def mem_paths2(escalation: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``mem_paths`` with the fail cell and the label apart: (F[m, jf, jl, i], S[m, jf, jl],
    A[m, jf, jl]) for first request m, fail-line cell jf and label jl (only ``human`` reads
    the label). ``F[:, j, j] == mem_paths(...)[0]``."""
    if escalation not in _PATHS2:
        F = np.zeros((N_MEM, N_MEM, N_MEM, N_MEM))
        S = -np.ones((N_MEM, N_MEM, N_MEM), dtype=int)
        A = np.zeros((N_MEM, N_MEM, N_MEM), dtype=int)
        for m in range(N_MEM):
            for jf in range(N_MEM):
                for jl in range(jf, N_MEM):
                    for i, ok in mem_path(m, jf, escalation, jl):
                        if ok:
                            S[m, jf, jl] = i
                        else:
                            F[m, jf, jl, i] += 1
                    A[m, jf, jl] = len(mem_path(m, jf, escalation, jl))
        _PATHS2[escalation] = (F, S, A)
    return _PATHS2[escalation]


def mem_paths(escalation: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(F[m, j, i]: failed attempts at cell i, S[m, j]: the cell that succeeds or -1,
    A[m, j]: attempts) for every first request m and label j."""
    if escalation not in _PATHS:
        F = np.zeros((N_MEM, N_MEM, N_MEM))
        S = -np.ones((N_MEM, N_MEM), dtype=int)
        A = np.zeros((N_MEM, N_MEM), dtype=int)
        for m in range(N_MEM):
            for j in range(N_MEM):
                p = mem_path(m, j, escalation)
                A[m, j] = len(p)
                for i, ok in p:
                    if ok:
                        S[m, j] = i
                    else:
                        F[m, j, i] += 1
        _PATHS[escalation] = (F, S, A)
    return _PATHS[escalation]


# ── the engine ───────────────────────────────────────────────────────────


@dataclass
class Priced:
    """Every request's cost on every row under one setting (``Engine.price``)."""

    setting: Setting
    rates: np.ndarray  # [N_MEM, N_CPU]
    cpu_tot: np.ndarray  # [n_cpu_rows, N_MEM, N_CPU], no GPU, penalties included
    cpu_fail: np.ndarray  # [n_cpu_rows, N_MEM]: ran out of attempts
    cpu_att: np.ndarray  # [n_cpu_rows, N_MEM]
    st: np.ndarray  # [n_cpu_rows, N_CPU]: stretch under the setting
    gpu_tot: np.ndarray  # [n_gpu_rows, N_GPU], without the no-GPU start's node price
    gpu_nogpu: np.ndarray  # [n_gpu_rows, N_GPU]: failed starts without a GPU
    gpu_fail: np.ndarray  # [n_gpu_rows, N_GPU]
    gpu_att: np.ndarray  # [n_gpu_rows, N_GPU]
    base: np.ndarray  # [n]: the label request's raw cost (the penalties' unit)
    min_cost: np.ndarray  # [n]: the cheapest request's cost (the oracle)
    label: np.ndarray  # [n]: the memory label cell under the setting's headroom (-1: GPU row)
    fit: np.ndarray | None = None  # [n]: the lowest memory cell that does not OOM (-1: GPU row)


class Engine:
    """Precomputes what does not depend on the setting; ``price(setting)`` does the rest."""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.n = len(rows)
        self.is_gpu = np.array([r["source"] == "gpu" for r in rows])
        self.ci = np.flatnonzero(~self.is_gpu)
        self.gi = np.flatnonzero(self.is_gpu)
        self.pos = np.zeros(self.n, dtype=int)  # index within its own group
        self.pos[self.ci] = np.arange(len(self.ci))
        self.pos[self.gi] = np.arange(len(self.gi))
        cr = [rows[i] for i in self.ci]
        self.need = np.array([float(r["need_mib"]) for r in cr])
        self.tpf = np.array([max(float(r["t_peak_frac"]), 0.05) for r in cr])
        self.label_cpu = np.array([int(r["label_cpu"]) for r in cr], dtype=int)
        self.need_cores = np.array([float(r["need_cores"]) for r in cr])
        self.st0 = np.array([[scoring.stretch(r, c) for c in grid.CPU_GRID] for r in cr]).reshape(len(cr), N_CPU)
        self.st_need = np.array([scoring.stretch(r, max(float(r["need_cores"]), 1e-3)) for r in cr])
        # calibration inputs: each row's throttle k and its cgroup line (NaN: none)
        self._cal_k = {c: np.array([scoring.throttle_k(r, c) for r in cr]) for c in scoring.CALIBRATIONS}
        self.cg_need = np.array([float(r["cg_need_mib"]) if r.get("cg_need_mib") is not None else np.nan for r in cr])
        gr = [rows[i] for i in self.gi]
        self._gr = gr
        self.gtpf = np.array([max(float(r["t_peak_frac"]), 0.02) for r in gr])
        self.glabel_price = np.array([grid.DEVICES[grid.device_of(int(r["label_gpu"]))].price for r in gr])
        self._gtab: dict[str, tuple] = {}

    def gpu_tables(self, escalation: str) -> tuple[np.ndarray, ...]:
        """Per GPU row and gpu cell: (sum of failed devices' prices, the successful device's
        price or 0, no-GPU starts, attempts, ran out of attempts) -- ``scoring.gpu_attempts``."""
        if escalation not in self._gtab:
            ng = len(self._gr)
            A, P, NN, NA, FL = (np.zeros((ng, N_GPU)) for _ in range(5))
            for k, r in enumerate(self._gr):
                for g in range(N_GPU):
                    tries = scoring.gpu_attempts(r, g, escalation)
                    for dev, ok in tries:
                        if dev is None:
                            NN[k, g] += 1
                        elif ok:
                            P[k, g] = grid.DEVICES[dev].price
                        else:
                            A[k, g] += grid.DEVICES[dev].price
                    NA[k, g] = len(tries)
                    FL[k, g] = float(not tries[-1][1])
            self._gtab[escalation] = (A, P, NN, NA.astype(int), FL.astype(bool))
        return self._gtab[escalation]

    def labels(self, s: Setting) -> np.ndarray:
        need = np.minimum(self.need * s.headroom / LABEL_HEADROOM, MEM[-1])
        return np.searchsorted(MEM, need - 1e-9, side="left").clip(0, N_MEM - 1)

    def fit_cells(self, s: Setting) -> np.ndarray:
        """The lowest memory cell that does not OOM under the setting's calibration: the
        label under ``k8s-2``; under ``rt-k8sval-3`` the cell of ``scoring.fail_line_mib``
        (the cgroup line where a row has one, else need / ``scoring.FAIL_DIV``)."""
        j = self.labels(s)
        if s.calibration == scoring.DEFAULT_CALIBRATION:
            return j
        need = np.minimum(self.need * s.headroom / LABEL_HEADROOM, MEM[-1])
        line = np.where(np.isfinite(self.cg_need) & (self.cg_need > 0), self.cg_need, need / scoring.FAIL_DIV)
        jf = np.searchsorted(MEM, line - 1e-9, side="left").clip(0, N_MEM - 1)
        if (jf > j).any():
            # the label would OOM (a cgroup line above it): the engine prices the label as one
            # attempt, so it cannot represent these rows; score them with ``scoring`` instead
            raise NotImplementedError(f"{int((jf > j).sum())} rows have a fail line above their label")
        return jf

    def stretch(self, s: Setting) -> np.ndarray:
        if s.cpu_nolimit:
            return np.ones_like(self.st0)
        st = self.st0
        if s.calibration != scoring.DEFAULT_CALIBRATION:
            st = 1.0 + self._cal_k[s.calibration][:, None] * (st - 1.0)
        return 1.0 + s.throttle * (st - 1.0)

    def price(self, s: Setting) -> Priced:
        scoring._check(s.escalation)
        scoring._check_cal(s.calibration)
        R = shape_rates(s.shape)
        F, S, A = mem_paths2(s.escalation)
        j = self.labels(s)
        jf = self.fit_cells(s)  # the attempts' fit line (= j under k8s-2); the label request fits at once
        st = self.stretch(s)
        oh, tpf = s.overhead, self.tpf
        nc = len(self.ci)
        # the label request (fits at once): the penalties' unit
        lc = self.label_cpu
        st_l = st[np.arange(nc), lc]
        base_c = R[j, lc] * (st_l + oh)
        fail_part = np.einsum("rmi,ic->rmc", F[:, jf, j, :].transpose(1, 0, 2), R)  # sum of failed cells' rates
        fail_part = fail_part * (st * tpf[:, None] + oh)[:, None, :]
        Sj = S[:, jf, j].T  # [nc, N_MEM]
        ok = Sj >= 0
        succ = R[np.where(ok, Sj, 0)] * (st + oh)[:, None, :]  # [nc, N_MEM, N_CPU]
        raw = fail_part + np.where(ok[:, :, None], succ, 0.0)
        att = A[:, jf, j].T  # [nc, N_MEM]
        tot = (raw + s.oom * base_c[:, None, None] * (att - 1)[:, :, None]
               + s.delay * base_c[:, None, None] * (st - 1.0)[:, None, :])
        if s.escalation == "human":
            tot = tot + scoring.HUMAN_DELAY * base_c[:, None, None] * (att > 1)[:, :, None]
        fail_c = ~ok
        if s.fail_penalty:
            tot = tot + (base_c * (1 + s.oom + scoring.HUMAN_DELAY))[:, None, None] * fail_c[:, :, None]
        # GPU rows
        GA, GP, GNN, GNA, GFL = self.gpu_tables(s.escalation)
        ohg = oh * GPU_OVERHEAD_RATIO
        base_g = self.glabel_price * (1 + ohg)
        gtot = GA * (self.gtpf + ohg)[:, None] + GP * (1 + ohg) + s.oom * base_g[:, None] * (GNA - 1)
        if s.escalation == "human":
            gtot = gtot + scoring.HUMAN_DELAY * base_g[:, None] * (GNA > 1)
        if s.fail_penalty:
            gtot = gtot + (base_g * (1 + s.oom + scoring.HUMAN_DELAY))[:, None] * GFL
        base = np.zeros(self.n)
        base[self.ci], base[self.gi] = base_c, base_g
        mn = np.zeros(self.n)
        mn[self.ci] = tot.reshape(nc, N_MEM * N_CPU).min(1) if nc else 0.0
        g0 = gtot.copy()
        g0[:, 0] += GNN[:, 0] * R[0, 0] * scoring.NO_GPU_FAIL_HOURS  # the oracle's candidates ask (0, 0, g)
        mn[self.gi] = g0.min(1)
        label = -np.ones(self.n, dtype=int)
        label[self.ci] = j
        fit = -np.ones(self.n, dtype=int)
        fit[self.ci] = jf
        return Priced(s, R, tot, fail_c, att, st, gtot, GNN, GFL, GNA, base, mn, label, fit)

    def cost(self, P: Priced, picks: np.ndarray, rows: np.ndarray | None = None) -> tuple[np.ndarray, ...]:
        """(cost, ran out of attempts, attempts) of `picks` [k, 3] on `rows` (indices; all by default)."""
        idx = np.arange(self.n) if rows is None else np.asarray(rows)
        picks = np.asarray(picks, dtype=int)
        m, c, g = picks[:, 0], picks[:, 1], picks[:, 2]
        out, failed, att = np.zeros(len(idx)), np.zeros(len(idx), dtype=bool), np.zeros(len(idx), dtype=int)
        isg = self.is_gpu[idx]
        # CPU rows, no GPU
        a = ~isg & (g == grid.NO_GPU)
        p = self.pos[idx[a]]
        out[a] = P.cpu_tot[p, m[a], c[a]]
        failed[a], att[a] = P.cpu_fail[p, m[a]], P.cpu_att[p, m[a]]
        # CPU rows given a GPU: every attempt on the GPU node's price
        b = ~isg & (g != grid.NO_GPU)
        if b.any():
            s = P.setting
            p = self.pos[idx[b]]
            price = GPU_PRICE[g[b]]
            F, S, A = mem_paths2(s.escalation)
            jl = P.label[idx[b]]
            j = (P.label if P.fit is None else P.fit)[idx[b]]
            nf = F[m[b], j, jl].sum(1)
            ok = S[m[b], j, jl] >= 0
            st = P.st[p, c[b]]
            base = P.base[idx[b]]
            na = A[m[b], j, jl]
            v = nf * price * (st * self.tpf[p] + s.overhead) + ok * price * (st + s.overhead)
            v = v + s.oom * base * (na - 1) + s.delay * base * (st - 1.0)
            if s.escalation == "human":
                v = v + scoring.HUMAN_DELAY * base * (na > 1)
            if s.fail_penalty:
                v = v + base * (1 + s.oom + scoring.HUMAN_DELAY) * ~ok
            out[b], failed[b], att[b] = v, ~ok, na
        # GPU rows
        p = self.pos[idx[isg]]
        gg = g[isg]
        out[isg] = P.gpu_tot[p, gg] + P.gpu_nogpu[p, gg] * P.rates[m[isg], c[isg]] * scoring.NO_GPU_FAIL_HOURS
        failed[isg], att[isg] = P.gpu_fail[p, gg], P.gpu_att[p, gg]
        return out, failed, att

    def continuous_oracle(self, P: Priced) -> np.ndarray:
        """O-16: the need priced exactly -- memory at ``need_mib`` (the label's 5% headroom
        included), cores at the busiest window, one attempt, throttled only by the 1 s samples
        above the window, or the label request where that is cheaper; GPU rows keep the
        cheapest device (devices are discrete)."""
        s = P.setting
        out = P.min_cost.copy()
        need = np.minimum(self.need * s.headroom / LABEL_HEADROOM, MEM[-1])
        st_need = self.st_need
        if s.calibration != scoring.DEFAULT_CALIBRATION:
            st_need = 1.0 + self._cal_k[s.calibration] * (st_need - 1.0)
        st = np.ones(len(self.ci)) if s.cpu_nolimit else 1.0 + s.throttle * (st_need - 1.0)
        base = P.base[self.ci]
        exact = rate_continuous(need, self.need_cores, s.shape) * (st + s.overhead) + s.delay * base * (st - 1.0)
        # at the busiest window's cores the 1 s samples above it still throttle; where that
        # costs more than the label request, the label is the continuous oracle's answer
        out[self.ci] = np.minimum(exact, base)
        return out


# ── decoding stored distributions ────────────────────────────────────────

_CPU_H = cpu_scoring.hit_matrix()
_GPU_H = gpu_scoring.hit_matrix()


def norm(P: np.ndarray) -> np.ndarray:
    return P / np.maximum(P.sum(-1, keepdims=True), 1e-300)


def dec_mem(pm: np.ndarray, C: np.ndarray) -> np.ndarray:
    """``bench.scoring.bayes_mem_index`` for every row: argmin_m sum_j C[m, j] p_j."""
    return np.argmin(norm(pm) @ C.T, axis=1)


def dec_cpu_hit(pc: np.ndarray) -> np.ndarray:
    """``bench_cpu.scoring.decode_index`` for every row."""
    return np.argmax(norm(pc) @ _CPU_H.T + 1e-6 * np.arange(N_CPU), axis=1)


def dec_gpu_hit(pg: np.ndarray) -> np.ndarray:
    """``bench_gpu.scoring.decode_index`` of P(gpu | some GPU), as a gpu cell (>= 1)."""
    rest = norm(pg[:, 1:])
    return 1 + np.argmax(rest @ _GPU_H.T + 1e-6 * np.arange(N_GPU - 1), axis=1)


def dec_cost(p: np.ndarray, C: np.ndarray) -> np.ndarray:
    return np.argmin(norm(p) @ C.T, axis=1)


_GIBH: dict[float, np.ndarray] = {}


def station_mem_matrix(oom: float) -> np.ndarray:
    """The stations' memory decoder (RightSizeMem's GiB-hour matrix) at an OOM penalty."""
    k = round(float(oom), 6)
    if k not in _GIBH:
        _GIBH[k] = gibh_cost_matrix(oom_penalty=k)
    return _GIBH[k]


def _rep_mem_rows() -> list[dict]:
    """One RightSizeMem-like row per memory cell: a need inside the cell, 1 core, t_peak 0.5."""
    return [{"source": "mem", "need_mib": float(MEM[j] * (0.85 if j else 0.5)), "t_peak_frac": 0.5,
             "mean_cores": 1.0, "need_cores": 1.0, "cpu_series_json": "[]", "label_mem": j,
             "label_cpu": grid.cpu_cell(1.0), "label_gpu": grid.NO_GPU, "peak_gpu_gib": float("nan")}
            for j in range(N_MEM)]


def _rep_cpu_rows() -> list[dict]:
    """One row per CPU cell: 30 s at a peak inside the cell, 30 s at half of it, 1 GiB."""
    out = []
    for j in range(N_CPU):
        peak = (CORES[j - 1] + CORES[j]) / 2 if j else CORES[0] * 0.8
        series = [peak] * 30 + [peak / 2] * 30
        out.append({"source": "cpu", "need_mib": 900.0, "t_peak_frac": 0.5, "mean_cores": 0.75 * peak,
                    "need_cores": peak, "cpu_series_json": json.dumps(series), "label_mem": grid.mem_cell(900.0),
                    "label_cpu": j, "label_gpu": grid.NO_GPU, "peak_gpu_gib": float("nan")})
    return out


def _rep_gpu_rows() -> list[dict]:
    cells = np.asarray(grid.GPU_MEM_GRID_GIB, dtype=float)
    out = []
    for j in range(len(cells)):
        peak = (cells[j - 1] + cells[j]) / 2 if j else cells[0] * 0.7
        out.append({"source": "gpu", "need_mib": float("nan"), "t_peak_frac": 0.1, "mean_cores": 1.0,
                    "need_cores": 1.0, "cpu_series_json": "[]", "label_mem": -1, "label_cpu": -1,
                    "label_gpu": 1 + gpu_grid.oracle_cell(peak, False, gpu_grid.DEFAULT_IMBALANCE),
                    "peak_gpu_gib": float(peak), "sharded": False, "gpu_imbalance": gpu_grid.DEFAULT_IMBALANCE})
    return out


_REP: dict[str, Engine] = {}


def cost_matrices(s: Setting) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Expected-cost decoders under a setting (the ``cost`` decoder): C[a, j] = the cost of
    asking cell a, over the cheapest request's, for a representative row whose need lies in
    cell j -- the reward tensor (``scoring.reward_tensor``) of one row per cell, under the
    setting. Memory at the representative's label CPU, CPU at its label memory, GPU over the
    GPU cells only (the no-GPU decision stays the threshold's)."""
    if not _REP:
        _REP["mem"], _REP["cpu"], _REP["gpu"] = Engine(_rep_mem_rows()), Engine(_rep_cpu_rows()), Engine(_rep_gpu_rows())
    pm, pc, pg = (_REP[k].price(s) for k in ("mem", "cpu", "gpu"))
    em, ec = _REP["mem"], _REP["cpu"]
    Cm = np.stack([pm.cpu_tot[j, :, em.label_cpu[j]] / pm.min_cost[j] for j in range(N_MEM)], axis=1)
    Cc = np.stack([pc.cpu_tot[j, ec.labels(s)[j], :] / pc.min_cost[j] for j in range(N_CPU)], axis=1)
    Cg = np.stack([pg.gpu_tot[j, 1:] / pg.min_cost[j] for j in range(N_GPU - 1)], axis=1)
    return Cm, Cc, Cg


@dataclass
class Dist:
    """One variant's stored distributions, every evaluated row: [n, 17], [n, 16], [n, 18]."""

    pm: np.ndarray
    pc: np.ndarray
    pg: np.ndarray

    def tempered(self, scale: float) -> "Dist":
        """p_T' with T' = scale * T: p^(1 / scale), renormalized (zeros stay zero)."""
        if scale == 1.0:
            return self
        return Dist(*(norm(np.power(x, 1.0 / scale)) for x in (self.pm, self.pc, self.pg)))


def log_pool(a: Dist, b: Dist, w: float) -> Dist:
    """``bench.hybrid.log_pool`` on every row and axis."""
    def pool(x, y):
        return norm(np.exp(w * np.log(x + 1e-9) + (1 - w) * np.log(y + 1e-9)))
    return Dist(pool(a.pm, b.pm), pool(a.pc, b.pc), pool(a.pg, b.pg))


class Decoded:
    """A distribution's setting-free decodes (CPU and GPU hit decoders, P(none)); the memory
    decode depends on the setting's matrix and is cached per matrix."""

    def __init__(self, d: Dist):
        self.d = d
        self.cpu = dec_cpu_hit(d.pc)
        self.gsome = dec_gpu_hit(d.pg)
        self.pnone = d.pg[:, 0]
        self._mem: dict[int, np.ndarray] = {}

    def mem(self, C: np.ndarray) -> np.ndarray:
        k = id(C)
        if k not in self._mem:
            self._mem = {k: dec_mem(self.d.pm, C)}  # one matrix at a time
        return self._mem[k]

    def picks(self, C: np.ndarray, theta: float, cost: tuple | None = None) -> np.ndarray:
        """[n, 3] requests: the stations' decoders (memory matrix `C`), or by expected cost
        under ``cost = cost_matrices(setting)``."""
        if cost is None:
            m, c, gs = self.mem(C), self.cpu, self.gsome
        else:
            k = ("cost", id(cost))
            if k not in self._mem:
                self._mem = {k: (dec_cost(self.d.pm, cost[0]), dec_cost(self.d.pc, cost[1]),
                                 1 + dec_cost(self.d.pg[:, 1:], cost[2]))}
            m, c, gs = self._mem[k]
        g = np.where(self.pnone >= theta, grid.NO_GPU, gs)
        return np.stack([m, c, g], axis=1)

    def argmax(self) -> np.ndarray:
        return np.stack([self.d.pm.argmax(1), self.d.pc.argmax(1), self.d.pg.argmax(1)], axis=1)


# ── grids: the stations' and the extended ones (B-11) ───────────────────

DEFAULT_GRIDS = {
    "theta": arms.GPU_THRESHOLDS, "w": tuple(round(w, 2) for w in np.linspace(0, 1, 11)), "t_scale": (1.0,),
    "q": arms.QUANTILES, "mm": arms.MARGINS, "mc": (1.0, 1.25), "mg": arms.MARGINS,
    "base": arms.SIZED_BASE_MIB, "k": arms.SIZED_K, "sm": arms.MARGINS,
}
EXT_GRIDS = {
    "theta": (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25) + arms.GPU_THRESHOLDS + (0.99,),
    "w": DEFAULT_GRIDS["w"], "t_scale": (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0),
    "q": (0.25,) + arms.QUANTILES + (0.99,),
    "mm": (0.8, 0.9) + arms.MARGINS + (2.5, 3.0), "mc": (0.5, 0.6, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5),
    "mg": (0.8, 0.9) + arms.MARGINS,
    "base": arms.SIZED_BASE_MIB + (768.0, 1024.0, 1536.0, 2048.0, 3072.0), "k": (0.25,) + arms.SIZED_K + (16.0,),
    "sm": (0.8, 0.9) + arms.MARGINS + (2.5, 3.0),
}
#: Every candidate value the in-cluster tables are built for (the union of both grids).
TABLE_GRIDS = {k: tuple(sorted(set(DEFAULT_GRIDS[k]) | set(EXT_GRIDS[k]))) for k in ("q", "mm", "mc", "mg", "base", "k", "sm")}


# ── re-tuning every approach under a setting ─────────────────────────────

#: The paper's leaderboard approaches (``analyze.LEAD``) and which of them are trained.
LEAD = ("static", "rules", "rules-sized", "gbt-dist", "jev-pointer", "jev-pointer-argmax", "rl-pointer",
        "rl-pointer-argmax", "pool-jev-pointer", "pool-jev-pointer-argmax", "pool-rl-pointer", "pool-rl-pointer-argmax",
        "gate-rl-pointer")
TRAINED = LEAD[3:]
RULES = ("static", "rules", "rules-sized")


@dataclass
class Base:
    """Seed-independent inputs (``ocost_base``), aligned to ``Engine.rows``."""

    split: np.ndarray  # str
    platform: np.ndarray
    source: np.ndarray
    n_history: np.ndarray
    gated_out: np.ndarray  # bool: the kNN gate sends the row to its outer member
    cuda: np.ndarray  # bool: the code mentions CUDA (the rules' GPU branch)
    has_mem: np.ndarray  # bool: the history holds a memory peak (rules-sized's warm branch)
    static_cells: dict  # {"mem": {q: cell}, "cpu": {q: cell}, "gpu": {q: cell}}
    M: dict  # margin_m -> [n] memory cell, -1 = the static cell
    C: dict  # margin_c -> [n]
    G: dict  # margin_g -> [n] (0 on non-CUDA rows), -1 = the static cell
    SZw: dict  # sized margin -> [n]
    SZc: dict  # (base, k) -> [n]


@dataclass
class Seed:
    """One training seed's stored distributions and fixed read-outs, aligned to the rows."""

    dists: dict  # variant -> Dist  (gbt-dist, jev-pointer, rl-pointer)
    argmax: dict  # variant -> [n, 3] stored picks of the -argmax read-outs
    stored: dict  # variant -> [n, 3] every stored pick (for reproduction checks)
    _dec: dict | None = None
    _pool: dict | None = None

    def decoded(self, v: str, scale: float = 1.0) -> Decoded:
        if self._dec is None:
            self._dec = {}
        k = (v, scale)
        if k not in self._dec:
            self._dec[k] = Decoded(self.dists[v].tempered(scale))
        return self._dec[k]

    def pooled(self, member: str, w: float) -> Decoded:
        if self._pool is None:
            self._pool = {}
        k = (member, round(w, 3))
        if k not in self._pool:
            self._pool[k] = Decoded(log_pool(self.dists["gbt-dist"], self.dists[member], w))
        return self._pool[k]


def _resolve(tab: np.ndarray, static: int) -> np.ndarray:
    return np.where(tab < 0, static, tab)


class Tuner:
    """Re-tunes and scores every leaderboard approach under one setting."""

    def __init__(self, eng: Engine, base: Base, priced: Priced, oracle: str = "cheapest", grids: dict | None = None,
                 decoder: str = "station"):
        self.e, self.b, self.P = eng, base, priced
        self.grids = grids or EXT_GRIDS
        self.den = priced.min_cost if oracle == "cheapest" else priced.base
        self.val = np.flatnonzero(base.split == "val")
        self.C = station_mem_matrix(priced.setting.oom)
        self.cost = cost_matrices(priced.setting) if decoder == "cost" else None

    def ratio(self, picks: np.ndarray, rows: np.ndarray) -> np.ndarray:
        c, _f, _a = self.e.cost(self.P, picks[rows], rows)
        return c / np.maximum(self.den[rows], 1e-12)

    def val_regret(self, picks: np.ndarray, rows: np.ndarray | None = None) -> float:
        rows = self.val if rows is None else rows
        return float(self.ratio(picks, rows).mean()) - 1.0

    def _argmin(self, cands, fn):
        best = None
        for k in cands:
            v = fn(k)
            if best is None or v < best[0] - 1e-15:
                best = (v, k)
        return best[1], best[0]

    # the classical arms -------------------------------------------------
    def static(self) -> tuple[np.ndarray, dict]:
        sc = self.b.static_cells
        n = self.e.n

        def picks(qq):
            return np.tile([sc["mem"][qq[0]], sc["cpu"][qq[1]], grid.NO_GPU], (n, 1))

        cands = [(a, b) for a in self.grids["q"] for b in self.grids["q"]]
        k, v = self._argmin(cands, lambda qq: self.val_regret(picks(qq)))
        return picks(k), {"q_mem": k[0], "q_cpu": k[1], "val": v}

    def rules(self, st_knobs: dict) -> tuple[np.ndarray, dict]:
        b, n, sc = self.b, self.e.n, self.b.static_cells
        sm, scp = sc["mem"][st_knobs["q_mem"]], sc["cpu"][st_knobs["q_cpu"]]
        cold_gpu = np.flatnonzero((b.split == "val") & (b.source == "gpu") & (b.n_history == 0))
        if not len(cold_gpu):
            cold_gpu = self.val

        def gq(q):
            return np.tile([sm, scp, sc["gpu"][q]], (n, 1))

        qg, _ = self._argmin(self.grids["q"], lambda q: self.val_regret(gq(q), cold_gpu))
        sg = sc["gpu"][qg]
        warm = np.flatnonzero((b.split == "val") & (b.n_history > 0))
        if not len(warm):
            warm = self.val

        def picks(k):
            mm, mc, mg = k
            return np.stack([_resolve(b.M[mm], sm), _resolve(b.C[mc], scp), _resolve(b.G[mg], sg)], axis=1)

        cands = [(a, c, d) for a in self.grids["mm"] for c in self.grids["mc"] for d in self.grids["mg"]]
        k, v = self._argmin(cands, lambda k: self.val_regret(picks(k), warm))
        return picks(k), {"static": {"mem": int(sm), "cpu": int(scp), "gpu": int(sg)}, "q_gpu": qg, "margins": list(k),
                          "val_warm": v}

    def rules_sized(self, rk: dict) -> tuple[np.ndarray, dict]:
        b = self.b
        st = rk["static"]
        mc, mg = rk["margins"][1], rk["margins"][2]
        c_rule = _resolve(b.C[mc], st["cpu"])
        g_rule = _resolve(b.G[mg], st["gpu"])

        def picks(margin, base, k):
            m = np.where(b.has_mem, b.SZw[margin], b.SZc[(base, k)])
            out = np.stack([m, c_rule, np.zeros_like(m)], axis=1)
            cu = b.cuda
            out[cu] = np.stack([np.full(cu.sum(), st["mem"]), np.full(cu.sum(), st["cpu"]), g_rule[cu]], axis=1)
            return out

        cpu_val = (b.split == "val") & (b.source != "gpu")
        cold = np.flatnonzero(cpu_val & (b.n_history == 0))
        warm = np.flatnonzero(cpu_val & (b.n_history > 0))
        cold = cold if len(cold) else self.val
        warm = warm if len(warm) else self.val
        sm0 = self.grids["sm"][0]
        (base, k), _ = self._argmin([(x, y) for x in self.grids["base"] for y in self.grids["k"]],
                                    lambda bk: self.val_regret(picks(sm0, *bk), cold))
        margin, v = self._argmin(self.grids["sm"], lambda mg_: self.val_regret(picks(mg_, base, k), warm))
        return picks(margin, base, k), {"k": [margin, base, k], "val_warm": v}

    # the trained arms ---------------------------------------------------
    def decoded(self, d: Decoded, scales=(1.0,), seed: Seed | None = None, v: str = "") -> tuple[np.ndarray, dict]:
        best = None
        for s in scales:
            dd = d if s == 1.0 else seed.decoded(v, s)
            for t in self.grids["theta"]:
                p = dd.picks(self.C, t, self.cost)
                r = self.val_regret(p)
                if best is None or r < best[0] - 1e-15:
                    best = (r, t, s, p)
        r, t, s, p = best
        return p, {"theta": t, "t_scale": s, "val": r}

    def pool(self, seed: Seed, member: str) -> tuple[np.ndarray, np.ndarray, dict]:
        best = None
        for w in self.grids["w"]:
            d = seed.pooled(member, w)
            for t in self.grids["theta"]:
                p = d.picks(self.C, t, self.cost)
                r = self.val_regret(p)
                if best is None or (r, -w) < (best[0] - 1e-15, -best[1]):
                    best = (r, w, t, p)
        r, w, t, p = best
        return p, seed.pooled(member, w).argmax(), {"w": w, "theta": t, "val": r}

    def all(self, seed: Seed) -> tuple[dict, dict]:
        """Every LEAD approach's picks [n, 3] and its tuned knobs."""
        picks, knobs = {}, {}
        picks["static"], knobs["static"] = self.static()
        picks["rules"], knobs["rules"] = self.rules(knobs["static"])
        picks["rules-sized"], knobs["rules-sized"] = self.rules_sized(knobs["rules"])
        picks["gbt-dist"], knobs["gbt-dist"] = self.decoded(seed.decoded("gbt-dist"))
        picks["jev-pointer"], knobs["jev-pointer"] = self.decoded(seed.decoded("jev-pointer"))
        picks["rl-pointer"], knobs["rl-pointer"] = self.decoded(seed.decoded("rl-pointer"), self.grids["t_scale"],
                                                                seed, "rl-pointer")
        for v in ("jev-pointer", "rl-pointer"):
            picks[f"{v}-argmax"] = seed.argmax[f"{v}-argmax"]
            pp, pa, kn = self.pool(seed, v)
            picks[f"pool-{v}"], picks[f"pool-{v}-argmax"], knobs[f"pool-{v}"] = pp, pa, kn
        g = self.b.gated_out[:, None]
        picks["gate-rl-pointer"] = np.where(g, picks["rl-pointer"], picks["pool-rl-pointer-argmax"])
        return picks, knobs


# ── scoring slices ───────────────────────────────────────────────────────


def slice_rows(base: Base, split: str, platform: str | None = None, cold: bool | None = None,
               source: str | None = None) -> np.ndarray:
    m = base.split == split
    if platform:
        m &= base.platform == platform
    if cold is not None:
        m &= (base.n_history == 0) == cold
    if source:
        m &= base.source == source
    return np.flatnonzero(m)


def regret_of(eng: Engine, P: Priced, picks: np.ndarray, rows: np.ndarray, den: np.ndarray | None = None) -> dict:
    """Mean per-pod regret, dollar regret and fail rate of `picks` on `rows`."""
    c, f, a = eng.cost(P, picks[rows], rows)
    d = (P.min_cost if den is None else den)[rows]
    r = c / np.maximum(d, 1e-12)
    return {"n": int(len(rows)), "regret": float(r.mean() - 1), "dollar": float(c.sum() / d.sum() - 1),
            "fail_rate": float(f.mean()), "first_fail": float((a > 1).mean())}


# ── O-14: the history a deployed approach leaves behind ──────────────────


def history_entry(row: dict, oracle_entry: dict, record: dict) -> dict:
    """An earlier run's history entry rewritten with what monitoring recorded at an approach's
    own request (``scoring.observe``'s ``record``), in the source's history schema
    (``dataset._history`` and ``k8s._twin_history``): RightSizeMem keeps its peak and mean
    cores, RightSizeCPU its busiest window, mean cores and peak (the CPU ones capped at the
    limit), RightSizeGPU its device peak and the device it ran on."""
    e = dict(oracle_entry)
    src = row["source"]
    e["wall_s"] = round(float(record.get("wall_s") or e.get("wall_s", 0.0)), 1)
    if src == "gpu":
        e["peak_gpu_mib"] = round(float(record["peak_gpu_mib"]))
        e["measured_on"] = record.get("measured_on", e.get("measured_on"))
        return e
    if "peak_mem_mib" in e:
        e["peak_mem_mib"] = round(float(record["peak_mem_mib"]), 1)
    if "peak_cores" in e:
        e["peak_cores"] = round(float(record["peak_cores"]), 3)
    if "mean_cores" in e:
        e["mean_cores"] = round(float(record["mean_cores"]), 3)
    return e


def align_history(task_runs: list[dict]) -> dict[str, list[str | None]]:
    """run_id -> for each entry of its stored history, the earlier evaluated run it records
    (None where the entry is a run that is not evaluated, e.g. measured but unusable). Entries
    and runs are aligned in run order when the counts agree, else by ``inputs_desc``."""
    runs = sorted(task_runs, key=lambda r: int(r["run_idx"]))
    out: dict[str, list[str | None]] = {}
    for k, r in enumerate(runs):
        hist = json.loads(r.get("history_json") or "[]")
        earlier = runs[:k]
        if len(hist) == len(earlier):
            out[r["run_id"]] = [x["run_id"] for x in earlier]
            continue
        by_desc: dict[str, list[str]] = {}
        for x in earlier:
            by_desc.setdefault(x.get("inputs_desc") or "", []).append(x["run_id"])
        ids: list[str | None] = []
        for h in hist:
            cand = by_desc.get(h.get("inputs_desc") or "", [])
            ids.append(cand.pop(0) if cand else None)
        out[r["run_id"]] = ids
    return out


def noisy_history(hist: list[dict], rng: np.random.Generator, sigma: dict) -> list[dict]:
    """Test-retest noise on an oracle history: each measured value times exp(sigma * N(0, 1))."""
    out = []
    for h in hist:
        e = dict(h)
        for key, sk in (("peak_mem_mib", "mem"), ("peak_cores", "cpu"), ("mean_cores", "cpu"), ("peak_gpu_mib", "gpu")):
            if key in e:
                e[key] = round(float(e[key]) * math.exp(sigma[sk] * rng.standard_normal()), 3)
        out.append(e)
    return out


#: O-14's noise levels (log-sd). ``base``: rt-k8sval-2's twin re-measures (memory measured /
#: predicted p5-p95 0.886-1.044, about +/-1.645 sd at 0.03) and round 20's slot vs
#: single-pod CPU pairs (44/44 within +/-25%, about 0.10); GPU taken as memory's (no re-measure
#: exists). ``high``: about three times that, as a bracket.
NOISE = {"base": {"mem": 0.03, "cpu": 0.10, "gpu": 0.03}, "high": {"mem": 0.10, "cpu": 0.25, "gpu": 0.10}}


def _rows_with(rows: list[dict], hist: dict[str, list[dict]]) -> list[dict]:
    return [{**r, "history_json": json.dumps(hist[r["run_id"]]), "n_history": len(hist[r["run_id"]])} for r in rows]


def replay(rows: list[dict], predict, escalation: str = "x2") -> tuple[dict, dict, dict]:
    """O-14: replay every task's evaluated runs in run order. Run k is predicted (``predict``:
    rows -> {run_id: pick}) with a history whose entries for earlier evaluated runs are what
    ``scoring.observe`` records at the approach's own requests on them; an earlier run whose
    request never succeeded is dropped (as the stored history drops failed runs); entries for
    runs that are not evaluated stay as stored. Returns (picks, records, the history used)."""
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        by_task.setdefault(r["task_id"], []).append(r)
    align: dict[str, list[str | None]] = {}
    for runs in by_task.values():
        align.update(align_history(runs))
    pos = {}
    for runs in by_task.values():
        for k, r in enumerate(sorted(runs, key=lambda r: int(r["run_idx"]))):
            pos[r["run_id"]] = k
    picks: dict[str, dict] = {}
    records: dict[str, dict | None] = {}
    used: dict[str, list[dict]] = {}
    by_id = {r["run_id"]: r for r in rows}
    for k in range(max(pos.values()) + 1 if pos else 0):
        batch = [r for r in rows if pos[r["run_id"]] == k]
        hist = {}
        for r in batch:
            stored = json.loads(r.get("history_json") or "[]")
            h = []
            for e, rid in zip(stored, align[r["run_id"]]):
                if rid is None:
                    h.append(e)
                elif records.get(rid) is not None:
                    h.append(history_entry(by_id[rid], e, records[rid]))
            hist[r["run_id"]] = h
        mine = _rows_with(batch, hist)
        pk = predict(mine)
        for r in mine:
            p = pk[r["run_id"]]
            picks[r["run_id"]] = p
            used[r["run_id"]] = hist[r["run_id"]]
            ob = scoring.observe(by_id[r["run_id"]], (p["mem_idx"], p["cpu_idx"], p["gpu_idx"]), escalation)
            records[r["run_id"]] = ob["record"]
    return picks, records, used


def ratchet(rows: list[dict], picks: dict[str, dict], records: dict[str, dict | None]) -> dict:
    """Tasks stuck in a CPU ratchet (plan, O-14): CPU-node tasks with at least two evaluated
    runs where, for every run k >= 1, the request's CPU cell is the cell of the busiest-window
    value ``observe`` recorded for run k-1 at that run's (throttling) limit, and that request is
    below run k's busiest-window need."""
    by_task: dict[str, list[dict]] = {}
    for r in rows:
        if r["source"] != "gpu":
            by_task.setdefault(r["task_id"], []).append(r)
    n, stuck, stuck_ids = 0, 0, []
    for tid, runs in by_task.items():
        runs = sorted(runs, key=lambda r: int(r["run_idx"]))
        if len(runs) < 2:
            continue
        n += 1
        ok = True
        for a, b in zip(runs, runs[1:]):
            rec = records.get(a["run_id"])
            c = int(picks[b["run_id"]]["cpu_idx"])
            if (rec is None or not rec.get("throttled") or c != grid.cpu_cell(float(rec["peak_cores"]))
                    or grid.CPU_GRID[c] >= float(b["need_cores"]) - 1e-9):
                ok = False
                break
        if ok:
            stuck += 1
            stuck_ids.append(tid)
    return {"tasks": n, "stuck": stuck, "share": stuck / max(n, 1), "examples": stuck_ids[:10]}


# ── LHS and variance-based indices (O-13) ────────────────────────────────

GSA_ESCALATIONS = scoring.ESCALATIONS
GSA_SHAPES = tuple(SHAPES)


def lhs_settings(n: int = 256, seed: int = 0) -> list[Setting]:
    """`n` Latin-hypercube settings: OOM penalty on [0, 20] (uniform in log1p), delay on
    [0.1, 10] (log), attempt overhead on [0.005, 0.5] h (log), node shape and escalation
    (uniform categories), headroom on [1.0, 1.2], throttle inflation on [1.0, 1.5]. ``same``
    and ``human`` carry the failure penalty."""
    rng = np.random.default_rng(seed)
    d = 7
    u = (np.stack([rng.permutation(n) for _ in range(d)], axis=1) + rng.uniform(size=(n, d))) / n
    out = []
    for x in u:
        esc = GSA_ESCALATIONS[min(int(x[4] * len(GSA_ESCALATIONS)), len(GSA_ESCALATIONS) - 1)]
        out.append(Setting(oom=float(np.expm1(x[0] * np.log1p(20.0))), delay=float(10 ** (-1 + 2 * x[1])),
                           overhead=float(10 ** (np.log10(0.005) + x[2] * 2)),
                           shape=GSA_SHAPES[min(int(x[3] * len(GSA_SHAPES)), len(GSA_SHAPES) - 1)],
                           escalation=esc, headroom=float(1.0 + 0.2 * x[5]), throttle=float(1.0 + 0.5 * x[6]),
                           fail_penalty=esc in ("same", "human")))
    return out


def first_order(x: np.ndarray, y: np.ndarray, categorical: bool = False, bins: int = 8) -> float:
    """Var(E[y | x]) / Var(y) by binning x (quantile bins, or its categories): a first-order
    variance-based (Sobol) index estimated from a space-filling sample."""
    y = np.asarray(y, dtype=float)
    if y.var() <= 0:
        return 0.0
    if categorical:
        keys = np.asarray(x)
    else:
        edges = np.quantile(np.asarray(x, dtype=float), np.linspace(0, 1, bins + 1)[1:-1])
        keys = np.searchsorted(edges, np.asarray(x, dtype=float))
    mu = y.mean()
    s = sum((keys == k).sum() * (y[keys == k].mean() - mu) ** 2 for k in np.unique(keys))
    return float(s / len(y) / y.var())


def kendall_tau(a: list[str], b: list[str]) -> float:
    """Kendall tau between two rankings of the same items (no ties)."""
    ra = {v: i for i, v in enumerate(a)}
    rb = {v: i for i, v in enumerate(b)}
    items = [v for v in a if v in rb]
    conc = disc = 0
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            s = np.sign(ra[items[i]] - ra[items[j]]) * np.sign(rb[items[i]] - rb[items[j]])
            conc += s > 0
            disc += s < 0
    return float((conc - disc) / max(conc + disc, 1))


# ── in-cluster readers ───────────────────────────────────────────────────

PROB_VARIANTS = ("gbt-dist", "jev-pointer", "rl-pointer")


def pack(obj: dict) -> str:
    """{name: ndarray | json-able} -> gz npz, base64 (arrays) with a JSON sidecar."""
    arrays = {k: v for k, v in obj.items() if isinstance(v, np.ndarray)}
    meta = {k: v for k, v in obj.items() if not isinstance(v, np.ndarray)}
    buf = io.BytesIO()
    np.savez_compressed(buf, __meta__=np.frombuffer(json.dumps(meta, default=float).encode(), dtype=np.uint8), **arrays)
    return base64.b64encode(buf.getvalue()).decode()


def unpack(s: str) -> dict:
    z = np.load(io.BytesIO(base64.b64decode(s)), allow_pickle=False)
    out = {k: z[k] for k in z.files if k != "__meta__"}
    out.update(json.loads(z["__meta__"].tobytes().decode()))
    return out


def eval_rows(rows: list[dict]) -> list[dict]:
    """The evaluated rows (usable, val/test/ood), in run_id order: every array here is aligned to it."""
    return sorted((r for r in rows if dataset.usable(r) and r["split"] in ("val", "test", "ood")),
                  key=lambda r: r["run_id"])


def probs_arrays(table: list[dict], run_ids: list[str], variants=PROB_VARIANTS) -> dict:
    """``paper.probs_table`` rows -> per variant a uint32 [n, 51] array of probs x 1e5 (the
    export's 5 decimals, exactly), aligned to `run_ids`, and its stored request."""
    ix = {rid: i for i, rid in enumerate(run_ids)}
    out: dict = {}
    for v in variants:
        P = np.zeros((len(run_ids), N_MEM + N_CPU + N_GPU), dtype=np.uint32)
        pick = -np.ones((len(run_ids), 3), dtype=np.int16)
        thr = None
        for t in table:
            if t["variant"] != v or t["run_id"] not in ix:
                continue
            i = ix[t["run_id"]]
            pm, pc, pg = json.loads(t["probs"])
            P[i] = np.rint(np.asarray(pm + pc + pg, dtype=float) * 1e5).astype(np.uint32)
            pick[i] = (t["mem_idx"], t["cpu_idx"], t["gpu_idx"])
            thr = t.get("threshold")
        out[f"probs:{v}"], out[f"pick:{v}"], out[f"threshold:{v}"] = P, pick, thr
    return out


def dist_of(arr: np.ndarray) -> Dist:
    x = arr.astype(float) / 1e5
    return Dist(x[:, :N_MEM], x[:, N_MEM:N_MEM + N_CPU], x[:, N_MEM + N_CPU:])


@allbench_env.task(report=False)
async def ocost_probs(probs: flyte.io.File, corpus: flyte.io.File) -> str:
    """The O-0 probs export (``rt-paper-probs-k2s<k>``) cut to ``PROB_VARIANTS``, aligned to
    ``eval_rows``: packed arrays, inline."""
    import pandas as pd

    rows = eval_rows(await read_rows(corpus))
    path = await probs.download()
    df = pd.read_parquet(path, columns=["variant", "run_id", "mem_idx", "cpu_idx", "gpu_idx", "threshold", "probs"])
    df = df[df["variant"].isin(PROB_VARIANTS)]
    out = probs_arrays(df.to_dict("records"), [r["run_id"] for r in rows])
    out["run_ids_crc"] = _crc([r["run_id"] for r in rows])
    return pack(out)


def _crc(ids: list[str]) -> int:
    import zlib

    return zlib.crc32("\n".join(ids).encode())


def _sentinel() -> dict:
    return {"mem": -1, "cpu": -1, "gpu": -1}


def rules_tables(rows: list[dict]) -> dict:
    """Per row, every candidate knob's request on each axis, so that the rules can be re-tuned
    offline (``Tuner.rules``): the axes of ``arms._rules_one`` are separable, and -1 stands
    for "the static cell" (tuned separately)."""
    sent = _sentinel()
    g = TABLE_GRIDS
    out: dict = {}
    hist = [arms._hist(r) for r in rows]
    out["cuda"] = np.array([arms.mentions_cuda(r["task_code"]) for r in rows])
    out["has_mem"] = np.array([any("peak_mem_mib" in x for x in h) for h in hist])
    for mm in g["mm"]:
        out[f"M:{mm}"] = np.array([arms._rules_one(r, (mm, 1.0, 1.0), sent)["mem_idx"] for r in rows], dtype=np.int16)
    for mc in g["mc"]:
        out[f"C:{mc}"] = np.array([arms._rules_one(r, (1.0, mc, 1.0), sent)["cpu_idx"] for r in rows], dtype=np.int16)
    for mg in g["mg"]:
        out[f"G:{mg}"] = np.array([arms._rules_one(r, (1.0, 1.0, mg), sent)["gpu_idx"] for r in rows], dtype=np.int16)
    st = {**sent, "margin_c": 1.0, "margin_g": 1.0}
    for sm in g["sm"]:
        out[f"SZw:{sm}"] = np.array([arms._sized_one(r, (sm, 64.0, 1.0), st)["mem_idx"] for r in rows], dtype=np.int16)
    for b in g["base"]:
        for k in g["k"]:
            out[f"SZc:{b}:{k}"] = np.array([arms._sized_one(r, (1.0, b, k), st)["mem_idx"] for r in rows],
                                           dtype=np.int16)
    return out


def static_cells(train: list[dict]) -> dict:
    cpu = [r for r in train if r["source"] != "gpu"]
    need = np.array([r["need_mib"] for r in cpu])
    cores = np.array([r["need_cores"] for r in cpu])
    peaks = np.array([r["peak_gpu_gib"] for r in train if r["source"] == "gpu"] or [8.0])
    return {"mem": {str(q): grid.mem_cell(float(np.quantile(need, q))) for q in TABLE_GRIDS["q"]},
            "cpu": {str(q): grid.cpu_cell(float(np.quantile(cores, q))) for q in TABLE_GRIDS["q"]},
            "gpu": {str(q): grid.gpu_cell(float(np.quantile(peaks, q))) for q in TABLE_GRIDS["q"]}}


def run_index_gap(rows: list[dict]) -> dict:
    """O-19: rows whose run index exceeds their history length (an earlier run failed and was
    dropped from history, but the run index still shows), per split, platform and corpus."""
    out: dict = {}
    for r in rows:
        k = f"{r['split']}/{dataset.platform_of(r)}/{r['source']}"
        c = out.setdefault(k, [0, 0])
        c[0] += int(int(r["run_idx"]) > int(r["n_history"]))
        c[1] += 1
    return out


def _feats(rows: list[dict], workers: int = 1) -> dict[str, dict[str, float]]:
    """``features.row_features`` per run_id (about 0.15 ms a row; `workers` is unused)."""
    return {r["run_id"]: features.row_features(r) for r in rows}


def base_bundle(all_rows: list[dict], workers: int = 8, knn: bool = True) -> dict:
    """``ocost_base``'s content: the evaluated rows' ids, splits, run indices; the rules'
    candidate tables and static cells; the kNN gate's routing (``gating.novelty_knn`` at
    ``GATE_Q`` on val); O-19's counts; and the classical arms refit with the stations' grids
    (their knobs, and their picks, to check the tables against)."""
    usable = [r for r in all_rows if dataset.usable(r)]
    splits = dataset.by_split(all_rows)
    ev = eval_rows(all_rows)
    out: dict = {"run_ids": np.array([r["run_id"] for r in ev]), "run_ids_crc": _crc([r["run_id"] for r in ev]),
                 "run_idx": np.array([int(r["run_idx"]) for r in ev]),
                 "task_id": np.array([r["task_id"] for r in ev]), "o19": run_index_gap(ev)}
    out.update(rules_tables(ev))
    out["static_cells"] = static_cells(splits["train"])
    refit = {}
    for arm in ("static", "rules", "rules-sized"):
        fit, predict = arms.ARMS[arm]
        state = fit(splits["train"], splits["val"])
        pk = predict(state, ev)
        refit[arm] = {k: v for k, v in state.items() if k != "clf"}
        out[f"refit:{arm}"] = np.array([[pk[r["run_id"]][k] for k in ("mem_idx", "cpu_idx", "gpu_idx")] for r in ev],
                                       dtype=np.int16)
    out["refit_knobs"] = refit
    if knn:
        fts = _feats(usable, workers)
        sig = gating.novelty_knn(usable, fts)
        val = [sig[r["run_id"]] for r in usable if r["split"] == "val"]
        tau = float(np.quantile(val, gating.GATE_Q))
        out["knn"] = np.array([sig[r["run_id"]] for r in ev])
        out["gated_out"] = out["knn"] > tau
        out["knn_tau"] = tau
    return out


@allbench_env.task(report=False)
async def ocost_base(corpus: flyte.io.File, workers: int = 8) -> str:
    """``base_bundle`` on a release's corpus, packed, inline."""
    import asyncio

    rows = await read_rows(corpus)
    return pack(await asyncio.to_thread(base_bundle, rows, workers))


def selfhist_bundle(all_rows: list[dict], workers: int = 8, seed: int = 0, trees: bool = True) -> dict:
    """O-14: rules, rules-sized and the trees (refit, deterministic) on test and unseen, with
    the stored (oracle) history, with self-generated history (``replay``), and with the stored
    history plus test-retest noise (``NOISE``). Picks are aligned to the test+unseen rows in
    run_id order; ratchet counts per approach, split and platform. ``trees=False`` skips the
    trees (their 57 quantile models take over an hour to refit on 4 cores)."""
    splits = dataset.by_split(all_rows)
    rows = sorted((r for r in all_rows if dataset.usable(r) and r["split"] in ("test", "ood")),
                  key=lambda r: r["run_id"])
    ids = [r["run_id"] for r in rows]
    out: dict = {"run_ids": np.array(ids), "run_ids_crc": _crc(ids)}
    states = {}
    import time

    t0 = time.time()
    for arm in ("rules", "rules-sized", "gbt-dist")[:3 if trees else 2]:
        fit, _predict = arms.ARMS[arm]
        states[arm] = fit(splits["train"], splits["val"])
        print(f"[selfhist] fit {arm} {time.time() - t0:.0f}s", flush=True)
    out["knobs"] = {"rules": states["rules"], "rules-sized": states["rules-sized"],
                    "gbt-dist": {"threshold": states["gbt-dist"]["threshold"]} if trees else None}
    # the trees: everything but the history features is fixed per row; compute it once
    names = features.feature_names()
    base_feats = _feats(rows, workers) if trees else {}

    def tree_predict(batch: list[dict]) -> dict:
        X = np.array([[({**base_feats[r["run_id"]], **features.history_features(
            json.loads(r["history_json"]), json.loads(r["input_bytes_json"]))}).get(n, 0.0) for n in names]
            for r in batch], dtype=np.float32)
        return _tree_decode(states["gbt-dist"], X, batch)

    predictors = {"rules": lambda b: arms.predict_rules(states["rules"], b),
                  "rules-sized": lambda b: arms.predict_rules_sized(states["rules-sized"], b),
                  "gbt-dist": tree_predict}
    if not trees:
        predictors.pop("gbt-dist")
    rng = np.random.default_rng(seed)
    noisy = {lvl: {r["run_id"]: noisy_history(json.loads(r.get("history_json") or "[]"), rng, NOISE[lvl]) for r in rows}
             for lvl in NOISE}
    out["ratchet"] = {}
    for a, pred in predictors.items():
        for mode in ("oracle", "self", "noise-base", "noise-high"):
            if mode == "self":
                pk, recs, _used = replay(rows, pred)
            else:
                use = rows if mode == "oracle" else _rows_with(rows, noisy[mode.removeprefix("noise-")])
                pk = {}
                for i in range(0, len(use), 2000):
                    pk.update(pred(use[i:i + 2000]))
                recs = {r["run_id"]: scoring.observe(r, (pk[r["run_id"]]["mem_idx"], pk[r["run_id"]]["cpu_idx"],
                                                         pk[r["run_id"]]["gpu_idx"]))["record"] for r in rows}
            print(f"[selfhist] {a} {mode} {time.time() - t0:.0f}s", flush=True)
            out[f"pick:{a}:{mode}"] = np.array([[pk[i]["mem_idx"], pk[i]["cpu_idx"], pk[i]["gpu_idx"]] for i in ids],
                                               dtype=np.int16)
            for split in ("test", "ood"):
                for plat in ("flyte", "k8s"):
                    sub = [r for r in rows if r["split"] == split and dataset.platform_of(r) == plat]
                    out["ratchet"][f"{a}/{mode}/{split}/{plat}"] = ratchet(sub, pk, recs)
    return out


def _tree_decode(state: dict, X: np.ndarray, batch: list[dict]) -> dict:
    """``arms.predict_gbt_dist`` on a precomputed feature matrix."""
    from ..bench.arms import quantiles_to_cell_probs

    levels = np.array(state["levels"])
    p_gpu = state["clf"].predict_proba(X)[:, 1]
    Q = {k: np.stack([m.predict(X) for m in state[k]], axis=1) for k in ("mem", "cpu", "gpu")}
    probs = {}
    for i, r in enumerate(batch):
        pm = quantiles_to_cell_probs(Q["mem"][i], levels, arms._MEM_EDGES)
        pc = quantiles_to_cell_probs(Q["cpu"][i], levels, arms._CPU_EDGES)
        pg_cells = quantiles_to_cell_probs(Q["gpu"][i], levels, arms._GPU_EDGES)
        probs[r["run_id"]] = (pm, pc, np.concatenate([[1.0 - p_gpu[i]], p_gpu[i] * pg_cells]))
    return arms.decode_all(probs, state["threshold"])


@allbench_env.task(report=False)
async def ocost_selfhist(corpus: flyte.io.File, workers: int = 8, trees: bool = True) -> str:
    """``selfhist_bundle`` on a release's corpus, packed, inline."""
    import asyncio

    from threadpoolctl import threadpool_limits

    rows = await read_rows(corpus)

    def run():
        # OpenMP sizes its pool to the node's cores, not the pod's CPU quota: the trees'
        # fits were throttled into spot reclaims (rt-ocost-selfhist-2/-4). Cap it.
        with threadpool_limits(limits=workers):
            return selfhist_bundle(rows, workers, 0, trees)

    return pack(await asyncio.to_thread(run))


#: The history features (``features.history_features``): the only columns O-14 changes.
HIST_FEATURES = tuple(sorted(features.history_features([], {})))
#: What the replay reads off an evaluated row beyond the rows export's scoring columns.
REPLAY_COLS = ("run_id", "task_id", "run_idx", "history_json", "inputs_desc", "input_bytes_json")


def tree_data(all_rows: list[dict]) -> dict:
    """O-14's trees on the laptop (spot pods did not live long enough to refit them,
    rt-ocost-selfhist-2..6): the trees' training and validation matrices and targets
    (``arms.fit_gbt_dist``'s inputs, float32 as ``arms._matrix`` builds them), and for the
    test+unseen rows the feature matrix plus what ``replay`` needs."""
    splits = dataset.by_split(all_rows)
    out: dict = {"names": np.array(features.feature_names())}
    for s in ("train", "val"):
        rows = splits[s]
        out[f"X:{s}"] = arms._matrix(rows)
        out[f"run_ids:{s}"] = np.array([r["run_id"] for r in rows])
        out[f"is_gpu:{s}"] = np.array([r["source"] == "gpu" for r in rows])
        cpu = [r for r in rows if r["source"] != "gpu"]
        out[f"y_mem:{s}"] = np.log2([r["need_mib"] for r in cpu]) if cpu else np.zeros(0)
        out[f"y_cpu:{s}"] = np.log2([max(r["need_cores"], 0.05) for r in cpu]) if cpu else np.zeros(0)
        out[f"y_gpu:{s}"] = np.log2([max(r["peak_gpu_gib"], 0.1) for r in rows if r["source"] == "gpu"] or [1.0])
    ev = sorted((r for r in all_rows if dataset.usable(r) and r["split"] in ("test", "ood")), key=lambda r: r["run_id"])
    out["X:eval"] = arms._matrix(ev)
    # as JSON metadata, not numpy strings: a fixed-width unicode array is as wide as the
    # longest history, gigabytes over 23k rows (rt-ocost-treedata-2 never finished packing)
    for c in REPLAY_COLS:
        out[f"eval:{c}"] = [str(r.get(c) if r.get(c) is not None else "") for r in ev]
    out["run_ids_crc"] = _crc([r["run_id"] for r in ev])
    return out


def fit_trees(td: dict, val_rows: list[dict]) -> dict:
    """``arms.fit_gbt_dist`` from ``tree_data``'s matrices (the same estimators, seeds, targets
    and threshold tuning), so the refit equals the stations' trees."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    from ..bench.arms import DIST_QUANTILES, _gbt

    X, g = td["X:train"], td["is_gpu:train"].astype(bool)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, random_state=0).fit(X, g)
    state = {"levels": list(DIST_QUANTILES), "clf": clf,
             "mem": [_gbt(float(q)).fit(X[~g], td["y_mem:train"]) for q in DIST_QUANTILES],
             "cpu": [_gbt(float(q)).fit(X[~g], td["y_cpu:train"]) for q in DIST_QUANTILES],
             "gpu": [_gbt(float(q)).fit(X[g], td["y_gpu:train"]) for q in DIST_QUANTILES], "threshold": 0.5}
    by_id = {r["run_id"]: r for r in val_rows}
    vrows = [by_id[i] for i in td["run_ids:val"]]
    probs = {}
    for k, v in _tree_decode(state, td["X:val"], vrows).items():
        probs[k] = tuple(np.asarray(x) for x in v["probs"])
    state["threshold"] = arms._tune(arms.GPU_THRESHOLDS, lambda t: arms.decode_all(probs, t), vrows)
    return state


def tree_predictor(state: dict, td: dict):
    """rows (with a replaced ``history_json``) -> picks: the stored feature row with its history
    features recomputed."""
    names = list(td["names"])
    hcols = [names.index(h) for h in HIST_FEATURES]
    pos = {rid: i for i, rid in enumerate(td["eval:run_id"])}

    def predict(batch: list[dict]) -> dict:
        X = td["X:eval"][[pos[r["run_id"]] for r in batch]].copy()
        for i, r in enumerate(batch):
            hf = features.history_features(json.loads(r["history_json"] or "[]"), json.loads(r["input_bytes_json"]))
            X[i, hcols] = [hf[h] for h in HIST_FEATURES]
        return _tree_decode(state, X, batch)

    return predict


@allbench_env.task(report=False)
async def ocost_treedata(corpus: flyte.io.File) -> str:
    """``tree_data`` on a release's corpus, packed, inline."""
    import asyncio

    rows = await read_rows(corpus)
    return pack(await asyncio.to_thread(tree_data, rows))


__all__ = ["Engine", "Setting", "NEUTRAL", "Tuner", "lhs_settings", "replay", "ratchet"]
_ = (replace, k8s)
