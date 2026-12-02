"""Round 25 recalibration (``scoring.CALIBRATIONS``): ``k8s-2`` is the cost model as it was,
``rt-k8sval-3`` the one refit on the C-1 real-pod probe (rt-k8sval-3-main-2). The default
calibration is byte-identical to the model before the switch; under the new one the cost
moves the way the probe says, the vectorized engine still equals ``scoring``, and the probe's
own per-run outcomes are predicted within the probe's reported accuracy."""

from __future__ import annotations

import csv
import hashlib
import math
from pathlib import Path
from random import Random

import numpy as np
import pytest

from resource_tuner.bench import dataset as mem_dataset
from resource_tuner.bench_all import dataset, grid, offline_cost as oc, offline_decode as od, scoring
from resource_tuner.bench_cpu import dataset as cpu_dataset
from resource_tuner.bench_gpu import dataset as gpu_dataset

from test_bench_all import _cpu_measure, _gpu_measure, _mem_measure

NEW = "rt-k8sval-3"
PROBE = Path(__file__).resolve().parents[1] / "research_log" / "2026-12-02-round-25-c1-probe"


@pytest.fixture(scope="module")
def ev():
    rng = Random(0)
    parts = []
    for ds, fake, n in ((mem_dataset, _mem_measure, 4), (cpu_dataset, _cpu_measure, 4), (gpu_dataset, _gpu_measure, 6)):
        rows = ds.generate_runs(n, seed=1)
        parts.append(ds.attach_history([ds.attach_measurement(r, fake(r, rng)) for r in rows]))
    return oc.eval_rows(dataset.with_k8s(dataset.unify(*parts)))


def _digest() -> str:
    h = hashlib.sha256()
    for j in range(0, grid.N_MEM, 3):
        for k in range(0, grid.N_CPU, 3):
            r = od.synthetic_cpu_row(j, k)
            h.update(scoring.reward_tensor(r).tobytes())
            for esc in ("x2", "human"):
                h.update(repr(scoring.cost(dict(r), max(j - 1, 0), max(k - 1, 0), 0, esc).__dict__).encode())
    for i in range(0, grid.N_GPU - 1, 4):
        h.update(scoring.reward_tensor(od.synthetic_gpu_row(i)).tobytes())
    return h.hexdigest()


# ── the default is unchanged ────────────────────────────────────────────


def test_default_calibration_is_byte_identical():
    """The digest was taken at c646651, before ``calibration`` existed (and reproduced after it)."""
    assert scoring.DEFAULT_CALIBRATION == "k8s-2"
    assert _digest() == "d4d7a724d6fd69378219fa3b28c699b133212e2d9008d4bcded9adf159505625"


def test_explicit_default_equals_implicit(ev):
    rng = np.random.default_rng(0)
    for r in ev[::5]:
        a = (int(rng.integers(grid.N_MEM)), int(rng.integers(grid.N_CPU)), int(rng.integers(grid.N_GPU)))
        assert scoring.cost(dict(r), *a).__dict__ == scoring.cost(dict(r), *a, calibration="k8s-2").__dict__
        assert scoring.min_cost(dict(r)) == scoring.min_cost(dict(r), calibration="k8s-2")
        assert scoring.cheapest_action(dict(r)) == scoring.cheapest_action(dict(r), calibration="k8s-2")
        assert np.array_equal(scoring.reward_tensor(dict(r)), scoring.reward_tensor(dict(r), calibration="k8s-2"))
        assert scoring.observe(dict(r), a) == scoring.observe(dict(r), a, calibration="k8s-2")
    preds = {r["run_id"]: {"mem_idx": r["label_mem"] if r["label_mem"] >= 0 else 0,
                           "cpu_idx": max(r["label_cpu"], 0), "gpu_idx": r["label_gpu"]} for r in ev}
    assert scoring.score([dict(r) for r in ev], preds, "cheapest") == \
        scoring.score([dict(r) for r in ev], preds, "cheapest", calibration="k8s-2")


def test_unknown_calibration_raises(ev):
    with pytest.raises(ValueError):
        scoring.cost(dict(ev[0]), 0, 0, 0, calibration="k8s-3")


def test_calibrations_cache_apart(ev):
    """One row dict scored under both calibrations keeps both oracles (no stale cache)."""
    r = dict(next(x for x in ev if x["source"] == "cpu"))
    a, b = scoring.min_cost(r), scoring.min_cost(r, calibration=NEW)
    assert scoring.min_cost(r) == a and scoring.min_cost(r, calibration=NEW) == b
    assert scoring.min_cost(dict(r)) == a


# ── the new calibration moves the cost the way the probe says ─────────────


def test_fail_line_and_throttle_k():
    row = {"need_mib": 1060.0, "source": "mem"}
    assert scoring.fail_line_mib(row) == 1060.0
    assert scoring.fail_line_mib(row, NEW) == pytest.approx(1000.0)
    assert scoring.fail_line_mib({**row, "cg_need_mib": 700.0}, NEW) == 700.0
    assert scoring.fail_line_mib({**row, "cg_need_mib": None}, NEW) == pytest.approx(1000.0)
    assert scoring.throttle_k(row) == 1.0
    assert scoring.throttle_k(row, NEW) == 1.10
    assert scoring.throttle_k({"source": "cpu"}, NEW) == 1.56
    assert scoring.throttle_k({"source": "gpu"}, NEW) == 1.0


def test_new_calibration_is_monotone_where_expected(ev):
    """Under rt-k8sval-3: stretch >= the fluid model's (equal where nothing throttles) and
    non-increasing in the CPU limit; no request takes more attempts than under k8s-2 (the
    line is lower); above the fit line, at a fixed CPU cell, cost rises with memory; GPU
    tasks cost what they did."""
    for r in ev:
        if r["source"] == "gpu":
            for g in range(grid.N_GPU):
                assert scoring.cost(dict(r), 0, 0, g, calibration=NEW).cost == scoring.cost(dict(r), 0, 0, g).cost
            continue
        st_old = np.array([scoring.stretch(r, c) for c in grid.CPU_GRID])
        st_new = np.array([scoring.stretch(r, c, NEW) for c in grid.CPU_GRID])
        assert (st_new >= st_old - 1e-12).all()
        assert np.allclose(st_new[st_old == 1.0], 1.0)
        assert (np.diff(st_new) <= 1e-12).all()
        for m in range(grid.N_MEM):
            assert len(scoring.mem_attempts(r, m, calibration=NEW)) <= len(scoring.mem_attempts(r, m))
        line = scoring.fail_line_mib(r, NEW)
        fit = next(i for i, x in enumerate(grid.MEMORY_GRID_MIB) if x >= line)
        assert fit <= int(r["label_mem"])
        for c in (0, int(r["label_cpu"]), grid.N_CPU - 1):
            cs = [scoring.cost(dict(r), m, c, grid.NO_GPU, calibration=NEW).cost for m in range(fit, grid.N_MEM)]
            assert all(b >= a - 1e-12 for a, b in zip(cs, cs[1:]))
            assert all(scoring.cost(dict(r), m, c, grid.NO_GPU, calibration=NEW).attempts == 1
                       for m in range(fit, grid.N_MEM))


def test_cells_between_the_lines_now_succeed():
    """A request between need / 1.06 and need OOMs under k8s-2 and runs under rt-k8sval-3."""
    row = {"run_id": "x", "source": "mem", "need_mib": 1050.0, "t_peak_frac": 0.5, "mean_cores": 1.0,
           "need_cores": 1.0, "cpu_series_json": "[]", "label_mem": grid.mem_cell(1050.0), "label_cpu": 3,
           "label_gpu": grid.NO_GPU, "peak_gpu_gib": float("nan")}
    m = grid.MEMORY_GRID_MIB.index(1024)
    assert scoring.cost(dict(row), m, 3, 0).attempts == 2
    o = scoring.cost(dict(row), m, 3, 0, calibration=NEW)
    assert o.attempts == 1 and o.first_ok
    assert scoring.observe(dict(row), (m, 3, 0), calibration=NEW)["oom"] is False
    assert scoring.observe(dict(row), (m, 3, 0))["oom"] is True


@pytest.mark.parametrize("esc", ("x2", "human", "same"))
def test_engine_is_scoring_under_the_new_calibration(ev, esc):
    rng = np.random.default_rng(3)
    e = oc.Engine(ev)
    P = e.price(oc.Setting(escalation=esc, calibration=NEW))
    g = np.where(rng.random(len(ev)) < 0.6, 0, rng.integers(0, grid.N_GPU, len(ev)))
    picks = np.stack([rng.integers(0, grid.N_MEM, len(ev)), rng.integers(0, grid.N_CPU, len(ev)), g], axis=1)
    c, f, a = e.cost(P, picks)
    for r, p, ci, fi, ai in zip(ev, picks, c, f, a):
        o = scoring.cost(dict(r), *map(int, p), escalation=esc, calibration=NEW)
        assert ci == pytest.approx(o.cost, rel=1e-12)
        assert (fi, ai) == (o.failed, o.attempts)
    assert np.allclose(P.min_cost, [scoring.min_cost(dict(r), esc, NEW) for r in ev], rtol=1e-12)
    assert np.allclose(P.base, [scoring.oracle_cost(dict(r), NEW) for r in ev], rtol=1e-12)


def test_engine_tensor_is_reward_tensor_under_the_new_calibration(ev):
    e = oc.Engine(ev)
    P = e.price(oc.Setting(calibration=NEW))
    for i in range(0, len(ev), 11):
        r = ev[i]
        if r["source"] == "gpu":
            continue
        T = scoring.reward_tensor(dict(r), calibration=NEW)
        assert np.allclose(P.cpu_tot[e.pos[i]] / P.min_cost[i], T[:, :, 0], rtol=1e-10)


# ── the probe's own rows ────────────────────────────────────────────────


def _csv(name):
    p = PROBE / name
    if not p.exists():
        pytest.skip(f"{p} not present")
    with open(p) as f:
        return list(csv.DictReader(f))


def test_probe_c1b_survival_below_the_label():
    """C-1b: 393 runs one and two cells below the label. First-attempt survival predicted by
    ``mem_attempts``: k8s-2 72% (reported 72%), rt-k8sval-3 80% (reported 80%); with each run's
    own cgroup line (peak x 1.05) as ``cg_need_mib``, 93%."""
    recs = [r for r in _csv("c1b-runs.csv") if int(r["d"]) > 0]
    assert len(recs) == 393
    acc = {}
    for name, cal, cg in (("old", "k8s-2", False), ("new", NEW, False), ("cg", NEW, True)):
        hit = []
        for r in recs:
            row = {"need_mib": float(r["need_mib"])}
            if cg:
                row["cg_need_mib"] = float(r["cg_peak_mib"]) * scoring.CG_HEADROOM
            m = grid.MEMORY_GRID_MIB.index(int(float(r["cell_mib"])))
            ok_pred = scoring.mem_attempts(row, m, calibration=cal)[0][1]
            hit.append(ok_pred == (r["outcome"] == "ok"))
        acc[name] = float(np.mean(hit))
    assert acc["old"] == pytest.approx(0.718, abs=0.005)
    assert acc["new"] >= 0.79
    assert acc["cg"] >= 0.92


def test_probe_c1c_stretch_within_the_fit_error():
    """C-1c: 1,047 throttled pods. Measured / predicted stretch under rt-k8sval-3: median within
    5% of 1 per corpus (RightSizeCPU below the window was 1.14 under k8s-2), median |log error|
    at the probe's fits (0.090 RightSizeCPU, 0.119 RightSizeMem; 0.125 for the fluid model)."""
    recs = _csv("c1c-runs.csv")
    assert len(recs) == 1047
    for src, err in (("cpu", 0.091), ("mem", 0.121)):
        rr = [r for r in recs if r["source"] == src]
        pred = np.array([1 + scoring.throttle_k({"source": src}, NEW) * (float(r["pred"]) - 1) for r in rr])
        meas = np.array([float(r["meas"]) for r in rr])
        lr = np.log(meas / pred)
        assert abs(math.exp(np.median(lr)) - 1) < 0.05
        assert np.median(np.abs(lr)) <= err
        below = np.array([r["below_window"] == "True" for r in rr])
        assert 0.9 <= float(np.median(meas[below] / pred[below])) <= 1.1
    cpu_below = [r for r in recs if r["source"] == "cpu" and r["below_window"] == "True"]
    old = np.median([float(r["meas"]) / float(r["pred"]) for r in cpu_below])
    assert old > 1.1  # the fluid model's 10-15% optimism the probe found
