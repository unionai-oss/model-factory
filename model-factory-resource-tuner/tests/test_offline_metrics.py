"""Round 25 (O-4..O-7, O-21, O-22): the in-cluster offline-metrics bundle, shaped locally.

``offline_metrics`` runs only on the cluster; these pin its lookups against
``scoring`` (every request's cost, the cheapest request, the penalty settings,
the HEAD cost model), the code-lookup baseline and the calibration records.
"""

from __future__ import annotations

import json
from random import Random

import numpy as np
import pytest

from resource_tuner.bench import dataset as mem_dataset
from resource_tuner.bench_all import arms as all_arms
from resource_tuner.bench_all import dataset, grid, k8s, scoring
from resource_tuner.bench_all import offline_metrics as om
from resource_tuner.bench_cpu import dataset as cpu_dataset
from resource_tuner.bench_gpu import dataset as gpu_dataset
from test_bench_all import _cpu_measure, _gpu_measure, _mem_measure


@pytest.fixture(scope="module")
def rows():
    rng = Random(0)
    parts = []
    for ds, fake, n in ((mem_dataset, _mem_measure, 4), (cpu_dataset, _cpu_measure, 4), (gpu_dataset, _gpu_measure, 6)):
        rs = ds.generate_runs(n, seed=1)
        parts.append(ds.attach_history([ds.attach_measurement(r, fake(r, rng)) for r in rs]))
    return dataset.with_k8s(dataset.unify(*parts))


def _fresh(r):
    return {k: v for k, v in r.items() if not k.startswith("_")}


def test_cost_tensor_matches_cost(rows):
    rng = np.random.default_rng(1)
    for r in [_fresh(r) for r in rows if dataset.usable(r)][:40]:
        t = om.cost_tensor(r)
        for _ in range(8):
            a = (int(rng.integers(grid.N_MEM)), int(rng.integers(grid.N_CPU)), int(rng.integers(grid.N_GPU)))
            assert t[a] == pytest.approx(scoring.cost(r, *a).cost, rel=1e-9)
        act, mc = om.cheapest_of(r, t)
        assert act == scoring.cheapest_action(_fresh(r))
        assert mc == pytest.approx(scoring.min_cost(_fresh(r)), rel=1e-9)


def test_head_model_and_settings(rows):
    gpu = [_fresh(r) for r in rows if dataset.usable(r) and r["source"] == "gpu"]
    cpu = [_fresh(r) for r in rows if dataset.usable(r) and r["source"] != "gpu"]
    for r in gpu[:10]:
        pc = om.pod_costs(r)
        with om.gpu_attempts_cap(4):
            for g in range(grid.N_GPU):
                assert pc["t_head"][0, 0, g] == pytest.approx(scoring.cost(_fresh(r), 0, 0, g).cost, rel=1e-9)
        assert scoring.cost(_fresh(r), 0, 0, 3).cost == pytest.approx(pc["t"][0, 0, 3], rel=1e-9)  # back at 6
    for r in (cpu + gpu)[:20]:
        pc = om.pod_costs(r)
        base = scoring.oracle_cost(r)
        for s in om.SENS:
            oom, delay = om.SETTINGS[s]
            ts, cheapest = pc["sens"][s]
            for a in [(3, 2, 0), (8, 5, 0), (0, 0, 4)]:
                x = scoring.raw_cost(r, *a)
                want = x.cost + oom * base * (x.attempts - 1) + delay * base * (x.slowdown - 1.0)
                assert ts[a] == pytest.approx(want, rel=1e-9, abs=1e-12)
            want_min = min(scoring.raw_cost(r, *a).cost + oom * base * (scoring.raw_cost(r, *a).attempts - 1)
                           + delay * base * (scoring.raw_cost(r, *a).slowdown - 1.0) for a in scoring.candidate_actions(r))
            assert cheapest == pytest.approx(want_min, rel=1e-9)


def test_lookup_flags(rows):
    r = next(_fresh(r) for r in rows if dataset.usable(r) and r["source"] == "mem")
    pc = om.pod_costs(r)
    lab = scoring.oracle_action(r)
    x = om.lookup(r, pc, lab, True)
    assert x["first_ok"] and not x["failed"] and x["cause"] == 0
    assert x["ratio"] == pytest.approx(scoring.cost(r, *lab).cost / scoring.min_cost(_fresh(r)), rel=1e-9)
    big = (lab[0], lab[1], 17)  # the largest GPU for a CPU task
    y = om.lookup(r, pc, big, True)
    assert y["gpu_on_cpu"] and y["over"] and y["cause"] == 1 and y["ratio"] > 10
    assert y["axis"][2] == pytest.approx(x["ratio"] if lab[2] == pc["cheap"][2] else y["axis"][2])
    if lab[0] > 0:
        z = om.lookup(r, pc, (0, lab[1], 0), False)
        assert not z["first_ok"] and z["mem_oom_first"]


def test_code_lookup_scales_by_size(rows):
    by_id = {r["run_id"]: r for r in rows}
    idx = om.train_index(rows)
    tr = next(r for r in rows if dataset.usable(r) and r["split"] == "train" and r["source"] == "mem"
              and dataset.platform_of(r) == "flyte")
    probe = {**tr, "run_id": "x", "split": "test"}
    a = om.lookup_request(probe, by_id, idx, 1.0)
    assert a is not None and a[2] == grid.NO_GPU
    # same size: the copied memory need is the training run's (up to grid rounding of the same need)
    sizes = json.loads(tr["input_bytes_json"])
    if sum(sizes.values()) and all(om._total(x) == om._total(tr) for x in idx[(tr["source"], tr["task_code"])]):
        assert a[0] == grid.mem_cell(tr["need_mib"])
    twice = {**probe, "input_bytes_json": json.dumps({k: 2 * v for k, v in sizes.items()})}
    b = om.lookup_request(twice, by_id, idx, 1.0)
    assert b[0] >= a[0]
    assert om.lookup_request({**probe, "task_code": "def nothing(): pass"}, by_id, idx, 1.0) is None
    jb = {**probe, "platform": "k8s", "twin_of": tr["run_id"], "task_code": "module", "staging": "init-tmpfs"}
    c = om.lookup_request(jb, by_id, idx, 1.0)
    w = k8s.workload_peak_mib(tr["need_mib"])
    want = grid.mem_cell(k8s.twin_need_mib(k8s.flyte_need_mib(w), sizes, "init-tmpfs"))
    near = min(idx[(tr["source"], tr["task_code"])], key=lambda x: (abs(np.log(om._total(tr) / om._total(x))), x["run_id"]))
    if near["run_id"] == tr["run_id"]:
        assert c[0] == want


def test_calibration_records():
    row = {"source": "mem", "label_mem": 3, "label_cpu": 2, "label_gpu": 0}
    pm = [0.0] * grid.N_MEM
    pm[3] = 1.0
    pc = [1 / grid.N_CPU] * grid.N_CPU
    pg = [1.0] + [0.0] * (grid.N_GPU - 1)
    rec = om.calib_records([pm, pc, pg], row)
    assert rec["mem"]["p"] == 1.0 and rec["mem"]["hit"] and rec["mem"]["c80"] and rec["mem"]["u95"]
    assert rec["needs_gpu"]["hit"] and rec["needs_gpu"]["p"] == 1.0
    s = om.calib_summary([rec, rec])
    assert s["mem"]["nll"] == pytest.approx(0.0) and s["mem"]["ece"] == pytest.approx(0.0)
    assert s["cpu"]["nll"] == pytest.approx(np.log(grid.N_CPU))
    grow = {"source": "gpu", "label_mem": -1, "label_cpu": -1, "label_gpu": 5}
    pg2 = [0.0] * grid.N_GPU
    pg2[5] = 1.0
    r2 = om.calib_records([pm, pc, pg2], grow)
    assert set(r2) == {"gpu", "needs_gpu"} and r2["gpu"]["hit"]


def test_build_and_pack(rows):
    rows = [_fresh(r) for r in rows]
    splits = dataset.by_split(rows)
    ev = [r for r in rows if dataset.usable(r) and r["split"] in ("val", "test", "ood")]
    recs = []
    for name in ("static", "rules-sized"):
        fit, predict = all_arms.ARMS[name]
        st = fit(splits["train"], splits["val"] or splits["test"])
        for rid, p in predict(st, ev).items():
            recs.append({"variant": name, "run_id": rid, "mem_idx": p["mem_idx"], "cpu_idx": p["cpu_idx"],
                         "gpu_idx": p["gpu_idx"], "probs": ""})
    rng = np.random.default_rng(0)
    for r in ev:
        probs = [list(rng.dirichlet(np.ones(n))) for n in (grid.N_MEM, grid.N_CPU, grid.N_GPU)]
        recs.append({"variant": "gbt-dist", "run_id": r["run_id"], "mem_idx": int(np.argmax(probs[0])),
                     "cpu_idx": int(np.argmax(probs[1])), "gpu_idx": int(np.argmax(probs[2])), "probs": json.dumps(probs)})
    b = om.build(rows, [(recs, {"arm": "x"})])
    m, a = b["meta"], b["arrays"]
    assert m["n_pods"] == len(ev) and a["ratio"].shape == (len(m["variants"]), len(ev))
    assert {"code-lookup", "code-lookup-cheap", "code-lookup-hist", "rules-sized", "gbt-dist"} <= set(m["variants"])
    assert m["check_max_rel_err"] < 2e-3  # float32 storage
    assert np.nanmin(a["ratio"].astype(float)) >= 1 - 1e-3  # nothing beats the cheapest request (no GPU on CPU tasks here)
    assert "test/all" in m["calib"]["gbt-dist"] or "val/all" in m["calib"]["gbt-dist"]
    u = om.unpack(om.pack(b))
    assert np.array_equal(u["arrays"]["flags"], a["flags"]) and u["meta"]["variants"] == m["variants"]
