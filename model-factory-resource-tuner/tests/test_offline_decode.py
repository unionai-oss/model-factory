"""Round 25 (O-12, O-18): the offline decoders and the per-pod lookups, on synthetic rows.

``o12_decode`` / ``o12_counterfactual`` only run on the cluster after every download; these pin
the pure functions they call so a shape or an off-by-one fails here.
"""

from __future__ import annotations

import json
from random import Random

import numpy as np
import pytest

from resource_tuner.bench import dataset as mem_dataset
from resource_tuner.bench import hybrid
from resource_tuner.bench.scoring import bayes_mem_index
from resource_tuner.bench_all import dataset, grid, scoring
from resource_tuner.bench_all import offline_decode as od
from resource_tuner.bench_cpu import dataset as cpu_dataset
from resource_tuner.bench_cpu import scoring as cpu_scoring
from resource_tuner.bench_cpu.scoring import decode_index as cpu_decode
from resource_tuner.bench_gpu import dataset as gpu_dataset
from resource_tuner.bench_gpu import scoring as gpu_scoring
from resource_tuner.bench_gpu.scoring import decode_index as gpu_decode
from test_bench_all import _cpu_measure, _gpu_measure, _mem_measure


@pytest.fixture(scope="module")
def rows():
    rng = Random(0)
    parts = []
    for ds, fake, n in ((mem_dataset, _mem_measure, 4), (cpu_dataset, _cpu_measure, 4), (gpu_dataset, _gpu_measure, 6)):
        rs = ds.generate_runs(n, seed=1)
        parts.append(ds.attach_history([ds.attach_measurement(r, fake(r, rng)) for r in rs]))
    allr = dataset.with_k8s(dataset.unify(*parts))
    return [r for r in allr if dataset.usable(r) and r["split"] in ("val", "test", "ood")]


@pytest.fixture(scope="module")
def tables():
    return od.synthetic_tables()


def _dists(rng, n, zero_rest=False):
    out = []
    for k in (grid.N_MEM, grid.N_CPU, grid.N_GPU):
        P = np.round(rng.dirichlet(np.ones(k) * 0.3, size=n), 5)
        out.append(P)
    if zero_rest:
        out[2][0] = 0.0
        out[2][0, 0] = 1.0
    return out


def test_synthetic_truths_sit_in_their_cells():
    for j in range(grid.N_MEM):
        assert grid.mem_cell(od.mem_interior(j)) == j
    for k in range(grid.N_CPU):
        r = od.synthetic_cpu_row(0, k)
        assert grid.cpu_cell(r["need_cores"]) == k == r["label_cpu"]
    for i in range(grid.N_GPU - 1):
        r = od.synthetic_gpu_row(i)
        assert r["label_gpu"] >= 1
        assert scoring.oracle_cost(dict(r)) > 0


def test_mem_dollar_matrix_is_scoring_cost(tables):
    tc, _ = tables
    M = od.mem_dollar_matrices(tc)
    for c, m, j in ((3, 5, 7), (0, 2, 2), (10, 9, 4), (15, 0, 16)):
        row = od.synthetic_cpu_row(j, c)
        want = scoring.cost(row, m, c, grid.NO_GPU).cost / scoring.min_cost(od.synthetic_cpu_row(j, c))
        assert M[c, m, j] == pytest.approx(want, rel=1e-9)


def test_decode_stations_matches_scoring_decode():
    rng = np.random.default_rng(0)
    PM, PC, PG = _dists(rng, 300, zero_rest=True)
    for theta in (0.05, 0.3, 0.9):
        got = od.decode_stations(PM, PC, PG, theta)
        for i in range(len(PM)):
            want = scoring.decode((PM[i], PC[i], PG[i]), theta, cpu_decode, bayes_mem_index, gpu_decode)
            assert tuple(got[i]) == want, i


def test_decode_cost_is_per_axis_bayes(tables):
    tc, _ = tables
    M = od.mem_dollar_matrices(tc)
    rng = np.random.default_rng(1)
    PM, PC, PG = _dists(rng, 200)
    got = od.decode_cost(PM, PC, PG, 0.4, M)
    for i in range(len(PM)):
        c = cpu_scoring.bayes_index(PC[i])
        m = int(np.argmin(M[c] @ (PM[i] / PM[i].sum())))
        g = grid.NO_GPU if PG[i][0] >= 0.4 else 1 + gpu_scoring.bayes_index(PG[i][1:] / PG[i][1:].sum())
        assert tuple(got[i]) == (m, c, g)


def test_joint_expected_ratio_is_the_independent_mixture(tables):
    tc, tg = tables
    rng = np.random.default_rng(2)
    PM, PC, PG = _dists(rng, 3)
    E = od.expected_ratio(PM, PC, PG, tc, tg)
    for i in range(3):
        pm, pc, pg = (x[i] / x[i].sum() for x in (PM, PC, PG))
        want = np.zeros(od.N_ACT)
        for j in range(grid.N_MEM):
            for k in range(grid.N_CPU):
                want += pg[0] * pm[j] * pc[k] * tc[j * grid.N_CPU + k]
        for g in range(1, grid.N_GPU):
            want += pg[g] * tg[g - 1]
        assert np.allclose(E[i], want, rtol=1e-5)
    picks = od.decode_joint(E, PG)
    flat = np.ravel_multi_index(picks.T, (grid.N_MEM, grid.N_CPU, grid.N_GPU))
    assert (flat == E.argmin(1)).all()
    th = od.decode_joint(E, PG, theta=0.0)  # every pod has P(none) >= 0: never a GPU
    assert (th[:, 2] == grid.NO_GPU).all()
    th = od.decode_joint(E, PG, theta=1.01)  # never no GPU
    assert (th[:, 2] != grid.NO_GPU).all()


def test_ratio_lookup_and_cheapest_match_scoring(rows):
    R = od._ratio_tensors(rows, workers=1)
    rng = np.random.default_rng(3)
    picks = np.stack([rng.integers(0, grid.N_MEM, len(rows)), rng.integers(0, grid.N_CPU, len(rows)),
                      rng.integers(0, grid.N_GPU, len(rows))], 1)
    got = od.ratios_of(R, picks)
    for i, r in enumerate(rows):
        r = dict(r)
        want = scoring.cost(r, *picks[i]).cost / scoring.min_cost(r)
        assert got[i] == pytest.approx(want, rel=1e-5)
        assert od.cheapest_cells(R[i], r["source"] == "gpu") == scoring.cheapest_action(r)


def test_temper_and_pool2():
    rng = np.random.default_rng(4)
    z = rng.normal(size=(5, 17))
    p5 = np.exp(z / 5) / np.exp(z / 5).sum(1, keepdims=True)
    p2 = np.exp(z / 2) / np.exp(z / 2).sum(1, keepdims=True)
    assert np.allclose(od.temper(p5, 5 / 2), p2)
    assert np.allclose(od.temper(p5, 1.0), p5)
    q = p5.copy()
    q[:, 3] = 0.0
    assert (od.temper(q, 0.3)[:, 3] == 0).all()
    a, b = od.normalize(rng.random((4, 16))), od.normalize(rng.random((4, 16)))
    for w in (0.0, 0.3, 1.0):
        want = np.stack([hybrid.log_pool(a[i], b[i], w) for i in range(4)])
        assert np.allclose(od.pool2(a, b, w, 1 - w), want)


def test_substitute_contamination_and_gate_routes():
    picks = np.array([[1, 2, 0], [3, 4, 5]])
    cheap = np.array([[9, 9, 9], [8, 8, 8]])
    assert od.substitute(picks, cheap, 1).tolist() == [[1, 9, 0], [3, 8, 5]]
    assert picks.tolist() == [[1, 2, 0], [3, 4, 5]]
    assert od.contaminated_share(np.zeros(5)) == 0.0
    assert od.contaminated_share(np.array([1.0])) == 1.0
    p = np.array([0.01, 0.1])
    assert od.contaminated_share(p, 16) == pytest.approx(np.mean(1 - (1 - p) ** 16))
    gate = np.array([[1, 1, 0], [2, 2, 0], [3, 3, 0], [4, 4, 0]])
    inner = np.array([[1, 1, 0], [9, 9, 0], [3, 3, 0], [7, 7, 0]])
    outer = np.array([[5, 5, 0], [2, 2, 0], [3, 3, 0], [8, 8, 0]])
    assert od.gate_routes(gate, inner, outer).tolist() == [0, 1, -1, -2]


def test_tune_theta_picks_the_lowest_val_regret(rows):
    R = od._ratio_tensors(rows, workers=1)
    rng = np.random.default_rng(5)
    PM, PC, PG = _dists(rng, len(rows))
    vi = np.array([i for i, r in enumerate(rows) if r["split"] == "val"])
    t, reg = od.tune_theta(R, PM, PC, PG, vi, od.decode_stations)
    for th in od.THETAS:
        assert reg <= od.ratios_of(R, od.decode_stations(PM[vi], PC[vi], PG[vi], th), vi).mean() - 1 + 1e-12


def test_counterfactual_contrasts():
    rows = []
    for base, labels in (("a", (3, 4, 3, 4)), ("b", (5, 5, 5, 6))):
        for st, lab in zip(("init-disk", "init-tmpfs", "boto3-disk", "boto3-tmpfs"), labels):
            rows.append({"run_id": f"{base}#{st}", "base": base, "staging": st, "label_mem": lab, "kind": "rendition"})
    picks = {"a#init-disk": 3, "a#init-tmpfs": 5, "a#boto3-disk": 3, "a#boto3-tmpfs": 4,
             "b#init-disk": 5, "b#init-tmpfs": 6, "b#boto3-disk": 5, "b#boto3-tmpfs": 5}
    rec = od.moved_stats(rows, picks, (("init-disk", "init-tmpfs"), ("boto3-disk", "boto3-tmpfs")))
    # a/init moved +1, picked +2 (right way, not exact, over); a/boto3 +1 exact; b/init unmoved but moved;
    # b/boto3 moved +1, stayed
    assert [x for x, _ in rec["moved_direction"]] == [1.0, 1.0, 0.0]
    assert [x for x, _ in rec["moved_exact"]] == [0.0, 1.0, 0.0]
    assert [x for x, _ in rec["over_move"]] == [1.0, 0.0, 0.0]
    assert [x for x, _ in rec["unmoved_kept"]] == [0.0]
    ratio = {r["run_id"]: [0, 1.0 + i / 10, 1.0] for i, r in enumerate(rows)}
    d = od.tmpfs_minus_disk(rows, ratio, "boto3")
    assert [round(x, 6) for x, _ in d] == [0.1, 0.1]
    assert od.summarize(d)["est"][0] == pytest.approx(0.1)


def test_analyze_seed_end_to_end(rows):
    rng = np.random.default_rng(6)
    n = len(rows)
    probs = {}
    for v in ("jev-pointer", "rl-pointer", "gbt-dist", "jev-pointer-k8s", "jev-pointer-flyte-adapt"):
        probs[v] = tuple(_dists(rng, n))
    metas = {"jev-pointer": {"arm": "jev-pointer", "gpu_threshold": 0.3, "temperatures": [1.0, 1.0, 1.1]},
             "jev-pointer-k8s": {"arm": "jev-pointer-k8s", "gpu_threshold": 0.3, "temperatures": [1, 1, 1]},
             "rl-pointer": {"arm": "rl-pointer", "gpu_threshold": 0.3, "temperatures": [5.0, 5.0, 5.0]},
             "gbt-dist": {"arm": "gbt-dist", "knobs": {"threshold": 0.5}},
             "jev-pointer-flyte-adapt": {"arm": "gate", "jev-pointer-flyte-adapt": {"gpu_threshold": 0.3}}}
    picks = {v: od.decode_stations(*probs[v], 0.3) for v in ("jev-pointer", "rl-pointer")}
    picks["pool-rl-pointer-argmax"] = od.decode_argmax(*probs["gbt-dist"])
    picks["gate-rl-pointer"] = np.where((np.arange(n) % 2 == 0)[:, None], picks["rl-pointer"],
                                        picks["pool-rl-pointer-argmax"])
    R = od._ratio_tensors(rows, workers=1)
    out = od.analyze_seed(rows, probs, picks, metas, R)
    assert out["combos"]["_reproduce"]["jev-pointer"] == 1.0
    ev = [i for i, r in enumerate(rows) if r["split"] != "val"]
    assert len(od.unvec(out["vectors"]["jev-pointer|cost"])) == len(ev) == len(out["rows"]["split"])
    # the stored-pick vector is the stations decode at the meta theta
    assert np.allclose(od.unvec(out["vectors"]["rl-pointer|stored"]), od.unvec(out["vectors"]["rl-pointer|stations@meta"]))
    assert set(out["temps"]) == {str(t) for t in od.RL_TEMPS}
    assert "_best" in out["pool2"]
    assert 0 <= out["c"]["jev-pointer/T=1"]["contaminated"] <= 1
    assert "jev-pointer-flyte-adapt|jev-pointer-k8s|cost" in out["o18"]
    json.loads(json.dumps(out, default=float))  # the payload is JSON
