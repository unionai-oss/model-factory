"""H-2's sealed scorer: the statistics, the frozen read-outs and the call shapes the cluster
tasks hand on (``score_stations``: ``g9_arrays`` -> ``score_rows`` -> ``score.aggregate``), on a
toy k8s-2-format corpus and fake private rows, so a shape error fails here and not after the
look's inputs have been built."""

from __future__ import annotations

import json
from random import Random

import numpy as np
import pytest

from resource_tuner.bench import dataset as mem_dataset
from resource_tuner.bench_all import arms, dataset, gating, policy
from resource_tuner.bench_all import offline_decode as od
from resource_tuner.bench_all import stations as all_stations
from resource_tuner.bench_cpu import dataset as cpu_dataset
from resource_tuner.bench_gpu import dataset as gpu_dataset
from resource_tuner.bench_private import dataset as private_dataset
from resource_tuner.bench_private import score
from resource_tuner.bench_private import score_stations as ss
from test_bench_all import _cpu_measure, _gpu_measure, _mem_measure
from test_bench_private import _fake

# ── statistics ──────────────────────────────────────────────────────────


def test_sign_flip_is_exact_and_two_sided():
    assert score.sign_flip_p([-1.0] * 7) == pytest.approx(2 / 128)
    assert score.sign_flip_p([1.0] * 6) == pytest.approx(2 / 64)
    assert score.sign_flip_p([-1.0, 1.0]) == 1.0
    # brute force on a mixed vector
    d = np.array([-0.3, -0.1, 0.05, -0.2, -0.4])
    import itertools
    stats = [abs(np.mean(np.array(s) * d)) for s in itertools.product((1, -1), repeat=5)]
    assert score.sign_flip_p(d) == pytest.approx(np.mean(np.array(stats) >= abs(d.mean()) - 1e-12))


def test_cluster_bootstrap_resamples_families_pod_weighted():
    fam = np.array(["a"] * 10 + ["b"] * 30)
    v = np.where(fam == "a", 1.0, 3.0)
    lo, hi = score.cluster_boot(v, fam, b=2000)
    assert 1.0 <= lo <= hi <= 3.0 and lo < 2.5 < hi  # pod-weighted mean 2.5
    assert score.cluster_boot(np.full(40, 0.7), fam, b=200) == pytest.approx((0.7, 0.7))


def test_paired_and_the_decision_rules():
    fam = np.repeat(list("abcdefg"), 5)
    a, b = np.zeros(35), np.full(35, 0.1)
    p = score.paired(a, b, fam, nboot=500)
    assert p["diff"] == pytest.approx(-0.1) and p["ci"][1] < 0 and p["p_signflip"] == pytest.approx(2 / 128)
    assert p["families_below_zero"] == 7 and p["n_families"] == 7
    assert score.decision(p["ci"], p["p_signflip"]).startswith("rule 1")
    assert score.decision([-0.2, 0.1], 0.5).startswith("rule 2")
    assert score.decision([0.05, 0.1], 0.01).startswith("rule 3")
    assert score.decision([-0.2, -0.1], 0.06).startswith("none")


# ── a toy k8s-2 corpus and fake private rows ────────────────────────────


@pytest.fixture(scope="module")
def k8s_rows():
    rng = Random(0)
    parts = []
    for ds, fake, n in ((mem_dataset, _mem_measure, 6), (cpu_dataset, _cpu_measure, 6), (gpu_dataset, _gpu_measure, 8)):
        rs = ds.generate_runs(n, seed=2)
        parts.append(ds.attach_history([ds.attach_measurement(r, fake(r, rng)) for r in rs]))
    rows = [dict(r) for r in dataset.with_k8s(dataset.unify(*parts))]
    for i, r in enumerate(rows):
        r["split"] = ["train", "train", "val", "test"][i % 4]
    return rows


@pytest.fixture(scope="module")
def private_rows():
    rng = Random(1)
    runs = private_dataset.generate_runs(2)
    return ss.eval_rows(private_dataset.k8s_rows(private_dataset.measured_rows(
        runs, {r["run_id"]: _fake(r, rng) for r in runs})))


def test_eval_rows(k8s_rows, private_rows):
    assert private_rows and all(r["split"] == "private" and r["ok"] for r in private_rows)
    dry = ss.eval_rows(k8s_rows, 3)
    assert dry == ss.eval_rows(k8s_rows, 3)  # seeded
    assert {r["split"] for r in dry} == {"test"} and {r["source"] for r in dry} == {"cpu"}
    ids = {r["run_id"] for r in dry}
    assert all(r["run_id"].removesuffix("@k8s") in ids for r in dry)


def test_parallel_gbt_dist_is_the_arm(k8s_rows, private_rows):
    """``score_stations.fit_gbt_dist`` (worker processes, stored threshold) predicts what
    ``arms.fit_gbt_dist`` (the k8s-2 arm) predicts."""
    splits = dataset.by_split(k8s_rows)
    fit, predict = arms.ARMS["gbt-dist"]
    ref = fit(splits["train"], splits["val"])
    mine = ss.fit_gbt_dist(splits["train"], ref["threshold"], 2)
    assert np.array_equal(ss.feature_matrix(private_rows, 2), arms._matrix(private_rows))
    a, b = predict(ref, private_rows), ss.gbt_predict(mine, private_rows, ss.feature_matrix(private_rows, 1))
    for rid in a:
        assert [a[rid][k] for k in ("mem_idx", "cpu_idx", "gpu_idx")] == [b[rid][k] for k in ("mem_idx", "cpu_idx", "gpu_idx")]
        for x, y in zip(a[rid]["probs"], b[rid]["probs"]):
            assert np.allclose(x, y, atol=1e-6)


def _fake_probs(n: int, rng) -> dict:
    return {f"P{a}": rng.dirichlet(np.ones(s), n) for a, s in enumerate(policy.SIZES)}


def test_score_rows_call_shape_and_only_aggregates(k8s_rows, private_rows):
    """The cluster path end to end at toy size: the frozen arms from their stored knobs, gbt-dist
    refit, G-9 arrays, fake LM distributions; aggregates only, every approach, both calibrations."""
    splits = dataset.by_split(k8s_rows)
    ev = private_rows
    ids = np.array([r["run_id"] for r in ev])
    metas = {}
    for arm in ("static", "rules", "rules-sized"):
        metas[arm] = {"arm": arm, "knobs": all_stations.knobs(arms.ARMS[arm][0](splits["train"], splits["val"]))}
    fit, predict = arms.ARMS["gbt-dist"]
    pred = predict(fit(splits["train"], splits["val"]), ev)
    gbt = {"run_id": ids, "picks": np.array([[pred[i][k] for k in ("mem_idx", "cpu_idx", "gpu_idx")] for i in ids]),
           **{f"P{a}": np.stack([np.asarray(pred[i]["probs"][a]) for i in ids]) for a in range(3)}}
    g9 = ss.g9_arrays(splits["train"], splits["val"], ev, metas["rules-sized"]["knobs"], 1, log=lambda *_: None)
    assert g9["Q0"].shape == (len(ev), 19) and g9["gate_signal"].shape == (len(ev),)
    tc, tg = od.synthetic_tables()
    for cal in score.CALIBRATIONS:
        g9[f"tc|{cal}"], g9[f"tg|{cal}"] = tc, tg
    rng = np.random.default_rng(0)
    lm = {m: {"run_id": ids, **_fake_probs(len(ev), rng)} for m in ss.LM_MODELS}
    metas["rl-pointer"] = {"gpu_threshold": 0.5}
    metas["pool"] = {"knobs": {"pool-jev-pointer": {"w_trees": 0.6}, "pool-rl-pointer": {"w_trees": 0.4}}}
    metas["gate"] = {"signals": {"knn": {"q": {"gate-knn-q95": {"tau": float(np.median(g9["gate_signal"]))}}}}}
    assert gating.GATE_SIGNAL == "knn"
    agg, picks = ss.score_rows(ev, gbt, g9, lm, metas, float(np.median(g9["knn"])), 1, nboot=200)
    assert set(picks) == set(score.CALIBRATIONS)
    for cal in score.CALIBRATIONS:
        assert set(picks[cal]) == set(score.APPROACHES)
        assert all(p.shape == (len(ev), 3) for p in picks[cal].values())
        job = agg[cal]["job"]
        assert set(job["approaches"]) == set(score.APPROACHES)
        assert "g9-trees - rules-sized" in job["paired"] and "rules-sized - g9-trees" in job["paired"]
        assert {"job", "flyte", "all", "job-first"} <= set(agg[cal])
    # rules-sized from its stored knobs is the rule G-9 shrinks to
    from resource_tuner.bench_all import g8_g9
    assert [tuple(p) for p in picks["k8s-2"]["rules-sized"].tolist()] == \
        [g8_g9.rule_cells(r, metas["rules-sized"]["knobs"]) for r in ev]
    prim = agg["primary"]
    assert prim["decision"].startswith(("rule", "none")) and "rt-k8sval-3" in prim
    text = json.dumps(agg, default=float)
    # sealed: nothing in the output is per pod (no list as long as the evaluated rows)
    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            assert len(x) < len(ev), len(x)
            for v in x:
                walk(v)
    walk(json.loads(text))
    assert not any(rid in text for rid in ids)
    from resource_tuner.bench_private.report import markdown
    md = markdown(json.loads(text))
    assert "## Primary comparison" in md and "## Per-family regret, Job pods, k8s-2" in md
    assert not any(rid in md for rid in ids)
