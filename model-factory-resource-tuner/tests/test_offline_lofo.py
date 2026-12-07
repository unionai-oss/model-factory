"""Round 25, O-11 / O-10 / O-20 (``bench_all.offline_lofo``, ``paper/scripts/conformal.py``):
the LOFO folds never let a held-out family's row into a fit, a tuning set, a kNN
index or a gate threshold; the fast paths (ratio tensors, composed rules picks,
batched decoding) agree with the arms' and scorer's own functions; CRC's lambda
controls the risk on synthetic exchangeable data."""

from __future__ import annotations

import importlib.util
import json
import os
from random import Random

import numpy as np
import pytest

from resource_tuner.bench_all import arms, dataset, offline_lofo as ol, scoring
from resource_tuner.bench import dataset as mem_dataset
from resource_tuner.bench_cpu import dataset as cpu_dataset
from resource_tuner.bench_gpu import dataset as gpu_dataset
from resource_tuner.bench.scoring import bayes_mem_index
from resource_tuner.bench_cpu.scoring import decode_index as cpu_decode
from resource_tuner.bench_gpu.scoring import decode_index as gpu_decode

from test_bench_all import _cpu_measure, _gpu_measure, _mem_measure

_spec = importlib.util.spec_from_file_location(
    "conformal", os.path.join(os.path.dirname(__file__), "..", "paper", "scripts", "conformal.py"))
conformal = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(conformal)


@pytest.fixture(scope="module")
def corpus():
    rng = Random(0)
    parts = []
    for ds, fake, n in ((mem_dataset, _mem_measure, 4), (cpu_dataset, _cpu_measure, 4), (gpu_dataset, _gpu_measure, 6)):
        rows = ds.generate_runs(n, seed=1)
        parts.append(ds.attach_history([ds.attach_measurement(r, fake(r, rng)) for r in rows]))
    return dataset.with_k8s(dataset.unify(*parts))


@pytest.fixture(scope="module")
def prep(corpus):
    return ol.build_prep([r for r in corpus if dataset.usable(r)], log=lambda m: None)


# ── folds ───────────────────────────────────────────────────────────────


def _fam_split():
    fams = [f"{s}:f{i}" for s in ("mem", "cpu", "gpu") for i in range(11)]
    fam, split = [], []
    rng = np.random.default_rng(0)
    for k, f in enumerate(fams):
        unseen = k % 5 == 0
        for _ in range(20):
            fam.append(f)
            split.append("ood" if unseen else rng.choice(["train", "val", "test"]))
    return np.array(fam), np.array(split)


@pytest.mark.parametrize("protocol", ["flat", "nested"])
def test_outer_folds_never_use_the_held_family(protocol):
    fam, split = _fam_split()
    for held in sorted(set(fam)):
        m = ol.outer_masks(fam, split, held, protocol)
        assert not (m["fit"] & (fam == held)).any()
        assert not (m["tune"] & (fam == held)).any()
        assert np.array_equal(m["eval"], fam == held)
        if protocol == "flat":
            assert set(split[m["fit"]]) <= {"train"} and set(split[m["tune"]]) <= {"val"}


def test_inner_folds_partition_the_other_families_by_family():
    fam, split = _fam_split()
    for held in sorted(set(fam)):
        plan = ol.nested_plan(fam, held)
        assert len(plan) == ol.INNER_K
        holds = np.zeros(len(fam), int)
        for fit, hold in plan:
            assert not ((fit | hold) & (fam == held)).any()
            assert not (fit & hold).any()
            assert not set(fam[fit]) & set(fam[hold])  # a family is wholly in or out
            # the gate's index and threshold rows come from the fit families only
            assert not set(fam[fit & (split == "val")]) & set(fam[hold])
            holds += hold
        assert np.array_equal(holds, (fam != held).astype(int))


def test_inner_groups_mix_sources():
    fams = [f"{s}:f{i}" for s in ("mem", "cpu", "gpu") for i in range(10)]
    gs = ol.inner_groups(fams)
    assert sorted(sum(gs, [])) == sorted(fams)
    assert all({f.split(":")[0] for f in g} == {"mem", "cpu", "gpu"} for g in gs)


def test_nested_fold_on_a_tiny_corpus_keeps_the_held_family_out(prep, monkeypatch):
    seen = []
    real = ol.fit_trees

    def spy(P, fit, pool):
        seen.append(set(P.fam[fit]))
        return real(P, fit, pool)

    monkeypatch.setattr(ol, "fit_trees", spy)
    held = sorted(set(prep.fam))[0]
    with ol.make_pool(2) as pool:
        out = ol.run_fold(prep, held, "nested", pool, {}, log=lambda m: None)
    assert len(seen) == ol.INNER_K + 1 and all(held not in s for s in seen)
    assert out["n_eval"] == int((prep.fam == held).sum())
    assert {"static", "rules", "rules-sized", "trees", "gate-sel", "router-gate", "lofo-selected"} <= set(out["arms"])


# ── the fast paths agree with the slow ones ─────────────────────────────


def test_ratio_tensor_matches_the_scorer(corpus):
    rng = np.random.default_rng(1)
    rows = [r for r in corpus if dataset.usable(r)]
    for r in rng.choice(len(rows), 25, replace=False):
        row = dict(rows[r])
        T, lf = ol.ratio_tensor(row)
        fresh = {k: v for k, v in rows[r].items() if not k.startswith("_")}
        mn, oc = scoring.min_cost(fresh), scoring.oracle_cost(fresh)
        assert lf == pytest.approx(mn / oc, rel=1e-9)
        for _ in range(6):
            m, c, g = int(rng.integers(17)), int(rng.integers(16)), int(rng.integers(18))
            assert T[m, c, g] == pytest.approx(scoring.cost(fresh, m, c, g).cost / mn, rel=1e-5)


def test_composed_rules_match_the_arms(prep):
    P = prep
    tr, va = P.idx(P.split == "train"), P.idx(P.split == "val")
    if not len(va):
        va = P.idx(P.split == "test")
    rows = P.rows
    train, val = [rows[i] for i in tr], [rows[i] for i in va]
    st = ol.fit_rules_all(P, tr, va)
    ev = np.arange(len(rows))
    for arm, mine in (("static", ol.static_picks(P, ev, st)),
                      ("rules", ol.rules_picks(P, ev, st["static"], st["rules_k"])),
                      ("rules-sized", ol.sized_picks(P, ev, st))):
        fit, predict = arms.ARMS[arm]
        ref = predict(fit(train, val), rows)
        got = [(int(a), int(b), int(c)) for a, b, c in zip(*mine)]
        want = [(ref[r["run_id"]]["mem_idx"], ref[r["run_id"]]["cpu_idx"], ref[r["run_id"]]["gpu_idx"]) for r in rows]
        assert got == want, arm


def test_batched_decode_matches_scoring_decode():
    rng = np.random.default_rng(2)
    Pm, Pc, Pg = (rng.dirichlet(np.ones(k) * 0.3, size=200) for k in (17, 16, 18))
    D = ol.decode_vec(Pm, Pc, Pg)
    for t in (0.3, 0.8):
        m, c, g = ol.decoded_pick(D, t)
        for i in range(200):
            assert (m[i], c[i], g[i]) == scoring.decode((Pm[i], Pc[i], Pg[i]), t, cpu_decode, bayes_mem_index, gpu_decode)


def test_log_pool_and_js_match_the_scalar_versions():
    from resource_tuner.bench import hybrid
    from resource_tuner.bench_all import gating

    rng = np.random.default_rng(3)
    A, B = rng.dirichlet(np.ones(17), size=5), rng.dirichlet(np.ones(17), size=5)
    np.testing.assert_allclose(ol.log_pool_vec(A, B, 0.3), [hybrid.log_pool(a, b, 0.3) for a, b in zip(A, B)])
    np.testing.assert_allclose(ol.js_vec(A, B), [gating.js(a, b) for a, b in zip(A, B)], rtol=1e-9)


def test_trees_fit_in_parallel_like_the_arm(prep):
    P = prep
    tr, va = P.idx(P.split == "train"), P.idx(P.split == "val")
    with ol.make_pool(2) as pool:
        state = ol.fit_trees(P, tr, pool)
    ref = arms.fit_gbt_dist([P.rows[i] for i in tr], [P.rows[i] for i in va])
    ev = P.idx(P.split != "train")
    mine = ol.tree_probs(state, P.X[ev])
    want = arms.distributions(ref, [P.rows[i] for i in ev])
    for k, i in enumerate(ev):
        for ax in range(3):
            np.testing.assert_allclose(mine[ax][k], want[P.rows[i]["run_id"]][ax], atol=1e-6)


# ── O-10 ────────────────────────────────────────────────────────────────


def test_compression_is_per_task_with_small_jitter(corpus):
    r = next(x for x in corpus if x.get("platform") == "flyte" and json.loads(x["history_json"]))
    f = ol.compress_factor(r["task_id"], 0)
    assert 1.0 <= f <= 8.0
    assert ol.perturb_row(r, 0, ())["input_bytes_json"] == r["input_bytes_json"]
    p = ol.perturb_row(r, 0, ("parquet", "csv", "jsonl", "npy"))
    old, new = json.loads(r["input_bytes_json"]), json.loads(p["input_bytes_json"])
    ratio = np.array([old[k] / new[k] for k in old if old[k] > 10_000])
    assert np.all(ratio / f > np.exp(-0.5)) and np.all(ratio / f < np.exp(0.5))
    # a history entry with the run's own inputs gets the run's jitter
    h = json.loads(p["history_json"])
    assert all(1 <= sum(x["input_bytes"].values()) for x in h)


def test_unperturbed_twins_are_reproduced(corpus):
    new, check = ol.perturb_rows(corpus, 0, "none")
    assert check["n_twins"] > 0
    assert all(v == 1.0 for k, v in check.items() if k != "n_twins"), check


# ── O-20: CRC ───────────────────────────────────────────────────────────


def test_crc_index_is_the_first_feasible_lambda():
    assert conformal.crc_index(99, [50, 10, 3, 0], 0.05) == 2  # (3+1)/100 <= 0.05
    assert conformal.crc_index(99, [50, 10, 5, 4], 0.05) == 3
    assert conformal.crc_index(9, [5, 3, 1], 0.05) is None  # (0+1)/10 > 0.05: too few pods for eps


def test_crc_controls_the_oom_rate_on_exchangeable_data():
    rng = np.random.default_rng(4)
    shifts = np.arange(-3, 9)
    realized = []
    for _ in range(400):
        need = rng.normal(0, 2.0, size=800)  # need - decoded cell, in cells
        cal, test = need[:400], need[400:]
        losses = [(cal > s).sum() for s in shifts]  # OOM iff the need sits above the shifted cell
        j = conformal.crc_index(len(cal), losses, 0.05)
        realized.append((test > shifts[j]).mean())
    assert np.mean(realized) <= 0.05 + 0.005
    assert np.mean(realized) >= 0.02  # and not trivially conservative


def test_mondrian_calibrates_each_group():
    tab = {"shift": {}}
    for grp, miss in (("cpu/k8s", 0.3), ("mem/flyte", 0.0)):
        n = 200
        tab["shift"][f"val|cpu:x|{grp}"] = [[n, int(n * miss * max(0, 1 - s / 3)), n * (1 + 0.1 * s)] for s in range(-3, 9)]
        tab["shift"][f"test|cpu:x|{grp}"] = tab["shift"][f"val|cpu:x|{grp}"]
    r = conformal.run_crc([tab], [tab], "shift", lambda p: p["split"] == "val", lambda p: p["split"] == "test",
                          "source x pod", 0.02)
    assert r["lambda"]["mem/flyte"] == -3 and r["lambda"]["cpu/k8s"] >= 3
    assert r["oom"] <= 0.02
