"""Round 26, k8s-3: the training corpus of a fold, the row budgets, the station view, the
pre-registered statistics, and one fold's read-outs end to end on a toy corpus (k8s-2-format
rows + fake addendum rows), so a split, shape or call error fails here and not on the cluster.

What these pin:

- ``train.join``: k8s-2 rows unchanged (split, values), addendum rows of the fold -> ``ood3``,
  the other folds' keep their split, ``origin``; the corpus is rejected on an unknown source, a
  family in two folds or one that collides with k8s-2;
- the process_pool exclusion: out of every k8s-3 fit, in every evaluation;
- the station view: every k8s-2 station function accepts the k8s-3 corpus through ``view`` (and
  ``by_split`` refuses it without), ``ood3`` reaches the read-outs;
- the budget: per source x platform the k8s-2 counts; without addendum rows the draw is
  ``balanced``'s exactly (k8s-2 unchanged);
- the trees on v1 features reproduce ``arms.fit_gbt_dist`` / H-2's ``g9_arrays``; the finalize step
  reproduces ``stations._policy_predictions``;
- the statistics: the meet-in-the-middle sign flip equals H-2's brute force, the pod bootstrap
  equals ``cluster_boot``, the ordered tests gate in sequence.
"""

from __future__ import annotations

import json
import math
import os
from random import Random

import numpy as np
import pytest
from test_bench_all import _cpu_measure, _gpu_measure, _mem_measure

from resource_tuner.bench import dataset as mem_dataset
from resource_tuner.bench_all import arms, dataset, g15, gating, k8s, policy, scoring
from resource_tuner.bench_all import stations as all_stations
from resource_tuner.bench_all.factory import K8S_ARM_KNOBS
from resource_tuner.bench_cpu import dataset as cpu_dataset
from resource_tuner.bench_gpu import dataset as gpu_dataset
from resource_tuner.bench_k8s3 import analysis, train
from resource_tuner.bench_k8s3 import train_stations as ts
from resource_tuner.bench_private import score
from resource_tuner.bench_private import score_stations as ss

WORKERS = min(8, os.cpu_count() or 2)
NBOOT = 300


# ── toy corpora ─────────────────────────────────────────────────────────


def _measured(ds, fake, n, seed, rng):
    rs = ds.generate_runs(n, seed=seed)
    return ds.attach_history([ds.attach_measurement(r, fake(r, rng)) for r in rs])


def _base(rid: str) -> str:
    return rid.removesuffix(k8s.SUFFIX)


def _raw_for(need: float) -> float:
    """The ru_maxrss peak whose Flyte need is `need` (``flyte_need_mib`` is affine)."""
    a = k8s.flyte_need_mib(0.0)
    return (need - a) / (k8s.flyte_need_mib(1.0) - a)


def _task_splits(rows) -> dict[str, str]:
    """train / train / val / test over each family's tasks in turn (every family in every split)."""
    by: dict[str, list[str]] = {}
    for t in sorted({(r["source"], r["family"], _base(r["task_id"])) for r in rows}):
        by.setdefault(f"{t[0]}:{t[1]}", []).append(t[2])
    return {t: ["train", "val", "test", "train"][i % 4] for ts_ in by.values() for i, t in enumerate(ts_)}


@pytest.fixture(scope="module")
def k8s2_rows():
    """k8s-2-format rows: train / train / val / test by task, and two unseen (``ood``) families."""
    rng = Random(0)
    parts = [_measured(mem_dataset, _mem_measure, 2, 2, rng), _measured(cpu_dataset, _cpu_measure, 3, 2, rng),
             _measured(gpu_dataset, _gpu_measure, 3, 2, rng)]
    rows = [dict(r) for r in dataset.with_k8s(dataset.unify(*parts))]
    split_of = _task_splits(rows)
    for r in rows:
        r["split"] = "ood" if r["family"] in ("duckdb_sql", "io_bound") else split_of[_base(r["task_id"])]
    return rows


@pytest.fixture(scope="module")
def add_rows():
    """Fake addendum rows: k8s-2 generators' CPU / GPU rows under new family names and run ids,
    the addendum's extra columns, a fold per family, a split per task (program hash)."""
    rng = Random(3)
    parts = [[], _measured(cpu_dataset, _cpu_measure, 3, 7, rng), _measured(gpu_dataset, _gpu_measure, 3, 7, rng)]
    rows = [dict(r) for r in dataset.with_k8s(dataset.unify(*parts))]
    fams = sorted({(r["source"], r["family"]) for r in rows})
    fold_of = {f: i % train.N_FOLDS for i, f in enumerate(fams)}
    split_of = _task_splits(rows)
    flyte_need = {r["run_id"]: r.get("need_mib") for r in rows if dataset.platform_of(r) == "flyte"}
    out = []
    for r in rows:
        x = dict(r)
        x["fold"] = fold_of[(r["source"], r["family"])]
        x["family"] = f"n3_{r['family']}"
        x["split"] = split_of[_base(r["task_id"])]
        for k in ("run_id", "task_id", "twin_of"):
            if x.get(k):
                x[k] = f"a3-{x[k]}"
        need = flyte_need.get(_base(r["run_id"]))
        raw = _raw_for(float(need)) if r["source"] == "cpu" and need and math.isfinite(float(need)) else math.nan
        x.update(category="cpu-new" if r["source"] == "cpu" else "gpu-new", process_tree=None, novelty="new",
                 label_kind="tree" if r["source"] == "cpu" else "gpu", peak_rss_mib_raw=raw, tree_peak_mib=raw,
                 program_hash=_base(x["task_id"]), uncompressed_bytes_json=json.dumps({"x": 1 << 20}))
        out.append(x)
    return out


@pytest.fixture(scope="module")
def fold0(k8s2_rows, add_rows):
    return train.join(k8s2_rows, add_rows, 0)


def _fams_of(rows, **kw):
    return {train.family_key(r) for r in rows if all(r.get(k) == v for k, v in kw.items())}


# ── constants ───────────────────────────────────────────────────────────


def test_recipe_is_k8s2s():
    assert {"per_source": train.PER_SOURCE, "epochs": train.EPOCHS, "max_len": train.MAX_LEN,
            "seed": train.SEED} == K8S_ARM_KNOBS
    cfg = g15.train_config(train.SEED)
    assert (cfg.epochs, cfg.max_len, cfg.seed, cfg.model_name) == (1, 3072, 1, "Qwen/Qwen3-1.7B")
    assert ts.t4_train_env.interruptible is False  # no spot T4 pool (CLAUDE.md)
    assert analysis.CALIBRATIONS == score.CALIBRATIONS and score.G9_Q == 0.9 and score.G9_KAPPA == 0.3


# ── the corpus of a fold ────────────────────────────────────────────────


def test_join_keeps_k8s2_rows_and_holds_out_the_fold(k8s2_rows, add_rows, fold0):
    k2 = {r["run_id"]: r for r in k8s2_rows}
    for r in fold0:
        if r["origin"] == train.ORIGIN_K8S2:
            src = k2[r["run_id"]]
            assert all(r[k] == v or (isinstance(v, float) and math.isnan(v)) for k, v in src.items())
            assert r["split"] == src["split"] and r["fold"] == train.REFERENCE and not r["heldout"]
        else:
            assert r["origin"] == train.ORIGIN_ADD
            assert (r["split"] == train.HELDOUT) == (r["fold"] == 0) == r["heldout"]
            if r["fold"] != 0:
                assert r["split"] == r["split_orig"] in ("train", "val", "test")
    assert len(fold0) == len(k8s2_rows) + len(add_rows)
    # k8s-2's unseen families stay ``ood``, distinct from the held-out fold
    assert {r["split"] for r in fold0 if r["origin"] == "k8s2"} == {"train", "val", "test", "ood"}
    assert _fams_of(fold0, split="ood") & _fams_of(fold0, split=train.HELDOUT) == set()
    ref = train.join(k8s2_rows, add_rows, train.REFERENCE)
    assert all(r["split"] == train.HELDOUT for r in ref if r["origin"] == "add")
    # folds partition the addendum families
    held = [_fams_of(train.join(k8s2_rows, add_rows, k), split=train.HELDOUT) for k in range(train.N_FOLDS)]
    assert set.union(*held) == {train.family_key(r) for r in add_rows} and sum(map(len, held)) == len(set.union(*held))


def test_join_rejects_bad_addendum_rows(k8s2_rows, add_rows):
    a = add_rows[0]
    with pytest.raises(ValueError, match="source"):
        train.join(k8s2_rows, [{**a, "source": "mem"}], 0)
    with pytest.raises(ValueError, match="folds"):
        train.join(k8s2_rows, [a, {**a, "run_id": "x", "fold": (a["fold"] + 1) % 3}], 0)
    with pytest.raises(ValueError, match="collides"):
        train.join(k8s2_rows, [{**a, "family": k8s2_rows[-1]["family"], "source": k8s2_rows[-1]["source"]}], 0)
    with pytest.raises(ValueError, match="fold"):
        train.join(k8s2_rows, add_rows, 3)
    with pytest.raises(ValueError, match="collide"):
        train.join(k8s2_rows, [a, dict(a)], 0)


def test_process_pool_training_rows_are_excluded_from_fits_not_evaluation(fold0):
    pp = [r for r in fold0 if r["origin"] == "k8s2" and r["source"] == "cpu" and r["family"] == "process_pool"]
    assert {r["split"] for r in pp} >= {"train", "test"}
    assert all(r["train_excluded"] == (r["split"] == "train") for r in pp)
    ids = {r["run_id"] for r in pp if r["split"] == "train"}
    assert ids
    v, sp = train.fit_sets(fold0, "k8s3")
    assert not ids & {r["run_id"] for r in v}
    assert not ids & {r["run_id"] for r in train.lm_train_rows(fold0, 20)[0]}
    assert not ids & {r["run_id"] for r in train.tree_train_rows(fold0, "k8s3")}
    assert not ids & {r["run_id"] for r in train.tree_train_rows(fold0, "k8s3", rows_matched=True)}
    # evaluated: process_pool test rows, in the k8s-3 view and the scored rows
    test_pp = {r["run_id"] for r in pp if r["split"] == "test" and train.usable(r)}
    assert test_pp <= {r["run_id"] for r in train.eval_rows(fold0)}
    assert test_pp <= {r["run_id"] for r in sp["test"]}
    # the k8s-2 recipe trains as k8s-2 did (process_pool included, no addendum row)
    k2_train = train.tree_train_rows(fold0, "k8s2")
    assert ids & {r["run_id"] for r in k2_train} == {r["run_id"] for r in pp if r["split"] == "train" and train.usable(r)}
    assert all(r["origin"] == "k8s2" for r in k2_train)


def test_the_view_maps_ood3_for_every_station(fold0):
    with pytest.raises(KeyError):
        dataset.by_split(fold0)  # the k8s-2 stations know four splits: ``ood3`` must be mapped
    for recipe in train.RECIPES:
        v, sp = train.fit_sets(fold0, recipe)
        assert set(sp) == set(dataset.SPLITS)
        assert {r["split"] for r in v} <= set(dataset.SPLITS)
        held = [r for r in sp["ood"] if r["split3"] == train.HELDOUT]
        assert held and all(r["origin"] == "add" for r in held)
        assert all(r["split3"] == "ood" for r in sp["ood"] if r["origin"] == "k8s2")
        if recipe == "k8s2":
            assert all(r["origin"] == "k8s2" for s in ("train", "val") for r in sp[s])
            assert {r["split3"] for r in sp["ood"] if r["origin"] == "add"} == {"train", "val", "test", train.HELDOUT}
        else:
            assert any(r["origin"] == "add" for r in sp["train"]) and any(r["origin"] == "add" for r in sp["val"])
        # scoring's per-split slices read the view without error
        preds = arms.predict_static(arms.fit_static(sp["train"], sp["val"]), [r for s in ("val", "test", "ood")
                                                                              for r in sp[s]])
        sl = scoring.score_slices([r for s in ("val", "test", "ood") for r in sp[s]], preds)
        assert "split=ood" in sl
    assert [r["run_id"] for r in train.lm_eval_rows(fold0)] == [
        r["run_id"] for s in ("val", "test", "ood") for r in train.fit_sets(fold0)[1][s]]


# ── budgets ─────────────────────────────────────────────────────────────


def test_budget_draw_without_addendum_rows_is_balanced(k8s2_rows):
    pool = [r for r in k8s2_rows if dataset.usable(r) and r["split"] == "train"]
    for cap in (5, 20, 5000):
        targets = train.k8s2_targets(k8s2_rows, cap)
        assert [r["run_id"] for r in train.budget_draw(pool, targets)] == \
               [r["run_id"] for r in dataset.balanced(pool, cap)]
    with pytest.raises(ValueError, match="unknown sources"):
        train.budget_draw([{**pool[0], "source": "tpu"}], {})


@pytest.mark.parametrize("within", train.WITHIN)
def test_lm_budget_keeps_k8s2_counts(fold0, k8s2_rows, within):
    cap = 12
    draw, summary = train.lm_train_rows(fold0, cap, within=within)
    k2_pool = [r for r in k8s2_rows if dataset.usable(r) and r["split"] == "train"]
    want: dict[str, int] = {}
    for r in dataset.balanced(k2_pool, cap):
        k = f"{r['source']}/{dataset.platform_of(r)}"
        want[k] = want.get(k, 0) + 1
    got = {k: sum(v.values()) for k, v in summary["by"].items()}
    assert got == want == summary["targets"] and not summary["shortfall"]
    assert summary["add_families"] > 0
    # mem has no addendum row: k8s-2's own draw, row for row
    assert {r["run_id"] for r in draw if r["source"] == "mem"} == \
           {r["run_id"] for r in dataset.balanced(k2_pool, cap) if r["source"] == "mem"}
    assert len({r["run_id"] for r in draw}) == len(draw)
    assert all(r["split"] == "train" and not r["train_excluded"] and not r["heldout"] for r in draw)
    if within == "family":  # water-filled: families within a source x platform differ by <= 1 unless exhausted
        for key in got:
            s, p = key.split("/")
            if s == "mem":
                continue
            avail: dict[str, int] = {}
            for r in train.fit_sets(fold0)[1]["train"]:
                if r["source"] == s and dataset.platform_of(r) == p:
                    avail[train.family_key(r)] = avail.get(train.family_key(r), 0) + 1
            n = {f: sum(1 for r in draw if train.family_key(r) == f and r["source"] == s and dataset.platform_of(r) == p)
                 for f in avail}
            top = max(n.values())
            assert all(n[f] >= top - 1 or n[f] == avail[f] for f in avail)
    assert train.lm_train_rows(fold0, cap, within=within)[0] == draw  # deterministic


def test_rows_matched_trees_use_k8s2_counts(fold0, k8s2_rows):
    rm = train.tree_train_rows(fold0, "k8s3", rows_matched=True)
    want = train.rows_matched_targets(fold0)
    got: dict[str, int] = {}
    for r in rm:
        k = f"{r['source']}/{dataset.platform_of(r)}"
        got[k] = got.get(k, 0) + 1
    # k8s-2's count per source x platform, short only where the k8s-3 pool (process_pool out) is smaller
    pool = train.fit_sets(fold0)[1]["train"]
    for k, n in want.items():
        avail = sum(1 for r in pool if f"{r['source']}/{dataset.platform_of(r)}" == k)
        assert got.get(k, 0) == min(n, avail)
    assert sum(want.values()) == sum(1 for r in k8s2_rows if dataset.usable(r) and r["split"] == "train")


def test_water_fill_and_family_subsets():
    assert train.water_fill({"a": 1, "b": 10, "c": 10}, 11) == {"a": 1, "b": 5, "c": 5}
    assert sum(train.water_fill({"a": 3, "b": 4}, 100).values()) == 7
    w = train.water_fill({"a": 5, "b": 5, "c": 5}, 4, seed=1)
    assert sum(w.values()) == 4 and max(w.values()) - min(w.values()) <= 1
    fams = [f"f{i}" for i in range(22)]
    subs = train.family_subsets(fams, draws=3)
    assert [(k, d) for k, d, _ in subs if k in (0, 22)] == [(0, 0), (22, 0)]
    assert all(len(f) == k and len(set(f)) == k for k, _d, f in subs)
    assert sum(1 for k, _d, _f in subs if k == 6) == 3
    assert {k for k, _d, _f in train.family_subsets(fams[:8])} == {0, 6, 8}


def test_ru_maxrss_label_recomputes_the_need(fold0):
    add = [r for r in train.eval_rows(fold0) if r["origin"] == "add" and r["source"] == "cpu"]
    assert any(dataset.platform_of(r) == "k8s" for r in add)
    same = train.ru_maxrss_rows(add)  # raw = the label's own peak: Flyte and Job need reproduced
    for a, b in zip(add, same):
        assert b["need_mib"] == pytest.approx(a["need_mib"], rel=1e-9) and b["label_mem"] == a["label_mem"]
    lower = train.ru_maxrss_rows([{**r, "peak_rss_mib_raw": r["peak_rss_mib_raw"] * 0.5} for r in add])
    assert all(b["need_mib"] < a["need_mib"] and b["label_mem"] <= a["label_mem"] for a, b in zip(add, lower))
    k2 = [r for r in train.eval_rows(fold0) if r["origin"] == "k8s2"][:20]
    assert train.ru_maxrss_rows(k2) == k2


# ── statistics ──────────────────────────────────────────────────────────


def test_sign_flip_matches_h2_brute_force_and_scales():
    rng = np.random.default_rng(0)
    for n in (1, 2, 5, 9, 12):
        d = rng.normal(-0.02, 0.05, n)
        assert analysis.sign_flip_p(d) == pytest.approx(score.sign_flip_p(d))
    assert analysis.sign_flip_p([0.1, -0.1]) == 1.0 == score.sign_flip_p([0.1, -0.1])
    assert analysis.sign_flip_p([-1.0] * 27) == pytest.approx(2 / 2 ** 27)
    d = rng.normal(-0.01, 0.05, 27)
    p = analysis.sign_flip_p(d)
    assert 0 < p <= 1
    # ties at the observed statistic count (H-2's tolerance)
    assert analysis.sign_flip_p([1.0, 1.0, 2.0]) == pytest.approx(score.sign_flip_p([1.0, 1.0, 2.0]))


def test_pod_bootstrap_is_h2s_cluster_bootstrap():
    rng = np.random.default_rng(1)
    fam = np.repeat([f"f{i}" for i in range(9)], rng.integers(2, 9, 9))
    v = rng.normal(0, 1, len(fam))
    fams = sorted(set(fam))
    S = [v[fam == f].sum() for f in fams]
    N = [(fam == f).sum() for f in fams]
    assert analysis.pod_boot(S, N, b=500) == pytest.approx(score.cluster_boot(v, fam, b=500))


def _fams(diffs: dict[str, float], a="A", b="B", n=4):
    return {f: {"n": n, "min": 1.0, "a": {a: [n * (1.1 + d), 1.0, n], b: [n * 1.1, 1.0, n]}} for f, d in diffs.items()}


def test_contrast_and_ordered_gating():
    good = _fams({f"cpu:f{i}": -0.05 - 0.001 * i for i in range(8)})
    c = analysis.contrast(good, "A", "B", nboot=NBOOT)
    assert c["diff"] == pytest.approx(np.mean([-0.05 - 0.001 * i for i in range(8)]))
    assert c["families_below_zero"] == 8 and c["p_signflip"] == pytest.approx(2 / 256)
    assert analysis.significant(c)
    bad = analysis.contrast(_fams({f"cpu:f{i}": (-1) ** i * 0.05 for i in range(8)}), "A", "B", nboot=NBOOT)
    assert not analysis.significant(bad)
    out = analysis.ordered_tests([("Q-A", c), ("Q-B", bad), ("Q-C", c)])
    assert [(t["confirmed"], t["gated"]) for t in out] == [(True, False), (False, False), (False, True)]
    assert out[2]["significant"]  # reported, never confirmed after a failure
    out = analysis.ordered_tests([("Q-A", None), ("Q-B", c)])
    assert out[0]["missing"] and not out[1]["confirmed"]
    assert analysis.contrast(good, "A", "C") is None


# ── one fold end to end (the tasks' pure bodies) ────────────────────────


def _picks_of(preds: dict, ids: list[str]) -> np.ndarray:
    return np.array([[preds[i][k] for k in ("mem_idx", "cpu_idx", "gpu_idx")] for i in ids], dtype=int)


def _fake_logits(rows, seed):
    rng = np.random.default_rng(seed)
    return [rng.normal(0, 1, (len(rows), n)).astype(np.float32) for n in policy.SIZES]


def test_finalize_is_policy_predictions(fold0, monkeypatch):
    ev = train.lm_eval_rows(fold0)
    lgs = _fake_logits(ev, 0)
    monkeypatch.setattr(policy, "logits", lambda *a, **k: lgs)
    meta: dict = {}
    want = all_stations._policy_predictions(None, None, None, ev, None, "jev-pointer", meta)
    got, kn = ts.finalize(ev, [r["run_id"] for r in ev], lgs, "jev-pointer")
    strip = [{k: v for k, v in r.items() if k != "split"} for r in want]
    assert [{k: v for k, v in r.items() if k != "split"} for r in got] == strip
    assert kn["temperatures"] == meta["temperatures"] and kn["gpu_threshold"] == meta["gpu_threshold"]
    assert {r["split"] for r in got} >= {train.HELDOUT}


@pytest.fixture(scope="module")
def fold_run(fold0):
    """The fold's arms, pool, gate, G-9 and aggregate as ``k8s3_fold`` builds them (no flyte)."""
    v, sp = train.fit_sets(fold0)
    ev_view = [r for s in ("val", "test", "ood") for r in sp[s]]
    split_of = {r["run_id"]: r["split3"] for r in ev_view}
    tables, metas = {}, {}
    for arm in ("static", "rules", "rules-sized"):
        fit, predict = arms.ARMS[arm]
        st = fit(sp["train"], sp["val"])
        tables[arm] = all_stations._pred_table(arm, predict(st, ev_view), split_of)
        metas[arm] = {"arm": arm, "knobs": all_stations.knobs(st)}
    for arm, rm in (("gbt-dist", False), ("gbt-dist-rm", True)):
        tr = train.tree_train_rows(fold0, "k8s3", rows_matched=rm)
        st, preds = ts.fit_predict_gbt(tr, sp["val"], ev_view, "v3", WORKERS)
        tables[arm] = all_stations._pred_table(arm, preds, split_of)
        metas[arm] = {"arm": arm, "knobs": {"threshold": st["threshold"]}}
    lm_ev = train.lm_eval_rows(fold0)
    ids = [r["run_id"] for r in lm_ev]
    for arm, seed in (("jev-pointer", 1), ("rl-pointer", 2)):
        tables[arm], kn = ts.finalize(lm_ev, ids, _fake_logits(lm_ev, seed), arm)
        metas[arm] = {"arm": arm, **kn}
    import pandas as pd

    def df(*names):
        return pd.DataFrame([x for n in names for x in tables[n]])

    usable = [r for r in v if train.usable(r)]
    probs = {**all_stations._probs_of(df("gbt-dist", "jev-pointer", "rl-pointer"))}
    pool_table, pool_knobs = all_stations.pool_all(usable, probs)
    tables["pool"] = pool_table
    metas["pool"] = {"arm": "pool", "knobs": pool_knobs}
    allp = df("gbt-dist", "jev-pointer", "rl-pointer", "pool")
    vmetas = {vv: metas[a] for a in ("gbt-dist", "jev-pointer", "rl-pointer", "pool")
              for vv in {x["variant"] for x in tables[a]}}
    gate_table, gate_knobs = all_stations.gate_all(usable, all_stations._probs_of(allp), all_stations._decoded_of(allp),
                                                   vmetas, "pool-rl-pointer-argmax", "rl-pointer", "rl-pointer")
    tables["gate"] = gate_table
    metas["gate"] = {"arm": "gate", **gate_knobs}
    g9 = {}
    ev = train.eval_rows(fold0)
    for name, rm in (("g9-trees", False), ("g9-trees-rm", True)):
        tr = train.tree_train_rows(fold0, "k8s3", rm)
        g9[name] = ts.g9_arrays(tr, sp["val"], train.eval_rows(v), metas["rules-sized"]["knobs"], "v3", WORKERS,
                                log=lambda m: None)
    jt = ts.joint_tables(sp["val"], WORKERS)
    return {"tables": tables, "metas": metas, "g9": g9, "jt": jt, "ev": ev, "sp": sp}


def test_every_station_reads_ood3(fold_run):
    ev_ids = {r["run_id"] for r in fold_run["ev"]}
    held = {r["run_id"] for r in fold_run["ev"] if train.split3(r) == train.HELDOUT}
    for name, table in fold_run["tables"].items():
        got = {x["run_id"] for x in table}
        assert held <= got, name  # the held-out family's rows are read out by every arm
        assert ev_ids <= got, name
        assert train.HELDOUT in {x["split"] for x in table} or name in ("pool", "gate")
    variants = {x["variant"] for t in fold_run["tables"].values() for x in t}
    assert set(analysis.FOLD_FIXED) <= variants
    assert {"pool-jev-pointer", "pool-rl-pointer"} <= set(fold_run["metas"]["pool"]["knobs"])
    for g in fold_run["g9"].values():
        assert np.isfinite(g["ref"]) and len(g["run_id"]) == len(fold_run["ev"])


def _fold_picks(fold_run):
    import pandas as pd

    ev = fold_run["ev"]
    ids = [r["run_id"] for r in ev]
    fixed, probs = {}, {}
    for t in fold_run["tables"].values():
        preds = pd.DataFrame(t)
        for v in preds["variant"].unique():
            if v in analysis.FOLD_FIXED and v not in fixed:
                fixed[v], P = ts._arm_preds(preds, v, ids, with_probs=v in analysis.FOLD_JOINT)
                if P is not None:
                    probs[v] = P
    jt = fold_run["jt"]
    tables = {cal: (jt[f"tc|{cal}"], jt[f"tg|{cal}"]) for cal in score.CALIBRATIONS}
    g9s = {k: {**{x: v[x] for x in ("rule", "rule_gpu", "rule_l2", "Q0", "Q1", "Q2", "p_gpu", "knn")},
               "ref": float(v["ref"]), "levels": v["levels"]} for k, v in fold_run["g9"].items()}
    return fixed, probs, tables, g9s


def test_fold_aggregate_and_report(fold_run):
    fixed, probs, tables, g9s = _fold_picks(fold_run)
    picks = analysis.fold_picks(fixed, probs, g9s, tables, tables)
    # the k8s-2 side as k8s3_reference_picks builds it (here from this fold's models)
    metas, ids = fold_run["metas"], [r["run_id"] for r in fold_run["ev"]]
    pk, gk = metas["pool"]["knobs"], metas["gate"]
    gt = gk["signals"][gating.GATE_SIGNAL]["q"][f"{gating.GATE_PREFIX}{gating.GATE_SIGNAL}-q95"]["tau"]
    kn = {"w_jev": pk["pool-jev-pointer"]["w_trees"], "w_rl": pk["pool-rl-pointer"]["w_trees"],
          "thr_rl": metas["rl-pointer"]["gpu_threshold"], "gate_tau": gt,
          "gate_signal": np.linspace(0, 2 * max(gt, 1e-3), len(ids))}
    stored = {a: fixed[a] for a in ("static", "rules", "rules-sized", "gbt-dist")}
    stored["gbt-dist-v3"] = fixed["gbt-dist"]
    pr = {"gbt-dist": probs["gbt-dist"], "jev-pointer": probs["jev-pointer"], "rl-pointer": probs["rl-pointer"],
          "gbt-dist-v3": probs["gbt-dist"]}
    ref = analysis.reference_picks(pr, stored, g9s["g9-trees"], g9s["g9-trees-rm"], kn,
                                   metas["jev-pointer"]["gpu_threshold"], tables)
    for cal in score.CALIBRATIONS:
        picks[cal].update(ref[cal])
        assert all(p.shape == (len(ids), 3) for p in picks[cal].values())
    for _name, a, b in analysis.ORDERED:
        assert a in picks[score.PRIMARY_CAL] and b in picks[score.PRIMARY_CAL]
    # the reference-picks npz round trip (keys carry '|' and ':')
    path = ts._npz("t-", **{f"{c}|{a}": p for c, by in ref.items() for a, p in by.items()})
    z = ss._load(path)
    assert np.array_equal(z["k8s-2|k8s2:gbt-dist|joint-emp"], ref["k8s-2"]["k8s2:gbt-dist|joint-emp"])
    stats = ts.fold_scores(fold_run["ev"], picks, WORKERS)
    assert set(stats) == set(score.CALIBRATIONS) and set(stats["k8s-2"]) == set(analysis.LABELS)
    prim = stats["k8s-2"]["tree"]["new-heldout/job"]
    assert prim and all(f.startswith(("cpu:n3_", "gpu:n3_")) for f in prim)
    assert set(stats["k8s-2"]["ru_maxrss"]) <= {k for k in stats["k8s-2"]["tree"] if k.split("/")[0] in analysis.RAW_GROUPS}
    agg = json.loads(json.dumps(ts._round({"fold": 0, "heldout_families": sorted(prim), "stats": stats}), default=float))
    # three folds holding disjoint families: reuse this one under renamed families
    folds = []
    for k in range(3):
        f = json.loads(json.dumps(agg))
        f["fold"] = k
        for cal in f["stats"].values():
            for lab in cal.values():
                for sl, fams in lab.items():
                    lab[sl] = {(fam if not sl.startswith("new-heldout") else f"{fam}_{k}"): e for fam, e in fams.items()}
        folds.append(f)
    rep = analysis.report(folds, nboot=NBOOT)
    assert [t["test"] for t in rep["primary"]["ordered"]] == ["Q-A", "Q-B", "Q-C"]
    assert all(not t.get("missing") for t in rep["primary"]["ordered"])
    assert len(rep["primary"]["families"]) == 3 * sum(1 for f in prim if f.startswith("cpu:"))
    assert any(k.startswith("gpu |") for k in rep["sensitivity"])
    assert "k8s-2 | tree | new-heldout/job" in rep["leaderboards"]
    md = analysis.markdown(json.loads(json.dumps(rep, default=float)))
    assert "Q-A" in md and "Q-C" in md
    with pytest.raises(ValueError, match="two folds"):
        analysis.report([agg, agg], nboot=NBOOT)


def test_learning_curve_point(fold0):
    pts = ts.curve_points(fold0, 2, 1, rows_fixed=True, workers=WORKERS, log=lambda m: None)
    assert [p["k"] for p in pts] == [2] and len(pts[0]["families"]) == 2
    st = pts[0]["stats"]
    assert st and all(k.startswith("new-heldout/") for k in st)
    assert all(set(e["a"]) == set(analysis.CURVE_APPROACHES) for fams in st.values() for e in fams.values())
    rep = analysis.curve_report([{"fold": 0, "points": pts + [{**pts[0], "k": 0}]}], nboot=NBOOT)
    assert set(rep["approaches"]) == set(analysis.CURVE_APPROACHES)


# ── k8s-2 unchanged: the v1 tree paths reproduce k8s-2's / H-2's ────────


def test_v1_trees_reproduce_k8s2(k8s2_rows):
    sp = dataset.by_split([r for r in k8s2_rows if dataset.usable(r)])
    ev = [r for s in ("test", "ood") for r in sp[s]]
    want_state = arms.fit_gbt_dist(sp["train"], sp["val"])
    want = arms.predict_gbt_dist(want_state, ev)
    st, got = ts.fit_predict_gbt(sp["train"], sp["val"], ev, "v1", WORKERS)
    assert st["threshold"] == want_state["threshold"]
    ids = [r["run_id"] for r in ev]
    assert np.array_equal(_picks_of(got, ids), _picks_of(want, ids))
    knobs = arms.fit_rules_sized(sp["train"], sp["val"])
    a = ts.g9_arrays(sp["train"], sp["val"], ev, knobs, "v1", WORKERS, log=lambda m: None)
    b = ss.g9_arrays(sp["train"], sp["val"], ev, knobs, WORKERS, log=lambda m: None)
    for k in ("rule", "rule_gpu", "rule_l2", "Q0", "Q1", "Q2", "p_gpu", "knn"):
        assert np.allclose(a[k], b[k], equal_nan=True), k
    assert float(a["ref"]) == pytest.approx(float(b["ref_recomputed"]))
