"""Round 25, G-15 (``bench_all.g15``): the decision model under leave-family-out.

- The folds are deterministic, balanced by row count, and with the k8s-2 model as fold 0
  every one of the 33 families is held out by exactly one model.
- No held-out family reaches a fold's training rows, its validation (temperature / threshold
  / ``joint-emp`` / pool / gate-threshold) rows, or the selection set that picks the
  configuration deployed on it.
- The chunked trainer reproduces ``policy.train_supervised`` exactly when resumed from its
  state, and the scoring runs end to end (call shapes: these only run on the cluster).
"""

from __future__ import annotations

import contextlib
import copy
import json
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest

from resource_tuner.bench import dataset as mem_dataset
from resource_tuner.bench.llm_arms import TrainConfig
from resource_tuner.bench_all import dataset, g15, offline_lofo as ol, policy, scoring
from resource_tuner.bench_cpu import dataset as cpu_dataset
from resource_tuner.bench_gpu import dataset as gpu_dataset
from test_bench_all import _cpu_measure, _gpu_measure, _mem_measure


@pytest.fixture(scope="module")
def corpus():
    rng = Random(0)
    parts = []
    for ds, fake, n in ((mem_dataset, _mem_measure, 4), (cpu_dataset, _cpu_measure, 4), (gpu_dataset, _gpu_measure, 6)):
        rows = ds.generate_runs(n, seed=1)
        parts.append(ds.attach_history([ds.attach_measurement(r, fake(r, rng)) for r in rows]))
    return [r for r in dataset.with_k8s(dataset.unify(*parts)) if dataset.usable(r)]


@pytest.fixture(scope="module")
def plan(corpus):
    return g15.fold_plan(corpus)


# ── folds ───────────────────────────────────────────────────────────────


def _counts():
    rng = np.random.default_rng(0)
    fams = [f"{s}:f{i}" for s in ("mem", "cpu", "gpu") for i in range(11)]
    return {f: int(rng.integers(1000, 2500)) for f in fams}, fams[::5][:7]


def test_folds_are_deterministic_and_partition_the_training_families():
    counts, unseen = _counts()
    a = g15.make_folds(counts, unseen)
    assert a == g15.make_folds(dict(reversed(list(counts.items()))), list(reversed(unseen)))
    assert len(a) == g15.N_FOLDS
    flat = sum(a, [])
    assert sorted(flat) == sorted(set(counts) - set(unseen))
    assert len(flat) == len(set(flat))


def test_folds_are_balanced_by_row_count():
    counts, unseen = _counts()
    tot = [sum(counts[f] for f in fold) for fold in g15.make_folds(counts, unseen)]
    # LPT: the spread is at most the largest family
    assert max(tot) - min(tot) <= max(counts.values())


def test_every_family_is_held_out_exactly_once(corpus, plan):
    hb = g15.held_by(plan)
    assert set(hb) == set(g15.family_counts(corpus))
    assert len(hb) == 33
    assert {f for f, m in hb.items() if m == g15.K2} == set(plan["unseen"])
    assert len(plan["unseen"]) == 7
    for m in plan["held"]:
        tf = set(g15.training_families(plan, m))
        assert not tf & set(plan["held"][m]) and not tf & set(plan["unseen"])
        assert tf | set(g15.out_of_family(plan, m)) == set(hb)


def test_fold_training_rows_never_hold_a_held_out_family(corpus, plan):
    for m in range(1, g15.N_FOLDS + 1):
        held = plan["held"][m]
        train = g15.fold_train_rows(corpus, held, per_source=5)
        fams = {g15.family_of(r) for r in train}
        assert fams and not fams & set(held) and not fams & set(plan["unseen"])
        assert {r["split"] for r in train} == {"train"}
        assert len(train) <= 5 * len(dataset.SOURCES) * 2  # per source and platform
        assert g15.ids_hash(train) == g15.ids_hash(g15.fold_train_rows(corpus, held, per_source=5))


def test_eval_rows_never_offer_a_held_out_row_as_validation(corpus, plan):
    for m in range(1, g15.N_FOLDS + 1):
        held = set(plan["held"][m])
        main = g15.eval_rows(corpus, sorted(held), "main")
        for r in main:
            f = g15.family_of(r)
            if f in held:
                assert r["split"] == g15.HELD_SPLIT and r["orig_split"] in ("train", "val", "test")
            else:
                assert r["split"] == "val" and f not in plan["unseen"]
        # every usable row of every held-out family is read, every split
        assert sum(g15.family_of(r) in held for r in main) == sum(g15.family_of(r) in held for r in corpus)
        uns = g15.eval_rows(corpus, sorted(held), "unseen")
        assert {g15.family_of(r) for r in uns} == set(plan["unseen"]) and {r["split"] for r in uns} == {"ood"}


def test_calibration_sees_only_the_training_families_validation_rows(corpus, plan, monkeypatch):
    held = plan["held"][1]
    ev = g15.eval_rows(corpus, held, "main") + g15.eval_rows(corpus, held, "unseen")
    by_id = {r["run_id"]: r for r in ev}
    rng = np.random.default_rng(0)
    lgs = [rng.normal(size=(len(ev), k)).astype(np.float32) for k in policy.SIZES]
    seen = []
    real = policy.calibrate

    def spy(z, rows):
        seen.extend(rows)
        return real(z, rows)

    monkeypatch.setattr(policy, "calibrate", spy)
    temps, thr, P, val = g15.calibrate_fold(by_id, [r["run_id"] for r in ev], lgs, held)
    assert seen and all(r["split"] == "val" and g15.family_of(r) not in held for r in seen)
    assert {g15.family_of(r) for r in seen} <= set(g15.training_families(plan, 1))
    assert len(temps) == 3 and thr in g15.arms.GPU_THRESHOLDS and P[0].shape == lgs[0].shape


def test_selection_never_uses_the_target_or_a_model_trained_on_it(plan):
    hb = g15.held_by(plan)
    for f in hb:
        S = g15.selection_set(plan, f)
        assert S and all(g != f for _m, g in S)
        assert all(f not in g15.training_families(plan, m) for m, _g in S)
        # every selection family is out-of-family for the model that scores it
        assert all(g in g15.out_of_family(plan, m) for m, g in S)
        if f in plan["unseen"]:
            assert {g for _m, g in S} == set(hb) - {f}
        else:
            assert {m for m, _g in S} == {hb[f]}
        loose = g15.selection_set(plan, f, strict=False)
        assert {g for _m, g in loose} == set(hb) - {f} and all(hb[g] == m for m, g in loose)


# ── the chunked trainer equals train_supervised ─────────────────────────


class _Torso(__import__("torch").nn.Module):
    def __init__(self, hidden=16, vocab=64):
        import torch

        super().__init__()
        self.emb = torch.nn.Embedding(vocab, hidden)
        self.mix = torch.nn.Linear(hidden, hidden)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.mix(self.emb(input_ids)))


@pytest.fixture
def fake(monkeypatch, corpus):
    torch = pytest.importorskip("torch")
    rows = corpus[:40]
    monkeypatch.setattr(policy, "_device", lambda: "cpu")
    monkeypatch.setattr(policy, "_autocast", contextlib.nullcontext)
    lengths = {r["run_id"]: 20 + i % 7 for i, r in enumerate(rows)}
    monkeypatch.setattr(policy, "_ids", lambda tok, rs, cfg: [[1 + (j % 60) for j in range(lengths[r["run_id"]])]
                                                              for r in rs])

    def build(cfg):
        torch.manual_seed(cfg.seed)
        return SimpleNamespace(pad_token_id=0), _Torso(), policy.head_module(16, [list(range(1, n + 1))
                                                                                for n in policy.SIZES])

    monkeypatch.setattr(policy, "build", build)
    cfg = TrainConfig(head="pointer", bench="all", max_len=64, seed=1, epochs=1, batch_size=4, grad_accum=2)
    return rows, cfg, build


def test_chunked_training_reproduces_train_supervised(fake):
    import torch

    rows, cfg, build = fake
    _tok, ref_model, ref_head, ref_hist = policy.train_supervised(rows, cfg, log=lambda *_: None)
    tok, model, head = build(cfg)
    items = g15.sup_items(tok, rows, cfg)
    plan = g15.sup_plan([len(x[0]) for x in items], cfg)
    bounds = g15.chunk_bounds(plan, 3, cfg.grad_accum)
    assert bounds[0] == 0 and bounds[-1] == len(plan) and all(plan[b][1] % cfg.grad_accum == 0 for b in bounds[1:-1])
    state = None
    for c in range(3):
        if c:  # a new task: fresh modules with the saved weights, the optimizer rebuilt from the state
            model, head = copy.deepcopy(model), copy.deepcopy(head)
            state = json.loads(json.dumps({k: v for k, v in state.items() if k in ("step", "pos", "n_params")})) | \
                {k: v for k, v in state.items() if k not in ("step", "pos", "n_params")}
        state = g15.train_chunk(tok, model, head, items, plan, cfg, bounds[c], bounds[c + 1], state, log=lambda *_: None)
    for a, b in zip(list(ref_model.parameters()) + list(ref_head.parameters()),
                    list(model.parameters()) + list(head.parameters())):
        assert torch.allclose(a, b, atol=1e-6)
    assert state["step"] == g15.total_steps(len(rows), cfg)
    assert [h["loss"] for h in state["history"]] == pytest.approx([h["loss"] for h in ref_hist])


def test_resume_refuses_a_misaligned_state(fake):
    rows, cfg, build = fake
    tok, model, head = build(cfg)
    items = g15.sup_items(tok, rows, cfg)
    plan = g15.sup_plan([len(x[0]) for x in items], cfg)
    st = g15.train_chunk(tok, model, head, items, plan, cfg, 0, 2, None, log=lambda *_: None)
    with pytest.raises(ValueError):
        g15.train_chunk(tok, model, head, items, plan, cfg, 4, 6, st, log=lambda *_: None)


# ── scoring: the fast paths and the call shape ──────────────────────────


@pytest.mark.parametrize("cal", ["k8s-2", "rt-k8sval-3"])
def test_ratio_row_matches_the_scorer(corpus, cal):
    rng = np.random.default_rng(1)
    for r in [corpus[i] for i in rng.choice(len(corpus), 12, replace=False)]:
        T, lf = g15.ratio_row(r, cal)
        ref = scoring.reward_tensor(dict(r), calibration=cal)
        assert np.allclose(T, ref, rtol=1e-5, atol=1e-6)
        assert lf == pytest.approx(scoring.min_cost(dict(r), calibration=cal) / scoring.oracle_cost(dict(r), cal), rel=1e-5)
        if cal == "k8s-2":
            T0, lf0 = ol.ratio_tensor(dict(r))
            assert np.allclose(T, T0, rtol=1e-5) and lf == pytest.approx(lf0, rel=1e-6)


def test_score_world_call_shape_and_out_of_family_only(corpus, plan, monkeypatch):
    rng = np.random.default_rng(2)
    probs = {r["run_id"]: tuple(rng.dirichlet(np.ones(k) * 0.4) for k in policy.SIZES) for r in corpus}
    fit_seen = []
    real = ol.fit_trees

    def spy(P, fit, pool):
        fit_seen.append(set(P.fam[fit]))
        return real(P, fit, pool)

    monkeypatch.setattr(ol, "fit_trees", spy)
    out = g15.score_world(corpus, {0: (probs, 0.5), 2: (probs, 0.7)}, "rt-k8sval-3", workers=2, log=lambda *_: None)
    out = json.loads(json.dumps(out, default=float))
    assert set(out["models"]) == {"0", "2"}
    for k, m in out["models"].items():
        oof = set(g15.out_of_family(plan, int(k)))
        assert set(m["families"]) <= oof
        f0 = next(iter(m["families"].values()))
        keys = set(f0["configs"])
        assert {"rules-sized", "trees", "dec|paper@meta", "dec|joint-emp", "pool-val|joint-emp", "pool|w=0.5|t=0.5",
                "gate|pool-val|joint-emp|rules-sized|knn|q=0.95", "router|dec|joint-emp"} <= keys
        assert f0["configs"]["rules-sized"]["all"][0] == f0["n"]
    assert len(fit_seen) == 2
    assert not fit_seen[0] & set(plan["unseen"])
    assert not fit_seen[1] & (set(plan["held"][2]) | set(plan["unseen"]))


def test_per_model_scoring_merges_to_the_joint_output(corpus):
    """g15_score_split scores each model in its own task: per-model outputs merge to the joint one."""
    rng = np.random.default_rng(3)
    probs = {r["run_id"]: tuple(rng.dirichlet(np.ones(k) * 0.4) for k in policy.SIZES) for r in corpus}
    models = {0: (probs, 0.5), 2: (probs, 0.7)}
    kw = dict(calibration="k8s-2", workers=2, log=lambda *_: None)
    joint = json.loads(json.dumps(g15.score_world(corpus, models, **kw), default=float))
    parts = [g15._unb64(g15._b64(g15.score_world(corpus, {m: v}, **kw))) for m, v in models.items()]
    merged = g15.merge_scores(parts)
    assert merged["plan"] == joint["plan"]
    for m in ("0", "2"):
        a, b = merged["models"][m]["families"], joint["models"][m]["families"]
        assert set(a) == set(b)
        for f in a:
            for key in ("rules-sized", "dec|joint-emp", "trees"):
                assert np.allclose(a[f]["configs"][key]["all"], b[f]["configs"][key]["all"])
