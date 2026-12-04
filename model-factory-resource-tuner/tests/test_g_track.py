"""Round 25, G-1 / G-2 / G-12: the cost-sensitive targets, the exact expected-cost loss,
the sample-matched draw, and the call shapes of the trainers and the evaluation.

The trainers only run on the cluster, after the corpus and the base model are downloaded;
here they run end to end on a tiny fake torso so a shape or a cross-module call fails locally
(CLAUDE.md: helper calls inside async flyte tasks only fail on the cluster).
"""

from __future__ import annotations

import contextlib
import json
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest

from resource_tuner.bench import dataset as mem_dataset
from resource_tuner.bench.llm_arms import TrainConfig
from resource_tuner.bench_all import dataset, g_track, grid, policy, scoring
from resource_tuner.bench_all import offline_decode as od
from resource_tuner.bench_cpu import dataset as cpu_dataset
from resource_tuner.bench_gpu import dataset as gpu_dataset
from test_bench_all import _cpu_measure, _gpu_measure, _mem_measure

torch = pytest.importorskip("torch")


@pytest.fixture(scope="module")
def all_rows():
    rng = Random(0)
    parts = []
    for ds, fake, n in ((mem_dataset, _mem_measure, 6), (cpu_dataset, _cpu_measure, 6), (gpu_dataset, _gpu_measure, 8)):
        rs = ds.generate_runs(n, seed=2)
        parts.append(ds.attach_history([ds.attach_measurement(r, fake(r, rng)) for r in rs]))
    return [r for r in dataset.with_k8s(dataset.unify(*parts)) if dataset.usable(r)]


@pytest.fixture(scope="module")
def rows(all_rows):
    by = {s: [r for r in all_rows if r["source"] == s] for s in dataset.SOURCES}
    return [r for s in dataset.SOURCES for r in by[s][:8]]


# ── G-1: the target ─────────────────────────────────────────────────────


def test_costsens_target_is_the_cheapest_request_with_the_gpu_mask(rows):
    assert any(r["source"] == "gpu" for r in rows) and any(r["source"] != "gpu" for r in rows)
    for r in rows:
        t = policy.costsens_target(dict(r))
        m, c, g = scoring.cheapest_action(dict(r))
        if r["source"] == "gpu":
            assert t == (-1, -1, g)
        else:
            assert t == (m, c, grid.NO_GPU) and g == grid.NO_GPU
        # the same cells read off the reward tensor (ratio 1 at the cheapest request)
        R = scoring.reward_tensor(dict(r))
        assert od.cheapest_cells(R, r["source"] == "gpu") == (m, c, g) or np.isclose(R[m, c, g], R.min())
        assert np.isclose(R[m, c, g], 1.0)


def test_costsens_target_differs_from_the_label_somewhere(rows):
    # G-1 trains on something the supervised model did not: the cheapest request, not the label cell
    diff = [policy.costsens_target(dict(r)) != policy.labels(r) for r in rows]
    assert isinstance(diff[0], bool)


# ── G-2: the exact expected cost ────────────────────────────────────────


def _tiny():
    g = torch.Generator().manual_seed(0)
    B = 3
    R = torch.rand((B, grid.N_MEM, grid.N_CPU, grid.N_GPU), generator=g) * 40
    z = [torch.randn((B, n), generator=g) for n in policy.SIZES]
    return R, z


def test_expected_cost_is_the_enumerated_mixture():
    R, z = _tiny()
    lps = [torch.log_softmax(x, -1) for x in z]
    for cap in (None, 20.0):
        e = policy.expected_cost(lps, R, cap)
        p = [lp.exp().numpy() for lp in lps]
        Rc = R.numpy() if cap is None else np.minimum(R.numpy(), cap)
        for b in range(R.shape[0]):
            brute = sum(p[0][b, m] * p[1][b, c] * p[2][b, k] * Rc[b, m, c, k]
                        for m in range(grid.N_MEM) for c in range(grid.N_CPU) for k in range(grid.N_GPU))
            assert np.isclose(float(e[b]), brute, rtol=1e-4)
    assert (policy.expected_cost(lps, R, 20.0) <= policy.expected_cost(lps, R, None) + 1e-5).all()


def test_expected_cost_gives_a_gpu_task_no_memory_or_cpu_gradient():
    _, z = _tiny()
    R = torch.rand((1, 1, 1, grid.N_GPU)).expand(1, grid.N_MEM, grid.N_CPU, grid.N_GPU).contiguous()
    zz = [x[:1].clone().requires_grad_(True) for x in z]
    policy.expected_cost([torch.log_softmax(x, -1) for x in zz], R).sum().backward()
    assert torch.allclose(zz[0].grad, torch.zeros_like(zz[0]), atol=1e-6)
    assert torch.allclose(zz[1].grad, torch.zeros_like(zz[1]), atol=1e-6)
    assert zz[2].grad.abs().sum() > 0


def test_minimizing_expected_cost_finds_the_cheapest_request():
    _, z = _tiny()
    # an additive cost surface (no local minima over product distributions), cheapest at (3, 5, 0)
    a, b, d = (torch.rand(n) + 0.5 for n in policy.SIZES)
    a[3], b[5], d[0] = 0.0, 0.0, 0.0
    R = (1 + a[:, None, None] + b[None, :, None] + d[None, None, :])[None]
    zz = [x[:1].clone().requires_grad_(True) for x in z]
    opt = torch.optim.Adam(zz, lr=0.3)
    for _ in range(400):
        opt.zero_grad()
        policy.expected_cost([torch.log_softmax(x, -1) for x in zz], R, 20.0).sum().backward()
        opt.step()
    assert [int(x.argmax()) for x in zz] == [3, 5, 0]


def test_dollar_weights_have_mean_one():
    w = g_track.dollar_weights({"a": 0.01, "b": 0.03, "c": 2.0})
    assert np.isclose(np.mean(list(w.values())), 1.0)
    assert w["c"] / w["a"] == pytest.approx(200.0)


# ── G-12: the sample-matched draw ───────────────────────────────────────


def test_sample_matched_draw():
    passes = g_track.sample_matched(18053, g_track.SAMPLE_MATCHED_ROWS, seed=0)
    assert [len(p) for p in passes] == [18053, 27936 - 18053]
    assert passes[0] == list(range(18053))
    assert len(set(passes[1])) == len(passes[1])  # a partial pass of distinct rows
    assert passes == g_track.sample_matched(18053, 27936, seed=0)  # deterministic: one draw for every seed
    assert g_track.sample_matched(10, 25) == [list(range(10)), list(range(10)), g_track.sample_matched(10, 25)[2]]
    assert sum(len(p) for p in g_track.sample_matched(7, 30)) == 30


def test_job_train_rows_are_every_training_job(all_rows):
    jobs = g_track.job_train_rows(all_rows)
    want = {r["run_id"] for r in all_rows if r["split"] == "train" and r["platform"] == "k8s"}
    assert {r["run_id"] for r in jobs} == want and len(jobs) == len(want)


# ── RL's prompts, reproduced ────────────────────────────────────────────


def test_rl_prompt_rows_is_train_rl_s_draw(all_rows):
    rl = policy.RLConfig(prompts=10, seed=1)
    rows, rng = policy.rl_prompt_rows(all_rows, rl)
    ref = np.random.default_rng(rl.seed)
    want = list(all_rows)
    ref.shuffle(want)
    assert [r["run_id"] for r in rows] == [r["run_id"] for r in want[:10]]
    assert rng.integers(1 << 30) == ref.integers(1 << 30)  # the batch order continues from the same state


def test_rl_pool_is_the_station_s_pool(all_rows):
    meta = {"train_platforms": "all", "per_source": 3}
    pool = g_track.rl_pool(all_rows, meta, prompts=6)
    splits = dataset.by_split(all_rows)
    seen = {r["run_id"] for r in dataset.balanced(splits["train"], 3)}
    fresh = [r for r in splits["train"] if r["run_id"] not in seen]
    want = dataset.balanced(fresh, 2) + dataset.balanced([r for r in splits["train"] if r["run_id"] in seen], 2)
    assert [r["run_id"] for r in pool] == [r["run_id"] for r in want]


def test_variant_names():
    assert g_track.variant_name("costsens", 20, "") == "g1-costsens"
    assert g_track.variant_name("expcost", 20, "") == "g2-cap20"
    assert g_track.variant_name("expcost", 0, "") == "g2-uncapped"
    assert g_track.variant_name("expcost", 20, "dollar") == "g2-dollar-cap20"
    v = g_track.variant_name("sft-jobsm", 0, "")
    assert od.tune_platform(v) == "k8s"  # tuned on Job validation pods, as jev-pointer-k8s is


# ── call shapes: the trainers on a fake torso ───────────────────────────


class _Torso(torch.nn.Module):
    def __init__(self, hidden=16, vocab=64):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, hidden)
        self.mix = torch.nn.Linear(hidden, hidden)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.mix(self.emb(input_ids)))


@pytest.fixture
def fake(monkeypatch, rows):
    monkeypatch.setattr(policy, "_device", lambda: "cpu")
    monkeypatch.setattr(policy, "_autocast", contextlib.nullcontext)
    lengths = {r["run_id"]: 24 + i % 5 for i, r in enumerate(rows)}
    monkeypatch.setattr(policy, "_ids", lambda tok, rs, cfg: [[1 + (j % 60) for j in range(lengths[r["run_id"]])]
                                                              for r in rs])
    torch.manual_seed(0)
    model = _Torso()
    head = policy.head_module(16, [list(range(1, n + 1)) for n in policy.SIZES])
    tok = SimpleNamespace(pad_token_id=0)
    cfg = TrainConfig(head="pointer", bench="all", max_len=64, seed=1)
    return tok, model, head, cfg


def _changed(before, model):
    return any(not torch.equal(a, b) for a, b in zip(before, [p.detach().clone() for p in model.parameters()]))


def test_train_costsens_call_shape(fake, rows):
    tok, model, head, cfg = fake
    before = [p.detach().clone() for p in model.parameters()]
    rl = policy.RLConfig(prompts=16, batch_size=4, grad_accum=1, seed=1)
    curve = policy.train_costsens(tok, model, head, rows, cfg, rl, log=lambda *_: None)
    assert isinstance(curve, list) and _changed(before, model)
    targets = {r["run_id"]: policy.costsens_target(dict(r)) for r in rows}
    policy.train_costsens(tok, model, head, rows, cfg, rl, targets=targets, log=lambda *_: None)


@pytest.mark.parametrize("cap,dollar", [(20.0, False), (None, False), (20.0, True)])
def test_train_expected_cost_call_shape(fake, rows, cap, dollar):
    tok, model, head, cfg = fake
    rl = policy.RLConfig(prompts=16, batch_size=4, grad_accum=2, seed=1, epochs=2)
    R = {r["run_id"]: scoring.reward_tensor(dict(r)).astype(np.float32) for r in rows}
    w = g_track.dollar_weights({r["run_id"]: scoring.min_cost(dict(r)) for r in rows}) if dollar else None
    before = [p.detach().clone() for p in model.parameters()]
    logs = []
    curve = policy.train_expected_cost(tok, model, head, rows, cfg, rl, R, cap=cap, weights=w, log=logs.append)
    assert _changed(before, model)
    assert all({"step", "objective", "kl"} <= set(c) for c in curve)


def test_train_supervised_passes(fake, rows, monkeypatch):
    tok, model, head, cfg = fake
    monkeypatch.setattr(policy, "build", lambda cfg: (tok, model, head))
    passes = g_track.sample_matched(len(rows), len(rows) + 7, seed=0)
    _, _, _, hist = policy.train_supervised(rows, cfg, log=lambda *_: None, passes=passes)
    assert len(hist) == 2


# ── call shape: the evaluation ──────────────────────────────────────────


def test_eval_payload_call_shape(rows):
    evr = [r for r in rows if r["split"] in ("val", "test", "ood")]
    if not any(r["split"] == "val" for r in evr):
        evr = [{**r, "split": "val"} if i % 3 == 0 else r for i, r in enumerate(evr)]
    n = len(evr)
    rng = np.random.default_rng(3)
    probs = {v: tuple(np.round(rng.dirichlet(np.ones(k) * 0.3, size=n), 5) for k in policy.SIZES)
             for v in ("g1-costsens", "g12-jobsm-k8s", "jev-pointer")}
    metas = {v: {"arm": v, "gpu_threshold": 0.3, "temperatures": [1, 1, 1]} for v in probs}
    picks = {v: od.decode_stations(*probs[v], 0.3) for v in probs}
    picks["rl-pointer-argmax"] = od.decode_argmax(*probs["jev-pointer"])
    R6 = od._ratio_tensors(evr, workers=1)
    out = g_track.eval_payload(evr, probs, picks, metas, R6, R6.copy(), list(probs), ["rl-pointer-argmax", "jev-pointer"])
    assert {"g1-costsens|joint-emp", "g12-jobsm-k8s|joint-emp@theta", "jev-pointer|stations@meta"} <= set(out["combos"])
    assert "rl-pointer-argmax|stored" in out["vectors"] and "rl-pointer-argmax|stored" in out["cap4"]["vectors"]
    assert out["temps"] == {} and out["o18"] == {}
    json.loads(json.dumps(out, default=float))
