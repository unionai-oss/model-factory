"""Round 25, G-8 (density head, exact expected-cost decoding) and G-9 (residual on the rule)."""

from __future__ import annotations

import contextlib
import json
import math
from random import Random
from types import SimpleNamespace

import numpy as np
import pytest

from resource_tuner.bench import dataset as mem_dataset
from resource_tuner.bench.llm_arms import TrainConfig
from resource_tuner.bench_all import arms, dataset, grid, policy
from resource_tuner.bench_all import g8_g9 as g
from resource_tuner.bench_all import offline_decode as od
from resource_tuner.bench_cpu import dataset as cpu_dataset
from resource_tuner.bench_gpu import dataset as gpu_dataset
from test_bench_all import _cpu_measure, _gpu_measure, _mem_measure

torch = pytest.importorskip("torch")

KNOBS = {"static": {"mem": 5, "cpu": 3, "gpu": 4, "margin_c": 1.25, "margin_g": 1.5}, "k": [1.25, 128.0, 2.0]}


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


# ── the rule and the residual target ────────────────────────────────────


def test_rule_cells_are_rules_sized_picks(all_rows):
    static = KNOBS["static"]
    for r in all_rows:
        p = arms._sized_one(r, tuple(KNOBS["k"]), static)
        assert g.rule_cells(r, KNOBS) == (p["mem_idx"], p["cpu_idx"], p["gpu_idx"])
    assert any(r["n_history"] for r in all_rows) and any(not r["n_history"] for r in all_rows)


def test_residual_target_is_log2_need_minus_log2_rule(all_rows):
    for r in all_rows:
        res = g.residual_targets(r, KNOBS)
        m, c, gg, _ = g.rule_values(r, KNOBS)
        if r["source"] == "gpu":
            assert math.isnan(res[0]) and math.isnan(res[1])
            assert res[2] == pytest.approx(math.log2(max(r["peak_gpu_gib"], 0.1)) - math.log2(max(gg, 0.1)))
        else:
            assert math.isnan(res[2])
            assert res[0] == pytest.approx(math.log2(r["need_mib"]) - math.log2(m))
            assert res[1] == pytest.approx(math.log2(max(r["need_cores"], 0.05)) - math.log2(max(c, 0.05)))
            # rule x 2^residual is the need: the request that asks for exactly the need
            assert m * 2 ** res[0] == pytest.approx(r["need_mib"])


# ── the mixture ─────────────────────────────────────────────────────────


def test_mixture_nll_matches_the_density():
    w = torch.tensor([[0.3, -0.2, 0.0, 1.0]])
    mu = torch.tensor([[10.0, 11.0, 12.0, 9.0]])
    sg = torch.tensor([[0.5, 0.3, 1.0, 0.7]])
    y = torch.tensor([10.4])
    p = torch.softmax(w, -1)[0]
    dens = sum(float(p[k]) * math.exp(-0.5 * ((10.4 - float(mu[0, k])) / float(sg[0, k])) ** 2)
               / (float(sg[0, k]) * math.sqrt(2 * math.pi)) for k in range(4))
    assert float(policy.mixture_nll(w, mu, sg, y)) == pytest.approx(-math.log(dens), rel=1e-5)
    # an unmeasured row is left out; an all-unmeasured batch costs 0
    w2, mu2, sg2 = (torch.cat([t, t]) for t in (w, mu, sg))
    assert float(policy.mixture_nll(w2, mu2, sg2, torch.tensor([10.4, float("nan")]))) == pytest.approx(-math.log(dens), rel=1e-5)
    assert float(policy.mixture_nll(w, mu, sg, torch.tensor([float("nan")]))) == 0.0


def test_mixture_nll_trains_the_head_toward_the_data():
    torch.manual_seed(0)
    head = policy.numeric_head_module(8, k=4, d=16)
    H = torch.randn(64, 3, 8)
    last = torch.full((64,), 2)
    y = torch.tensor(np.r_[np.full(32, 9.0), np.full(32, 13.0)], dtype=torch.float32)
    H[:32, 2, 0] += 3.0  # the state tells the two groups apart
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    first = None
    for _ in range(300):
        wl, mu, sg = head(H, last)[0]
        loss = policy.mixture_nll(wl, mu, sg, y)
        first = float(loss) if first is None else first
        opt.zero_grad(), loss.backward(), opt.step()
    assert float(loss) < first - 1.0


def test_cell_probs_integrate_the_mixture_exactly():
    rng = np.random.default_rng(0)
    w = g.mix_weights(rng.normal(size=(5, 4)))
    mu = rng.uniform(8, 15, size=(5, 4))
    sg = rng.uniform(0.05, 1.0, size=(5, 4))
    P = g.mixture_cell_probs(w, mu, sg, g.EDGES[0])
    assert P.shape == (5, grid.N_MEM) and np.allclose(P.sum(1), 1.0) and (P >= 0).all()
    # cell j is (e_{j-1}, e_j]: sampled needs land where the cell masses say
    for i in range(5):
        k = rng.choice(4, size=200_000, p=w[i])
        y = rng.normal(mu[i, k], sg[i, k])
        cells = np.array([grid.mem_cell(x) for x in 2.0 ** y[:20000]])
        emp = np.bincount(cells, minlength=grid.N_MEM) / len(cells)
        assert np.abs(emp - P[i]).max() < 0.02
    # a point mass (sigma 0) at a value inside a cell puts all of it there; a shift moves it
    pm = g.mixture_cell_probs(np.ones((1, 1)), np.array([[math.log2(3000.0)]]), np.zeros((1, 1)), g.EDGES[0])
    assert pm[0].argmax() == grid.mem_cell(3000.0) and pm[0].max() == 1.0
    sh = g.mixture_cell_probs(np.ones((1, 1)), np.zeros((1, 1)), np.zeros((1, 1)), g.EDGES[0],
                              shift=np.array([math.log2(3000.0)]))
    assert np.array_equal(sh, pm)


def test_shrunk_mixture_is_the_scaled_variable_and_quantiles_invert_the_cdf():
    rng = np.random.default_rng(1)
    w = g.mix_weights(rng.normal(size=(3, 4)))
    mu, sg = rng.normal(size=(3, 4)), rng.uniform(0.1, 1, size=(3, 4))
    s = np.array([1.0, 0.5, 0.0])
    w2, mu2, sg2 = g.shrink_mixture(w, mu, sg, s)
    x = np.array([0.3, 0.3, 0.3])
    assert g.mixture_cdf(x[:2], w2[:2], mu2[:2], sg2[:2]) == pytest.approx(
        g.mixture_cdf(x[:2] / s[:2], w[:2], mu[:2], sg[:2]))
    assert g.mixture_cdf(np.array([1e-12]), w2[2:], mu2[2:], sg2[2:])[0] == pytest.approx(1.0)  # all mass at 0
    q = g.mixture_quantile(w, mu, sg, 0.8)
    assert g.mixture_cdf(q, w, mu, sg) == pytest.approx(np.full(3, 0.8), abs=1e-6)


# ── exact expected-cost decoding on a tiny case ─────────────────────────


def test_bayes_decode_is_the_exact_expected_cost_argmin():
    """A CPU task's memory need is spread over three cells; the joint decoder's request is the
    argmin over every request of sum_cells P(cell) x the per-cell ratio tensor, enumerated."""
    tc, tg = od.synthetic_tables()
    w = np.array([[0.6, 0.3, 0.1]])
    mu = np.array([[math.log2(1500.0), math.log2(2600.0), math.log2(7000.0)]])
    sg = np.full((1, 3), 0.15)
    PM = g.mixture_cell_probs(w, mu, sg, g.EDGES[0])
    PC = np.zeros((1, grid.N_CPU))
    PC[0, grid.cpu_cell(1.0)] = 1.0
    PG = g.gpu_axis(np.ones(1), np.full((1, grid.N_GPU - 1), 1 / (grid.N_GPU - 1)))
    E = od.expected_ratio(PM, PC, PG, tc, tg)
    pick = od.decode_joint(E, PG)[0]
    brute = np.zeros(od.N_ACT)
    for j in range(grid.N_MEM):
        brute += PM[0, j] * tc[j * grid.N_CPU + grid.cpu_cell(1.0)]
    m, c, gg = np.unravel_index(int(np.argmin(brute)), (grid.N_MEM, grid.N_CPU, grid.N_GPU))
    assert tuple(pick) == (m, c, gg) and gg == grid.NO_GPU
    # hedging: the expected-cost request covers more than the most likely cell, not the 10% tail at any price
    assert grid.mem_cell(1500.0) <= m <= grid.mem_cell(7000.0)


# ── G-9: the point read-out and kappa ───────────────────────────────────


def test_point_picks_at_zero_shrinkage_are_the_rule(all_rows):
    vals = np.array([g.rule_values(r, KNOBS)[:3] for r in all_rows])
    gpu = np.array([g.rule_values(r, KNOBS)[3] for r in all_rows], dtype=float)
    n = len(all_rows)
    rng = np.random.default_rng(0)
    q = [rng.normal(size=n) for _ in range(3)]
    picks = g.point_picks(vals, gpu, rng.uniform(size=n), *q, np.zeros(n))
    assert [tuple(p) for p in picks.tolist()] == [g.rule_cells(r, KNOBS) for r in all_rows]
    # full trust in the residual: the cell of rule x 2^q
    full = g.point_picks(vals, gpu, gpu, *q, np.ones(n))
    assert (full[:, 0] == [grid.mem_cell(v * 2 ** x) for v, x in zip(vals[:, 0], q[0])]).all()


def test_shrinkage():
    nov = g.novelty(np.array([0.5, 1.0, 2.0, 5.0]), 1.0)
    assert nov.tolist() == [0.0, 0.0, 1.0, 4.0]
    assert g.shrinkage(nov, 0.0).tolist() == [1.0] * 4
    assert g.shrinkage(nov, 1.0).tolist() == [1.0, 1.0, 0.5, 0.2]
    assert g.shrinkage(nov, math.inf).tolist() == [1.0, 1.0, 0.0, 0.0]


def test_kappa_selection_never_sees_the_held_out_family():
    rng = np.random.default_rng(0)
    fams = np.array([f"f{i}" for i in range(6)] * 40 + ["unseen"] * 30)
    split = np.array([["train", "val", "test"][(i // 6) % 3] for i in range(240)] + ["ood"] * 30)
    folds = g.kappa_folds(fams, split)
    assert [h for h, *_ in folds] == [f"f{i}" for i in range(6)]  # never an unseen family
    for h, fit, ref, ev in folds:
        assert not (fams[fit] == h).any() and not (fams[ref] == h).any()
        assert (fams[ev] == h).all() and set(split[ev]) <= {"train", "val"}
        assert not np.isin(split[fit | ref | ev], ("test", "ood")).any()
    # the selection is a function of the fold rows only: anything in a test or unseen row is invisible
    loss = rng.uniform(size=(len(fams), len(g.KAPPAS)))

    def choose(L):
        table = {k: (0.0, 0) for k in g.KAPPAS}
        for _h, _fit, _ref, ev in folds:
            for j, k in enumerate(g.KAPPAS):
                s, n = table[k]
                table[k] = (s + L[ev, j].sum(), n + int(ev.sum()))
        return g.select(table, list(g.KAPPAS))

    base = choose(loss)
    poke = loss.copy()
    poke[np.isin(split, ("test", "ood"))] = -100.0 * rng.uniform(size=(int(np.isin(split, ("test", "ood")).sum()), len(g.KAPPAS)))
    assert choose(poke) == base


# ── call shapes ─────────────────────────────────────────────────────────


class _Torso(torch.nn.Module):
    def __init__(self, hidden=16, vocab=64):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, hidden)
        self.mix = torch.nn.Linear(hidden, hidden)
        self.config = SimpleNamespace(hidden_size=hidden)

    def forward(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.mix(self.emb(input_ids)))


def test_train_numeric_and_outputs_call_shape(rows, monkeypatch, tmp_path):
    monkeypatch.setattr(policy, "_device", lambda: "cpu")
    monkeypatch.setattr(policy, "_autocast", contextlib.nullcontext)
    lengths = {r["run_id"]: 24 + i % 5 for i, r in enumerate(rows)}
    monkeypatch.setattr(policy, "_ids", lambda tok, rs, cfg: [[1 + (j % 60) for j in range(lengths[r["run_id"]])]
                                                              for r in rs])
    torch.manual_seed(0)
    model = _Torso()
    head = policy.head_module(16, [list(range(1, n + 1)) for n in policy.SIZES])
    tok = SimpleNamespace(pad_token_id=0)
    monkeypatch.setattr(policy, "build", lambda cfg: (tok, model, head))
    cfg = TrainConfig(head="pointer", bench="all", max_len=64, seed=1, epochs=2, batch_size=4, grad_accum=1)
    base = {r["run_id"]: g.rule_log2(r, KNOBS) for r in rows}
    before = [p.detach().clone() for p in model.parameters()]
    tok2, model2, head2, heads, hist = policy.train_numeric(rows, cfg, base, log=lambda *_: None)
    assert any(not torch.equal(a, b) for a, b in zip(before, model2.parameters()))
    assert set(heads) == set(policy.NUMERIC_HEADS) and hist[-1]["epoch"] == 1
    outs = policy.numeric_outputs(tok2, model2, head2, heads, rows, cfg, batch_size=5)
    assert [z.shape for z in outs["logits"]] == [(len(rows), s) for s in policy.SIZES]
    path = str(tmp_path / "numeric.npz")
    g.save_outputs(path, rows, outs, [1.0, 1.5, 2.0])
    back = g.load_outputs(path)
    assert back["run_id"] == [r["run_id"] for r in rows] and len(back["density"]) == 3
    p_none = back["probs"][2][:, 0]
    PM, PC, PG = g.mixture_probs(back["density"], p_none)
    assert PM.shape == (len(rows), grid.N_MEM) and np.allclose(PG.sum(1), 1.0, atol=1e-5)
    shift = np.array([base[r["run_id"]] for r in rows])
    s = np.linspace(0, 1, len(rows))
    PM2, _, _ = g.mixture_probs(back["residual"], p_none, shift=shift, s=s)
    assert PM2[0].max() == pytest.approx(1.0)  # s = 0: all mass on the rule's cell
    assert PM2[0].argmax() == grid.mem_cell(2 ** shift[0][0])


def test_cells_of_is_the_grid_s_cells():
    rng = np.random.default_rng(0)
    for a, fn, lo, hi in ((0, grid.mem_cell, 50, 2e5), (1, grid.cpu_cell, 0.01, 20), (2, grid.gpu_cell, 0.1, 200)):
        v = np.exp(rng.uniform(np.log(lo), np.log(hi), 3000))
        edges = [grid.MEMORY_GRID_MIB, grid.CPU_GRID, grid.GPU_MEM_GRID_GIB][a]
        v = np.concatenate([v, np.array(edges, dtype=float)])
        assert (g.cells_of(a, v) == [fn(x) for x in v]).all()


def test_trees_run_and_eval_call_shape(all_rows, tmp_path):
    """G-9 trees end to end on a toy corpus (two folds), then every variant built and scored under
    both cost models, with the calibration table: the shapes the cluster tasks hand on."""
    rows = [dict(r) for r in all_rows]
    fams = sorted({f"{r['source']}:{r['family']}" for r in rows})
    for i, r in enumerate(rows):  # every split present, an unseen family
        r["split"] = ("ood" if f"{r['source']}:{r['family']}" == fams[0] else ["train", "train", "val", "test"][i % 4])
    out = g.g9_trees_run(rows, KNOBS, workers=1, log=lambda *_: None, max_folds=2)
    info = json.loads(str(out["info"]))
    assert len(info["folds"]) == 2 and fams[0] not in info["folds"]
    evr = [r for r in rows if r["split"] in g.EVAL]
    assert list(out["run_id"]) == [r["run_id"] for r in evr]
    sel_point, sel_bayes = g.parse_select(info)
    assert sel_point[0] in g.REF_QS and sel_bayes[1] in g.KAPPA_KEYS
    assert set(info["tables"]) == {"novel", "familiar"}
    # a fake numeric model's outputs, in g89_predict's file format
    n = len(evr)
    rng = np.random.default_rng(0)
    outs = {"logits": [rng.normal(size=(n, s)).astype(np.float32) for s in policy.SIZES]}
    for name, loc in (("density", policy.NUM_LOC), ("residual", policy.RES_LOC)):
        outs[name] = [(rng.normal(size=(n, 4)), loc[a] + rng.normal(size=(n, 4)), rng.uniform(0.1, 1, (n, 4)))
                      for a in range(3)]
    path = str(tmp_path / "numeric.npz")
    g.save_outputs(path, evr, outs, [1.0, 1.0, 1.0])
    num = g.load_outputs(path)
    probs, picks, cont = g.build_variants(evr, num, dict(out), sel_point, sel_bayes)
    assert {"g8-density", "g8-ce", "g9-ptr", "g9-trees", "g9-trees@rule"} <= set(probs)
    # at the rule, the point read-out is rules-sized
    assert [tuple(p) for p in picks["g9-trees-point@rule"].tolist()] == [g.rule_cells(r, KNOBS) for r in evr]
    R = {"k8s-2": g.parallel(g._tensor_chunk_cal, evr, 1, 500, "k8s-2"),
         "rt-k8sval-3": g.parallel(g._tensor_chunk_cal, evr, 1, 500, "rt-k8sval-3")}
    metas = {v: {"arm": v} for v in [*probs, *picks]}
    res = g.eval_run(evr, probs, picks, metas, R, list(probs), list(picks))
    assert "g8-density|joint-emp" in res["combos"] and "g9-trees-point|stored" in res["rt-k8sval-3"]["vectors"]
    cal = g.calibration_table(evr, cont, {k: probs[k] for k in ("g8-density", "g9-trees@k0")})
    assert {"g8-density|continuous", "g8-density|cell", "g9-trees(residual)|continuous"} <= set(cal)
    json.loads(json.dumps(res, default=float))
