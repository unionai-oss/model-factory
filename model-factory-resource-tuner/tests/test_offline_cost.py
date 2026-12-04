"""Round 25 O-13..O-16, O-19 (``bench_all.offline_cost``): the vectorized cost engine is
``scoring.cost`` at neutral settings, the offline re-tuning reproduces the stations' arms
with the stations' grids, and the self-generated history replay reproduces the stored
history when the approach asks for the label."""

from __future__ import annotations

import json
from random import Random

import numpy as np
import pytest

from resource_tuner.bench import dataset as mem_dataset
from resource_tuner.bench_all import arms, dataset, grid, offline_cost as oc, scoring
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
    return dataset.with_k8s(dataset.unify(*parts))


@pytest.fixture(scope="module")
def ev(corpus):
    return oc.eval_rows(corpus)


def _random_picks(n, rng):
    g = np.where(rng.random(n) < 0.6, 0, rng.integers(0, grid.N_GPU, n))
    return np.stack([rng.integers(0, grid.N_MEM, n), rng.integers(0, grid.N_CPU, n), g], axis=1)


def test_mem_path_is_scoring_mem_attempts():
    for esc in scoring.ESCALATIONS:
        for j in range(grid.N_MEM):
            need = grid.MEMORY_GRID_MIB[j] * 0.97 if j else 100.0
            row = {"need_mib": need, "label_mem": j}
            for m in range(grid.N_MEM):
                assert oc.mem_path(m, j, esc) == scoring.mem_attempts(row, m, esc)


@pytest.mark.parametrize("esc", scoring.ESCALATIONS)
def test_engine_at_neutral_is_scoring_cost(ev, esc):
    rng = np.random.default_rng(1)
    e = oc.Engine(ev)
    P = e.price(oc.Setting(escalation=esc))
    picks = _random_picks(len(ev), rng)
    c, f, a = e.cost(P, picks)
    for r, p, ci, fi, ai in zip(ev, picks, c, f, a):
        o = scoring.cost(r, *map(int, p), escalation=esc)
        assert ci == pytest.approx(o.cost, rel=1e-12)
        assert (fi, ai) == (o.failed, o.attempts)
    assert np.allclose(P.min_cost, [scoring.min_cost(r, esc) for r in ev], rtol=1e-12)
    assert np.allclose(P.base, [scoring.oracle_cost(r) for r in ev], rtol=1e-12)


def test_engine_full_tensor_is_reward_tensor(ev):
    e = oc.Engine(ev)
    P = e.price(oc.NEUTRAL)
    for i in range(0, len(ev), 37):
        r = ev[i]
        T = scoring.reward_tensor(r)
        if r["source"] == "gpu":
            continue
        assert np.allclose(P.cpu_tot[e.pos[i]] / P.min_cost[i], T[:, :, 0], rtol=1e-10)


def test_variants_at_neutral_values_reproduce_default(ev):
    """Each knob at its default value is the default cost; moving it moves the cost the right way."""
    e = oc.Engine(ev)
    ref = e.price(oc.NEUTRAL)
    rng = np.random.default_rng(2)
    picks = _random_picks(len(ev), rng)
    c0 = e.cost(ref, picks)[0]
    for s in (oc.Setting(shape="m6i"), oc.Setting(throttle=1.0), oc.Setting(headroom=1.05),
              oc.Setting(fail_penalty=True)):  # x2 almost never exhausts on this corpus
        c = e.cost(e.price(s), picks)[0]
        exhausted = e.cost(ref, picks)[1]
        assert np.allclose(c[~exhausted], c0[~exhausted], rtol=1e-12)
    # more delay, more OOM penalty, more overhead: never cheaper
    for s in (oc.Setting(delay=3.0), oc.Setting(oom=5.0), oc.Setting(overhead=0.1), oc.Setting(throttle=1.5)):
        assert (e.cost(e.price(s), picks)[0] >= c0 - 1e-12).all()
    # no CPU limit: nothing is slowed, so the cost at the label CPU never rises
    nl = e.price(oc.Setting(cpu_nolimit=True))
    assert (nl.st == 1.0).all()


def test_shape_rates_m6i_is_bench_pricing():
    from resource_tuner.bench.grid import dollars_per_hr

    R = oc.shape_rates("m6i")
    F = oc.shape_rates("fargate")
    for i, mem in enumerate(grid.MEMORY_GRID_MIB):
        for j, cores in enumerate(grid.CPU_GRID):
            assert R[i, j] == pytest.approx(dollars_per_hr(mem, cores))
            assert F[i, j] == pytest.approx(dollars_per_hr(mem, cores, "fargate"))


def test_continuous_oracle_is_a_floor_for_the_label(ev):
    e = oc.Engine(ev)
    P = e.price(oc.NEUTRAL)
    cont = e.continuous_oracle(P)
    cpu = ~e.is_gpu
    # the label rounds memory and CPU up to a grid cell: the exact need is never dearer, and
    # usually cheaper
    assert (cont[cpu] <= P.base[cpu] * (1 + 1e-9)).all()
    assert (cont[cpu] < P.base[cpu] * (1 - 1e-6)).mean() > 0.5


def _base_from_bundle(b: dict) -> oc.Base:
    def tab(prefix, conv=float):
        return {conv(k.split(":", 1)[1]): v.astype(int) for k, v in b.items() if k.startswith(prefix + ":")}

    sz = {}
    for k, v in b.items():
        if k.startswith("SZc:"):
            _, base, kk = k.split(":")
            sz[(float(base), float(kk))] = v.astype(int)
    sc = {ax: {float(q): c for q, c in d.items()} for ax, d in b["static_cells"].items()}
    return oc.Base(split=b["split"], platform=b["platform"], source=b["source"], n_history=b["n_history"],
                   gated_out=b.get("gated_out", np.zeros(len(b["split"]), dtype=bool)), cuda=b["cuda"],
                   has_mem=b["has_mem"], static_cells=sc, M=tab("M"), C=tab("C"), G=tab("G"), SZw=tab("SZw"), SZc=sz)


def test_tuner_with_station_grids_reproduces_the_classical_arms(corpus, ev):
    b = oc.base_bundle(corpus, knn=False)
    b.update(split=np.array([r["split"] for r in ev]), platform=np.array([dataset.platform_of(r) for r in ev]),
             source=np.array([r["source"] for r in ev]), n_history=np.array([int(r["n_history"]) for r in ev]))
    base = _base_from_bundle(oc.unpack(oc.pack(b)))
    e = oc.Engine(ev)
    t = oc.Tuner(e, base, e.price(oc.NEUTRAL), oracle="label", grids=oc.DEFAULT_GRIDS)
    ps, ks = t.static()
    pr, kr = t.rules(ks)
    pz, kz = t.rules_sized(kr)
    knobs = b["refit_knobs"]
    assert [ks["q_mem"], ks["q_cpu"]] == [knobs["static"]["q_mem"], knobs["static"]["q_cpu"]]
    assert kr["margins"] == knobs["rules"]["margins"]
    assert kz["k"] == knobs["rules-sized"]["k"]
    for arm, p in (("static", ps), ("rules", pr), ("rules-sized", pz)):
        assert (p == b[f"refit:{arm}"]).all(), arm


def test_decoders_match_the_stations():
    from resource_tuner.bench.scoring import bayes_mem_index
    from resource_tuner.bench_cpu.scoring import decode_index as cpu_decode
    from resource_tuner.bench_gpu.scoring import decode_index as gpu_decode

    rng = np.random.default_rng(3)
    d = oc.Dist(oc.norm(rng.dirichlet(np.ones(grid.N_MEM) * 0.3, 200)), oc.norm(rng.dirichlet(np.ones(grid.N_CPU) * 0.3, 200)),
                oc.norm(rng.dirichlet(np.ones(grid.N_GPU) * 0.3, 200)))
    dd = oc.Decoded(d)
    C = oc.station_mem_matrix(1.0)
    p = dd.picks(C, 0.5)
    for i in range(200):
        ref = scoring.decode((d.pm[i], d.pc[i], d.pg[i]), 0.5, cpu_decode, bayes_mem_index, gpu_decode)
        assert tuple(p[i]) == ref


def test_cost_matrices_are_reward_ratios():
    Cm, Cc, Cg = oc.cost_matrices(oc.NEUTRAL)
    assert Cm.shape == (grid.N_MEM, grid.N_MEM) and Cc.shape == (grid.N_CPU, grid.N_CPU)
    assert Cg.shape == (grid.N_GPU - 1, grid.N_GPU - 1)
    assert (Cm.min(0) >= 1 - 1e-9).all() and (Cc.min(0) >= 1 - 1e-9).all()


def test_replay_with_the_label_reproduces_stored_history(ev):
    rows = [r for r in ev if r["split"] in ("test", "ood")]

    def label(batch):
        return {r["run_id"]: {"mem_idx": max(int(r["label_mem"]), 0), "cpu_idx": max(int(r["label_cpu"]), 0),
                              "gpu_idx": int(r["label_gpu"])} for r in batch}

    _picks, _recs, used = oc.replay(rows, label)
    by_id = {r["run_id"]: r for r in rows}
    compared = 0
    for rid, h in used.items():
        stored = json.loads(by_id[rid]["history_json"])
        if len(h) != len(stored):
            continue
        for a, b in zip(h, stored):
            for k, tol in (("peak_mem_mib", 0.2), ("peak_cores", 0.011), ("peak_gpu_mib", 1.0)):
                if k in b:
                    assert a[k] == pytest.approx(b[k], abs=tol), (rid, k)
                    compared += 1
    assert compared > 20


def test_self_history_caps_cpu_at_the_limit(ev):
    rows = [r for r in ev if r["split"] in ("test", "ood")]

    def tiny(batch):  # the smallest CPU cell, memory at the label
        return {r["run_id"]: {"mem_idx": max(int(r["label_mem"]), 0), "cpu_idx": 0, "gpu_idx": int(r["label_gpu"])}
                for r in batch}

    _picks, recs, used = oc.replay(rows, tiny)
    for rid, h in used.items():
        for e in h:
            if "peak_cores" in e:
                assert e["peak_cores"] <= grid.CPU_GRID[0] + 1e-9
    rat = oc.ratchet(rows, _picks, recs)
    assert rat["tasks"] >= rat["stuck"] >= 0


def test_trees_from_exported_matrices_equal_the_arm(corpus):
    """O-14's laptop refit (``tree_data`` -> ``fit_trees`` -> ``tree_predictor``) is ``arms.gbt-dist``."""
    splits = dataset.by_split(corpus)
    td = oc.unpack(oc.pack(oc.tree_data(corpus)))
    state = oc.fit_trees(td, splits["val"])
    ref_state = arms.fit_gbt_dist(splits["train"], splits["val"])
    assert state["threshold"] == ref_state["threshold"]
    ev = [r for r in splits["test"] + splits["ood"]]
    ref = arms.predict_gbt_dist(ref_state, ev)
    got = oc.tree_predictor(state, td)(ev)
    for r in ev:
        assert [got[r["run_id"]][k] for k in ("mem_idx", "cpu_idx", "gpu_idx")] == \
               [ref[r["run_id"]][k] for k in ("mem_idx", "cpu_idx", "gpu_idx")]


def test_lhs_covers_its_ranges():
    ss = oc.lhs_settings(64, seed=1)
    assert len({s.key() for s in ss}) == 64
    assert min(s.oom for s in ss) < 0.5 and max(s.oom for s in ss) > 10
    assert {s.escalation for s in ss} == set(scoring.ESCALATIONS)
    assert {s.shape for s in ss} == set(oc.SHAPES)
    assert all(1.0 <= s.headroom <= 1.2 and 1.0 <= s.throttle <= 1.5 for s in ss)
    assert all(s.fail_penalty == (s.escalation in ("same", "human")) for s in ss)


def test_first_order_index():
    rng = np.random.default_rng(0)
    x1, x2 = rng.uniform(size=2000), rng.uniform(size=2000)
    y = 4 * x1 + 0.1 * x2
    assert oc.first_order(x1, y) > 0.9 > 0.05 > oc.first_order(x2, y)
    assert oc.kendall_tau(["a", "b", "c"], ["a", "b", "c"]) == 1.0
    assert oc.kendall_tau(["a", "b", "c"], ["c", "b", "a"]) == -1.0


def test_tasks_are_statically_importable():
    """The bundler ships only statically-imported modules: the tasks' helpers live at module top."""
    assert oc.ocost_base and oc.ocost_selfhist and oc.ocost_probs
    _ = arms
