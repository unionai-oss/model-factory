"""Round 25 offline simulation (O-1, O-2, O-3, O-8, O-9): the perturbed cost model reduces
to ``scoring.cost`` at its defaults, each knob moves cost the way it says, and the probe
and replicate readers count what they claim to."""

from __future__ import annotations

import json
from random import Random

import numpy as np
import pytest
from test_bench_all import corpus  # noqa: F401 -- the combined bench's fake-measured corpus

from resource_tuner.bench_all import dataset, grid, k8s, scoring
from resource_tuner.bench_all import offline_sim as osim
from resource_tuner.bench_gpu import grid as gpu_grid


@pytest.fixture(scope="module")
def twinned(corpus):  # noqa: F811
    return [r for r in dataset.with_k8s(corpus) if dataset.usable(r)]


def _fresh(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def _actions(rng: Random, n: int = 12):
    return [(rng.randrange(grid.N_MEM), rng.randrange(grid.N_CPU),
             grid.NO_GPU if rng.random() < 0.7 else rng.randrange(grid.N_GPU)) for _ in range(n)]


def _gpu_row(peak: float, sharded: bool = False, tpf: float = 0.1) -> dict:
    imb = gpu_grid.DEFAULT_IMBALANCE if sharded else 1.0
    return {"run_id": f"g{peak}{sharded}", "task_id": "gt", "source": "gpu", "peak_gpu_gib": peak, "sharded": sharded,
            "gpu_imbalance": imb, "t_peak_frac": tpf, "label_gpu": 1 + gpu_grid.oracle_cell(peak, sharded, imb),
            "label_mem": -1, "label_cpu": -1, "need_cores": 1.0, "mean_cores": 1.0, "family": "x", "split": "test"}


def test_default_variant_is_the_default_cost_model(twinned):
    """Variant() reproduces scoring.cost, oracle_cost and min_cost on every row."""
    rng = Random(0)
    gpu_rows = [_gpu_row(p, s) for p in (0.7, 9.0, 14.9, 20.0, 40.0, 70.0, 150.0) for s in (False, True)]
    n = 0
    for r in [_fresh(x) for x in twinned[:400]] + gpu_rows:
        rc = osim.RowCosts(r, osim.Variant())
        assert rc.min == pytest.approx(scoring.min_cost(r), rel=1e-12)
        assert rc.label_cost() == pytest.approx(scoring.oracle_cost(r), rel=1e-12)
        for a in _actions(rng) + [scoring.cheapest_action(r), scoring.oracle_action(r)]:
            assert rc.cost(*a) == pytest.approx(scoring.cost(r, *a).cost, rel=1e-12), (r["run_id"], a)
            n += 1
    assert n > 4000


def test_factor_one_knobs_are_the_default(twinned):
    """Every multiplicative knob at 1.0 (and explicit m6i pricing) changes nothing."""
    v = osim.Variant("ones", oom_penalty=1.0, delay_penalty=1.0, overhead_mult=1.0, pricing="m6i",
                     throttle_mult=1.0, throttle_excess=1.0, fail_div=1.0)
    for r in [_fresh(x) for x in twinned[:120]]:
        a, b = osim.RowCosts(r, v), osim.RowCosts(r, osim.Variant())
        assert np.array_equal(a.table, b.table) if not a.gpu else np.array_equal(a.vec, b.vec)


def test_oom_line_at_need_over_headroom(twinned):
    """fail_div=1.05: the cell just below the label survives iff need/1.05 fits it."""
    seen = 0
    for r in [_fresh(x) for x in twinned if x["source"] != "gpu"][:300]:
        L = int(r["label_mem"])
        if L == 0:
            continue
        lo = grid.MEMORY_GRID_MIB[L - 1]
        tries = osim.mem_attempts(r, L - 1, 1.05)
        assert tries[0][1] == (float(r["need_mib"]) / 1.05 <= lo)
        assert not osim.mem_attempts(r, L - 1, 1.0)[0][1]
        seen += tries[0][1]
    # and a synthetic row in the band: need 1.03 x the lower cell
    r = {"need_mib": 1.03 * 1024, "source": "mem"}
    assert osim.mem_attempts(r, grid.MEMORY_GRID_MIB.index(1024), 1.05) == [(grid.MEMORY_GRID_MIB.index(1024), True)]


def test_throttle_mult_only_below_the_busiest_window(twinned):
    v = osim.Variant("t", throttle_mult=1.5)
    for r in [_fresh(x) for x in twinned if x["source"] == "cpu"][:50]:
        s0, s1 = osim.stretch_vec(r, osim.Variant()), osim.stretch_vec(r, v)
        below = np.array(grid.CPU_GRID) < float(r["need_cores"]) - 1e-9
        assert np.allclose(s1[below], 1.5 * s0[below]) and np.array_equal(s1[~below], s0[~below])


def test_mem_cpu_free_removes_the_cpu_axis(twinned):
    v = osim.Variant("f", mem_cpu_free=True)
    rows = [_fresh(x) for x in twinned if x["source"] == "mem"][:40]
    for r in rows:
        t = osim.RowCosts(r, v).table
        assert np.allclose(t, t[:, :1])  # every CPU cell costs the same
    cpu = [_fresh(x) for x in twinned if x["source"] == "cpu"][:5]
    for r in cpu:  # other corpora untouched
        assert np.array_equal(osim.RowCosts(r, v).table, osim.RowCosts(r, osim.Variant()).table)


def test_pricing_and_penalties():
    assert osim.node_rate(16384, 4, "m6i") == pytest.approx(0.192)
    assert osim.node_rate(32768, 16, "c5") == pytest.approx(0.68)
    assert osim.node_rate(1024, 1, "fargate") == pytest.approx(0.04048 + 0.004445)
    r = {"run_id": "m", "task_id": "t", "source": "mem", "need_mib": 3000.0, "t_peak_frac": 0.5, "need_cores": 1.0,
         "mean_cores": 1.0, "cpu_series_json": "[]", "label_mem": grid.mem_cell(3000.0), "label_cpu": grid.cpu_cell(1.0)}
    base = osim.RowCosts(dict(r), osim.Variant())
    hi = osim.RowCosts(dict(r), osim.Variant("o", oom_penalty=3.0))
    m = grid.MEMORY_GRID_MIB.index(1024)  # 1 GiB -> OOM, retry at 2 GiB -> OOM, then 4 GiB
    c = int(r["label_cpu"])
    assert hi.cost(m, c, 0) - base.cost(m, c, 0) == pytest.approx(2 * 2 * base.base)


def test_tpf_overrides_follow_the_twin_accounting(twinned):
    by_id = {r["run_id"]: r for r in twinned}
    n = 0
    for t in twinned:
        f = by_id.get(t.get("twin_of") or "")
        if f is None or t["source"] != "cpu" or not k8s.is_boto3(t["staging"]):
            continue
        got = osim.row_tpf(t, osim.Variant("x", tpf_cpu=0.9), f)
        sizes = json.loads(f.get("input_bytes_json") or "{}")
        want = k8s._twin_cpu({**f, "t_peak_frac": 0.9}, sizes, t["staging"])["t_peak_frac"]
        assert got == pytest.approx(want)
        assert osim.row_tpf(t, osim.Variant(), f) == float(t["t_peak_frac"])
        n += 1
    assert n > 0


def test_ratios_and_summary(twinned):
    rows = [x for x in twinned if x["platform"] == "k8s"][:200]
    for r in rows:
        r["split"] = "test" if hash(r["run_id"]) % 2 else "ood"
    picks = {"rules-sized": {r["run_id"]: list(scoring.oracle_action(r)) for r in rows},
             "gbt-dist": {r["run_id"]: list(scoring.cheapest_action(r)) for r in rows}}
    rat = osim.ratios(rows, picks, osim.Variant(), approaches=("rules-sized", "gbt-dist"))
    assert np.allclose(rat["gbt-dist"], 1.0)
    assert np.allclose(rat["rules-sized"], rat[osim.LABEL])
    split = np.array([r["split"] for r in rows])
    s = osim.summarize(rows, rat, {"test": split == "test", "ood": split == "ood"}, ci=True, b=200,
                       approaches=("rules-sized", "gbt-dist"), trained=("gbt-dist",))
    assert s["table"]["gbt-dist"]["test"]["r"][0] == pytest.approx(0.0, abs=1e-12)
    d = s["diff"]["rules-sized - gbt-dist"]["ood"]["r"][0]
    assert d == pytest.approx(np.nanmean(rat["rules-sized"][split == "ood"] - 1.0))
    assert "fam" in s["table"]["gbt-dist"]["ood"]


def test_kendall_tau():
    assert osim.kendall_tau([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert osim.kendall_tau([1, 2, 3], [30, 20, 10]) == pytest.approx(-1.0)
    assert osim.kendall_tau([1, 2, 3, 4], [1, 3, 2, 4]) == pytest.approx(4 / 6)


def test_exclusions():
    rows = [{"run_id": "a", "family": "image_batch", "source": "mem", "task_code": "np.load(p, mmap_mode=\"r\")"},
            {"run_id": "b", "family": "image_batch", "source": "mem", "task_code": "np.load(p)"},
            {"run_id": "c", "family": "process_pool", "source": "cpu", "task_code": ""},
            {"run_id": "d", "family": "x", "source": "gpu", "label_gpu": 1 + gpu_grid.oracle_cell(18.0, False, 1.0)},
            {"run_id": "e", "family": "x", "source": "gpu", "label_gpu": 1 + gpu_grid.oracle_cell(5.0, False, 1.0)}]
    ex = osim.exclusions(rows, {})
    assert ex["no_mmap"].tolist() == [False, True, True, True, True]
    assert ex["no_mmap_families"].tolist() == [False, False, True, True, True]
    assert ex["no_process_pool"].tolist() == [True, True, False, True, True]
    assert ex["no_modelled_gpu"].tolist() == [True, True, True, False, True]
    assert ex["no_all3"].tolist() == [False, True, False, False, True]


def _pod(rid, kind, limit, outcome, staging="init-disk", anon_mib=100.0):
    x = {"run_id": rid, "kind": kind, "staging": staging, "limit_mib": limit}
    if outcome == "ran":
        x.update(status="done", job={"rc": 0, "events": {"oom_kill": 0}, "peak": {"anon_shmem": anon_mib * 2**20},
                                     "memory_peak": int(anon_mib * 1.1 * 2**20)})
    elif outcome == "oom":
        x.update(status="pod-failed", error="[main] terminated with exit code (137). Reason [OOMKilled].")
    else:
        x.update(status="pod-failed", error="did not tolerate taint")
    return x


def test_boundary_table_drops_bottom_cell_runs():
    meta = {"a": {"family": "f", "twin_label_mib": 240.0}, "b": {"family": "f", "twin_label_mib": 700.0},
            "c": {"family": "g", "twin_label_mib": 1000.0}, "d": {"family": "g", "twin_label_mib": 1000.0}}
    res = [_pod("a", "label", 256, "ran"), _pod("a", "below", 256, "ran"), _pod("a", "measure", 2048, "ran", anon_mib=200),
           _pod("b", "label", 768, "ran"), _pod("b", "below", 512, "ran"), _pod("b", "measure", 2048, "ran", anon_mib=500),
           _pod("c", "label", 1024, "ran"), _pod("c", "below", 768, "oom"), _pod("c", "measure", 4096, "ran", anon_mib=900),
           _pod("d", "label", 1024, "ran"), _pod("d", "below", 768, "other"), _pod("d", "measure", 4096, "ran", anon_mib=700)]
    t = osim.boundary_table(meta, res)["all"]
    assert t["bottom"] == 1 and t["non_bottom"] == 3 and t["below_other"] == 1
    assert t["survived"] == 1 and t["survival"][0] == pytest.approx(0.5)
    assert t["share_cg_fits_below"] == pytest.approx(0.5)  # b: 500 < 512; c: 900 > 768
    assert t["share_headroom_band"] == pytest.approx(0.0)  # b: 700/1.05 = 667 > 512; c: 952 > 768
    assert t["label_ok"][0] == 1.0


def test_replicate_picks_use_the_corpus_accounting(twinned):
    by_id = {r["run_id"]: r for r in twinned}
    f = next(r for r in twinned if r["platform"] == "flyte" and r["source"] == "mem" and r["run_id"] + k8s.SUFFIX in by_id)
    peak = k8s.workload_peak_mib(float(f["need_mib"]))
    p = osim.replicate_picks(by_id, [{"run_id": f["run_id"], "ok": True, "control_own_hwm_mib": peak}])
    t = by_id[f["run_id"] + k8s.SUFFIX]
    assert p["replicate"][f["run_id"]][0] == int(f["label_mem"])  # the same peak -> the corpus label
    assert p["replicate"][t["run_id"]][0] == int(t["label_mem"])
    nf = osim.noise_floor(by_id, [{"run_id": f["run_id"], "ok": True, "control_own_hwm_mib": peak,
                                   "job_own_hwm_mib": peak}])
    assert nf["own_hwm"]["n_joined"] == 2
    assert nf["own_hwm"]["flyte"]["replicate_minus_label"][0] == pytest.approx(0.0)


def test_gpu_attempt_cap_variant(monkeypatch):
    """gpu_max_attempts=4 is the pre-F-3 cost model; the module constant is restored."""
    from resource_tuner.bench_gpu import scoring as gs
    rows = [_gpu_row(p, s) for p in (0.7, 14.9, 40.0, 70.0, 150.0) for s in (False, True)]
    got = {r["run_id"]: osim.RowCosts(dict(r), osim.Variant("g4", gpu_max_attempts=4)).vec for r in rows}
    assert gs.MAX_ATTEMPTS == 6
    monkeypatch.setattr(gs, "MAX_ATTEMPTS", 4)
    for r in rows:
        want = [scoring.cost(dict(r), 0, 0, g).cost for g in range(grid.N_GPU)]
        assert np.allclose(got[r["run_id"]], want, rtol=1e-12)


def test_simulate_end_to_end(twinned):
    """The task's pure body on the fake corpus: every variant and subset scores, base = scoring."""
    rows = [_fresh(r) for r in twinned]
    for i, r in enumerate(rows):
        if r["split"] not in ("test", "ood"):
            r["split"] = ("test", "ood")[i % 2]
    k8s_rows = [r for r in rows if r["platform"] == "k8s"]
    picks = {a: {r["run_id"]: list(scoring.oracle_action(r)) for r in k8s_rows} for a in osim.LEAD}
    picks["gbt-dist"] = {r["run_id"]: list(scoring.cheapest_action(r)) for r in k8s_rows}
    reps = [{"run_id": r["run_id"], "ok": True, "control_own_hwm_mib": k8s.workload_peak_mib(float(r["need_mib"])),
             "job_own_hwm_mib": 100.0} for r in rows if r["platform"] == "flyte" and r["source"] != "gpu"][:20]
    out = osim.simulate(rows, picks, list(osim.DEFAULT_VARIANTS), ci=True, reps=reps, b=50)
    assert set(out["variants"]) == {v.name for v in osim.DEFAULT_VARIANTS}
    assert out["variants"]["base"]["table"]["gbt-dist"]["test"]["r"][0] == pytest.approx(0.0, abs=1e-12)
    want = np.mean([scoring.cost(r, *scoring.oracle_action(r)).cost / scoring.min_cost(r)
                    for r in k8s_rows if r["split"] == "ood"]) - 1
    assert out["variants"]["base"]["table"]["rules-sized"]["ood"]["r"][0] == pytest.approx(want)
    assert set(out["subsets"]) == {"no_mmap", "no_mmap_families", "no_process_pool", "no_modelled_gpu", "no_all3"}
    assert out["o9"]["own_hwm"]["n_joined"] >= 20
    json.dumps(out, default=float)
