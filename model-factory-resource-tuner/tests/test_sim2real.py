"""Round 25, C-1 (rt-k8sval-3): the pure parts of the sim-to-real probe.

- The escalation controller, fed the simulator's fit rule, reproduces ``scoring.mem_attempts``.
- Realized attempts priced with simulated times reproduce ``scoring.cost`` exactly.
- Stratified sampling meets its quotas, spills short strata to ``other`` and weights cells.
- The probe's pod packing and outcome classification.
"""

from __future__ import annotations

import json
from random import Random

import numpy as np
import pytest
from test_bench_all import corpus  # noqa: F401 -- the combined bench's fake-measured corpus

from resource_tuner.bench_all import dataset, grid, scoring
from resource_tuner.bench_all import sim2real as s2r
from resource_tuner.bench_all.k8s_probe import c1c_limits, pack, ref_limits, replay_requests


@pytest.fixture(scope="module")
def twins(corpus):  # noqa: F811
    return [r for r in dataset.with_k8s(corpus) if dataset.usable(r) and dataset.platform_of(r) == "k8s"
            and r["source"] != "gpu"]


def _fresh(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def test_controller_matches_scoring_attempts(twins):
    """The controller sees only outcomes; fed `mem >= need` it walks scoring's x2 ladder."""
    n = 0
    for r in twins[:300]:
        need = float(r["need_mib"])
        for m in range(grid.N_MEM):
            lad = s2r.ladder(m, lambda mi: grid.MEMORY_GRID_MIB[mi] >= need)
            assert lad == scoring.mem_attempts(r, m), (r["run_id"], m)
            # next_attempt, one step at a time, is the same walk
            seq = [lad[0]]
            while (nxt := s2r.next_attempt(seq)) is not None:
                seq.append((nxt, grid.MEMORY_GRID_MIB[nxt] >= need))
            assert seq == lad
            n += 1
    assert n > 1000


def test_controller_at_the_top_and_the_cap():
    assert s2r.next_mem_cell(grid.N_MEM - 1) is None
    assert s2r.ladder(grid.N_MEM - 1, lambda mi: False) == [(grid.N_MEM - 1, False)]
    assert len(s2r.ladder(0, lambda mi: False, max_attempts=3)) == 3
    # x2 from 384 Mi is 768 Mi (two cells up), from 256 Mi one cell is 512 Mi
    assert s2r.next_mem_cell(1) == grid.MEMORY_GRID_MIB.index(768)
    assert s2r.next_mem_cell(0) == grid.MEMORY_GRID_MIB.index(512)


def _sim_attempts(row: dict, m: int, c: int) -> list[dict]:
    """The simulator's attempts as a realized record: a nominal hour of 3600 s, an OOM
    after t_peak_frac of the stretched run."""
    st = scoring.stretch(row, grid.CPU_GRID[c])
    tpf = max(float(row["t_peak_frac"]), 0.05)
    return [{"m": mi, "ok": ok, "t_s": 3600.0 * st * (1.0 if ok else tpf)} for mi, ok in scoring.mem_attempts(row, m)]


def test_pricing_reproduces_scoring_cost(twins):
    """Realized pricing with the simulator's own times is scoring.cost, penalties included."""
    rng = Random(1)
    n = 0
    for r in [_fresh(x) for x in twins[:250]]:
        lm, lc = int(r["label_mem"]), int(r["label_cpu"])
        base = s2r.realized_base(_sim_attempts(r, lm, lc), lc, 3600.0, clamp=False)
        assert base == pytest.approx(scoring.oracle_cost(r), rel=1e-12)
        for _ in range(8):
            m, c = rng.randrange(grid.N_MEM), rng.randrange(grid.N_CPU)
            got = s2r.price_attempts(_sim_attempts(r, m, c), c, grid.NO_GPU, 3600.0, base, clamp=False)
            want = scoring.cost(r, m, c, grid.NO_GPU)
            if want.failed:  # ran out of attempts: the simulator still charges the stretch's delay; no realized analogue
                continue
            assert got["cost"] == pytest.approx(want.cost, rel=1e-12), (r["run_id"], m, c)
            assert got["attempts"] == want.attempts and got["failed"] == want.failed
            n += 1
    assert n > 1500


def test_pricing_clamps_noise_and_charges_failures():
    """A success faster than the reference is priced at stretch 1; an OOM costs its time,
    the overhead and one penalty."""
    c = grid.CPU_GRID.index(1)
    m = grid.MEMORY_GRID_MIB.index(1024)
    rate = s2r.attempt_rate(m, c, grid.NO_GPU)
    fast = s2r.price_attempts([{"m": m, "ok": True, "t_s": 90.0}], c, grid.NO_GPU, 100.0, base=1.0)
    assert fast["cost"] == pytest.approx(rate * (1.0 + scoring.ATTEMPT_OVERHEAD))
    two = s2r.price_attempts([{"m": m - 1, "ok": False, "t_s": 50.0}, {"m": m, "ok": True, "t_s": 120.0}],
                             c, grid.NO_GPU, 100.0, base=0.5)
    r0 = s2r.attempt_rate(m - 1, c, grid.NO_GPU)
    want = r0 * (0.5 + scoring.ATTEMPT_OVERHEAD) + rate * (1.2 + scoring.ATTEMPT_OVERHEAD) + 0.5 * 1 + 0.5 * 0.2
    assert two["cost"] == pytest.approx(want)
    assert two["attempts"] == 2 and not two["first_ok"] and not two["failed"]
    # a GPU asked for a CPU task: every attempt at the GPU's price
    g = 1
    gp = s2r.price_attempts([{"m": m, "ok": True, "t_s": 100.0}], c, g, 100.0, base=1.0)
    assert gp["cost"] == pytest.approx(grid.DEVICES[grid.device_of(g)].price * (1 + scoring.ATTEMPT_OVERHEAD))


def test_stratified_sample_quotas_and_weights():
    rng = Random(2)
    rows, strata = [], []
    for i in range(2000):
        s = rng.choice(["duckdb", "mmap", "throttle", "other", "other", "other"])
        rows.append({"run_id": f"r{i}", "task_id": f"t{i // 3}", "split": rng.choice(["test", "ood"])})
        strata.append(s)
    # process_pool and boto3-tmpfs are empty: their quota spills to other
    q = {"duckdb": 30, "process_pool": 10, "mmap": 20, "boto3-tmpfs": 5, "throttle": 40, "other": 50}
    idx, w = s2r.stratified_sample(rows, strata, q, seed=3)
    got = {s: sum(1 for i in idx if strata[i] == s) for s in s2r.STRATA}
    assert got == {"duckdb": 30, "process_pool": 0, "mmap": 20, "boto3-tmpfs": 0, "throttle": 40, "other": 65}
    assert len(set(idx)) == len(idx) == 155
    # split evenly, and each weight is N_cell / n_cell
    for s in ("duckdb", "throttle"):
        for k in ("test", "ood"):
            cell = [i for i in range(len(rows)) if strata[i] == s and rows[i]["split"] == k]
            mine = [i for i in idx if i in set(cell)]
            assert abs(len(mine) - q[s] / 2) <= 1
            for i in mine:
                assert w[i] == pytest.approx(len(cell) / len(mine))
    # the weighted count of a stratum is its population
    pop = sum(1 for s in strata if s == "duckdb")
    assert sum(w[i] for i in idx if strata[i] == "duckdb") == pytest.approx(pop)
    # deterministic, and one run per task first
    assert s2r.stratified_sample(rows, strata, q, seed=3)[0] == idx
    tasks = [rows[i]["task_id"] for i in idx if strata[i] == "duckdb"]
    assert len(set(tasks)) == len(tasks)


def test_strata_and_requests(twins):
    picks = {a: {r["run_id"]: [int(r["label_mem"]), max(int(r["label_cpu"]) - 1, 0), grid.NO_GPU] for r in twins}
             for a in ("rules-sized", "gbt-dist", "pool-jev-pointer", "gate-rl-pointer")}
    reqs = replay_requests(twins[:50], picks)
    for r in twins[:50]:
        q = reqs[r["run_id"]]
        assert set(q) == set(s2r.APPROACHES)
        assert q["label"] == scoring.oracle_action(r)
        assert q["cheapest"] == tuple(scoring.cheapest_action(r))
        s = s2r.stratum_of(r, q)
        assert s in s2r.STRATA
        if "duckdb" in r["family"]:
            assert s == "duckdb"
    boto = next(r for r in twins if r["staging"] == "boto3-tmpfs" and "duckdb" not in r["family"]
                and r["family"] != "process_pool")
    assert s2r.stratum_of(boto, {}) in ("boto3-tmpfs", "mmap")


def test_pack_respects_pod_limits():
    rng = Random(4)
    specs = [{"key": f"k{i}", "cores": rng.choice(grid.CPU_GRID), "mem_run": rng.choice(grid.MEMORY_GRID_MIB[:14])}
             for i in range(60)]
    pods = pack(specs, cpu_cap=9.0, mem_cap=26624, n_cap=8)
    assert sorted(s["key"] for p in pods for s in p) == sorted(s["key"] for s in specs)
    for p in pods:
        assert len(p) <= 8
        assert len(p) == 1 or (sum(s["cores"] for s in p) <= 9.0 + 1e-9 and sum(s["mem_run"] for s in p) <= 26624)


def test_ref_and_c1c_limits(twins):
    for r in twins[:200]:
        m, c = ref_limits(r)
        assert m >= min(2 * float(r["need_mib"]), 20480) - 1e-6 and m in grid.MEMORY_GRID_MIB
        assert c in grid.CPU_GRID and c >= min(float(r["need_cores"]), 8.0) - 1e-9
        lim = c1c_limits(r)
        assert lim["label"] == grid.CPU_GRID[int(r["label_cpu"])]
        assert lim["cheapest"] == grid.CPU_GRID[int(scoring.cheapest_action(r)[1])]
        if "below_cheapest" in lim:
            assert lim["below_cheapest"] < lim["cheapest"]


def test_classify():
    assert s2r.classify({"status": "done", "rc": 0}) == "ok"
    assert s2r.classify({"status": "done", "rc": -9}) == "oom"
    assert s2r.classify({"status": "done", "rc": 1, "stderr": "duckdb.OutOfMemoryException: Out of Memory Error"}) == "app-oom"
    assert s2r.classify({"status": "done", "rc": 1, "stderr": "KeyError"}) == "error"
    assert s2r.classify({"status": "killed", "phase": "job"}) == "oom"
    assert s2r.classify({"status": "killed", "phase": "stage"}) == "stage-oom"
    assert s2r.classify({"status": "never-started"}) == "lost"
    assert all(s2r.is_mem_failure(x) for x in ("oom", "stage-oom", "app-oom"))
    assert not s2r.is_mem_failure("error")


def test_fit_throttle_recovers_knobs():
    rng = np.random.default_rng(5)
    pred = 1 + rng.exponential(0.5, 400)
    below = rng.random(400) < 0.5
    meas = 1 + 1.3 * (pred - 1)
    f = s2r.fit_throttle(pred, meas, below)
    assert f["throttle_excess"] == pytest.approx(1.3)
    meas2 = np.where(below, pred * 1.2, pred)
    assert s2r.fit_throttle(pred, meas2, below)["throttle_mult"] == pytest.approx(1.2)


def test_replicate_row(twins):
    r = next(x for x in twins if x["source"] == "cpu")
    rep = {"own_hwm_mib": 300.0, "tmpfs_mib": 0.0, "series": [1.0] * 10 + [2.0] * 20 + [1.0] * 10, "wall_s": 40.0,
           "cpu_s": 50.0}
    out = s2r.replicate_row(r, rep)
    assert out["need_mib"] == pytest.approx(300.0 * 1.05)
    assert out["label_mem"] == grid.mem_cell(315.0)
    assert out["need_cores"] == pytest.approx(2.0)
    assert json.loads(out["cpu_series_json"]) == rep["series"]
    m = next(x for x in twins if x["source"] == "mem")
    out = s2r.replicate_row(m, {**rep, "series": []})
    assert out["need_cores"] == pytest.approx(50.0 / 40.0)


def test_spearman():
    assert s2r.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert s2r.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert s2r.spearman([1, 1, 2, 3], [1, 1, 2, 3]) == pytest.approx(1.0)
