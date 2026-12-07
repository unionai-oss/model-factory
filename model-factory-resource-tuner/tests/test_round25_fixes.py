"""Round 25's code fixes (methodology review, work package F), one test each.

F-1/F-2 the real-pod probe's labels; F-3 the GPU ladder's reach; F-4 the
cheapest request's tie-break; F-5 run-index-free Job URIs; F-6 the GPU
corpus's allocator peak; F-7 the reward tensor; F-8 what monitoring
observes; F-9 escalation policies; F-10 the shipped read-out.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import yaml
from test_bench_all import corpus  # noqa: F401 -- the combined bench's fake-measured corpus

from resource_tuner.bench_all import dataset, grid, hub, hub_pointer, k8s, k8s_probe, prompting, scoring
from resource_tuner.bench_gpu import dataset as gpu_dataset
from resource_tuner.bench_gpu import grid as gpu_grid
from resource_tuner.bench_gpu import scoring as gpu_scoring


@pytest.fixture(scope="module")
def twinned(corpus):  # noqa: F811
    return [r for r in dataset.with_k8s(corpus) if dataset.usable(r)]


def _fresh(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}


def _gpu_row(peak: float, sharded: bool = False, tpf: float = 0.1) -> dict:
    imb = gpu_grid.DEFAULT_IMBALANCE if sharded else 1.0
    return {"run_id": f"g{peak}{sharded}", "source": "gpu", "peak_gpu_gib": peak, "sharded": sharded,
            "gpu_imbalance": imb, "t_peak_frac": tpf, "label_gpu": 1 + gpu_grid.oracle_cell(peak, sharded, imb),
            "label_mem": -1, "label_cpu": -1, "need_cores": 1.0, "mean_cores": 1.0}


# ── F-1 / F-2: the probe ────────────────────────────────────────────────


def test_probe_label_uses_the_corpus_runtime(twinned):
    """The probe's twin label is the corpus's: 70 MiB of Flyte runtime, not 180, and not
    RightSizeMem's ``required_mib`` (which carries the 180)."""
    by_id = {r["run_id"]: r for r in twinned}
    n = 0
    for t in twinned:
        f = by_id.get(t.get("twin_of") or "")
        if f is None or t["source"] == "gpu":
            continue
        peak = k8s.workload_peak_mib(float(f["need_mib"]))
        sizes = json.loads(f.get("input_bytes_json") or "{}")
        row = {"peak_rss_mib": peak, "required_mib": (peak + 180.0) * 1.05}
        got = k8s_probe._twin_label_mib(row, sizes, t["staging"])
        assert got == pytest.approx(k8s.twin_need_mib(k8s.flyte_need_mib(peak), sizes, t["staging"]))
        assert got == pytest.approx(float(t["need_mib"]))
        assert k8s_probe._flyte_need(peak) == k8s.flyte_need_mib(peak)
        n += 1
    assert n > 10


def test_probe_has_no_below_pod_at_the_bottom_cell():
    tiny = {"peak_rss_mib": 20.0}
    label, below = k8s_probe.label_and_below_mib(tiny, {}, "init-disk")
    assert label == grid.MEMORY_GRID_MIB[0] and below is None
    big = {"peak_rss_mib": 3000.0}
    label, below = k8s_probe.label_and_below_mib(big, {}, "init-disk")
    i = grid.MEMORY_GRID_MIB.index(label)
    assert i > 0 and below == grid.MEMORY_GRID_MIB[i - 1]


# ── F-3: the GPU ladder ─────────────────────────────────────────────────


def _ladder_len() -> int:
    n, dev = 1, gpu_grid.device_for(gpu_grid.GPU_MEM_GRID_GIB[0])
    while (dev := gpu_grid.next_device_up(dev)) is not None:
        n += 1
    return n


def test_gpu_attempts_reach_the_top_of_the_ladder():
    assert gpu_scoring.MAX_ATTEMPTS >= _ladder_len() == 6


@pytest.mark.parametrize("peak,sharded", [(100.0, True), (60.0, True), (140.0, True), (30.0, False), (12.0, False),
                                          (60.0, False)])
def test_no_failing_gpu_request_scores_below_a_succeeding_one(peak, sharded):
    r = _gpu_row(peak, sharded)
    outs = [scoring.cost(r, 0, 0, g) for g in range(grid.N_GPU)]
    ok = [o.cost for o in outs if not o.failed]
    bad = [o.cost for o in outs if o.failed]
    if ok and bad:
        assert min(bad) >= max(ok)
    # the bench's own simulator: every cell that can succeed does
    sh, imb = gpu_scoring.run_fit(r)
    fails = [gpu_scoring.simulate(i, peak, 0.1, sh, imb)[2] for i in range(gpu_scoring.N)]
    assert len(set(fails)) == 1


# ── F-4: the cheapest request breaks ties toward the smaller ────────────


def test_cheapest_request_ties_go_to_the_smaller_request(twinned):
    n_tied = 0
    for r in twinned:
        r = _fresh(r)
        a = scoring.cheapest_action(r)
        best = scoring.cost(r, *a).cost
        tied = [act for act in scoring.candidate_actions(r) if abs(scoring.cost(r, *act).cost - best) <= 1e-12]
        assert a == min(tied)
        n_tied += len(tied) > 1
    assert n_tied > 0  # the corpus has ties (memory is free under the CPU share)


def test_hub_publishes_the_smaller_tied_request(twinned):
    for r in twinned[:: max(1, len(twinned) // 20)]:
        rec = hub.pod_record(_fresh(r))
        assert (rec["cheapest_mem"], rec["cheapest_cpu"], rec["cheapest_gpu"]) == scoring.cheapest_action(_fresh(r))
        assert rec["cheapest_cost"] == pytest.approx(scoring.min_cost(_fresh(r)))


# ── F-5: URIs without the run index ────────────────────────────────────


def test_job_uris_do_not_carry_the_run_index():
    from resource_tuner.bench import workloads as mem_w

    t = mem_w.make_task("pandas_join", 5, n_runs=3)
    code = mem_w.render_task(t)
    docs = [k8s.manifest(code, t.inputs, st, "abcd1234", k) for st in k8s.STAGINGS for k in range(3)]
    for d in docs:
        assert "/run-" not in d
        yaml.safe_load(d)
    for st in k8s.STAGINGS:  # deterministic, and distinct per run
        a, b = (k8s.manifest(code, t.inputs, st, "abcd1234", k) for k in (0, 1))
        assert a == k8s.manifest(code, t.inputs, st, "abcd1234", 0) and a != b
    assert k8s._run_key("abcd1234", 1) != k8s._run_key("abcd1235", 1)


# ── F-6: the allocator's peak stays in the GPU corpus ──────────────────


def test_gpu_dataset_keeps_torch_max_allocated():
    row = gpu_dataset.generate_runs(1, seed=0, runs_per_task=1, families=["gpt_train"])[0]
    m = {"ok": True, "peak_gpu_mib": 3000.0, "torch_max_allocated_mib": 2100.5, "torch_max_reserved_mib": 2400.0}
    assert gpu_dataset.attach_measurement(row, m)["torch_max_allocated_mib"] == 2100.5
    del m["torch_max_allocated_mib"]
    assert gpu_dataset.attach_measurement(row, m)["torch_max_allocated_mib"] is None


# ── F-7: the reward tensor ──────────────────────────────────────────────


def _sample(twinned, n_per=6):
    out = []
    for src in ("mem", "cpu", "gpu"):
        rs = [r for r in twinned if r["source"] == src]
        out += rs[:: max(1, len(rs) // n_per)][:n_per]
    return out + [_gpu_row(100.0, True), _gpu_row(30.0, False)]


def test_reward_tensor_matches_cost_cell_by_cell(twinned):
    for r in _sample(twinned):
        r = _fresh(r)
        T = scoring.reward_tensor(r)
        assert T.shape == (grid.N_MEM, grid.N_CPU, grid.N_GPU) == (17, 16, 18)
        mc = scoring.min_cost(r)
        want = np.array([[[scoring.cost(r, m, c, g).cost / mc for g in range(grid.N_GPU)]
                          for c in range(grid.N_CPU)] for m in range(grid.N_MEM)])
        np.testing.assert_allclose(T, want, rtol=1e-12, atol=0)
        assert T[scoring.cheapest_action(r)] == pytest.approx(1.0)
        a = scoring.candidate_actions(r)
        assert min(T[x] for x in a) == pytest.approx(1.0)


def test_reward_tensor_follows_the_escalation(twinned):
    for r in _sample(twinned, 3):
        for esc in ("x1.5", "human", "same"):
            r = _fresh(r)
            T = scoring.reward_tensor(r, esc)
            mc = scoring.min_cost(r, esc)
            for m, c, g in ((0, 0, 0), (3, 2, 0), (8, 5, 1), (16, 15, 17)):
                assert T[m, c, g] == pytest.approx(scoring.cost(r, m, c, g, esc).cost / mc, rel=1e-12)


# ── F-8: what monitoring observes ───────────────────────────────────────


def test_observe_agrees_with_cost(twinned):
    for r in _sample(twinned):
        r = _fresh(r)
        for act in ((0, 0, 0), (2, 1, 0), (6, 4, 0), (12, 10, 0), (0, 0, 1), (4, 3, 5), (16, 15, 17)):
            for esc in ("x2", "human", "same"):
                o, ob = scoring.cost(r, *act, esc), scoring.observe(r, act, esc)
                assert len(ob["attempts"]) == o.attempts
                assert ob["oom"] == (not o.first_ok) and ob["failed"] == o.failed
                assert (ob["record"] is None) == o.failed
                for a in ob["attempts"]:
                    if a["outcome"] == "oom":  # killed at the limit: the need is not recorded
                        assert a["oom_at_mib"] == a["memory_mib"] < float(r["need_mib"])
                    if a["outcome"] == "cuda_oom":
                        assert a["oom_at_gib"] == next(d.capacity_gib for d in grid.DEVICES if d.name == a["gpu"])
                if r["source"] != "gpu" and ob["record"]:
                    cores = grid.CPU_GRID[act[1]]
                    rec = ob["record"]
                    assert rec["peak_cores"] <= cores + 1e-12 and rec["mean_cores"] <= cores + 1e-12
                    assert max(rec.get("cpu_series") or [0.0]) <= cores + 1e-12
                    assert rec["throttled"] == (float(r["need_cores"]) > cores + 1e-9)


def test_observe_records_the_peak_the_corpus_measured(twinned):
    by_id = {r["run_id"]: r for r in twinned}
    for t in twinned:
        f = by_id.get(t.get("twin_of") or "")
        if f is None or f["source"] == "gpu":
            continue
        rec = scoring.observe(_fresh(f), scoring.oracle_action(f))["record"]
        assert rec["peak_mem_mib"] == pytest.approx(k8s.workload_peak_mib(float(f["need_mib"])))
        rec_t = scoring.observe(_fresh(t), scoring.oracle_action(t))["record"]
        assert k8s.need_from_peak(rec_t["peak_mem_mib"], "k8s") == pytest.approx(float(t["need_mib"]))
        break


# ── F-9: escalation ─────────────────────────────────────────────────────


def test_default_escalation_is_unchanged(twinned):
    """``x2`` is the code path every result through round 24 used: the same numbers with
    or without the argument, and the GPU part is ``bench_gpu.scoring.simulate``."""
    for r in _sample(twinned):
        r = _fresh(r)
        for act in ((0, 0, 0), (3, 2, 0), (8, 5, 3), (16, 15, 17), (0, 0, 1)):
            a, b = scoring.cost(r, *act), scoring.cost(r, *act, escalation="x2")
            assert (a.cost, a.attempts, a.failed) == (b.cost, b.attempts, b.failed)
        if r["source"] == "gpu":
            sh, imb = gpu_scoring.run_fit(r)
            for g in range(1, grid.N_GPU):
                c2, att, failed = gpu_scoring.simulate(g - 1, float(r["peak_gpu_gib"]), float(r["t_peak_frac"]), sh, imb)
                o = scoring.raw_cost(r, 0, 0, g)
                assert (o.cost, o.attempts, o.failed) == (c2, att, failed)
    preds = {r["run_id"]: {"mem_idx": 2, "cpu_idx": 1, "gpu_idx": 0} for r in twinned}
    assert scoring.score(twinned, preds) == scoring.score(twinned, preds, escalation="x2")


def test_escalation_attempt_sequences():
    cpu = {"source": "mem", "need_mib": 3000.0, "label_mem": grid.mem_cell(3000.0)}
    mems = lambda esc: [grid.MEMORY_GRID_MIB[m] for m, _ in scoring.mem_attempts(cpu, 0, esc)]
    assert mems("x2") == [256, 512, 1024, 2048, 4096]
    assert mems("x1.5") == [256, 384, 768, 1536, 3072]
    assert mems("x4") == [256, 1024, 4096]
    assert mems("human") == [256, 3072]
    assert mems("same") == [256, 256]
    assert scoring.mem_attempts(cpu, 0, "same")[-1] == (0, False)

    g = _gpu_row(100.0, True)  # a sharded 100 GiB run: its share fits only 4xL40S, the top
    names = lambda g0, esc: [None if d is None else grid.DEVICES[d].name
                             for d, _ in scoring.gpu_attempts(g, g0, esc)]
    assert names(1, "x2") == ["T4", "L4", "L40S", "4xL4", "8xT4", "4xL40S"]
    assert names(1, "x1.5") == names(1, "x2")
    assert names(1, "x4") == ["T4", "L40S", "8xT4", "4xL40S"]  # two shapes a step, one at the top
    label = grid.DEVICES[grid.device_of(g["label_gpu"])].name
    assert names(1, "human") == ["T4", label]
    assert names(1, "same") == ["T4", "T4"]
    assert names(0, "x2")[:2] == [None, "T4"]
    assert names(0, "human") == [None, label]
    assert names(0, "same") == [None, None]
    assert scoring.cost(g, 0, 0, 0, "same").failed


def test_human_escalation_pays_the_resubmission_delay():
    cpu = {"run_id": "x", "source": "mem", "need_mib": 3000.0, "label_mem": grid.mem_cell(3000.0),
           "label_cpu": 3, "label_gpu": 0, "need_cores": 1.0, "mean_cores": 1.0, "t_peak_frac": 0.5}
    base = scoring.oracle_cost(cpu)
    h = scoring.cost(cpu, 0, 3, 0, "human")
    assert h.attempts == 2 and not h.failed
    raw = scoring.raw_cost(cpu, 0, 3, 0, "human")
    assert h.cost == pytest.approx(raw.cost + (scoring.OOM_PENALTY + scoring.HUMAN_DELAY) * base)
    with pytest.raises(ValueError):
        scoring.cost(cpu, 0, 3, 0, "x3")


# ── F-10: the shipped read-out ──────────────────────────────────────────


class _FakePointer(hub_pointer.RightSizePointer):
    def __init__(self, config, probs):
        super().__init__(None, None, None, config, "cpu")
        self._p = probs

    def probabilities(self, messages):
        return dict(zip(self.config["keys"], self._p))


def test_pointer_request_follows_the_shipped_readout():
    from resource_tuner.bench.scoring import bayes_mem_index
    from resource_tuner.bench_cpu.scoring import decode_index as cpu_decode
    from resource_tuner.bench_gpu.scoring import decode_index as gpu_decode

    rng = np.random.default_rng(0)
    base = {"keys": list(prompting.KEYS), "options": [list(o) for o in prompting.OPTIONS], "gpu_threshold": 0.4,
            "decoder": hub.decoder_config()}
    json.dumps(base)  # it goes into rightsize_config.json
    n_diff = 0
    for _ in range(40):
        probs = [rng.dirichlet(np.full(len(o), 0.3)).tolist() for o in prompting.OPTIONS]
        want = scoring.decode(tuple(probs), 0.4, cpu_decode, bayes_mem_index, gpu_decode)
        argmax = [int(np.argmax(p)) for p in probs]
        dec = _FakePointer({**base, "readout": "decoded"}, probs).request([])
        am = _FakePointer({**base, "readout": "argmax"}, probs).request([])
        old = _FakePointer({k: v for k, v in base.items() if k != "decoder"}, probs).request([])  # k8s-2 configs
        idx = lambda req: [prompting.OPTIONS[a].index(req[k]) for a, k in enumerate(prompting.KEYS)]
        assert idx(dec) == list(want)
        assert idx(am) == idx(old) == argmax
        assert idx(_FakePointer({**base, "readout": "argmax"}, probs).request([], readout="decoded")) == list(want)
        n_diff += idx(dec) != argmax
    assert n_diff > 0


def test_release_selects_the_readout_on_validation(twinned):
    val = [r for r in twinned if r["split"] == "val"]
    good = {r["run_id"]: scoring.cheapest_action(r) for r in val}
    bad = {r["run_id"]: (grid.N_MEM - 1, grid.N_CPU - 1, grid.N_GPU - 1) for r in val}
    assert hub.select_readout(twinned, {"a": good, "a-argmax": bad}, "a")[0] == "decoded"
    readout, reg = hub.select_readout(twinned, {"a": bad, "a-argmax": good}, "a")
    assert readout == "argmax" and abs(reg["argmax"]) < 1e-9 < reg["decoded"]
    assert hub.select_readout(twinned, {"a": bad}, "a")[0] == "decoded"
