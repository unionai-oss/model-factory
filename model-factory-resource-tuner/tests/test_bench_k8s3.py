"""The k8s-3 addendum (round 26): families, inputs, the harness, rows, features.

What these pin (r1-inventory §4 applied to the addendum, r4 §4):

- every family renders a Flyte module and a harness that compile and run the same body, and whose
  Kubernetes twin (``bench_all.k8s.module_code``) compiles too;
- the code imports only what rt-bench3 / rt-gpubench3 pin (+ the stdlib); CPU code has no CUDA
  token, GPU code has one; no code has a Kubernetes token; pools <= 6; a ``TIME_BUDGET_S`` loop;
  no row count as a literal;
- each family runs end to end through the new harness at its smallest input (skipped where a
  package is not installed locally);
- leakage: knobs, family, fold, category, novelty, label kind, measurements never change a
  feature (v1 or v3); the neutral names never carry the family's name, and collide with none of the
  40 existing families' names or function names;
- split hygiene (program hash), the fold draw, the row format (Flyte rows, Job twins, extra columns,
  the max(ru_maxrss, tree) label);
- the harness: on a fork pool the tree is larger than ``ru_maxrss``; the guard censors a run; the
  process group kill leaves no orphans (setsid grandchildren included).
"""

from __future__ import annotations

import ast
import importlib.util
import json
import multiprocessing as mp
import sys
import time
from random import Random

import numpy as np
import psutil
import pytest

from resource_tuner.bench import measure as k8s2_measure
from resource_tuner.bench import workloads as mem_workloads
from resource_tuner.bench.workloads import scale_input
from resource_tuner.bench_all import dataset as all_dataset
from resource_tuner.bench_all import k8s
from resource_tuner.bench_all.features import CUDA_TOKENS, K8S_TOKENS
from resource_tuner.bench_cpu import grid as cpu_grid
from resource_tuner.bench_cpu import workloads as cpu_workloads
from resource_tuner.bench_cpu.features import declared_pools
from resource_tuner.bench_gpu import workloads as gpu_workloads
from resource_tuner.bench_k8s3 import dataset, features, inputs, kit, measure, workloads
from resource_tuner.bench_k8s3.envs import CPU_MODULES, GPU_MODULES
from resource_tuner.bench_k8s3.workloads import (
    FAMILIES,
    make_task,
    render_harness,
    render_task,
)
from resource_tuner.bench_private import workloads as private_workloads

ALL = sorted(FAMILIES)
CPU_FAMS = [f for f in ALL if not FAMILIES[f].gpu]
GPU_FAMS = [f for f in ALL if FAMILIES[f].gpu]
EXISTING_MODULES = (mem_workloads, cpu_workloads, gpu_workloads, private_workloads)
SEEDS = range(24)


def _tasks(family: str):
    return [make_task(family, s) for s in SEEDS]


@pytest.fixture(scope="module")
def runs():
    return dataset.generate_runs(6)


# ── registry, names ─────────────────────────────────────────────────────


def test_reference_families_registered_with_tags():
    assert {"agent_context", "xgboost_hist", "grpo_lm"} <= set(FAMILIES)
    for f in FAMILIES.values():
        assert f.category in kit.CATEGORIES and f.novelty in kit.NOVELTY
        assert f.gpu == (f.category == "gpu")
    assert set(workloads.active_families()) <= set(FAMILIES)


def test_no_name_collides_with_the_40_existing_families():
    existing = set()
    funcs = set()
    for mod in EXISTING_MODULES:
        existing |= set(mod.FAMILIES)
        funcs |= {mod.make_task(f, 0).func_name for f in mod.FAMILIES}
    assert sum(len(m.FAMILIES) for m in EXISTING_MODULES) == 40  # 39 names: one is in two benches
    assert not set(FAMILIES) & existing
    assert not set(workloads.FUNC_NAMES) & (existing | funcs)
    assert not set(workloads.ENV_PREFIXES) & {e.replace("_", "-") for e in existing}


@pytest.mark.parametrize("family", ALL)
def test_neutral_names_never_carry_the_family(family):
    variants = {family, family.replace("_", "-"), family.replace("_", "")}
    variants |= {p for p in family.split("_") if len(p) > 4 and p not in ("dedup",)}
    for t in _tasks(family):
        code = render_task(t)
        env = k8s.job_name(code)
        assert env == workloads.env_name(t.task_id) and t.func_name in workloads.FUNC_NAMES
        for v in (family, family.replace("_", "-")):
            assert v not in code and v not in env
        assert not any(c.isdigit() for c in env.split("-")[-1])  # no numeric literal from the name
    names = {workloads.env_name(t.task_id) for t in _tasks(family)}
    assert len(names) > 1  # drawn per task, not per family


# ── code rules ──────────────────────────────────────────────────────────


def _top_modules(code: str) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            out.add(node.module.split(".")[0])
    return out


def _string_modules(code: str) -> set[str]:
    """Imports inside code strings (a subprocess's ``-c`` program)."""
    out = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "import " in node.value:
            try:
                out |= _top_modules(node.value)
            except SyntaxError:
                pass
    return out


@pytest.mark.parametrize("family", ALL)
def test_renders_compile_with_parity_and_a_twin(family):
    for t in _tasks(family):
        code, harness = render_task(t), render_harness(t)
        compile(code, "task", "exec")
        compile(harness, "harness", "exec")
        body = mem_workloads._ind(t.body)
        assert body in code and body in harness  # the same lines run in both
        # module_code keeps the head verbatim; an `await` there is fine inside a module-level async def (kit.ASYNC_DRIVE),
        # and a top-level one fails the compiles below
        assert "flyte" not in t.imports and "await" not in t.body
        twin = k8s.module_code(code, [scale_input(s, 1.0) for s in t.inputs], "init-disk")
        compile(twin, "twin", "exec")


@pytest.mark.parametrize("family", ALL)
def test_imports_only_from_the_image(family):
    allowed = set(sys.stdlib_module_names) | set(GPU_MODULES if FAMILIES[family].gpu else CPU_MODULES)
    for t in _tasks(family):
        h = render_harness(t)
        assert _top_modules(h) <= allowed, _top_modules(h) - allowed
        assert _string_modules(h) <= allowed
        for p in FAMILIES[family].packages:
            assert p in (GPU_MODULES if FAMILIES[family].gpu else CPU_MODULES)


@pytest.mark.parametrize("family", ALL)
def test_cuda_and_k8s_tokens(family):
    for t in _tasks(family):
        code = render_task(t)
        assert not any(tok in code for tok in K8S_TOKENS)
        if FAMILIES[family].gpu:
            assert any(tok in code for tok in CUDA_TOKENS)
        else:
            assert not any(tok in code for tok in CUDA_TOKENS)


@pytest.mark.parametrize("family", CPU_FAMS)
def test_pools_fit_a_slot(family):
    for t in _tasks(family):
        assert max(declared_pools(render_task(t)) or [1]) <= kit.MAX_POOL
        assert FAMILIES[family].effective_cores(t.knobs) <= kit.MAX_POOL
        for k in kit.POOL_KNOBS:
            v = t.knobs.get(k)
            if isinstance(v, int):
                assert v <= kit.MAX_POOL
                assert v == 1 or declared_pools(render_task(t)), f"{k}={v} not declared in a parsed form"


@pytest.mark.parametrize("family", ALL)
def test_time_budget_loop_and_no_network_or_row_literals(family):
    for t in _tasks(family):
        h = render_harness(t)
        assert 'os.environ.get("TIME_BUDGET_S"' in h
        assert "while time.monotonic() - t0 < TIME_BUDGET_S:" in h
        assert not _top_modules(h) & {"socket", "urllib", "http", "requests", "httpx", "boto3"}
        rows = {s["rows"] for s in t.inputs if "rows" in s} | {s["shape"][0] for s in t.inputs if "shape" in s}
        lits = {n.value for n in ast.walk(ast.parse(h)) if isinstance(n, ast.Constant) and isinstance(n.value, int)}
        assert not {r for r in rows if r > 64} & lits, "a row count as a literal"


@pytest.mark.parametrize("family", CPU_FAMS)
def test_cpu_estimate_fits_the_guard_at_2x(family):
    est = FAMILIES[family].estimate
    if est is None:
        pytest.skip("no estimate")
    for t in _tasks(family):
        assert est(t.knobs) * max(t.size_factors) <= measure.GUARD_MIB / 1024, t.knobs


# ── smoke runs ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("family", ALL)
def test_a_real_workload_runs(family, monkeypatch):
    """The family's cheapest task end to end through the new harness, inputs at 2%, for 1 s."""
    for p in FAMILIES[family].packages:
        pytest.importorskip(p)
    monkeypatch.setenv("TIME_BUDGET_S", "1")
    t = workloads.cheapest_task(family, seeds=range(32))
    ins = [scale_input(s, 0.02) for s in t.run_inputs(0)]
    if FAMILIES[family].gpu:
        m = measure.measure_gpu_run(render_harness(t), ins, seed=0, timeout_s=300)
        assert m["ok"], (m["error"], render_harness(t))
        assert m["host_ru_maxrss_mib"] > 0
    else:
        m = measure.measure_run(render_harness(t), ins, seed=0, timeout_s=300)
        assert m["ok"], (m["error"], render_harness(t))
        assert m["wall_s"] >= 1 and m["ru_maxrss_mib"] > 0 and m["tree_peak_mib"] > 0
        assert m["leftover_procs"] == 0


# ── inputs ──────────────────────────────────────────────────────────────


def _table(fmt: str, **extra) -> dict:
    cols = [kit.col("a", "i64", dist="zipf", a=1.3), kit.col("b", "f64", null_frac=0.2), kit.col("c", "str", len=8),
            kit.col("d", "cat", card=5)]
    return kit.table("t", fmt, 500, cols, **extra)


@pytest.mark.parametrize("fmt,extra", [("parquet", {"codec": "zstd", "row_group_rows": 100}), ("csv.gz", {}),
                                       ("jsonl.gz", {}), ("xml", {"root": "rows", "element": "row"}),
                                       ("xlsx", {"sheet": "data"}),
                                       ("jsonl", {"nest": {"field": "items", "len": 3,
                                                           "columns": [kit.col("x", "f32")]}})])
def test_new_formats_write_and_describe(fmt, extra, tmp_path):
    if fmt == "xlsx":
        pytest.importorskip("openpyxl")
    spec = _table(fmt, **extra)
    inputs.validate(spec)
    p = inputs.write_input(spec, tmp_path, 3)
    meta = inputs.input_meta(spec, p)
    assert p.exists() and meta["bytes"] > 0 and meta["uncompressed"] >= (meta["bytes"] if fmt.endswith(".gz") else 0)
    d = inputs.describe_input(spec, meta["bytes"], meta)
    assert d.startswith("t: ") and "zipf" not in d and "dist" not in d
    if fmt == "parquet":
        assert "zstd" in d and "5 row groups" in d and "nulls" in d
    scaled = scale_input(spec, 0.5)
    assert scaled["rows"] == 250 and all(k in scaled for k in extra)


def test_legacy_specs_are_byte_identical_to_k8s2(tmp_path):
    """A k8s-2 spec (the campaign offset) gets k8s-2's exact file."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    t = cpu_workloads.make_task("io_bound", 1)
    for i, s in enumerate(scale_input(x, 0.05) for x in t.inputs):
        assert inputs.is_legacy(s)
        a = inputs.write_input(s, tmp_path / "a", 7 + i)
        b = k8s2_measure.write_input(s, tmp_path / "b", 7 + i)
        assert a.read_bytes() == b.read_bytes()


# ── harness ─────────────────────────────────────────────────────────────

_FORK = '''import multiprocessing as mp
import time


def work(n):
    b = bytearray(n)
    for i in range(0, n, 4096):
        b[i] = 1
    time.sleep(0.8)
    return len(b)


def main():
    with mp.get_context("fork").Pool(3) as pool:
        out = pool.map(work, [120 * 2**20] * 3)
    return {"n": sum(out)}
'''

_HOG = '''import time


def main():
    b = bytearray(400 * 2**20)
    for i in range(0, len(b), 4096):
        b[i] = 1
    time.sleep(5)
    return {"n": len(b)}
'''

_ORPHANS = '''import subprocess
import sys


def main():
    a = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    b = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    return {"pids": [a.pid, b.pid]}
'''


def _gone(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True


def test_tree_sampler_sees_a_fork_pool_beyond_ru_maxrss(tmp_path):
    # Launch from a fresh interpreter: on Linux a child's ru_maxrss starts at its parent's RSS
    # (the pre-exec address space counts), and pytest is ~1 GiB by the time CI reaches this test.
    with mp.get_context("spawn").Pool(1) as pool:
        m = pool.apply(measure.run_workload, (_FORK, [], tmp_path), {"timeout_s": 60})
    assert m["ok"], m["error"]
    assert m["n_procs_peak"] >= 3
    assert m["tree_peak_mib"] > 1.5 * m["ru_maxrss_mib"], (m["tree_peak_mib"], m["ru_maxrss_mib"])
    assert m["label_kind"] == "tree"


def test_guard_censors_and_kills(tmp_path):
    t0 = time.monotonic()
    m = measure.run_workload(_HOG, [], tmp_path, timeout_s=60, guard_mib=150)
    assert not m["ok"] and m["censored"] and m["error"].startswith("guard")
    assert time.monotonic() - t0 < 4  # killed, not waited out
    assert m["leftover_procs"] == 0


def test_group_kill_leaves_no_orphans(tmp_path):
    m = measure.run_workload(_ORPHANS, [], tmp_path, timeout_s=60)
    assert m["ok"], m["error"]
    assert m["leftover_procs"] == 0
    time.sleep(0.2)
    assert all(_gone(p) for p in m["result"]["pids"])


def test_async_main_is_a_failure(tmp_path):
    m = measure.run_workload("async def main():\n    return {}\n", [], tmp_path, timeout_s=30)
    assert not m["ok"] and "coroutine" in m["error"]


# ── splits, folds, rows, features ───────────────────────────────────────


def test_splits_by_program_hash_within_family(runs):
    by: dict[str, set] = {}
    for r in runs:
        by.setdefault(r["program_hash"], set()).add(r["split"])
        assert r["program_hash"] == workloads.program_hash(r["harness_code"])
    assert all(len(s) == 1 for s in by.values())
    big = dataset.assign_splits([f"h{i}" for i in range(150)])
    assert sorted(big.values()).count("train") == 105 and sorted(big.values()).count("val") == 15


def test_generation_is_deterministic_and_salted():
    a, b = dataset.generate_runs(2), dataset.generate_runs(2)
    assert [r["task_code"] for r in a] == [r["task_code"] for r in b]
    assert all(r["run_id"] == f"{r['task_id']}-r{r['run_idx']}" for r in a)
    assert len({r["run_id"] for r in a}) == len(a)


def test_fold_draw_is_stratified_and_not_committed_yet():
    fams = [f"f{i}" for i in range(33)]
    cats = ["agentic"] * 7 + ["rl"] * 6 + ["data"] * 14 + ["gpu"] * 6
    orig = dataset.strata_key
    try:
        dataset.strata_key = lambda n: (cats[int(n[1:])], int(n[1:]) % 2 == 0, "familiar" if int(n[1:]) % 3 else "new")
        d = dataset.assign_folds(fams, 11)
        assert d == dataset.assign_folds(fams, 11) and set(d) == set(fams)
        sizes = [list(d.values()).count(k) for k in range(3)]
        assert max(sizes) - min(sizes) <= 1
        for c in set(cats):
            per = [sum(1 for f in fams if cats[int(f[1:])] == c and d[f] == k) for k in range(3)]
            assert max(per) - min(per) <= 2, (c, per)
    finally:
        dataset.strata_key = orig
    if dataset.FOLD_SEED is None:
        with pytest.raises(RuntimeError):
            dataset.folds()


def _fake(row: dict, rng: Random, tree_wins: bool) -> dict:
    sizes = {s["name"]: 1000 * (s.get("rows") or s["shape"][0]) for s in json.loads(row["inputs_json"])}
    if row["gpu"]:
        return {"ok": True, "input_bytes": sizes, "input_meta": {}, "peak_gpu_mib": rng.uniform(500, 12000),
                "device_total_mib": 15360.0, "device_name": "Tesla T4", "wall_s": 60.0, "mean_util": 50.0,
                "host_ru_maxrss_mib": 900.0, "host_tree_peak_mib": 950.0, "torch_max_allocated_mib": 400.0}
    series = [rng.uniform(0.5, 3.0) for _ in range(45)]
    raw = rng.uniform(100, 4000)
    return {"ok": True, "input_bytes": sizes, "input_meta": {}, "peak_cores": cpu_grid.peak_window(series),
            "mean_cores": float(np.mean(series)), "peak_cores_1s": max(series), "cpu_series": series, "wall_s": 45.0,
            "cpu_source": "fake", "peak_rss_mib": raw, "ru_maxrss_mib": raw,
            "tree_peak_mib": raw * (1.7 if tree_wins else 0.8), "leftover_procs": 0, "stale_procs": 0}


def _corpus(n: int = 3):
    rng = Random(0)
    runs = dataset.generate_runs(n)
    measured = {r["run_id"]: _fake(r, rng, i % 2 == 0) for i, r in enumerate(runs)}
    lost = next(r for r in runs if not r["gpu"] and r["run_idx"] == 0)
    measured.pop(lost["run_id"])
    rows = dataset.measured_rows(runs, measured)
    folds = {f: i % 3 for i, f in enumerate(sorted({r["family"] for r in runs}))}
    return runs, rows, dataset.k8s_rows(rows, folds), lost, folds


def test_rows_come_out_in_the_k8s2_format():
    runs, rows, corpus, lost, folds = _corpus()
    flyte = [r for r in corpus if r["platform"] == "flyte"]
    twins = [r for r in corpus if r["platform"] == "k8s"]
    assert len(flyte) == len(twins) == len(runs)
    ref = all_dataset.unify_row(next(r for r in rows if not r["gpu"] and r["ok"]), "cpu")
    for r in corpus:
        assert set(ref) <= set(r)
        assert all(k in r for k in dataset.EXTRA)
        assert r["fold"] == folds[r["family"]]
        assert r["source"] == ("gpu" if FAMILIES[r["family"]].gpu else "cpu")
        assert r["run_id"].startswith(r["source"] + ":")
    assert {r["staging"] for r in twins} <= set(k8s.STAGINGS)
    by = {r["run_id"]: r for r in corpus}
    assert not by[f"cpu:{lost['run_id']}"]["ok"]
    for r in rows:
        if not r["gpu"] and r["ok"]:
            assert r["peak_rss_mib"] == max(r["peak_rss_mib_raw"], r["tree_peak_mib"])
            assert r["label_kind"] == ("tree" if r["tree_peak_mib"] > r["peak_rss_mib_raw"] else "ru_maxrss")
            # k8s-2's CPU history protocol: no memory in a CPU row's history
            assert all("peak_rss_mib" not in h and "peak_mem_mib" not in h for h in json.loads(r["history_json"]))
        assert r["inputs_desc"] == inputs.describe_inputs(json.loads(r["inputs_json"]), json.loads(r["input_bytes_json"]),
                                                          {})


def test_guard_censored_run_is_not_usable():
    runs = dataset.generate_runs(1, families=["agent_context"])
    m = {runs[0]["run_id"]: {"ok": False, "censored": True, "error": "guard: tree 10500MiB > 10240MiB"}}
    rows = dataset.k8s_rows(dataset.measured_rows(runs[:1], m))
    assert not any(r["ok"] for r in rows)


_HIDDEN = ("knobs_json", "family", "fold", "category", "process_tree", "novelty", "label_kind", "peak_rss_mib_raw",
           "tree_peak_mib", "program_hash", "driver", "size_factor", "peak_rss_mib", "need_mib", "label_mem",
           "label_cpu", "label_gpu", "peak_gpu_gib", "peak_cores", "mean_cores", "wall_s", "ok", "split", "run_id",
           "task_id", "source", "cpu_series_json", "t_peak_frac")


@pytest.mark.parametrize("version", ["v1", "v3"])
def test_features_cannot_see_the_answer(version):
    _runs, _rows, corpus, _lost, _folds = _corpus(2)
    for r in corpus[:: max(1, len(corpus) // 40)]:
        base = features.row_features(r, version)
        poisoned = dict(r)
        for k in _HIDDEN:
            if k in poisoned:
                v = poisoned[k]
                poisoned[k] = (not v) if isinstance(v, bool) else (v * 7 + 3) if isinstance(v, (int, float)) else (
                    json.dumps({"x": 99}) if str(k).endswith("_json") else "POISON")
        assert features.row_features(poisoned, version) == base
    assert set(features.feature_names("v1")) < set(features.feature_names("v3"))


def test_v3_reads_new_input_metadata():
    spec = _table("parquet", codec="zstd")
    row = {"inputs_json": json.dumps([spec]), "input_bytes_json": json.dumps({"t": 1000}),
           "uncompressed_bytes_json": json.dumps({"t": 4000}), "task_code": "import xgboost as xgb\n",
           "history_json": "[]"}
    f = features.row_features(row, "v3")
    assert f["v3_codec_zstd"] == 1 and f["v3_has_uncompressed"] == 1 and f["v3_log_uncompressed_ratio"] == 2
    assert f["v3_imp_xgboost"] == 1 and f["v3_ncol_nullable"] == 1
    row.pop("uncompressed_bytes_json")
    assert features.row_features(row, "v3")["v3_has_uncompressed"] == 0


def test_pilot_gates_and_retest():
    _runs, rows, _corpus_rows, _lost, _folds = _corpus(3)
    g = dataset.pilot_gates(rows)
    assert set(g) == {r["family"] for r in rows}
    assert any("not ok" in x for x in g["agent_context"]["reasons"] + g["xgboost_hist"]["reasons"])
    rt = dataset.retest_summary(rows, rows)
    assert rt["same_cell"] == 1.0 and all(d["pass"] for d in rt["families"].values())
    md = dataset.summary_markdown({"mode": "pilot", "gates": g, "retest": rt, "counts": dataset.counts(rows)})
    assert "Pilot gates" in md and "Test-retest" in md


def test_offset_sample_and_pairs():
    rng = Random(1)
    stored = [{"run_id": f"r{i}", "task_id": f"t{i}", "family": f"fam{i % 4}", "split": "train", "harness_code": "",
               "inputs_json": "[]", "seed": i, "peak_rss_mib": rng.uniform(50, 5000), "peak_cores": 2.0,
               "mean_cores": 1.0, "wall_s": 40.0, "ok": True, "censored": False} for i in range(400)]
    s = dataset.offset_sample(stored, 40)
    assert len(s) == 40 and {r["family"] for r in s} == {f"fam{i}" for i in range(4)}
    m = {r["run_id"]: {"ok": True, "ru_maxrss_mib": r["peak_rss_mib"] * 1.05, "tree_peak_mib": 0.0,
                       "peak_cores": 2.1} for r in s}
    o = dataset.offset_summary(dataset.offset_pairs(s, m))
    assert o["overall"]["ok"] == 40 and abs(o["overall"]["median_log2_raw"] - np.log2(1.05)) < 1e-3


def test_measure_module_is_importable_without_procfs():
    assert hasattr(measure, "TreeMemory") and measure.GUARD_MIB == 10240
    assert importlib.util.find_spec("resource_tuner.bench_k8s3.stations") is not None
