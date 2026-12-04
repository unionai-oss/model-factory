"""H-2's private families: the generators and the rows they become.

What these pin: the pre-registered sizes (>= 250 tasks per family, >= 2 runs per task at
different input scales), that every family's code compiles, runs, reads its time budget, fits a
pinned measurement slot, imports only what the measurement image pins, and is a name no existing
family has; and that the rows come out in the k8s-2 format (Flyte rows and their Job twins, history
built the k8s-2 way).
"""

from __future__ import annotations

import ast
import json
from random import Random

import numpy as np
import pytest

from resource_tuner.bench import workloads as mem_workloads
from resource_tuner.bench.workloads import render_harness, render_task, scale_input
from resource_tuner.bench_all import dataset as all_dataset
from resource_tuner.bench_all.features import CUDA_TOKENS, K8S_TOKENS
from resource_tuner.bench_cpu import grid as cpu_grid
from resource_tuner.bench_cpu import measure
from resource_tuner.bench_cpu import workloads as cpu_workloads
from resource_tuner.bench_cpu.features import declared_pools
from resource_tuner.bench_gpu import workloads as gpu_workloads
from resource_tuner.bench_private import dataset, workloads
from resource_tuner.bench_private.workloads import FAMILIES, make_task

#: Top-level modules the measurement image (``bench.envs.bench_image``) provides: the stdlib the
#: families use, and the pinned workload libraries.
IMAGE_MODULES = {"os", "time", "json", "csv", "itertools", "sqlite3", "zlib", "bz2", "collections", "concurrent",
                 "multiprocessing", "numpy", "pandas", "polars", "pyarrow", "scipy"}


@pytest.fixture(scope="module")
def runs():
    return dataset.generate_runs()


def test_seven_new_families_none_of_them_existing():
    assert len(FAMILIES) == 7
    existing = set(mem_workloads.FAMILIES) | set(cpu_workloads.FAMILIES) | set(gpu_workloads.FAMILIES)
    assert not set(FAMILIES) & existing


def test_preregistered_sizes(runs):
    by_task: dict[str, list[dict]] = {}
    for r in runs:
        by_task.setdefault(r["task_id"], []).append(r)
    per_family: dict[str, int] = {}
    for tid, rs in by_task.items():
        per_family[rs[0]["family"]] = per_family.get(rs[0]["family"], 0) + 1
        assert len(rs) >= 2
        f = sorted(r["size_factor"] for r in rs)
        assert f[-1] / f[0] >= 1.35 - 1e-9  # different input scales
        assert sorted(r["run_idx"] for r in rs) == list(range(len(rs)))
    assert all(n >= 250 for n in per_family.values()), per_family
    assert len(runs) == 3500
    assert len({r["run_id"] for r in runs}) == len(runs)
    assert {r["split"] for r in runs} == {"private"}


def test_generation_is_deterministic():
    a = dataset.generate_runs(3)
    b = dataset.generate_runs(3)
    assert [r["task_code"] for r in a] == [r["task_code"] for r in b]
    assert [r["inputs_json"] for r in a] == [r["inputs_json"] for r in b]


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_every_family_renders_code_that_compiles(family):
    for seed in range(12):
        t = make_task(family, seed)
        compile(render_task(t), "task", "exec")
        compile(render_harness(t), "harness", "exec")


def _top_modules(code: str) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module.split(".")[0])
    return out


def test_code_uses_only_the_image_and_no_gpu_or_job_tokens(runs):
    for r in runs:
        assert _top_modules(r["harness_code"]) <= IMAGE_MODULES, r["harness_code"]
        assert not any(t in r["task_code"] for t in CUDA_TOKENS)
        assert not any(t in r["task_code"] for t in K8S_TOKENS)


def test_pools_fit_a_pinned_slot(runs):
    for r in runs:
        knobs = json.loads(r["knobs_json"])
        assert max(declared_pools(r["task_code"]) or [1]) <= measure.SLOT_CORES - 1
        for k in ("threads", "processes", "readers"):
            assert (knobs.get(k) or 1) <= measure.SLOT_CORES - 1


def test_every_family_reads_its_time_budget(runs):
    for r in runs:
        assert 'os.environ.get("TIME_BUDGET_S"' in r["harness_code"]
        assert "while time.monotonic() - t0 < TIME_BUDGET_S:" in r["harness_code"]


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_a_real_workload_runs(family, monkeypatch):
    """Each family end to end through RightSizeCPU's harness, at 2% of its inputs, for 1 s."""
    monkeypatch.setenv("TIME_BUDGET_S", "1")
    for seed in range(2):
        t = make_task(family, 100 + seed)
        m = measure.measure_run(render_harness(t), [scale_input(s, 0.02) for s in t.inputs], seed=0, timeout_s=120)
        assert m["ok"], (m["error"], render_harness(t))
        assert m["wall_s"] >= 1 and m["peak_rss_mib"] > 0


def _fake(row: dict, rng: Random) -> dict:
    series = [rng.uniform(0.5, 3.0) for _ in range(45)]
    sizes = {s["name"]: 1000 * (s.get("rows") or s["shape"][0]) for s in json.loads(row["inputs_json"])}
    return {"ok": True, "input_bytes": sizes, "peak_cores": cpu_grid.peak_window(series),
            "mean_cores": float(np.mean(series)), "peak_cores_1s": max(series), "cpu_series": series,
            "wall_s": 45.0, "cpu_source": "fake", "peak_rss_mib": rng.uniform(100, 4000)}


def test_rows_come_out_in_the_k8s2_format():
    rng = Random(0)
    runs = dataset.generate_runs(4)
    measured = {r["run_id"]: _fake(r, rng) for r in runs}
    measured.pop(runs[0]["run_id"])  # a lost shard: the run fails, the next run of its task has no history
    cpu_rows = dataset.measured_rows(runs, measured)
    rows = dataset.k8s_rows(cpu_rows)
    flyte = [r for r in rows if r["platform"] == "flyte"]
    k8s = [r for r in rows if r["platform"] == "k8s"]
    assert len(flyte) == len(k8s) == len(runs)
    # the same columns the k8s-2 corpus's unified rows carry
    ref = all_dataset.unify_row(cpu_rows[1], "cpu")
    assert set(ref) <= set(flyte[0])
    for r in rows:
        assert r["source"] == "cpu" and r["split"] == "private"
        assert r["run_id"].startswith("cpu:")
        assert r["label_gpu"] == 0
    assert {r["staging"] for r in k8s} <= {"init-disk", "init-tmpfs", "boto3-disk", "boto3-tmpfs"}
    assert all(r["twin_of"] in {f["run_id"] for f in flyte} for r in k8s)
    by = {r["run_id"]: r for r in rows}
    first = f"cpu:{runs[0]['run_id']}"
    assert not by[first]["ok"]
    second = f"cpu:{runs[1]['run_id']}"
    assert by[second]["n_history"] == 0  # its only earlier run failed
    later = [r for r in flyte if r["n_history"] == 1]
    assert later and all(json.loads(r["history_json"])[0]["peak_cores"] > 0 for r in later)


def test_time_budget_is_the_big_profile():
    assert workloads._BUDGETS == cpu_workloads.PROFILES["big"][1]
    assert max(workloads._POOLS) == max(cpu_workloads.PROFILES["big"][0])
