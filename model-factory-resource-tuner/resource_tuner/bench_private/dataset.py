"""H-2's rows: tasks -> runs -> measured -> rows in the k8s-2 format.

The conventions are k8s-2's, step for step:

1. ``generate_runs``: RightSizeCPU's run rows (``bench_cpu.dataset.generate_runs``), from the
   private families, every task in one split, ``private`` (no row trains, tunes or selects).
2. ``bench_cpu.dataset.attach_measurement`` / ``attach_history``: the measured peak memory
   (``ru_maxrss``), the busiest 15 s window and mean cores, the per-second series; run k carries
   runs 0..k-1 (those that succeeded) as history, exactly as RightSizeCPU big-1's corpus did.
3. ``bench_all.dataset.unify_row(r, "cpu")``: the joint labels with the measured 70 MiB Flyte
   runtime (``k8s.FLYTE_RUNTIME_MIB``) and the unified history schema.
4. ``bench_all.k8s.with_twins``: each run's Kubernetes Job twin under its task's staging
   (init-disk / init-tmpfs / boto3-disk / boto3-tmpfs), the twin's history in container units.

Pure logic: no flyte.
"""

from __future__ import annotations

import json
import zlib
from random import Random

from ..bench.workloads import render_harness, render_task
from ..bench_all import dataset as all_dataset
from ..bench_all import k8s
from ..bench_cpu.dataset import attach_history, attach_measurement
from .workloads import FAMILIES, PROFILE, RUNS_PER_TASK, TASKS_PER_FAMILY, make_task

SPLIT = "private"
#: The generation seed (fixed with the generators, before any measurement).
SEED = 2512


def generate_runs(tasks_per_family: int = TASKS_PER_FAMILY, seed: int = SEED, runs_per_task: int = RUNS_PER_TASK,
                  families: list[str] | None = None) -> list[dict]:
    """``bench_cpu.dataset.generate_runs`` for the private families."""
    rng = Random(seed)
    rows: list[dict] = []
    for family in families or sorted(FAMILIES):
        seen: set[str] = set()
        while len(seen) < tasks_per_family:
            task = make_task(family, rng.randint(0, 2**31), n_runs=runs_per_task)
            if task.task_id in seen:
                continue
            seen.add(task.task_id)
            code, harness = render_task(task), render_harness(task)
            for k in range(runs_per_task):
                rows.append({
                    "bench": "cpu",
                    "profile": PROFILE,
                    "run_id": f"{task.task_id}-r{k}",
                    "task_id": task.task_id,
                    "family": family,
                    "driver": task.memory_driver,
                    "run_idx": k,
                    "split": SPLIT,
                    "knobs_json": json.dumps(task.knobs, sort_keys=True),
                    "inputs_json": json.dumps(task.run_inputs(k)),
                    "size_factor": task.size_factors[k],
                    "task_code": code,
                    "harness_code": harness,
                    "seed": zlib.crc32(f"{task.task_id}-{k}".encode()) % 2**31,
                })
    return rows


def measured_rows(runs: list[dict], measured: dict[str, dict]) -> list[dict]:
    """RightSizeCPU's measured corpus rows: measurement attached, histories built."""
    table = [attach_measurement(r, measured.get(r["run_id"], {"ok": False, "error": "shard lost"})) for r in runs]
    return attach_history(table)


def k8s_rows(cpu_rows: list[dict]) -> list[dict]:
    """The rows in the k8s-2 corpus's format: every run as a Flyte task and as its Job twin."""
    return all_dataset.with_k8s([all_dataset.unify_row(r, "cpu") for r in cpu_rows])


__all__ = ["SEED", "SPLIT", "generate_runs", "k8s_rows", "measured_rows", "k8s"]
