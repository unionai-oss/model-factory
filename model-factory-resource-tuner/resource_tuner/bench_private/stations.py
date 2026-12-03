"""H-2's Flyte tasks: generate, measure, build rows, publish.

    private_corpus     generate_runs -> RightSizeCPU big-1's pinned-pair measurement
                       (``bench_cpu.stations.measure_cpu_pair_shard``: two workloads per spot
                       15-CPU pod, each on its own 7 cores; peak ``ru_maxrss`` and the busiest
                       15 s of the cgroup-free per-process CPU series) -> k8s-2 rows
    publish_private    one file as an ``rt-private-*`` artifact

Nothing here is a factory station: the artifacts are published by name (``paper.paper_publish``'s
pattern), so no factory and no existing artifact name is touched. Per-pod rows never leave the
cluster; ``score_private`` (``scoring_stations``) reads them there.
"""

from __future__ import annotations

import asyncio
import json
import time

import flyte
import flyte.artifacts as artifacts
import flyte.io
import pandas as pd

from ..bench.common import read_rows, shard, write_parquet
from ..bench.envs import bench_image
from ..bench_cpu.envs import cpu_measure_pair_env
from ..bench_cpu.stations import measure_cpu_pair_shard
from ..config import cluster_env_vars
from . import dataset

#: Orchestration only: on demand (a spot reclaim of the driver would re-issue every shard; they
#: are cached, but the bookkeeping is not worth the risk), the CPU shape the benches' drivers use.
private_env = flyte.TaskEnvironment(
    name="rt-private",
    image=bench_image,
    resources=flyte.Resources(cpu=2, memory="8Gi"),
    env_vars=cluster_env_vars(),
    depends_on=[cpu_measure_pair_env],
)

#: Runs per pinned-pair shard (three per slot). RightSizeCPU big-1 used 8 at 30-60 s; the private
#: families have passes that can outlast their budget (a serial bz2 pass over a 1.4 GB file), so
#: 6 runs and a 30-minute max_runtime keep a reclaimed shard's retry cheap.
SHARD_SIZE = 6
SHARD_MAX_RUNTIME_S = 1800
#: Shards in flight. The project runs ~30 actions at once (CLAUDE.md); this driver and the run
#: itself are two of them, and other work in the project shares the rest.
CONCURRENCY = 24
KEEP = ("run_id", "harness_code", "inputs_json", "seed")
#: big-1's pair pod plus a /dev/shm sized to the pod (``shm="auto"``): Kubernetes' default 64 MiB
#: /dev/shm kills every ``shm_reduce`` task that shares its matrix through
#: ``multiprocessing.shared_memory`` (SIGBUS, "no status (killed?)"; pilot rt-private-pilot-1).
PAIR_RESOURCES = flyte.Resources(cpu=15, memory="24Gi", disk="60Gi", shm="auto")
#: H-2's own cache version for the measurement shards (the pilot's shm failures are not reused).
MEASURE_CACHE = flyte.Cache(behavior="override", version_override="h2-measure-shm-v1")


def _log(msg: str) -> None:
    print(msg, flush=True)


async def measure_runs(rows: list[dict], shard_size: int = SHARD_SIZE, concurrency: int = CONCURRENCY,
                       retries: int = 4) -> tuple[dict[str, dict], dict]:
    """Every run through ``measure_cpu_pair_shard`` (spot, retried, max_runtime so a reclaim
    that strands an attempt becomes a retry). A shard that fails every attempt is recorded, not
    raised: its runs become "shard lost" rows."""
    shards = shard(rows, KEEP, shard_size)
    task = measure_cpu_pair_shard.override(retries=retries, timeout=flyte.Timeout(max_runtime=SHARD_MAX_RUNTIME_S),
                                           resources=PAIR_RESOURCES, cache=MEASURE_CACHE)
    sem = asyncio.Semaphore(concurrency)
    measured: dict[str, dict] = {}
    lost: list[str] = []
    done = {"n": 0}
    t0 = time.time()

    async def one(i: int, s: str) -> None:
        async with sem:
            try:
                for m in json.loads(await task(s)):
                    measured[m["run_id"]] = m
            except Exception as e:  # noqa: BLE001 -- a lost shard is a result
                lost.append(f"shard {i}: {type(e).__name__}: {str(e)[:300]}")
            done["n"] += 1
            if done["n"] % 10 == 0 or done["n"] == len(shards):
                _log(f"{done['n']}/{len(shards)} shards, {len(measured)} runs back, {len(lost)} lost, "
                     f"{(time.time() - t0) / 60:.0f} min")

    await asyncio.gather(*(one(i, s) for i, s in enumerate(shards)))
    return measured, {"shards": len(shards), "lost": lost, "minutes": (time.time() - t0) / 60}


@private_env.task(report=False, produces_artifacts=True)
async def publish_private(f: flyte.io.File, name: str, description: str = "") -> flyte.io.File:
    """One file as an artifact (``paper.paper_publish``); only ``rt-private-*`` names."""
    if not name.startswith("rt-private-"):
        raise ValueError(f"H-2 publishes only rt-private-* artifacts, not {name!r}")
    return artifacts.new(f, artifacts.Metadata(name=name, kind="data", description=description or None))


def summary(rows: list[dict]) -> dict:
    """Counts only (what the driver may print): runs, usable runs per family and platform."""
    df = pd.DataFrame(rows)
    ok = df[df["ok"]]
    return {"rows": len(df), "usable": len(ok),
            "usable_by_family_platform": {f"{f}/{p}": int(n) for (f, p), n in
                                          ok.groupby(["family", "platform"]).size().items()},
            "errors": {str(k)[:100]: int(v) for k, v in
                       df[~df["ok"]]["error"].fillna("").str.slice(0, 100).value_counts().head(12).items()}
            if "error" in df else {}}


@private_env.task(report=False, timeout=flyte.Timeout(max_runtime=20 * 3600))
async def private_corpus(tasks_per_family: int = 0, publish: bool = True, tag: str = "") -> str:
    """Generate -> measure -> k8s-2 rows; publish ``rt-private-runs``, ``-measured``, ``-corpus``
    (``publish=False``: a pilot). Returns counts only, never a row."""
    runs = dataset.generate_runs(tasks_per_family or dataset.TASKS_PER_FAMILY)
    _log(f"{len(runs)} runs generated")
    measured, info = await measure_runs(runs)
    cpu_rows = dataset.measured_rows(runs, measured)
    rows = dataset.k8s_rows(cpu_rows)
    runs_f = await flyte.io.File.from_local(write_parquet(runs, "runs.parquet"))
    meas_f = await flyte.io.File.from_local(write_parquet(cpu_rows, "measured.parquet"))
    corpus_f = await flyte.io.File.from_local(write_parquet(rows, "corpus.parquet"))
    out = {"tag": tag, "measure": {**info, "lost": info["lost"][:20], "n_lost": len(info["lost"])},
           "cpu_ok": int(sum(bool(r["ok"]) for r in cpu_rows)), **summary(rows)}
    if publish:
        sfx = f"-{tag}" if tag else ""
        for f, name, desc in ((runs_f, "rt-private-runs", "H-2 private holdout: generated runs (code, inputs)"),
                              (meas_f, "rt-private-measured", "H-2 private holdout: RightSizeCPU big-1 measurements"),
                              (corpus_f, "rt-private-corpus", "H-2 private holdout: rows in the k8s-2 format")):
            await publish_private(f=f, name=name + sfx, description=desc)
    out["corpus_uri"] = corpus_f.path
    return json.dumps(out)


@private_env.task(report=False)
async def private_rows(measured: flyte.io.File) -> flyte.io.File:
    """Rebuild the k8s-2 rows from a measured file (no re-measurement)."""
    return await flyte.io.File.from_local(write_parquet(dataset.k8s_rows(await read_rows(measured)), "corpus.parquet"))
