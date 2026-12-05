"""The addendum's Flyte tasks: generate -> measure -> rows -> publish ``rt3-*``.

    measure_k8s3_pair_shard   pair pod (spot, 15 CPU / 24Gi, shm auto): two pinned slots of 7
                              cores, ``measure.measure_run`` (group kill, tree sampler, guard)
    measure_k8s3_t4_shard     one on-demand T4 (no spot T4 pool exists: CLAUDE.md)
    measure_k8s3_l40s_shard   one L40S: the runs that CUDA-OOMed the T4 (the only climb, r4 §2)
    k8s3_corpus               mode pilot | repeat | full (driver; on demand)
    k8s3_offset               the campaign offset: a stratified k8s-2 CPU sample re-measured here
    k8s3_rows                 rebuild the corpus rows from a measured file (no re-measurement)
    publish_k8s3              one file as an ``rt3-*`` artifact (``bench_private.publish_private``)

Modes (``k8s3_corpus``):

- ``pilot``: ``tasks_per_family`` (default 3) tasks of every active family, both runs; the pilot
  gates (``dataset.pilot_gates``). Never published.
- ``repeat``: the test-retest: ``n_repeat`` runs (stratified by family) measured twice, two
  independent shard sets (``rep`` 1 and 2 in the shard: different cache keys); same-cell share per
  family (gate: >= 90%). Never published.
- ``full``: the corpus. Needs the committed fold draw (``dataset.FOLD_SEED``); publishes
  ``rt3-runs``, ``rt3-measured``, ``rt3-corpus`` (``tag`` suffixes each name).

Nothing here is a factory station, and no existing artifact name is touched (the names are new,
so no partition schema is at stake). The measurement tasks have their own cache versions, a hash
of the sources that decide a measurement (``CACHE_SOURCES``), so a harness change re-measures and
nothing else does; k8s-2's corpus keys are not touched (no k8s-2 module is edited). Shards in
flight are capped at ``CONCURRENCY`` across CPU and GPU together (the project runs ~30 actions
at once), GPU shards also at ``GPU_CONCURRENCY``.
"""

from __future__ import annotations

import asyncio
import json
import os
import time

import flyte
import flyte.io
import pandas as pd
from flyte import artifacts

from ..bench.common import read_rows, shard, write_parquet
from ..bench.versioning import _hash
from . import dataset
from .envs import driver_env, l40s_env, pair_env, t4_env
from .measure import measure_gpu_run, measure_many, measure_run, slot_cpus

#: The sources a measurement's result depends on (besides its shard: code, inputs, seed).
CACHE_SOURCES = ("bench_k8s3/measure", "bench_k8s3/inputs", "bench_k8s3/envs", "bench/measure", "bench_cpu/measure",
                 "bench_gpu/measure")
MEASURE_CACHE = flyte.Cache(behavior="override", version_override=f"k8s3-measure-{_hash(*CACHE_SOURCES)}")
GPU_MEASURE_CACHE = flyte.Cache(behavior="override", version_override=f"k8s3-gpu-measure-{_hash(*CACHE_SOURCES)}")

#: Runs per shard and each shard's max_runtime: a spot reclaim that strands an attempt becomes a
#: retry (CLAUDE.md). Pair: 6 runs of <= 60 s budgets + prep, three per slot (H-2's numbers).
PAIR_SHARD, PAIR_MAX_RUNTIME_S = 6, 1800
#: T4: 6 runs of <= 90 s + model build (bench_gpu's pass 1); L40S: 4 (bench_gpu's ``l40s``).
T4_SHARD, T4_MAX_RUNTIME_S = 6, 2400
L40S_SHARD, L40S_MAX_RUNTIME_S = 4, 3600
CONCURRENCY = 26
GPU_CONCURRENCY = 10
#: Shard row keys. ``rep`` (repeat mode) only changes the cache key.
KEEP = ("run_id", "harness_code", "inputs_json", "seed")
DRIVER_MAX_RUNTIME_S = 20 * 3600


def _log(msg: str) -> None:
    print(msg, flush=True)


# ── measurement shards ──────────────────────────────────────────────────


def _measure_cpu_one(r: dict) -> dict:
    try:
        m = measure_run(r["harness_code"], json.loads(r["inputs_json"]), seed=int(r["seed"]), shared=True)
    except Exception as e:  # noqa: BLE001 -- a broken prep is a result, not a crash
        m = {"ok": False, "error": f"prep: {type(e).__name__}: {e}"[:500]}
    _log(f"{r['run_id']}: ok={m.get('ok')} ru={m.get('ru_maxrss_mib', 0):.0f} tree={m.get('tree_peak_mib', 0):.0f}MiB "
         f"({m.get('label_kind')}) cores={m.get('peak_cores', 0):.2f} wall={m.get('wall_s', 0):.0f}s "
         f"left={m.get('leftover_procs')} {str(m.get('error', ''))[:120]}")
    return {"run_id": r["run_id"], **{k: v for k, v in m.items() if k != "result"}}


def _slot(cpus: set[int], rows: list[dict]) -> list[dict]:
    os.sched_setaffinity(0, cpus)  # per thread, inherited by the prep child and the workload
    return [_measure_cpu_one(r) for r in rows]


@pair_env.task(retries=4, cache=MEASURE_CACHE, timeout=flyte.Timeout(max_runtime=PAIR_MAX_RUNTIME_S))
async def measure_k8s3_pair_shard(rows_json: str) -> str:
    """``bench_cpu.stations.measure_cpu_pair_shard`` with this package's harness."""
    rows = json.loads(rows_json)
    halves = await asyncio.gather(*(asyncio.to_thread(_slot, cpus, rows[i::2]) for i, cpus in enumerate(slot_cpus(2))))
    return json.dumps([m for h in halves for m in h])


def _measure_gpu_one(r: dict, gpus: list[int] | None = None) -> dict:
    try:
        m = measure_gpu_run(r["harness_code"], json.loads(r["inputs_json"]), seed=int(r["seed"]), gpus=gpus)
    except Exception as e:  # noqa: BLE001
        m = {"ok": False, "error": f"prep: {type(e).__name__}: {e}"[:500]}
    _log(f"{r['run_id']}: ok={m.get('ok')} oom={m.get('censored')} peak={m.get('peak_gpu_mib', 0):.0f}MiB "
         f"host={m.get('host_tree_peak_mib', 0):.0f}MiB wall={m.get('wall_s', 0):.0f}s on {m.get('device_name')} "
         f"{str(m.get('error', ''))[:120]}")
    return {"run_id": r["run_id"], **{k: v for k, v in m.items() if k != "result"}}


@t4_env.task(retries=2, cache=GPU_MEASURE_CACHE,
             timeout=flyte.Timeout(max_runtime=T4_MAX_RUNTIME_S, max_queued_time=2 * 3600))
async def measure_k8s3_t4_shard(rows_json: str) -> str:
    return json.dumps(measure_many(json.loads(rows_json), _measure_gpu_one, "per_gpu"))


@l40s_env.task(retries=1, cache=GPU_MEASURE_CACHE,
               timeout=flyte.Timeout(max_runtime=L40S_MAX_RUNTIME_S, max_queued_time=8 * 3600))
async def measure_k8s3_l40s_shard(rows_json: str) -> str:
    """Runs that CUDA-OOMed a T4, on one 48 GB L40S."""
    return json.dumps(measure_many(json.loads(rows_json), _measure_gpu_one, "per_gpu"))


# ── the driver's measurement loop ───────────────────────────────────────


class _Gate:
    """Shards in flight: ``CONCURRENCY`` overall, split into two independent pools, CPU
    (``CONCURRENCY - GPU_CONCURRENCY``) and GPU (``GPU_CONCURRENCY``). One shared FIFO gate let the
    1,350 pair shards, queued first, hold every slot: rt3-corpus-1 started no GPU shard in 8 h."""

    def __init__(self) -> None:
        self.cpu = asyncio.Semaphore(CONCURRENCY - GPU_CONCURRENCY)
        self.gpu = asyncio.Semaphore(GPU_CONCURRENCY)


async def _run_shards(name: str, shards: list[str], call, gate: _Gate, gpu: bool, measured: dict[str, dict]) -> list[str]:
    """Measure `shards`; returns the lost ones (every attempt failed): their runs stay unmeasured."""
    lost: list[str] = []
    done = {"n": 0}
    t0 = time.time()

    async def one(s: str) -> None:
        async with gate.gpu if gpu else gate.cpu:
            try:
                for m in json.loads(await call(s)):
                    measured[m["run_id"]] = m
            except Exception as e:  # noqa: BLE001 -- a lost shard is a result
                lost.append(s)
                _log(f"{name} shard lost: {type(e).__name__}: {str(e)[:300]}")
        done["n"] += 1
        if done["n"] % 10 == 0 or done["n"] == len(shards):
            _log(f"{name}: {done['n']}/{len(shards)} shards, {len(lost)} lost, {(time.time() - t0) / 60:.0f} min")

    await asyncio.gather(*(one(s) for s in shards))
    return lost


class _Null:
    async def __aenter__(self):
        return None

    async def __aexit__(self, *a):
        return False


_NULL = _Null()


def _keep(rows: list[dict]) -> tuple[str, ...]:
    return KEEP + (("rep",) if rows and "rep" in rows[0] else ())


async def measure_runs(rows: list[dict], gate: _Gate | None = None) -> tuple[dict[str, dict], dict]:
    """CPU runs on pair pods; GPU runs on a T4, then the T4's CUDA OOMs on an L40S (a run whose
    L40S shard is lost keeps its T4 OOM: censored, excluded)."""
    gate = gate or _Gate()
    cpu = [r for r in rows if not r.get("gpu")]
    gpu = [r for r in rows if r.get("gpu")]
    measured: dict[str, dict] = {}
    t0 = time.time()
    keep = _keep(rows)

    async def gpu_path() -> dict[str, int]:
        lost_t4 = await _run_shards("t4", shard(gpu, keep, T4_SHARD), measure_k8s3_t4_shard, gate, True, measured)
        oomed = [r for r in gpu if (measured.get(r["run_id"]) or {}).get("censored")]
        if not oomed:
            return {"t4_lost": len(lost_t4), "climbed": 0, "l40s_lost": 0}
        _log(f"l40s: {len(oomed)} runs that CUDA-OOMed a T4")
        sub: dict[str, dict] = {}
        lost_l40s = await _run_shards("l40s", shard(oomed, keep, L40S_SHARD), measure_k8s3_l40s_shard, gate, True, sub)
        for k, m in sub.items():
            measured[k] = {**m, "climbed": True}
        return {"t4_lost": len(lost_t4), "climbed": len(oomed), "l40s_lost": len(lost_l40s)}

    cpu_lost, g = await asyncio.gather(_run_shards("pair", shard(cpu, keep, PAIR_SHARD), measure_k8s3_pair_shard, gate, False, measured),
                                       gpu_path())
    return measured, {"cpu_runs": len(cpu), "gpu_runs": len(gpu), "pair_shards_lost": len(cpu_lost), **g,
                      "minutes": round((time.time() - t0) / 60, 1)}


# ── tasks ───────────────────────────────────────────────────────────────


@driver_env.task(report=False, produces_artifacts=True)
async def publish_k8s3(f: flyte.io.File, name: str, description: str = "") -> flyte.io.File:
    """One file as an artifact (``paper.paper_publish``); only ``rt3-*`` names."""
    if not name.startswith("rt3-"):
        raise ValueError(f"k8s-3 publishes only rt3-* artifacts, not {name!r}")
    return artifacts.new(f, artifacts.Metadata(name=name, kind="data", description=description or None))


async def _file(rows: list[dict], name: str) -> flyte.io.File:
    return await flyte.io.File.from_local(write_parquet(rows, name))


MODES = ("pilot", "repeat", "full")


@driver_env.task(report=False, timeout=flyte.Timeout(max_runtime=DRIVER_MAX_RUNTIME_S))
async def k8s3_corpus(mode: str = "pilot", tasks_per_family: int = 0, n_repeat: int = 300, families: str = "",
                      publish: bool = True, tag: str = "") -> str:
    """Generate -> measure -> rows (see the module docstring for the modes). `families`: a comma
    list to restrict to (a reserve's pilot); empty = the active families. Returns a JSON summary
    (counts and gates, never a row) with the files' URIs."""
    if mode not in MODES:
        raise ValueError(f"mode {mode!r} not in {MODES}")
    fams = [f for f in families.split(",") if f] or None
    fold_of = dataset.folds() if mode == "full" else {}
    n_tasks = tasks_per_family or (3 if mode == "pilot" else dataset.TASKS_PER_FAMILY)
    runs = dataset.generate_runs(n_tasks if mode != "repeat" else max(n_tasks, 10), families=fams)
    out: dict = {"mode": mode, "tag": tag}
    _log(f"{len(runs)} runs generated ({mode})")
    if mode == "repeat":
        sample = dataset.sample_runs(runs, n_repeat)
        gate = _Gate()  # both passes share the cap
        (ma, ia), (mb, ib) = await asyncio.gather(measure_runs([{**r, "rep": 1} for r in sample], gate),
                                                  measure_runs([{**r, "rep": 2} for r in sample], gate))
        a, b = dataset.measured_rows(sample, ma), dataset.measured_rows(sample, mb)
        out.update(retest=dataset.retest_summary(a, b), measure={"a": ia, "b": ib}, counts=dataset.counts(a + b))
        out["measured_uri"] = (await _file([{**r, "rep": 1} for r in a] + [{**r, "rep": 2} for r in b],
                                           "retest.parquet")).path
        return json.dumps(out)
    measured, info = await measure_runs(runs)
    rows = dataset.measured_rows(runs, measured)
    out.update(measure=info, counts=dataset.counts(rows))
    meas_f = await _file(rows, "measured.parquet")
    out["measured_uri"] = meas_f.path
    if mode == "pilot":
        out["gates"] = dataset.pilot_gates(rows)
        return json.dumps(out)
    corpus = dataset.k8s_rows(rows, fold_of)
    runs_f, corpus_f = await _file(runs, "runs.parquet"), await _file(corpus, "corpus.parquet")
    out.update(corpus_uri=corpus_f.path, folds=fold_of, corpus_rows=len(corpus),
               usable=int(sum(bool(r["ok"]) for r in corpus)))
    if publish:
        sfx = f"-{tag}" if tag else ""
        for f, name, desc in ((runs_f, "rt3-runs", "k8s-3 addendum: generated runs (code, inputs, split)"),
                              (meas_f, "rt3-measured", "k8s-3 addendum: measurements (pair harness v3, T4/L40S)"),
                              (corpus_f, "rt3-corpus", "k8s-3 addendum: rows in the k8s-2 format, with folds")):
            await publish_k8s3(f=f, name=name + sfx, description=desc)
    return json.dumps(out)


@driver_env.task(report=False, timeout=flyte.Timeout(max_runtime=8 * 3600))
async def k8s3_offset(k8s2_cpu: flyte.io.File, n: int = 550, tag: str = "") -> str:
    """The campaign offset: ~`n` stratified usable runs of the k8s-2 CPU corpus (RightSizeCPU
    big-1, ``rt-cpubench-corpus``) re-measured with this harness; the stored label vs the new one
    per run (analysis only, never training). Returns the summary and the pairs file's URI."""
    stored = dataset.offset_sample(await read_rows(k8s2_cpu), n)
    _log(f"{len(stored)} k8s-2 runs sampled")
    measured, info = await measure_runs([{**r, "gpu": False, "rep": f"offset{tag}"} for r in stored])
    pairs = dataset.offset_pairs(stored, measured)
    f = await _file(pairs, "offset.parquet")
    return json.dumps({"mode": "offset", "tag": tag, "measure": info, "offset": dataset.offset_summary(pairs),
                       "pairs_uri": f.path})


@driver_env.task(report=False)
async def k8s3_rows(measured: flyte.io.File, with_folds: bool = True) -> flyte.io.File:
    """Rebuild the corpus rows from a measured file (no re-measurement)."""
    rows = await read_rows(measured)
    return await _file(dataset.k8s_rows(rows, dataset.folds() if with_folds else {}), "corpus.parquet")


def frame_summary(rows: list[dict]) -> dict:
    """Usable rows by family and platform (a quick look at a corpus)."""
    df = pd.DataFrame(rows)
    ok = df[df["ok"]]
    return {f"{f}/{p}": int(n) for (f, p), n in ok.groupby(["family", "platform"]).size().items()}


__all__ = ["CACHE_SOURCES", "CONCURRENCY", "MODES", "k8s3_corpus", "k8s3_offset", "k8s3_rows", "measure_k8s3_l40s_shard",
           "measure_k8s3_pair_shard", "measure_k8s3_t4_shard", "measure_runs", "publish_k8s3"]
