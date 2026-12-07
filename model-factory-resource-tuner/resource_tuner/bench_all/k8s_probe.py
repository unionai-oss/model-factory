"""In-cluster probes behind the Kubernetes twin's accounting (``k8s``, round 22).

Two questions, each answered by measurement on demo.hosted pods:

1. **What does staging cost?** (``staging_probe``) For inputs of 64 MiB to
   4 GiB uploaded to the cluster's object store: the resident memory boto3
   adds to a job (import, client, ``download_file``; peak during the
   transfer and what stays after it), the transfer's throughput and cores,
   and how much of a file written to a memory-backed volume the container's
   memory cgroup is charged (``memory.stat`` shmem). These set the
   constants in ``k8s``.
2. **Does the twin's label hold for real workloads?** (``validate``) A
   stratified sample of RightSizeMem and RightSizeCPU runs, each run twice
   in one pod: as the Flyte bench measured it (the harness, the control),
   and as its K8s twin -- the rendered ``job.py`` staging its inputs from
   the object store, with the init-container stagings done by a separate
   process, as an init container is. The twin's memory is read where the
   kernel charges it: the job's own ``ru_maxrss`` plus the tmpfs pages
   (cgroup ``shmem``) while it runs. Agreement with ``k8s.twin``'s label,
   by ladder cell, is the result.

The memory-backed volume is the pod's ``/dev/shm`` (``Resources(shm=...)``
mounts an ``emptyDir {medium: Memory}`` there), the same kind of volume the
twins' manifests declare.
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import flyte
import flyte.io
import numpy as np

from ..bench import workloads as mem_w
from ..bench.common import read_rows
from ..bench.grid import LABEL_HEADROOM, mem_index_covering
from ..bench.llm_arms import TrainConfig
from ..bench.measure import _base_env, _maxrss_mib, prepare_inputs
from ..bench_cpu import workloads as cpu_w
from ..bench_gpu import workloads as gpu_w
from ..shared.reporting import Reporter
from . import dataset, grid, k8s, policy, scoring
from .envs import allbench_train_env, k8s_probe_env
from .paper import _arm_tables

TMPFS = "/dev/shm"
CG = "/sys/fs/cgroup"


# ── cgroup reads ────────────────────────────────────────────────────────


def cgroup_version() -> int:
    return 2 if os.path.exists(f"{CG}/memory.stat") and os.path.exists(f"{CG}/cgroup.controllers") else 1


def mem_stat() -> dict[str, int]:
    """This container's memory cgroup counters (bytes): anon, shmem, file, current."""
    path = f"{CG}/memory.stat" if cgroup_version() == 2 else f"{CG}/memory/memory.stat"
    out: dict[str, int] = {}
    with open(path) as f:
        for line in f:
            k, v = line.split()
            out[k] = int(v)
    cur = f"{CG}/memory.current" if cgroup_version() == 2 else f"{CG}/memory/memory.usage_in_bytes"
    with open(cur) as f:
        out["current"] = int(f.read().strip())
    if "anon" not in out and "rss" in out:  # cgroup v1 names
        out["anon"] = out["rss"]
    if "file" not in out and "cache" in out:
        out["file"] = out["cache"]
    return out


class Sampler:
    """Samples the cgroup's anon + shmem every 20 ms while a child runs."""

    def __init__(self):
        self.peak = {"anon": 0, "shmem": 0, "anon_shmem": 0}
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            s = mem_stat()
            a, sh = s.get("anon", 0), s.get("shmem", 0)
            self.peak["anon"] = max(self.peak["anon"], a)
            self.peak["shmem"] = max(self.peak["shmem"], sh)
            self.peak["anon_shmem"] = max(self.peak["anon_shmem"], a + sh)
            time.sleep(0.02)

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=2)


#: Prepended to every measured child: at exit it writes its own VmHWM. A
#: child's ``ru_maxrss`` from ``wait4`` is not its own peak -- at ``exec`` the
#: kernel folds the *parent's* high-water mark into the child's
#: (``setmax_mm_hiwater_rss`` on the old mm), so a child of a 400 MiB parent
#: reports >= 400 MiB however little it used (rt-k8sprobe-1: 228-490 MiB
#: ru_maxrss for children whose own VmHWM was 74-80 MiB).
_SELF_HWM = r"""
import atexit as _ae, os as _os
def _rsk_dump():
    p = _os.environ.get("RSK_HWM_FILE")
    if p:
        with open(p, "w") as f:
            f.write(" ".join(l.split()[1] for l in open("/proc/self/status") if l.startswith("VmHWM:")))
_ae.register(_rsk_dump)
"""


def _run_child(argv: list[str], env: dict | None = None) -> dict:
    """Run `python argv...` and measure it three ways: its own VmHWM (at exit),
    ``ru_maxrss`` from ``wait4`` (inherits the parent's peak, kept to measure
    that), and the container cgroup's anon + shmem peak over the run."""
    hwm_file = tempfile.mktemp(prefix="rsk-hwm-")
    env = {**(env or _base_env(1)), "RSK_HWM_FILE": hwm_file}
    with tempfile.TemporaryFile("w+") as out, tempfile.TemporaryFile("w+") as err:
        base = mem_stat()
        with Sampler() as smp:
            t0 = time.monotonic()
            proc = subprocess.Popen([sys.executable, *argv], stdout=out, stderr=err, env=env)
            _, status, ru = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)  # reaped by wait4
            wall = time.monotonic() - t0
        out.seek(0), err.seek(0)
        own = 0.0
        if os.path.exists(hwm_file):
            with open(hwm_file) as f:
                own = float(f.read().strip() or 0) / 1024
            os.remove(hwm_file)
        return {"rc": proc.returncode, "maxrss_mib": _maxrss_mib(ru), "own_hwm_mib": own,
                "cg_anon_mib": (smp.peak["anon"] - base.get("anon", 0)) / 2**20,
                "cg_peak_mib": (smp.peak["anon_shmem"] - base.get("anon", 0) - base.get("shmem", 0)) / 2**20,
                "cg_shmem_peak_mib": smp.peak["shmem"] / 2**20, "cpu_s": ru.ru_utime + ru.ru_stime,
                "wall_s": wall, "stdout": out.read()[-4000:], "stderr": err.read()[-2000:]}


def _self_hwm_mib() -> float:
    with open("/proc/self/status") as f:
        return next(float(ln.split()[1]) / 1024 for ln in f if ln.startswith("VmHWM:"))


_DOWNLOAD = r"""
import json, os, sys, time, gc
def vm(k):
    for line in open("/proc/self/status"):
        if line.startswith(k):
            return int(line.split()[1]) / 1024
t0 = time.monotonic()
base = vm("VmRSS:")
import boto3
s3 = boto3.client("s3")
t_import = time.monotonic() - t0
client = vm("VmRSS:")
bucket, key = sys.argv[1].removeprefix("s3://").split("/", 1)
t1 = time.monotonic()
s3.download_file(bucket, key, sys.argv[2])
t_dl = time.monotonic() - t1
gc.collect()
print(json.dumps({"base_rss": base, "client_rss": client, "after_rss": vm("VmRSS:"), "hwm": vm("VmHWM:"),
                  "t_import": t_import, "t_download": t_dl, "boto3": boto3.__version__}))
"""


def _write_random(path: str, mib: int) -> None:
    rng = np.random.default_rng(mib)
    with open(path, "wb") as f:
        f.writelines(rng.integers(0, 256, 16 * 2**20, dtype=np.uint8).tobytes() for _ in range(mib // 16))


@k8s_probe_env.task(report=True)
async def staging_probe(sizes_mib: list[int] | None = None, repeats: int = 2) -> str:
    """boto3's footprint, transfer throughput and cores, and tmpfs charging (question 1)."""
    sizes_mib = sizes_mib or [64, 512, 2048, 4096]
    out = {"cgroup": cgroup_version(), "cpu_count": os.cpu_count(), "runs": []}
    out["python_pass"] = _run_child(["-c", "pass"])["maxrss_mib"]
    out["python_boto3_client"] = _run_child(["-c", "import boto3; boto3.client('s3')"])["maxrss_mib"]
    work = tempfile.mkdtemp(prefix="k8sprobe-")
    for mib in sizes_mib:
        src = os.path.join(work, f"blob-{mib}.bin")
        _write_random(src, mib)
        uri = (await flyte.io.File.from_local(src)).path
        os.remove(src)
        for rep in range(repeats):
            for where in ("disk", "tmpfs"):
                dest = os.path.join(TMPFS if where == "tmpfs" else work, f"dl-{mib}-{rep}.bin")
                before = mem_stat()
                r = _run_child(["-c", _SELF_HWM + _DOWNLOAD, uri, dest])
                after = mem_stat()
                info = json.loads(r["stdout"].strip().splitlines()[-1]) if r["rc"] == 0 else {"error": r["stderr"]}
                size = os.path.getsize(dest) if os.path.exists(dest) else 0
                if os.path.exists(dest):
                    os.remove(dest)
                freed = mem_stat()
                out["runs"].append({
                    "mib": mib, "rep": rep, "where": where, "uri": uri, **info,
                    "child_maxrss_mib": r["maxrss_mib"], "child_own_hwm_mib": r["own_hwm_mib"],
                    "child_cg_anon_mib": r["cg_anon_mib"], "child_cpu_s": r["cpu_s"], "child_wall_s": r["wall_s"],
                    "cores_during_download": r["cpu_s"] / max(info.get("t_download", r["wall_s"]), 1e-6),
                    "MBps": size / 1e6 / max(info.get("t_download", 1e-6), 1e-6),
                    "shmem_delta_mib": (after["shmem"] - before["shmem"]) / 2**20,
                    "shmem_freed_mib": (after["shmem"] - freed["shmem"]) / 2**20,
                    "current_delta_mib": (after["current"] - before["current"]) / 2**20,
                    "peak_anon_shmem_delta_mib": r["cg_peak_mib"],
                    "file_bytes": size,
                })
                print(json.dumps(out["runs"][-1]), flush=True)
    rep = Reporter("K8s twin: staging probe", f"cgroup v{out['cgroup']}, {out['cpu_count']} CPUs")
    rep.kv({"python -c pass (MiB)": f"{out['python_pass']:.1f}",
            "import boto3 + client (MiB)": f"{out['python_boto3_client']:.1f}"})
    rep.table(["MiB", "where", "after RSS", "HWM", "MB/s", "cores", "shmem delta", "peak anon+shmem delta"],
              [[str(x["mib"]), x["where"], f"{x.get('after_rss', 0):.0f}", f"{x.get('hwm', 0):.0f}", f"{x['MBps']:.0f}",
                f"{x['cores_during_download']:.2f}", f"{x['shmem_delta_mib']:.0f}", f"{x['peak_anon_shmem_delta_mib']:.0f}"]
               for x in out["runs"]])
    await rep.flush()
    return json.dumps(out)


# ── question 2: real workloads, Flyte control vs K8s twin ───────────────

_INIT = r"""
import sys, boto3
s3 = boto3.client("s3")
for uri, path in zip(sys.argv[1::2], sys.argv[2::2]):
    bucket, key = uri.removeprefix("s3://").split("/", 1)
    s3.download_file(bucket, key, path)
"""

#: The Flyte bench's measured child, as ``bench.measure._CHILD`` runs it.
_CONTROL = _SELF_HWM + r"""
import json, sys
spec = json.loads(sys.argv[1])
ns = {}
exec(compile(open(spec["harness"]).read(), "workload", "exec"), ns)
ns["main"](*spec["paths"])
"""

#: The twin runs as ``python job.py args``, the hook prepended to the file itself
#: (rt-k8sval-2 ran it through runpy, which broke process pools: a worker cannot
#: unpickle a function defined in a runpy module).


def _job_source(module: str, stage: str) -> str:
    """The rendered job.py, its /data volume pointed at this pod's staging dir,
    and the upload skipped (the twin's bucket is fictional)."""
    src = module.replace('"/data', f'"{stage}')
    return src.replace("    s3.upload_file(", "    pass  # s3.upload_file(")


def validate_one(row: dict, staging: str, uris: dict[str, str], paths: list[str], sizes: dict[str, int],
                 work: Path) -> dict:
    """Control (the harness on local files, as the Flyte bench measured it), then
    the twin: its ``job.py`` staging the same files from the object store."""
    inputs = json.loads(row["inputs_json"])
    harness = work / "workload.py"
    harness.write_text(row["harness_code"])
    parent_hwm = _self_hwm_mib()
    control = _run_child(["-c", _CONTROL, json.dumps({"harness": str(harness), "paths": paths})])
    for p in paths:
        os.remove(p)
    stage = TMPFS if k8s.is_tmpfs(staging) else str(work / "data")
    os.makedirs(stage, exist_ok=True)
    job = work / "job.py"
    job.write_text(_SELF_HWM + _job_source(k8s.module_code(row["task_code"], inputs, staging), stage))
    staged = [os.path.join(stage, k8s._file_name(s)) for s in inputs]
    env = {**_base_env(1), "OUTPUT_URI": "s3://unused/out/"}
    shmem0 = mem_stat().get("shmem", 0)
    if not k8s.is_boto3(staging):  # the init container: another process, done before the job starts
        init = _run_child(["-c", _INIT, *[x for s, p in zip(inputs, staged) for x in (uris[s["name"]], p)]])
        if init["rc"] != 0:
            return {"run_id": row["run_id"], "staging": staging, "ok": False, "error": "init: " + init["stderr"][-300:]}
        args = staged
    else:
        env.update({k8s._env_name(s): uris[s["name"]] for s in inputs})
        args = []
    pre = mem_stat().get("shmem", 0) - shmem0  # what the init container left on the tmpfs
    job_run = _run_child([str(job), *args], env=env)
    for p in staged:
        if os.path.exists(p):
            os.remove(p)
    tmpfs_mib = max(job_run["cg_shmem_peak_mib"] - shmem0 / 2**20, 0.0) if k8s.is_tmpfs(staging) else 0.0
    # two instruments, each compared like for like:
    #   rss: own VmHWM (what ru_maxrss would be without the parent's) + the tmpfs pages
    #   cgroup: the container's anon (+ shmem) delta, all processes, as the kernel charges it
    pred_rss = k8s.container_peak_mib(control["own_hwm_mib"], sizes, staging)
    meas_rss = job_run["own_hwm_mib"] + tmpfs_mib
    pred_cg = (control["cg_anon_mib"] + (k8s.BOTO3_CG_MIB if k8s.is_boto3(staging) else 0.0)
               + (k8s.staged_bytes(sizes) / 2**20 if k8s.is_tmpfs(staging) else 0.0))
    meas_cg = job_run["cg_peak_mib"] + pre / 2**20
    return {
        "run_id": row["run_id"], "family": row["family"], "staging": staging,
        "ok": job_run["rc"] == 0 and control["rc"] == 0,
        "error": (job_run["stderr"] if job_run["rc"] else control["stderr"] if control["rc"] else "")[-300:],
        "input_mib": sum(sizes.values()) / 2**20, "parent_hwm_mib": parent_hwm,
        "corpus_peak_mib": float(row["peak_rss_mib"]),
        "control_own_hwm_mib": control["own_hwm_mib"], "control_maxrss_mib": control["maxrss_mib"],
        "control_cg_mib": control["cg_anon_mib"],
        "job_own_hwm_mib": job_run["own_hwm_mib"], "job_maxrss_mib": job_run["maxrss_mib"],
        "job_cg_mib": meas_cg, "tmpfs_mib": tmpfs_mib,
        "pred_rss_mib": pred_rss, "meas_rss_mib": meas_rss, "pred_cg_mib": pred_cg, "meas_cg_mib": meas_cg,
        "cell_pred": mem_index_covering(pred_rss * LABEL_HEADROOM),
        "cell_meas": mem_index_covering(meas_rss * LABEL_HEADROOM),
        "cell_corpus": mem_index_covering(k8s.twin_need_mib(_flyte_need(float(row["peak_rss_mib"])), sizes, staging)),
        "job_wall_s": job_run["wall_s"], "job_cpu_s": job_run["cpu_s"],
        "control_wall_s": control["wall_s"], "control_cpu_s": control["cpu_s"],
    }


def _flyte_need(peak_rss_mib: float) -> float:
    """The corpus's Flyte need as ``bench_all.dataset`` labels it: the measured 70 MiB runtime
    (``k8s.flyte_need_mib``). Through round 24 this added the single-axis bench's 180 MiB and
    preferred RightSizeMem's ``required_mib`` (also 180), so the probe's label sat above the
    corpus's (round 25, F-1)."""
    return k8s.flyte_need_mib(peak_rss_mib)


@k8s_probe_env.task(retries=1)
async def validate_shard(rows_json: str) -> str:
    """Each (row, staging) of the shard: upload its inputs, then control and twin (``validate_one``)."""
    out = []
    for item in json.loads(rows_json):
        row, staging = item["row"], item["staging"]
        with tempfile.TemporaryDirectory(prefix="k8sval-") as d:
            work = Path(d)
            inputs = json.loads(row["inputs_json"])
            try:
                paths, sizes = prepare_inputs(inputs, work, int(row["seed"]))
                uris = {s["name"]: (await flyte.io.File.from_local(p)).path for s, p in zip(inputs, paths)}
                res = await asyncio.to_thread(validate_one, row, staging, uris, paths, sizes, work)
            except Exception as e:  # noqa: BLE001 -- one bad run must not sink the shard
                res = {"run_id": row["run_id"], "staging": staging, "ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
        print(json.dumps(res), flush=True)
        out.append(res)
    return json.dumps(out)


def sample_rows(rows: list[dict], n: int, max_need_mib: float, max_input_mib: float, seed: int = 0) -> list[dict]:
    """Usable runs, family-stratified, small enough for one probe pod (tmpfs included)."""
    ok = [r for r in rows if r.get("ok") and not r.get("censored") and float(r.get("peak_rss_mib") or 0) > 0
          and float(r["peak_rss_mib"]) + 200 < max_need_mib
          and sum(json.loads(r.get("input_bytes_json") or "{}").values()) / 2**20 < max_input_mib]
    by_fam: dict[str, list[dict]] = {}
    for r in sorted(ok, key=lambda r: r["run_id"]):
        by_fam.setdefault(r["family"], []).append(r)
    rng = random.Random(seed)
    per = max(1, n // max(1, len(by_fam)))
    out = []
    for fam in sorted(by_fam):
        out += rng.sample(by_fam[fam], min(per, len(by_fam[fam])))
    return out


_KEEP = ("run_id", "family", "task_code", "harness_code", "inputs_json", "input_bytes_json", "seed", "peak_rss_mib",
         "required_mib")


@k8s_probe_env.task(report=True)
async def validate(mem: flyte.io.File, cpu: flyte.io.File, n_per_source: int = 96, shard_size: int = 8) -> str:
    """Question 2 over a stratified sample of both CPU-side corpora; every staging equally often."""
    picked = []
    for name, f in (("mem", mem), ("cpu", cpu)):
        rows = await read_rows(f)
        picked += [{**{k: r.get(k) for k in _KEEP}, "run_id": f"{name}:{r['run_id']}"}
                   for r in sample_rows(rows, n_per_source, max_need_mib=8192, max_input_mib=3072)]
    items = [{"row": r, "staging": k8s.STAGINGS[i % len(k8s.STAGINGS)]} for i, r in enumerate(picked)]
    shards = [items[i: i + shard_size] for i in range(0, len(items), shard_size)]
    results = []
    for chunk in await asyncio.gather(*(validate_shard(json.dumps(s, default=str)) for s in shards)):
        results += json.loads(chunk)
    good = [x for x in results if x.get("ok")]
    rep = Reporter("K8s twin: validation", f"{len(good)} of {len(results)} runs measured as control + twin")
    for st in k8s.STAGINGS:
        sub = [x for x in good if x["staging"] == st]
        if not sub:
            continue
        rss = np.array([x["meas_rss_mib"] / max(x["pred_rss_mib"], 1e-6) for x in sub])
        cg = np.array([x["meas_cg_mib"] / max(x["pred_cg_mib"], 1e-6) for x in sub])
        rep.kv({st: f"n={len(sub)}; measured/predicted, own RSS: median {np.median(rss):.3f} "
                    f"(p10 {np.percentile(rss, 10):.3f}, p90 {np.percentile(rss, 90):.3f}); cgroup: median "
                    f"{np.median(cg):.3f} (p10 {np.percentile(cg, 10):.3f}, p90 {np.percentile(cg, 90):.3f}); "
                    f"same cell {np.mean([x['cell_meas'] == x['cell_pred'] for x in sub]):.1%}, within one "
                    f"{np.mean([abs(x['cell_meas'] - x['cell_pred']) <= 1 for x in sub]):.1%}"})
    infl = np.array([x["corpus_peak_mib"] / max(x["control_own_hwm_mib"], 1e-6) for x in good])
    if len(infl):
        rep.kv({"corpus peak / re-measured own peak": f"median {np.median(infl):.3f} (p10 {np.percentile(infl, 10):.3f}, "
                                                      f"p90 {np.percentile(infl, 90):.3f})"})
    await rep.flush()
    return json.dumps(results)


# ── trainer throughput on the L4 at the K8s context length ──────────────


def synthetic_rows(n: int, seed: int = 0) -> list[dict]:
    """Prompt-shaped rows (Flyte and twin) from the workload generators, with
    random labels: what a training step costs, not what it learns."""
    rng = random.Random(seed)
    rows: list[dict] = []
    gens = (("mem", mem_w), ("cpu", cpu_w), ("gpu", gpu_w))
    while len(rows) < n:
        src, mod = gens[len(rows) // 2 % 3]
        t = mod.make_task(rng.choice(sorted(mod.FAMILIES)), rng.randint(0, 2**31), n_runs=2)
        ins = t.run_inputs(1)
        sizes = {x["name"]: rng.randint(10**6, 2 * 10**9) for x in ins}
        hist = [{"inputs_desc": mem_w.describe_inputs(t.run_inputs(0), sizes), "input_bytes": sizes, "wall_s": 30.0,
                 **({"peak_gpu_mib": 9000.0, "mean_util": 80.0} if src == "gpu" else
                    {"peak_mem_mib": 900.0, "peak_cores": 1.2, "mean_cores": 1.0})}]
        r = {"run_id": f"{src}:{t.task_id}-r1", "task_id": f"{src}:{t.task_id}", "source": src, "run_idx": 1,
             "split": "train", "task_code": mem_w.render_task(t), "inputs_json": json.dumps(ins),
             "input_bytes_json": json.dumps(sizes), "inputs_desc": mem_w.describe_inputs(ins, sizes),
             "history_json": json.dumps(hist), "wall_s": 30.0, "need_mib": 1500.0, "need_cores": 1.0,
             "mean_cores": 1.0, "t_peak_frac": 0.5, "cpu_series_json": "[]", "platform": "flyte", "manifest": "",
             "label_mem": rng.randrange(grid.N_MEM) if src != "gpu" else -1,
             "label_cpu": rng.randrange(grid.N_CPU) if src != "gpu" else -1,
             "label_gpu": rng.randrange(1, grid.N_GPU) if src == "gpu" else 0}
        tw = k8s.twin(r)
        tw.update(label_mem=r["label_mem"], label_cpu=r["label_cpu"], label_gpu=r["label_gpu"])
        rows += [r, tw]
    return rows[:n]


@allbench_train_env.task(report=True)
async def train_timing(n_rows: int = 480, max_len: int = 3072) -> str:
    """Seconds per training sample and per scored row for the decision model on this GPU."""
    import torch

    rows = synthetic_rows(n_rows)
    cfg = TrainConfig(model_name="Qwen/Qwen3-1.7B", epochs=1, head="pointer", bench="all", max_len=max_len)
    t0 = time.time()
    tok, model, head, hist = policy.train_supervised(rows, cfg)
    train_s = time.time() - t0
    t1 = time.time()
    policy.logits(tok, model, head, rows, cfg)
    score_s = time.time() - t1
    out = {"gpu": torch.cuda.get_device_name(0), "n": len(rows), "max_len": max_len, "train_s": train_s,
           "s_per_train_sample": train_s / len(rows), "s_per_scored_row": score_s / len(rows),
           "max_mem_gib": torch.cuda.max_memory_allocated() / 2**30, "loss": hist}
    rep = Reporter("Decision-model throughput", out["gpu"])
    rep.kv({k: str(v)[:120] for k, v in out.items()})
    await rep.flush()
    return json.dumps(out)


# ── question 3 (after review): the twin in real pods ────────────────────

from . import pod_probe  # noqa: E402


def job_template(image: str, row: dict, staging: str, uris: dict[str, str], limit_mib: int,
                 init_limit_mib: int = 256) -> flyte.PodTemplate:
    """The twin's pod as its manifest declares it (``k8s.manifest``), plus Flyte's
    waiting primary: the init container (256Mi, the manifest's) for the init
    stagings, the emptyDir with or without ``medium: Memory``, and the job in a
    container of its own whose limit is ``limit_mib``."""
    from kubernetes.client import (V1Container, V1EmptyDirVolumeSource, V1EnvVar, V1PodSpec, V1ResourceRequirements,
                                   V1Volume, V1VolumeMount)

    inputs = json.loads(row["inputs_json"])
    mount = [V1VolumeMount(name="data", mount_path="/data")]
    src = k8s.module_code(row["task_code"], inputs, staging).replace("    s3.upload_file(", "    pass  # s3.upload_file(")
    env = [V1EnvVar(name=v, value="1") for v in k8s.THREAD_ENV] + [
        V1EnvVar(name="OUTPUT_URI", value="s3://unused/out/"), V1EnvVar(name="JOB_SRC", value=src),
        V1EnvVar(name="WRAP_SRC", value=pod_probe.WRAP)]
    files = [f"/data/{k8s._file_name(s)}" for s in inputs]
    init = []
    if k8s.is_boto3(staging):
        env += [V1EnvVar(name=k8s._env_name(s), value=uris[s["name"]]) for s in inputs]
        args: list[str] = []
    else:
        args = files
        init = [V1Container(name="stage-inputs", image=image, volume_mounts=mount,
                            command=["python", "-c", pod_probe.INIT, *[x for s, f in zip(inputs, files)
                                                                       for x in (uris[s["name"]], f)]],
                            resources=V1ResourceRequirements(requests={"cpu": "500m", "memory": "256Mi"},
                                                             limits={"cpu": "500m", "memory": f"{init_limit_mib}Mi"}))]
    job = V1Container(name="main", image=image, volume_mounts=mount, env=env,
                      command=["python", "-c", pod_probe.BOOT, *args],
                      resources=V1ResourceRequirements(requests={"cpu": "2", "memory": f"{limit_mib}Mi"},
                                                       limits={"cpu": "2", "memory": f"{limit_mib}Mi"}))
    vol = V1Volume(name="data", empty_dir=V1EmptyDirVolumeSource(medium="Memory") if k8s.is_tmpfs(staging)
                   else V1EmptyDirVolumeSource())
    spec = V1PodSpec(containers=[V1Container(name="primary", volume_mounts=mount), job], init_containers=init or None,
                     volumes=[vol])
    return flyte.PodTemplate(pod_spec=spec, primary_container_name="primary")


@k8s_probe_env.task(retries=1)
async def upload_inputs(rows_json: str) -> str:
    """Write each row's inputs (``bench.measure.prepare_inputs``) and upload them: run_id -> {uris, sizes}."""
    out = {}
    for row in json.loads(rows_json):
        with tempfile.TemporaryDirectory(prefix="k8spod-") as d:
            inputs = json.loads(row["inputs_json"])
            paths, sizes = prepare_inputs(inputs, Path(d), int(row["seed"]))
            uris = {s["name"]: (await flyte.io.File.from_local(p)).path for s, p in zip(inputs, paths)}
        out[row["run_id"]] = {"uris": uris, "sizes": sizes}
    return json.dumps(out)


def _twin_label_mib(row: dict, sizes: dict[str, int], staging: str) -> float:
    return k8s.twin_need_mib(_flyte_need(float(row["peak_rss_mib"])), sizes, staging)


def label_and_below_mib(row: dict, sizes: dict[str, int], staging: str) -> tuple[int, int | None]:
    """The twin's label limit and the limit one cell below it, MiB; ``None`` below the
    bottom cell (round 25, F-2: a "below" pod at cell 0 re-ran the label, and counted as
    surviving one cell below)."""
    cell = grid.mem_cell(_twin_label_mib(row, sizes, staging))
    return grid.MEMORY_GRID_MIB[cell], (grid.MEMORY_GRID_MIB[cell - 1] if cell > 0 else None)


#: The waiting primary's limit: the pod's memory limit is the sum of its containers', so
#: whatever of this the primary does not use is slack a pod-level charge can hide in.
PRIMARY_MIB = 256


async def _one_pod_run(image: str, row: dict, staging: str, up: dict, limit_mib: int, kind: str,
                       init_limit_mib: int = 256) -> dict:
    tmpl = job_template(image, row, staging, up["uris"], limit_mib, init_limit_mib)
    try:
        t = pod_probe.job_pod.override(pod_template=tmpl,
                                       resources=flyte.Resources(cpu=0.5, memory=f"{PRIMARY_MIB}Mi"))
        res = json.loads(await t(row["run_id"]))
    except Exception as e:  # noqa: BLE001 -- an init container OOM fails the pod: that is a result
        res = {"run_id": row["run_id"], "status": "pod-failed", "error": f"{type(e).__name__}: {e}"[-600:]}
    return {**res, "kind": kind, "staging": staging, "limit_mib": limit_mib, "init_limit_mib": init_limit_mib}


async def _flyte_run(row: dict, up: dict) -> dict:
    need = _flyte_need(float(row["peak_rss_mib"]))
    mem = int(min(24576, max(2048, 2 * need + 1024)))
    try:
        t = pod_probe.flyte_task_measure.override(resources=flyte.Resources(cpu=2, memory=f"{mem}Mi"))
        return json.loads(await t(json.dumps({k: row[k] for k in ("run_id", "task_code")}), json.dumps(up["uris"])))
    except Exception as e:  # noqa: BLE001
        return {"run_id": row["run_id"], "ok": False, "error": f"{type(e).__name__}: {e}"[-600:]}


@pod_probe.k8s_pod_driver_env.task(report=True)
async def validate_pods(mem: flyte.io.File, cpu: flyte.io.File, image: str, n_per_source: int = 48,
                        n_init_tmpfs_large: int = 8, upload_shard: int = 6) -> str:
    """Question 3: each sampled run as a real Flyte task pod, as its twin's pod
    under a generous limit, at the twin's label cell, and one cell below.
    Stagings rotate; ``n_init_tmpfs_large`` extra runs with inputs over 256 MiB
    are staged init-tmpfs, which is where the manifest's 256Mi init container
    and the kernel's charge-to-the-writer rule meet."""
    picked = []
    for name, f in (("mem", mem), ("cpu", cpu)):
        rows = await read_rows(f)
        picked += [{**{k: r.get(k) for k in _KEEP}, "run_id": f"{name}:{r['run_id']}"}
                   for r in sample_rows(rows, n_per_source, max_need_mib=12288, max_input_mib=3072, seed=3)]
        big = [r for r in rows if r.get("ok") and not r.get("censored") and float(r.get("peak_rss_mib") or 0) > 0
               and 300 < sum(json.loads(r.get("input_bytes_json") or "{}").values()) / 2**20 < 3072
               and float(r["peak_rss_mib"]) < 8192]
        random.Random(9).shuffle(big)
        picked += [{**{k: r.get(k) for k in _KEEP}, "run_id": f"{name}:{r['run_id']}", "_force": "init-tmpfs"}
                   for r in big[: n_init_tmpfs_large // 2]]
    items = []
    for i, r in enumerate(picked):
        items.append((r, r.pop("_force", None) or k8s.STAGINGS[i % len(k8s.STAGINGS)]))
    shards = [[r for r, _ in items[i: i + upload_shard]] for i in range(0, len(items), upload_shard)]
    uploads: dict = {}
    for chunk in await asyncio.gather(*(upload_inputs(json.dumps(s, default=str)) for s in shards)):
        uploads.update(json.loads(chunk))
    jobs = []
    for r, st in items:
        up = uploads[r["run_id"]]
        sizes = {k: int(v) for k, v in up["sizes"].items()}
        label, below = label_and_below_mib(r, sizes, st)
        staged = k8s.staged_bytes(sizes) / 2**20 if k8s.is_tmpfs(st) else 0.0
        generous = int(min(20480, 2 * float(r["peak_rss_mib"]) + staged + 1024))
        # init-tmpfs: k8s-1's manifest gave the init container 256Mi, which the staged bytes
        # (charged to the container that writes them) OOM-kill (rt-k8spod-pilot-2); give it
        # room for them, and also try the job at its label without the staged bytes: pages
        # the init container leaves are reparented to the pod, whose limit is the sum of the
        # containers' -- do they still count?
        init_lim = int(256 + staged) + 1 if k8s.is_tmpfs(st) and not k8s.is_boto3(st) else 256
        jobs += [_flyte_run(r, up), _one_pod_run(image, r, st, up, generous, "measure", init_lim),
                 _one_pod_run(image, r, st, up, label, "label", init_lim)]
        if below is not None:  # no cell below the bottom one: no "below" pod
            jobs.append(_one_pod_run(image, r, st, up, below, "below", init_lim))
        if init_lim > 256:
            bare = grid.MEMORY_GRID_MIB[grid.mem_cell(_twin_label_mib(r, sizes, st) - staged * LABEL_HEADROOM)]
            jobs += [_one_pod_run(image, r, st, up, bare, "label-without-staged", init_lim),
                     _one_pod_run(image, r, st, up, label, "label-init256", 256)]
    results = await asyncio.gather(*jobs)
    meta = {r["run_id"]: {"staging": st, "family": r["family"], "peak_rss_mib": r["peak_rss_mib"],
                          "required_mib": r.get("required_mib"), "sizes": uploads[r["run_id"]]["sizes"],
                          "twin_label_mib": _twin_label_mib(r, {k: int(v) for k, v in uploads[r["run_id"]]["sizes"].items()}, st)}
            for r, st in items}
    n_below = sum(1 for x in results if x.get("kind") == "below")
    rep = Reporter("K8s twin: real pods", f"{len(items)} runs x (Flyte task, twin pod: measure, @label), "
                   f"and @label-1 for the {n_below} runs with a cell below their label")
    by = {}
    for x in results:
        by.setdefault(x.get("kind", "flyte"), []).append(x)
    rep.kv({k: f"{len(v)} pods; " + ", ".join(f"{s}={sum(1 for y in v if y.get('status', 'ok' if y.get('ok') else 'failed') == s)}"
                                               for s in sorted({y.get('status', 'ok' if y.get('ok') else 'failed') for y in v}))
            for k, v in by.items()})
    await rep.flush()
    return json.dumps({"meta": meta, "results": results})


# ── round 25, C-1 (rt-k8sval-3): the simulator against real pods ─────────
#
# One driver (``k8sval3``) plans every measured run, packs runs into pods of several
# single-job containers (``multi_template``; ``pod_probe.multi_job_pod`` is the primary),
# and replays each approach's request under a real x2 escalation controller
# (``replay_requests`` plans the first requests; ``sim2real.next_attempt`` decides each
# retry from the outcomes). Every pod's record is written to the object store under
# ``prefix``, so a re-run with the same prefix resumes instead of re-measuring.

from . import sim2real as s2r  # noqa: E402
from .offline_sim import is_mmap  # noqa: E402

#: The largest memory limit one job container is given. A request above it is run at it
#: (``mem_run``) and priced at the request: rows are capped at ``max_need_mib`` (10 GiB),
#: so any request above 24 GiB is more than twice the need and fits either way.
C1_MEM_CAP_MIB = 20480
#: One pod's job containers: total cores, memory and count (small enough to fit beside other
#: projects' pods on a busy c5.4xlarge spot pool).
C1_POD_CPU, C1_POD_MEM_MIB, C1_POD_N = 6.0, 20480, 8
#: The primary: waits and writes JSON (boto3 imported).
C1_PRIMARY = dict(cpu=0.25, memory="400Mi")


def replay_requests(rows: list[dict], picks: dict[str, dict],
                    approaches=s2r.APPROACHES) -> dict[str, dict[str, tuple[int, int, int]]]:
    """C-1a's plan: each row's first request per approach (``sim2real.first_requests``).
    The controller takes it from there: an OOM resubmits at ``sim2real.next_mem_cell``,
    the CPU request unchanged (``scoring.mem_attempts``)."""
    return {r["run_id"]: s2r.first_requests(r, picks, approaches) for r in rows}


def c1_job_src(row: dict) -> str:
    """The twin's ``job.py`` (its ``task_code``), the upload skipped, the VmHWM hook prepended."""
    return _SELF_HWM + row["task_code"].replace("    s3.upload_file(", "    pass  # s3.upload_file(")


def c1_spec(row: dict, up: dict, mem_mib: int, cores: float, key: str, leg: str, **extra) -> dict:
    """One measured run: the row's job at (``mem_mib``, ``cores``). ``mem_run`` is the limit
    actually set (``C1_MEM_CAP_MIB`` at most)."""
    inputs = json.loads(row["inputs_json"])
    st = row["staging"]
    files = [f"/data/{k8s._file_name(s)}" for s in inputs]
    spec = {"key": key, "leg": leg, "run_id": row["run_id"], "staging": st, "mem_mib": int(mem_mib),
            "mem_run": int(min(mem_mib, C1_MEM_CAP_MIB)), "cores": float(cores),
            "dur": expected_wall_s(row, float(cores)) + 20.0, **extra}
    if k8s.is_boto3(st):
        spec.update(env={k8s._env_name(s): up["uris"][s["name"]] for s in inputs}, args=[], stage=[])
    else:
        spec.update(env={}, args=files,
                    stage=[x for s, f in zip(inputs, files) for x in (up["uris"][s["name"]], f)])
    return spec


def multi_template(image: str, specs: list[dict], job_src: dict[str, str]) -> tuple[flyte.PodTemplate, dict]:
    """A pod of single-job containers ``j0..``, one per spec, each with its own limits
    (requests = limits) and its own directory on a disk or memory-backed ``emptyDir``
    mounted at ``/data`` (``subPath``), and the waiting primary, which mounts both volumes."""
    from kubernetes.client import (V1Container, V1EmptyDirVolumeSource, V1EnvVar, V1PodSpec, V1ResourceRequirements,
                                   V1Volume, V1VolumeMount)

    prim = V1Container(name="primary", volume_mounts=[V1VolumeMount(name="disk", mount_path="/vol-disk"),
                                                      V1VolumeMount(name="mem", mount_path="/vol-mem")])
    containers, names = [prim], {}
    for i, s in enumerate(specs):
        c = f"j{i}"
        vol = "mem" if k8s.is_tmpfs(s["staging"]) else "disk"
        names[c] = vol
        env = ([V1EnvVar(name=v, value="1") for v in k8s.THREAD_ENV]
               + [V1EnvVar(name="OUTPUT_URI", value="s3://unused/out/"),
                  V1EnvVar(name="JOB_SRC", value=job_src[s["run_id"]]),
                  V1EnvVar(name="WRAP_SRC", value=pod_probe.WRAP2), V1EnvVar(name="STAGE_SRC", value=pod_probe.STAGE),
                  V1EnvVar(name="RSK_SPEC", value=json.dumps({"key": s["key"], "args": s["args"], "stage": s["stage"]}))]
               + [V1EnvVar(name=k, value=v) for k, v in s["env"].items()])
        lim = {"cpu": f"{max(int(round(s['cores'] * 1000)), 50)}m", "memory": f"{s['mem_run']}Mi"}
        containers.append(V1Container(name=c, image=image, command=["python", "-c", pod_probe.BOOT2], env=env,
                                      volume_mounts=[V1VolumeMount(name=vol, mount_path="/data", sub_path=c)],
                                      resources=V1ResourceRequirements(requests=lim, limits=lim)))
    spec = V1PodSpec(containers=containers, volumes=[
        V1Volume(name="disk", empty_dir=V1EmptyDirVolumeSource()),
        V1Volume(name="mem", empty_dir=V1EmptyDirVolumeSource(medium="Memory"))])
    return flyte.PodTemplate(pod_spec=spec, primary_container_name="primary"), names


def pack(specs: list[dict], cpu_cap: float = C1_POD_CPU, mem_cap: int = C1_POD_MEM_MIB,
         n_cap: int = C1_POD_N) -> list[list[dict]]:
    """First-fit decreasing by expected duration (``dur``), then cores: groups of specs whose
    limits fit one pod, each pod's containers of similar length (a pod holds its cores
    until its slowest container ends)."""
    pods: list[list[dict]] = []
    for s in sorted(specs, key=lambda s: (-s.get("dur", 0.0), -s["cores"], -s["mem_run"], s["key"])):
        for p in pods:
            if (len(p) < n_cap and sum(x["cores"] for x in p) + s["cores"] <= cpu_cap + 1e-9
                    and sum(x["mem_run"] for x in p) + s["mem_run"] <= mem_cap):
                p.append(s)
                break
        else:
            pods.append([s])
    return pods


_TERM = re.compile(r"\[(j\d+)\] terminated with exit code \((-?\d+)\)\. Reason \[(\w+)\]")


def _s3_get(uri: str) -> str | None:
    import boto3
    from botocore.exceptions import ClientError

    bucket, key = uri.removeprefix("s3://").split("/", 1)
    try:
        return boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read().decode()
    except ClientError:
        return None


def ref_limits(row: dict) -> tuple[int, float]:
    """A generous request: memory at least twice the need (+1 GiB), cores above the busiest second."""
    need = float(row["need_mib"])
    mem = grid.MEMORY_GRID_MIB[grid.mem_cell(min(max(2 * need, need + 1024), C1_MEM_CAP_MIB))]
    series = json.loads(row.get("cpu_series_json") or "[]")
    peak = max([float(row["need_cores"]), *series]) if series else 2 * float(row["need_cores"])
    cores = grid.CPU_GRID[grid.cpu_cell(min(max(1.25 * peak, 1.0), 8.0))]
    return int(mem), float(cores)


def expected_wall_s(row: dict, cores: float) -> float:
    return float(row.get("wall_s") or 30.0) * scoring.stretch(row, cores)


def c1c_limits(row: dict) -> dict[str, float]:
    """C-1c's CPU limits: the label, the cheapest request's CPU, one cell below it, 0.5 x the label."""
    lab = int(row["label_cpu"])
    ch = int(scoring.cheapest_action(row)[1])
    out = {"label": grid.CPU_GRID[lab], "cheapest": grid.CPU_GRID[ch], "half_label": max(round(grid.CPU_GRID[lab] / 2, 3), 0.1)}
    if ch > 0:
        out["below_cheapest"] = grid.CPU_GRID[ch - 1]
    return out


_COMPACT = ("run_id", "task_id", "twin_of", "family", "split", "source", "staging", "platform", "need_mib",
            "need_cores", "mean_cores", "t_peak_frac", "cpu_series_json", "label_mem", "label_cpu", "label_gpu",
            "wall_s", "input_bytes_json", "run_idx", "n_history", "peak_gpu_gib", "sharded", "gpu_imbalance", "ok")


@pod_probe.k8s_pod_driver_env.task(report=False)
async def k8sval3(corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir], mem: flyte.io.File, cpu: flyte.io.File,
                  image: str, legs: str = "a,b,c", n_a: int = 300, n_b: int = 75, n_c_cpu: int = 100,
                  n_c_mem: int = 40, dry_run: bool = True, prefix: str = "", tag: str = "rt-k8sval-3",
                  concurrency: int = 14, max_need_mib: int = 10240, max_input_mib: int = 2048,
                  max_wall_s: float = 900.0, seed: int = 25, max_rows: int = 0, keys: str = "") -> str:
    """C-1: plan, measure and replay. Returns gzipped JSON, base64: the sampled rows
    (compact), strata and weights, each approach's requests and simulated record, every
    measured container's record, and each approach's realized attempt sequence (C-1a).

    Legs: ``a`` sim-to-real replay (+ two generous references per row: the realized
    nominal hour, the cgroup peak, and C-1g's test-retest pair), ``b`` the memory
    boundary {label, -1, -2} x 3, ``c`` CPU limits {label, cheapest, one below, half the
    label} x 2. ``dry_run``: the plan and its size only, nothing launched."""
    import hashlib

    t_start = time.time()
    legs_set = set(legs.split(","))
    rows = await read_rows(corpus)
    flyte_by_id = {r["run_id"]: r for r in rows if dataset.platform_of(r) == "flyte"}
    picks: dict[str, dict] = {}
    for d in arm_dirs:
        p, _meta = await _arm_tables(d)
        for v, by in p.items():
            if v in s2r.APPROACHES:
                picks.setdefault(v, {}).update({k: x[:3] for k, x in by.items()})
    bench: dict[str, dict] = {}
    for name, f in (("mem", mem), ("cpu", cpu)):
        for r in await read_rows(f):
            bench[f"{name}:{r['run_id']}"] = {"seed": r.get("seed"), "inputs_json": r.get("inputs_json"),
                                              "peak_rss_mib": r.get("peak_rss_mib")}
    cand = [r for r in rows if dataset.usable(r) and dataset.platform_of(r) == "k8s" and r["split"] in ("test", "ood")
            and r["source"] in ("mem", "cpu")]
    excl: dict[str, int] = {}

    def why_not(r: dict, reqs: dict) -> str:
        b = bench.get(r.get("twin_of") or "")
        if b is None or b.get("seed") is None:
            return "no bench row"
        if b.get("inputs_json") != r.get("inputs_json"):
            return "inputs differ"
        if any(a not in reqs for a in s2r.APPROACHES):
            return "missing pick"
        if float(r["need_mib"]) > max_need_mib:
            return "need above cap"
        if sum(json.loads(r.get("input_bytes_json") or "{}").values()) / 2**20 > max_input_mib:
            return "inputs above cap"
        cores = {grid.CPU_GRID[c] for _, c, _ in reqs.values()} | set(c1c_limits(r).values())
        if max(expected_wall_s(r, c) for c in cores) > max_wall_s:
            return "too slow when throttled"
        return ""

    elig, strata = [], []
    reqs_all = replay_requests(cand, picks)
    for r in cand:
        w = why_not(r, reqs_all[r["run_id"]])
        if w:
            excl[w] = excl.get(w, 0) + 1
            continue
        elig.append(r)
        strata.append(s2r.stratum_of(r, reqs_all[r["run_id"]], flyte_by_id.get(r.get("twin_of") or "")))
    base_q = {"duckdb": 45, "process_pool": 25, "mmap": 35, "boto3-tmpfs": 45, "throttle": 70, "other": 80}
    tot = sum(base_q.values())
    quotas = {k: int(round(v * n_a / tot)) for k, v in base_q.items()}
    idx_a, weights = s2r.stratified_sample(elig, strata, quotas, seed=seed)
    by_id = {r["run_id"]: r for r in elig}
    stratum = {r["run_id"]: s for r, s in zip(elig, strata)}
    sample_a = [elig[i]["run_id"] for i in idx_a]
    w_a = {elig[i]["run_id"]: weights[i] for i in idx_a}
    # C-1b: non-bottom rows of the C-1a sample, families round-robin
    rng = random.Random(seed + 1)
    fams: dict[str, list[str]] = {}
    for rid in sorted(sample_a):
        if int(by_id[rid]["label_mem"]) > 0:
            fams.setdefault(by_id[rid]["family"], []).append(rid)
    for v in fams.values():
        rng.shuffle(v)
    sample_b: list[str] = []
    while len(sample_b) < n_b and any(fams.values()):
        for fam in sorted(fams):
            if fams[fam] and len(sample_b) < n_b:
                sample_b.append(fams[fam].pop())
    # C-1c: RightSizeCPU rows (half of them with the cheapest CPU cell below the label) and RightSizeMem rows
    in_a = set(sample_a)

    def pick_c(pool: list[str], n: int) -> list[str]:
        pool = sorted(pool)
        random.Random(seed + 2).shuffle(pool)
        pool.sort(key=lambda rid: rid not in in_a)  # prefer rows C-1a measures anyway (stable)
        return pool[:n]

    cpu_rows = [r["run_id"] for r in elig if r["source"] == "cpu"]
    below = [rid for rid in cpu_rows if int(scoring.cheapest_action(by_id[rid])[1]) < int(by_id[rid]["label_cpu"])]
    sample_c = pick_c(below, n_c_cpu // 2)
    sample_c += pick_c([rid for rid in cpu_rows if rid not in set(sample_c)], n_c_cpu - len(sample_c))
    sample_c += pick_c([r["run_id"] for r in elig if r["source"] == "mem"], n_c_mem)
    samples = {"a": sample_a if "a" in legs_set else [], "b": sample_b if "b" in legs_set else [],
               "c": sample_c if "c" in legs_set else []}
    row_ids = sorted(set(samples["a"]) | set(samples["b"]) | set(samples["c"]))
    rerun = json.loads(keys) if keys else None  # re-measure exactly these runs (keys of an earlier run)
    if rerun is not None:
        row_ids = sorted({k.split('|')[0] for k in rerun})
        samples = {k: [x for x in v if x in set(row_ids)] for k, v in samples.items()}
    if max_rows:
        row_ids = row_ids[:max_rows]
        samples = {k: [x for x in v if x in set(row_ids)] for k, v in samples.items()}
    requests = {rid: reqs_all[rid] for rid in row_ids}

    # ── the measured runs (uploads are needed for the specs' URIs; placeholders in a dry run) ──
    def specs_for(rid: str, up: dict) -> list[dict]:
        r = by_id[rid]
        out = []
        m_ref, c_ref = ref_limits(r)
        for rep in range(2):
            out.append(c1_spec(r, up, m_ref, c_ref, f"{rid}|ref|{rep}", "ref", rep=rep))
        if rid in samples["a"]:
            for m, c in sorted({(m, c) for m, c, _ in requests[rid].values()}):
                out.append(c1_spec(r, up, grid.MEMORY_GRID_MIB[m], grid.CPU_GRID[c], f"{rid}|a|{m}|{c}", "a", m=m, c=c))
        if rid in samples["b"]:
            lab = int(r["label_mem"])
            for d in (0, 1, 2):
                if lab - d < 0:
                    continue
                for rep in range(3):
                    out.append(c1_spec(r, up, grid.MEMORY_GRID_MIB[lab - d], grid.CPU_GRID[int(r["label_cpu"])],
                                       f"{rid}|b|{lab - d}|{rep}", "b", m=lab - d, d=d, rep=rep))
        if rid in samples["c"]:
            mem_c = grid.MEMORY_GRID_MIB[min(int(r["label_mem"]) + 1, grid.N_MEM - 1)]
            for cores in sorted(set(c1c_limits(r).values())):
                for rep in range(2):
                    out.append(c1_spec(r, up, mem_c, cores, f"{rid}|c|{cores}|{rep}", "c", cores_lim=cores, rep=rep))
        return out

    fake_up = {rid: {"uris": {s["name"]: "s3://x/y" for s in json.loads(by_id[rid]["inputs_json"])}}
               for rid in row_ids}
    plan_specs = {rid: specs_for(rid, fake_up[rid]) for rid in row_ids}
    n_specs = sum(len(v) for v in plan_specs.values())
    est_s = sum(s["dur"] for v in plan_specs.values() for s in v)
    plan_pods = pack([s for v in plan_specs.values() for s in v])
    n_pods = len(plan_pods)
    meta = {"n_candidates": len(cand), "n_eligible": len(elig), "excluded": excl,
            "eligible_by_split_stratum": {f"{k}/{s}": sum(1 for r, x in zip(elig, strata) if r["split"] == k and x == s)
                                          for k in ("test", "ood") for s in s2r.STRATA},
            "n_rows": len(row_ids), "n_a": len(samples["a"]), "n_b": len(samples["b"]), "n_c": len(samples["c"]),
            "a_by_stratum": {s: sum(1 for rid in samples["a"] if stratum[rid] == s) for s in s2r.STRATA},
            "a_by_split": {k: sum(1 for rid in samples["a"] if by_id[rid]["split"] == k) for k in ("test", "ood")},
            "n_first_round_specs": n_specs, "n_first_round_pods": n_pods,
            "est_container_hours_first_round": est_s / 3600,
            "est_pod_hours_first_round": sum(max(x["dur"] for x in p) + 120 for p in plan_pods) / 3600,
            "est_core_hours_first_round": sum((max(x["dur"] for x in p) + 120) * (sum(x["cores"] for x in p) + 0.25)
                                              for p in plan_pods) / 3600,
            "image": image, "legs": legs}
    print(json.dumps(meta), flush=True)
    compact = {rid: {k: by_id[rid].get(k) for k in _COMPACT} for rid in row_ids}
    for rid in row_ids:
        compact[rid]["stratum"] = stratum[rid]
        compact[rid]["mmap"] = is_mmap(by_id[rid], flyte_by_id.get(by_id[rid].get("twin_of") or ""))
    sim = {rid: {a: s2r.sim_record(by_id[rid], tuple(x)) for a, x in requests[rid].items()} for rid in row_ids}
    out = {"meta": meta, "rows": compact, "samples": samples, "weights": w_a, "requests": requests, "sim": sim,
           "min_cost": {rid: scoring.min_cost(by_id[rid]) for rid in row_ids},
           "oracle_cost": {rid: scoring.oracle_cost(by_id[rid]) for rid in row_ids},
           "cheapest": {rid: list(scoring.cheapest_action(by_id[rid])) for rid in row_ids}}
    if dry_run:
        return base64.b64encode(gzip.compress(json.dumps(out, default=float).encode())).decode()

    # ── the object-store prefix every record goes under ──
    if not prefix:
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as fh:
            fh.write(tag)
        marker = (await flyte.io.File.from_local(fh.name)).path
        prefix = "/".join(marker.split("/")[:7]) + f"/{tag}/"
    out["meta"]["prefix"] = prefix
    print("prefix", prefix, flush=True)
    sem = asyncio.Semaphore(concurrency)

    # ── uploads, cached under the prefix ──
    up_uri = prefix + "uploads.json"
    cached = await asyncio.to_thread(_s3_get, up_uri)
    uploads: dict = json.loads(cached) if cached else {}
    todo = [rid for rid in row_ids if rid not in uploads]
    up_rows = [{"run_id": rid, "inputs_json": by_id[rid]["inputs_json"], "seed": bench[by_id[rid]["twin_of"]]["seed"]}
               for rid in todo]

    async def upload(chunk: list[dict]) -> dict:
        async with sem:
            t = upload_inputs.override(timeout=flyte.Timeout(max_runtime=3600), retries=2,
                                       resources=flyte.Resources(cpu=2, memory="12Gi", disk="40Gi"))
            return json.loads(await t(json.dumps(chunk, default=str)))

    for res in await asyncio.gather(*(upload(up_rows[i: i + 6]) for i in range(0, len(up_rows), 6))):
        uploads.update(res)
    await asyncio.to_thread(pod_probe._put_s3, up_uri, json.dumps(uploads))
    job_src = {rid: c1_job_src(by_id[rid]) for rid in row_ids}

    results: dict[str, dict] = {}
    pod_log: list[dict] = []

    async def run_pod(group: list[dict]) -> None:
        keys = sorted(s["key"] for s in group)
        pod_id = hashlib.sha1("\n".join(keys).encode()).hexdigest()[:16]
        uri = f"{prefix}pods/{pod_id}.json"
        deadline = int(min(3 * max(s["dur"] for s in group) + 600, 3600))
        rec, err, tries = None, "", 0
        cached = await asyncio.to_thread(_s3_get, uri)
        if cached:
            rec = json.loads(cached)
        while rec is None and tries < 3:
            tries += 1
            tmpl, names = multi_template(image, group, job_src)
            t = pod_probe.multi_job_pod.override(pod_template=tmpl, resources=flyte.Resources(**C1_PRIMARY),
                                                 timeout=flyte.Timeout(max_runtime=deadline + 1500))
            try:
                async with sem:
                    rec = json.loads(await t(pod_id, json.dumps(names), uri, deadline))
            except Exception as e:  # noqa: BLE001 -- an OOM-killed container fails the pod; the record is in S3
                err = f"{type(e).__name__}: {e}"[-1500:]
                got = await asyncio.to_thread(_s3_get, uri)
                rec = json.loads(got) if got else None
                if rec is not None:
                    rec["pod_error"] = err
            if rec is not None and all(c.get("status") == "never-started" for c in rec["containers"].values()):
                rec = None  # nothing ran: scheduling; try again
        term = {m.group(1): (int(m.group(2)), m.group(3)) for m in _TERM.finditer((rec or {}).get("pod_error", "") or err)}
        pod_log.append({"pod_id": pod_id, "keys": keys, "n": len(group), "tries": tries,
                        "ok": rec is not None, "error": err[-400:]})
        for i, s in enumerate(group):  # multi_template names group[i] j{i}
            c = f"j{i}"
            cr = (rec or {}).get("containers", {}).get(c, {"status": "lost"})
            cr = {k: v for k, v in cr.items() if k not in ("key",)}
            if c in term:
                cr["exit_code"], cr["reason"] = term[c]
            o = s2r.classify(cr)
            if o == "oom" or cr.get("reason") == "OOMKilled":
                o = "stage-oom" if cr.get("phase") == "stage" else "oom"
            results[s["key"]] = {**{k: v for k, v in s.items() if k not in ("env", "args", "stage")},
                                 **cr, "outcome": o, "pod_id": pod_id}

    async def run_round(specs: list[dict]) -> None:
        groups = pack(specs)
        print(f"round: {len(specs)} runs in {len(groups)} pods", flush=True)
        await asyncio.gather(*(run_pod(g) for g in groups))

    # round 0: every planned run; then the controller's retries, round by round
    if rerun is not None:
        want = set(rerun)
        extra = {}  # an escalation's later attempt is not in the first-round plan: rebuild it from its key
        for k in want:
            rid, leg, *rest = k.split("|")
            if leg == "a":
                m, c = int(rest[0]), int(rest[1])
                extra[k] = c1_spec(by_id[rid], uploads[rid], grid.MEMORY_GRID_MIB[m], grid.CPU_GRID[c], k, "a", m=m, c=c)
        planned = {s["key"]: s for rid in row_ids for s in specs_for(rid, uploads[rid])}
        await run_round([planned.get(k) or extra[k] for k in sorted(want) if k in planned or k in extra])
        out["meta"]["rerun_keys"] = len(want)
        out.update(results=results, ladders={}, pods=pod_log)
        body = base64.b64encode(gzip.compress(json.dumps(out, default=float).encode())).decode()
        await asyncio.to_thread(pod_probe._put_s3, prefix + "out.b64", body)
        return body
    await run_round([s for rid in row_ids for s in specs_for(rid, uploads[rid])])
    ladders = {rid: {a: [f"{rid}|a|{m}|{c}"] for a, (m, c, _g) in requests[rid].items()} for rid in samples["a"]}
    rounds = 1
    while True:
        need, progressed = {}, False
        for rid, lad in ladders.items():
            for a, keys in lad.items():
                last = results.get(keys[-1])
                if last is None or not s2r.is_mem_failure(last["outcome"]):
                    continue  # ok, error or lost: the ladder stops
                nxt = s2r.next_attempt([(int(results[k]["m"]), False) for k in keys])
                if nxt is None:
                    continue
                c = int(last["c"])
                k = f"{rid}|a|{nxt}|{c}"
                keys.append(k)
                progressed = True
                if k not in results:
                    need[k] = c1_spec(by_id[rid], uploads[rid], grid.MEMORY_GRID_MIB[nxt], grid.CPU_GRID[c], k, "a",
                                      m=nxt, c=c)
        if not progressed:
            break
        if need:
            rounds += 1
            await run_round(list(need.values()))
    out["meta"]["rounds"] = rounds
    out.update(results=results, ladders=ladders, pods=pod_log)
    out["meta"]["wall_h"] = (time.time() - t_start) / 3600
    body = base64.b64encode(gzip.compress(json.dumps(out, default=float).encode())).decode()
    await asyncio.to_thread(pod_probe._put_s3, prefix + "out.b64", body)
    return body


_DUCKDB_SETTING = r'''
import sys, duckdb
c = duckdb.connect()
print("RSK", duckdb.__version__, c.sql("SELECT current_setting('memory_limit'), current_setting('threads')").fetchall(),
      file=sys.stderr)
'''


@pod_probe.k8s_pod_driver_env.task(report=False)
async def duckdb_limit_probe(image: str, limits_mib: list[int], prefix: str) -> str:
    """C-1d (E2): DuckDB's default ``memory_limit`` inside job containers of each memory limit
    (does DuckDB size its buffer pool from the container's cgroup or from the node?)."""
    specs = [{"key": f"duckdb|{m}", "run_id": "duckdb", "staging": "boto3-disk", "mem_mib": m, "mem_run": m,
              "cores": 1.0, "env": {}, "args": [], "stage": []} for m in limits_mib]
    tmpl, names = multi_template(image, specs, {"duckdb": _DUCKDB_SETTING})
    uri = prefix + "duckdb-setting.json"
    t = pod_probe.multi_job_pod.override(pod_template=tmpl, resources=flyte.Resources(**C1_PRIMARY),
                                         timeout=flyte.Timeout(max_runtime=1800))
    try:
        return await t("duckdb-setting", json.dumps(names), uri, 600)
    except Exception as e:  # noqa: BLE001
        got = await asyncio.to_thread(_s3_get, uri)
        return got or f"{type(e).__name__}: {e}"
