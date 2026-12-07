"""The twin's labels, checked in real pods (round 22, after review).

rt-k8sval-2 ran the control, the "init container" and ``job.py`` as sibling
processes in one Flyte pod: one memory cgroup, ``/dev/shm`` for the volume.
That checks the arithmetic of the accounting, not Kubernetes. Here every
sampled run is measured in pods of its own:

- **flyte** (``flyte_task_measure``): the run as the Flyte task it is -- the
  rendered task module, its ``File`` inputs downloaded by Flyte from the
  object store -- in a fresh task pod. The container cgroup's anon + shmem is
  sampled from task start, so the Flyte runtime's own footprint (the 180 MiB
  the Flyte labels add) is measured, not assumed.
- **job** (``job_pod``, measure): the twin's pod spec as the manifest
  declares it -- an init container with the manifest's 256Mi limit for the
  init stagings, the emptyDir with or without ``medium: Memory``, the job in
  its own container -- under a generous limit. The job container samples its
  own cgroup, so pages are counted where the kernel charges them (a tmpfs
  page goes to the container that wrote it).
- **job @ label**: the same pod with the job container's limit at the twin's
  label cell, and one cell below: does the label run, and does the cell below
  fail?

Flyte runs a task as the primary container of a pod it builds; here the
primary only waits (in its own container and cgroup) for the job container's
result on the shared volume. This module imports nothing heavy at the top, so
``flyte_task_measure``'s process starts as a bare Flyte task does.
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time

import flyte
import flyte.io

from ..bench.envs import bench_image
from ..config import cluster_env_vars
from .envs import k8s_probe_env

CG = "/sys/fs/cgroup"
THREADS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

k8s_pod_image = bench_image.with_pip_packages("boto3>=1.35,<2", "kubernetes>=30,<37")
#: The task pods. A job pod's primary only waits; its job container's limit is set per call.
k8s_pod_env = flyte.TaskEnvironment(
    name="rt-k8spod",
    image=k8s_pod_image,
    resources=flyte.Resources(cpu=1, memory="1Gi"),
    interruptible=True,
    env_vars=cluster_env_vars(),
)


def mem_stat() -> dict[str, int]:
    out = {}
    with open(f"{CG}/memory.stat") as f:
        for ln in f:
            k, v = ln.split()
            out[k] = int(v)
    return out


def _status_kib(key: str) -> float:
    with open("/proc/self/status") as f:
        for ln in f:
            if ln.startswith(key + ":"):
                return float(ln.split()[1])
    return 0.0


class Sampler:
    """Peak anon, shmem, anon + shmem and file of this container's cgroup, every 50 ms."""

    def __init__(self):
        self.peak = {"anon": 0, "shmem": 0, "anon_shmem": 0, "file": 0}
        self._stop = threading.Event()

    def _run(self):
        while not self._stop.is_set():
            s = mem_stat()
            a, sh = s.get("anon", 0), s.get("shmem", 0)
            for k, v in (("anon", a), ("shmem", sh), ("anon_shmem", a + sh), ("file", s.get("file", 0))):
                self.peak[k] = max(self.peak[k], v)
            time.sleep(0.05)

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._t.join(timeout=2)


def _mib(b: float) -> float:
    return b / 2**20


#: The sweep's driver (``k8s_probe.validate_pods``): reads the corpora and builds the pod templates.
k8s_pod_driver_env = flyte.TaskEnvironment(
    name="rt-k8spod-driver",
    image=k8s_pod_image,
    resources=flyte.Resources(cpu=2, memory="12Gi"),
    env_vars=cluster_env_vars(),
    depends_on=[k8s_pod_env, k8s_probe_env],
)


# ── the Flyte task, measured as a Flyte task ────────────────────────────


@k8s_pod_env.task(retries=3)
async def flyte_task_measure(row_json: str, uris_json: str, memory_mib: int = 16384) -> str:
    """Run the rendered Flyte task module's function in this task pod, on its
    inputs in the object store, and read the container's cgroup throughout.
    ``base`` is the runtime alone: the task process before the workload's
    module is imported."""
    row, uris = json.loads(row_json), json.loads(uris_json)
    base = mem_stat()
    base_rss = _status_kib("VmRSS") / 1024
    for v in THREADS:  # the measurement's thread floor (bench.measure._base_env)
        os.environ[v] = "1"
    out = {"run_id": row["run_id"], "base_anon_mib": _mib(base.get("anon", 0)), "base_rss_mib": base_rss}
    t0 = time.monotonic()
    try:
        with Sampler() as smp:
            # a real module, as Flyte loads one: a process pool's workers unpickle its functions by name
            import importlib
            import sys
            import tempfile

            d = tempfile.mkdtemp(prefix="rsk-task-")
            with open(os.path.join(d, "rsk_task_module.py"), "w") as f:
                f.write(row["task_code"])
            sys.path.insert(0, d)
            ns = vars(importlib.import_module("rsk_task_module"))
            fn = next(v for k, v in ns.items() if k != "env" and hasattr(v, "func") and hasattr(v, "forward"))
            args = {name: flyte.io.File.from_existing_remote(u) for name, u in uris.items()}
            await fn.func(**args)
        out.update(ok=True, peak_anon_shmem_mib=_mib(smp.peak["anon_shmem"]), peak_anon_mib=_mib(smp.peak["anon"]),
                   peak_file_mib=_mib(smp.peak["file"]), own_hwm_mib=_status_kib("VmHWM") / 1024)
    except Exception as e:  # noqa: BLE001 -- recorded, not raised: one bad run must not fail the sweep
        out.update(ok=False, error=f"{type(e).__name__}: {e}"[:400])
    out["wall_s"] = time.monotonic() - t0
    return json.dumps(out)


# ── the twin's pod: init container, volume, job container ───────────────

#: The job container's entrypoint: write job.py and the wrapper from the env,
#: then exec the wrapper, which runs the job as its child and samples this
#: container's own cgroup (the wrapper's ~10 MiB is read and reported).
BOOT = ("import os, sys\n"
        "open('/tmp/job.py', 'w').write(os.environ['JOB_SRC'])\n"
        "open('/tmp/wrap.py', 'w').write(os.environ['WRAP_SRC'])\n"
        "os.execvp(sys.executable, [sys.executable, '/tmp/wrap.py', '/tmp/job.py', *sys.argv[1:]])\n")

WRAP = r'''
import json, os, subprocess, sys, threading, time
CG = "/sys/fs/cgroup"
def stat():
    d = {}
    for ln in open(f"{CG}/memory.stat"):
        k, v = ln.split(); d[k] = int(v)
    return d
def kv(path):
    d = {}
    for ln in open(path):
        k, v = ln.split(); d[k] = int(v)
    return d
os.makedirs("/data/out", exist_ok=True)
res_path, beat = "/data/out/_probe.json", "/data/out/_beat"  # job.py writes /data/out/result.json itself
base = stat()
peak = {"anon": 0, "shmem": 0, "anon_shmem": 0, "file": 0}
done = threading.Event()
def sample():
    while not done.is_set():
        s = stat(); a, sh = s.get("anon", 0), s.get("shmem", 0)
        for k, v in (("anon", a), ("shmem", sh), ("anon_shmem", a + sh), ("file", s.get("file", 0))):
            peak[k] = max(peak[k], v)
        open(beat, "w").write(str(time.time()))
        time.sleep(0.05)
th = threading.Thread(target=sample, daemon=True); th.start()
own = [l for l in open("/proc/self/status") if l.startswith("VmRSS:")]
t0 = time.time()
p = subprocess.Popen([sys.executable, *sys.argv[1:]], stderr=subprocess.PIPE, text=True)
_, err = p.communicate()
done.set(); th.join(2)
res = {"rc": p.returncode, "wall_s": time.time() - t0, "stderr": (err or "")[-600:],
       "base": {k: base.get(k, 0) for k in ("anon", "shmem", "file")}, "peak": peak,
       "wrapper_rss_kib": int(own[0].split()[1]) if own else 0,
       "memory_peak": int(open(f"{CG}/memory.peak").read()) if os.path.exists(f"{CG}/memory.peak") else -1,
       "memory_max": open(f"{CG}/memory.max").read().strip(), "events": kv(f"{CG}/memory.events"),
       "cpu": kv(f"{CG}/cpu.stat")}
json.dump(res, open(res_path + ".tmp", "w")); os.rename(res_path + ".tmp", res_path)
'''

#: The init container: the manifest's ``aws s3 cp``, as boto3 (the probe image
#: has no aws-cli), then its own cgroup's view of what it left behind.
INIT = r'''
import json, os, sys, boto3
s3 = boto3.client("s3")
for uri, path in zip(sys.argv[1::2], sys.argv[2::2]):
    bucket, key = uri.removeprefix("s3://").split("/", 1)
    s3.download_file(bucket, key, path)
st = {}
for ln in open("/sys/fs/cgroup/memory.stat"):
    k, v = ln.split(); st[k] = int(v)
pk = "/sys/fs/cgroup/memory.peak"
json.dump({"shmem": st.get("shmem", 0), "anon": st.get("anon", 0), "file": st.get("file", 0),
           "memory_peak": int(open(pk).read()) if os.path.exists(pk) else -1,
           "sizes": {p: os.path.getsize(p) for p in sys.argv[2::2]}}, open("/data/init.json", "w"))
'''


@k8s_pod_env.task(retries=3, timeout=flyte.Timeout(max_runtime=3600))
async def job_pod(run_id: str, deadline_s: int = 1800) -> str:
    """The primary container of a twin's pod (``job_template``): wait for the job
    container's result on the shared volume. A job container killed by the
    kernel writes nothing; its heartbeat going stale says so."""
    t0, last_beat = time.time(), time.time()
    res_path, beat = "/data/out/_probe.json", "/data/out/_beat"
    out: dict = {"run_id": run_id}
    while True:
        if os.path.exists(res_path):
            with open(res_path) as f:
                out["job"] = json.load(f)
            out["status"] = "done"
            break
        if os.path.exists(beat):
            last_beat = max(last_beat, os.path.getmtime(beat))
            if time.time() - last_beat > 45:
                out["status"] = "killed"  # the job container (wrapper and job) was OOM-killed or died
                break
        elif time.time() - t0 > 600:
            out["status"] = "never-started"
            break
        if time.time() - t0 > deadline_s:
            out["status"] = "timeout"
            break
        await asyncio.sleep(1.0)
    if os.path.exists("/data/init.json"):
        with open("/data/init.json") as f:
            out["init"] = json.load(f)
    out["waited_s"] = time.time() - t0
    return json.dumps(out)


# ── round 25, C-1 (rt-k8sval-3): many single-job containers per pod ─────
#
# Each measured run is one container of its own, with its own memory and CPU limit: its
# cgroup is the Job's. The run stages its own inputs (init stagings: a separate process
# first, timed apart from the job; boto3 stagings: job.py itself), so every page it stages
# is charged to its container -- the label's model -- and no pod-level slack (the waiting
# primary's, or an init container's) can hide a page (A-M1). A pod carries several such
# containers; the primary only waits for them and reports. A container the kernel
# OOM-kills dies whole (cgroup v2 group kill: the wrapper with the job), so its last
# heartbeat is the record: phase, elapsed job time and peak so far.

#: The job container's entrypoint: write the wrapper from the env and exec it.
BOOT2 = ("import os, sys\n"
         "open('/tmp/wrap.py', 'w').write(os.environ['WRAP_SRC'])\n"
         "os.execvp(sys.executable, [sys.executable, '/tmp/wrap.py'])\n")

WRAP2 = r'''
import json, os, subprocess, sys, threading, time
CG = "/sys/fs/cgroup"
def kv(p):
    d = {}
    try:
        for ln in open(p):
            k, v = ln.split(); d[k] = int(v)
    except Exception:
        pass
    return d
def rd(p):
    try:
        return int(open(p).read().strip())
    except Exception:
        return -1
spec = json.loads(os.environ["RSK_SPEC"])
pd = "/data/_rsk"
os.makedirs(pd, exist_ok=True)
open("/tmp/job.py", "w").write(os.environ["JOB_SRC"])
S = {"phase": "start", "job_t0": None, "series": [], "stage_peak": None,
     "peak": {"anon": 0, "shmem": 0, "anon_shmem": 0, "file": 0}}
base = kv(f"{CG}/memory.stat")
done = threading.Event()
def beat():
    b = {"phase": S["phase"], "t": time.time(),
         "job_elapsed": (time.monotonic() - S["job_t0"]) if S["job_t0"] is not None else None,
         "peak": S["peak"], "current": rd(f"{CG}/memory.current"), "memory_peak": rd(f"{CG}/memory.peak")}
    with open(pd + "/beat.tmp", "w") as f:
        json.dump(b, f)
    os.replace(pd + "/beat.tmp", pd + "/beat.json")
def sample():
    last_u, last_t, n = None, None, 0
    while not done.is_set():
        s = kv(f"{CG}/memory.stat"); a, sh = s.get("anon", 0), s.get("shmem", 0)
        for k, v in (("anon", a), ("shmem", sh), ("anon_shmem", a + sh), ("file", s.get("file", 0))):
            if v > S["peak"][k]:
                S["peak"][k] = v
        if S["job_t0"] is not None:
            now = time.monotonic()
            if last_t is None or now - last_t >= 1.0:
                u = kv(f"{CG}/cpu.stat").get("usage_usec", 0)
                if last_t is not None:
                    S["series"].append(round((u - last_u) / 1e6 / (now - last_t), 3))
                last_u, last_t = u, now
        n += 1
        if n % 10 == 0:
            beat()
        time.sleep(0.05)
th = threading.Thread(target=sample, daemon=True); th.start()
out = {"key": spec["key"], "base": {k: base.get(k, 0) for k in ("anon", "shmem", "file")},
       "memory_max": open(f"{CG}/memory.max").read().strip(), "cpu_max": open(f"{CG}/cpu.max").read().strip()}
stage_s, cpu0 = 0.0, kv(f"{CG}/cpu.stat")
if spec.get("stage"):
    S["phase"] = "stage"; beat()
    t = time.monotonic()
    p = subprocess.run([sys.executable, "-c", os.environ["STAGE_SRC"], *spec["stage"]], capture_output=True, text=True)
    stage_s = time.monotonic() - t
    S["stage_peak"] = dict(S["peak"])
    if p.returncode != 0:
        done.set(); th.join(2)
        out.update(rc=None, stage_rc=p.returncode, stage_err=p.stderr[-600:], phase="stage", stage_s=stage_s,
                   stage_peak=S["stage_peak"])
        json.dump(out, open(pd + "/res.tmp", "w")); os.replace(pd + "/res.tmp", pd + "/res.json")
        sys.exit(0)
cpu1 = kv(f"{CG}/cpu.stat")
shmem_staged = kv(f"{CG}/memory.stat").get("shmem", 0)
env = dict(os.environ, RSK_HWM_FILE=pd + "/hwm")
S["phase"] = "job"; S["job_t0"] = time.monotonic(); beat()
p = subprocess.Popen([sys.executable, "/tmp/job.py", *spec.get("args", [])], stderr=subprocess.PIPE, text=True, env=env)
_, err = p.communicate()
wall = time.monotonic() - S["job_t0"]
cpu2 = kv(f"{CG}/cpu.stat")
done.set(); th.join(2)
hwm = 0.0
try:
    hwm = float(open(pd + "/hwm").read().strip() or 0) / 1024
except Exception:
    pass
try:  # the job's own result: RightSizeCPU workloads run for a time budget and report the work done (passes)
    out["result"] = json.loads(open("/data/out/result.json").read()[:4000])
except Exception:
    pass
out.update(rc=p.returncode, phase="job", wall_s=wall, stage_s=stage_s, stderr=(err or "")[-600:], own_hwm_mib=hwm,
           peak=S["peak"], stage_peak=S["stage_peak"], shmem_staged=shmem_staged, series=S["series"],
           memory_peak=rd(f"{CG}/memory.peak"), events=kv(f"{CG}/memory.events"),
           cpu_stage={k: cpu1.get(k, 0) - cpu0.get(k, 0) for k in ("usage_usec", "nr_periods", "nr_throttled", "throttled_usec")},
           cpu_job={k: cpu2.get(k, 0) - cpu1.get(k, 0) for k in ("usage_usec", "nr_periods", "nr_throttled", "throttled_usec")})
json.dump(out, open(pd + "/res.tmp", "w")); os.replace(pd + "/res.tmp", pd + "/res.json")
'''

#: The init stagings' download, run by the job container before the job (``aws s3 cp``, as boto3).
STAGE = r'''
import sys, boto3
s3 = boto3.client("s3")
for uri, path in zip(sys.argv[1::2], sys.argv[2::2]):
    bucket, key = uri.removeprefix("s3://").split("/", 1)
    s3.download_file(bucket, key, path)
'''


def _put_s3(uri: str, body: str) -> None:
    import boto3

    bucket, key = uri.removeprefix("s3://").split("/", 1)
    boto3.client("s3").put_object(Bucket=bucket, Key=key, Body=body.encode())


@k8s_pod_env.task(retries=0)
async def multi_job_pod(pod_id: str, containers_json: str, result_uri: str, deadline_s: int = 1800,
                        stale_s: int = 40, start_s: int = 1200) -> str:
    """The primary of a C-1 pod (``k8s_probe.multi_template``): wait for every job
    container's result on its volume, and write them all to ``result_uri`` before
    returning -- a container the kernel OOM-killed fails the pod, and with it this
    task's output, so the object store is the record (``k8s_probe`` reads it back).

    ``containers_json``: {container name: volume ("disk" | "mem")}. Per container:
    ``status`` done (its result), killed (heartbeat stale: the last beat is kept),
    never-started, or timeout."""
    names = json.loads(containers_json)
    t0 = time.time()
    out: dict = {"pod_id": pod_id, "containers": {}}
    pending = dict(names)
    while pending:
        for c, vol in list(pending.items()):
            d = f"/vol-{vol}/{c}/_rsk"
            res, beat = os.path.join(d, "res.json"), os.path.join(d, "beat.json")
            rec = None
            if os.path.exists(res):
                with open(res) as f:
                    rec = {"status": "done", **json.load(f)}
            elif os.path.exists(beat):
                if time.time() - os.path.getmtime(beat) > stale_s:
                    try:
                        with open(beat) as f:
                            b = json.load(f)
                    except Exception:  # noqa: BLE001
                        b = {}
                    rec = {"status": "killed", "phase": b.get("phase"), "last_beat": b}
                elif time.time() - t0 > deadline_s:
                    rec = {"status": "timeout"}
            elif time.time() - t0 > start_s:
                rec = {"status": "never-started"}
            if rec is not None:
                rec["seen_at_s"] = time.time() - t0
                out["containers"][c] = rec
                pending.pop(c)
        if pending:
            await asyncio.sleep(1.0)
    out["waited_s"] = time.time() - t0
    body = json.dumps(out)
    for _ in range(3):
        try:
            await asyncio.to_thread(_put_s3, result_uri, body)
            out["stored"] = True
            break
        except Exception as e:  # noqa: BLE001
            out["store_error"] = f"{type(e).__name__}: {e}"[:300]
            await asyncio.sleep(2.0)
    return json.dumps(out)
