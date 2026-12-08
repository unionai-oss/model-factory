"""The addendum's harnesses: RightSizeCPU big-1's pinned pair and RightSizeGPU's, copied and fixed.

``bench_cpu.measure`` and ``bench_gpu.measure`` are in the k8s-2 corpus cache keys and stay as they
are; these are copies (helpers that need no change are imported, not copied). Three things change,
all from the round-26 feasibility review (B1, B2, M6):

1. **Process groups.** The workload starts in its own session (``start_new_session=True``), and
   the whole group is killed (``killpg``) after every run, success included, and on a timeout or
   a guard kill; every process ever seen in the tree is killed too (a ``setsid`` grandchild
   leaves the group), and every process carrying the run's token (``RUN_TOKEN_VAR``, inherited
   through the environment: a daemon whose parent exited is reparented out of the tree; the
   sampler adopts such processes once a second). The k8s-2 harness killed only the direct child, so an orphaned pool or
   sandbox kept running on the slot's pinned cores into the next run, invisible to its CPU and
   memory. ``leftover_procs`` (still alive after the kill) and ``stale_procs`` (alive from this
   slot's previous run when the next starts) are recorded; both should be 0.
2. **Tree memory.** ``ru_maxrss`` from ``wait4`` is the largest single process, so a fork pool
   is labelled by one worker (k8s-2's A-M7; the probe measured the tree at 2.3x). The sampler
   reads every process in the tree every 20 ms: total RSS first (``statm``, ~70 us a process); it
   walks ``/proc/<pid>/smaps_rollup`` only when that total exceeds the best tree peak so far (PSS
   <= RSS, so no peak is missed, and the ~28 ms walk of a big fork tree runs rarely). Tree
   memory = sum of ``Pss_Anon + Pss_Shmem`` + the largest file-backed RSS in the tree: shared
   code counts once and the label does not move with what the *other* slot's workload maps.
   Without procfs (a laptop) USS stands in for the anonymous PSS, or RSS where macOS denies USS
   (shared pages then count once per process: an over-estimate, local tests only).
3. **A per-slot guard.** A tree past ``GUARD_MIB`` (10 GiB: two slots and the harness share a
   24Gi pod) is killed and the run marked ``censored`` (``guard``): the co-tenant survives, where
   an OOM of the pod used to lose a random run of another family with it.

The child also fails a run whose ``main`` returned a coroutine (an ``async def main`` would
otherwise "succeed" without running). Labels: ``peak_rss_mib`` is still ``ru_maxrss`` (the k8s-2
field, so the campaign offset compares like with like); ``tree_peak_mib`` is the tree; the label is
their max (``dataset``), and ``label_kind`` says which won.

Workloads are imported as module files (``importlib``), so a process pool pickles its worker by
name and fork children inherit module state.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

import psutil

from ..bench.measure import _base_env, _maxrss_mib
from ..bench_cpu import grid as cpu_grid
from ..bench_cpu.measure import (
    SLOT_CORES,
    TreeCpu,
    cgroup_cpu_seconds,
    per_second,
    slot_cpus,
)
from ..bench_gpu.measure import _nvml, gpu_count, measure_many, summarize
from .inputs import prepare_inputs

#: Per-slot tree memory guard (MiB): two 7-core slots + the harness in a 24Gi pod.
GUARD_MIB = 10 * 1024.0
#: Host memory guard for a GPU run (T4 pods have 13Gi; the design keeps hosts under 10 GiB).
HOST_GUARD_MIB = 11 * 1024.0
MEM_TICK_S = 0.02
CPU_TICK_S = 1.0
RUN_TIMEOUT_S = 400.0
GPU_RUN_TIMEOUT_S = 900.0

_CHILD = r"""
import importlib, inspect, json, sys, time
spec = json.loads(sys.argv[1])
sys.path.insert(0, spec["dir"])
t0 = time.monotonic()
try:
    result = importlib.import_module("workload").main(*spec["paths"])
    if inspect.iscoroutine(result):
        result.close()
        raise TypeError("main returned a coroutine: drive async code with asyncio.run inside the body")
    status = {"ok": True, "result": result}
except MemoryError as e:
    status = {"ok": False, "error": "MemoryError: " + str(e)[:300]}
except Exception as e:
    name = type(e).__name__
    oom = name == "OutOfMemoryError" or "CUDA out of memory" in str(e)
    status = {"ok": False, "oom": oom, "error": name + ": " + str(e)[:300]}
status["wall_s"] = time.monotonic() - t0
if spec.get("gpu"):
    try:
        import torch
        if torch.cuda.is_available():
            status["torch_max_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
            status["torch_max_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            status["device_name"] = torch.cuda.get_device_name(0)
    except Exception:
        pass
with open(spec["status"], "w") as f:
    json.dump(status, f, default=str)
"""

_PROCFS = Path("/proc/self/smaps_rollup").exists()


def _smaps(pid: int) -> tuple[int, int] | None:
    """(Pss_Anon + Pss_Shmem, RssFile) in KiB, from procfs."""
    try:
        anon = 0
        with open(f"/proc/{pid}/smaps_rollup") as f:
            for line in f:
                if line.startswith(("Pss_Anon:", "Pss_Shmem:")):
                    anon += int(line.split()[1])
        rss_file = 0
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("RssFile:"):
                    rss_file = int(line.split()[1])
                    break
        return anon, rss_file
    except (OSError, ValueError, IndexError):
        return None


#: Every process of a run inherits this variable (a fresh token per run), so a process that left
#: the tree (a daemon whose parent exited is reparented to init, out of ``children()``) is still
#: found, sampled and killed.
RUN_TOKEN_VAR = "RT3_RUN_TOKEN"


def tagged(token: str) -> dict[int, float]:
    """pid -> create_time of every process carrying `token` in its environment."""
    out = {}
    for p in psutil.process_iter():
        try:
            if p.pid != os.getpid() and p.environ().get(RUN_TOKEN_VAR) == token:
                out[p.pid] = p.create_time()
        except (psutil.Error, OSError, SystemError):  # macOS raises SystemError from environ(); never kill the sampler
            continue
    return out


class TreeMemory:
    """The process tree's memory: cheap total RSS every tick, the PSS walk only on a new high."""

    def __init__(self, pid: int, procfs: bool | None = None, token: str | None = None):
        self.pid = pid
        self.token = token
        self.extra: set[int] = set()  # run processes found outside the tree (``adopt``)
        self.procfs = _PROCFS if procfs is None else procfs
        self.peak_mib = 0.0
        self.rss_peak_mib = 0.0
        self.n_procs_peak = 0
        self.walks = 0
        self.t_peak = 0.0
        self.seen: dict[int, float] = {}  # pid -> create_time, every process ever in the tree

    def adopt(self) -> None:
        """Find the run's processes that left the tree (by the run token): sampled from now on."""
        if self.token:
            tree = {p.pid for p in self.procs()}
            self.extra = set(tagged(self.token)) - tree

    def procs(self) -> list[psutil.Process]:
        out: dict[int, psutil.Process] = {}
        for pid in (self.pid, *sorted(self.extra)):
            try:
                root = psutil.Process(pid)
                for p in (root, *root.children(recursive=True)):
                    out.setdefault(p.pid, p)
            except psutil.Error:
                continue
        out = list(out.values())
        for p in out:
            try:
                self.seen.setdefault(p.pid, p.create_time())
            except psutil.Error:
                pass
        return out

    def walk(self, procs: list[psutil.Process]) -> float:
        """Sum of anonymous + shmem PSS, plus the largest file-backed RSS (MiB)."""
        self.walks += 1
        anon_kib, file_kib = 0, 0
        for p in procs:
            if self.procfs:
                r = _smaps(p.pid)
            else:  # no procfs: USS for the anonymous part, or RSS where USS is denied (macOS)
                try:
                    m = p.memory_full_info()
                    r = (int(m.uss) // 1024, max(0, int(m.rss - m.uss)) // 1024)
                except psutil.AccessDenied:
                    try:
                        r = (int(p.memory_info().rss) // 1024, 0)
                    except psutil.Error:
                        r = None
                except psutil.Error:
                    r = None
            if r:
                anon_kib += r[0]
                file_kib = max(file_kib, r[1])
        return (anon_kib + file_kib) / 1024

    def sample(self, now: float, guard_mib: float | None = None) -> tuple[float, float | None]:
        """(total RSS MiB, tree MiB if walked). Walks when the RSS total beats the tree peak,
        and when it is past the guard (so a kill is decided on tree memory, not RSS)."""
        procs = self.procs()
        rss = 0
        for p in procs:
            try:
                rss += p.memory_info().rss
            except psutil.Error:
                pass
        rss_mib = rss / 2**20
        self.rss_peak_mib = max(self.rss_peak_mib, rss_mib)
        self.n_procs_peak = max(self.n_procs_peak, len(procs))
        tree = None
        if rss_mib > self.peak_mib or (guard_mib and rss_mib > guard_mib):
            tree = self.walk(procs)
            if tree > self.peak_mib:
                self.peak_mib, self.t_peak = tree, now
        return rss_mib, tree


def _alive(seen: dict[int, float]) -> list[int]:
    """Pids from `seen` (pid -> create_time) still running (zombies and recycled pids excluded)."""
    out = []
    for pid, ct in seen.items():
        try:
            p = psutil.Process(pid)
            if abs(p.create_time() - ct) < 0.01 and p.status() != psutil.STATUS_ZOMBIE:
                out.append(pid)
        except psutil.Error:
            continue
    return out


def kill_tree(pgid: int | None, seen: dict[int, float]) -> None:
    """SIGKILL the workload's process group (its session leader's pid) and every process ever
    seen in its tree."""
    if pgid and pgid > 1:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    for pid in _alive(seen):
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


def _reap_check(pgid: int, seen: dict[int, float], wait_s: float = 2.0, token: str | None = None) -> int:
    """Kill the group (and, by `token`, every process of the run wherever it went), then wait for
    it to go; returns how many processes are still alive."""
    if token:
        seen.update(tagged(token))
    kill_tree(pgid, seen)
    deadline = time.monotonic() + wait_s
    left = _alive(seen)
    while left and time.monotonic() < deadline:
        time.sleep(0.05)
        left = _alive(seen)
    return len(left)


#: Per slot (thread): the processes of its previous run, checked before the next one starts.
_LAST: dict[int, dict[int, float]] = {}


def _stale() -> int:
    prev = _LAST.get(threading.get_ident()) or {}
    left = _alive(prev)
    if left:
        kill_tree(None, {p: prev[p] for p in left})
    return len(left)


def _spawn(harness_code: str, paths: list[str], workdir: Path, env: dict, gpu: bool = False):
    (workdir / "workload.py").write_text(harness_code)
    status_path = workdir / "status.json"
    spec = json.dumps({"dir": str(workdir), "paths": paths, "status": str(status_path), "gpu": gpu})
    proc = subprocess.Popen([sys.executable, "-c", _CHILD, spec], cwd=workdir, env=env, start_new_session=True)
    return proc, status_path


def run_workload(harness_code: str, paths: list[str], workdir: Path, timeout_s: float = RUN_TIMEOUT_S,
                 shared: bool = True, guard_mib: float | None = GUARD_MIB, tick_s: float = CPU_TICK_S,
                 mem_tick_s: float = MEM_TICK_S) -> dict:
    """``bench_cpu.measure.run_workload`` with the process-group kill, the tree sampler and the
    guard. `shared`: another workload shares the pod, so CPU comes from the process tree."""
    stale = _stale()
    source = "psutil" if shared else ("cgroup" if cgroup_cpu_seconds() is not None else "psutil")
    t0 = time.monotonic()
    token = uuid.uuid4().hex
    proc, status_path = _spawn(harness_code, paths, workdir, {**_base_env(1), RUN_TOKEN_VAR: token})
    pgid = proc.pid
    read = cgroup_cpu_seconds if source == "cgroup" else TreeCpu(proc.pid)
    mem = TreeMemory(proc.pid, token=token)
    base = read() or 0.0
    stamps: list[tuple[float, float]] = [(0.0, 0.0)]
    killed = {"why": "", "guard": False}
    done = threading.Event()
    sampler_cpu = {"s": 0.0}

    def sample() -> None:
        c0, next_cpu = time.thread_time(), tick_s
        while not done.wait(mem_tick_s):
            now = time.monotonic() - t0
            _rss, tree = mem.sample(now, guard_mib)
            if guard_mib and tree is not None and tree > guard_mib:
                killed.update(why=f"guard: tree {tree:.0f}MiB > {guard_mib:.0f}MiB", guard=True)
                kill_tree(pgid, mem.seen)
                break
            if now >= next_cpu:
                mem.adopt()
                used = (read() or 0.0) - base
                if source != "cgroup":
                    used = max(used, stamps[-1][1])
                stamps.append((now, used))
                next_cpu += tick_s
            if now > timeout_s:
                killed["why"] = f"timeout {timeout_s:.0f}s"
                kill_tree(pgid, mem.seen)
                break
        sampler_cpu["s"] = time.thread_time() - c0

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    _, _, ru = os.wait4(proc.pid, 0)
    wall = time.monotonic() - t0
    done.set()
    proc.returncode = 0  # reaped by wait4; keep Popen from waiting again
    sampler.join(timeout=5)
    leftover = _reap_check(pgid, mem.seen, token=token)
    _LAST[threading.get_ident()] = dict(mem.seen)
    child_cpu = ru.ru_utime + ru.ru_stime
    if source == "cgroup":
        stamps.append((wall, (read() or 0.0) - base))
    else:
        stamps.append((wall, max(stamps[-1][1], child_cpu)))
    series = per_second(stamps)
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    cpu_s = stamps[-1][1]
    ru_mib = float(_maxrss_mib(ru))
    tree = float(mem.peak_mib)
    return {
        "ok": bool(status.get("ok")) and not killed["why"],
        "censored": bool(killed["guard"]),
        "error": killed["why"] or status.get("error", "" if status else "no status (killed?)"),
        "ru_cpu_s": float(child_cpu),
        "cpu_source": source,
        "wall_s": float(wall),
        "cpu_s": float(cpu_s),
        "mean_cores": float(cpu_s / wall) if wall > 0 else 0.0,
        "peak_cores": float(cpu_grid.peak_window(series)),
        "peak_cores_1s": float(max(series, default=0.0)),
        "cpu_series": [round(x, 3) for x in series],
        # memory: ru_maxrss (k8s-2's label), the tree, and which one the label takes
        "peak_rss_mib": ru_mib,
        "ru_maxrss_mib": ru_mib,
        "tree_peak_mib": tree,
        "label_kind": "tree" if tree > ru_mib else "ru_maxrss",
        "rss_sum_peak_mib": float(mem.rss_peak_mib),
        "n_procs_peak": int(mem.n_procs_peak),
        "tree_t_peak_frac": float(min(1.0, mem.t_peak / wall)) if wall > 0 else 1.0,
        "sampler_walks": int(mem.walks),
        "sampler_cpu_s": float(sampler_cpu["s"]),
        "n_procs_seen": len(mem.seen),
        "leftover_procs": int(leftover),
        "stale_procs": int(stale),
        "procfs": _PROCFS,
        "result": status.get("result"),
    }


def measure_run(harness_code: str, inputs: list[dict], seed: int, timeout_s: float = RUN_TIMEOUT_S,
                shared: bool = True, guard_mib: float | None = GUARD_MIB) -> dict:
    with tempfile.TemporaryDirectory(prefix="rt3-") as d:
        workdir = Path(d)
        t0 = time.monotonic()
        paths, sizes, meta = prepare_inputs(inputs, workdir, seed)
        prep_s = time.monotonic() - t0
        out = run_workload(harness_code, paths, workdir, timeout_s, shared=shared, guard_mib=guard_mib)
    out.update(input_bytes=sizes, input_meta=meta, prep_s=prep_s, kernel=os.uname().release)
    return out


# ── GPU: ``bench_gpu.measure.run_workload`` with the same group kill and a host-memory guard ──


def run_gpu_workload(harness_code: str, paths: list[str], workdir: Path, timeout_s: float = GPU_RUN_TIMEOUT_S,
                     tick_s: float = 0.5, gpus: list[int] | None = None,
                     host_guard_mib: float | None = HOST_GUARD_MIB) -> dict:
    """NVML every `tick_s` (``memory.used`` peak, utilization), CUDA OOM = censored (the station
    climbs it to an L40S); the host tree sampled too: past `host_guard_mib` the run is killed and
    failed (not censored: a bigger GPU would not help), so the T4 pod (13Gi) survives."""
    stale = _stale()
    read, total_mib = _nvml(gpus)
    base = [m for m, _u in read()] if read else []
    env = _base_env(1)
    if gpus is not None:
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, gpus))
    pinned = gpus is not None and gpu_count() > len(gpus)
    cpu0 = None if pinned else cgroup_cpu_seconds()
    t0 = time.monotonic()
    token = uuid.uuid4().hex
    proc, status_path = _spawn(harness_code, paths, workdir, {**env, RUN_TOKEN_VAR: token}, gpu=True)
    pgid = proc.pid
    mem = TreeMemory(proc.pid, token=token)
    samples: list[tuple[float, list[float], list[float]]] = []
    killed = {"why": ""}
    done = threading.Event()

    def sample() -> None:
        next_gpu, next_adopt = tick_s, 1.0
        while not done.wait(0.1):
            now = time.monotonic() - t0
            if now >= next_adopt:
                mem.adopt()
                next_adopt += 1.0
            _rss, tree = mem.sample(now, host_guard_mib)
            if host_guard_mib and tree is not None and tree > host_guard_mib:
                killed["why"] = f"host guard: tree {tree:.0f}MiB > {host_guard_mib:.0f}MiB"
                kill_tree(pgid, mem.seen)
                break
            if read and now >= next_gpu:
                try:
                    r = read()
                    samples.append((now, [m for m, _u in r], [u for _m, u in r]))
                except Exception:  # noqa: BLE001
                    pass
                next_gpu += tick_s
            if now > timeout_s:
                killed["why"] = f"timeout {timeout_s:.0f}s"
                kill_tree(pgid, mem.seen)
                break

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    _, _, ru = os.wait4(proc.pid, 0)
    wall = time.monotonic() - t0
    done.set()
    proc.returncode = 0
    sampler.join(timeout=5)
    leftover = _reap_check(pgid, mem.seen, token=token)
    _LAST[threading.get_ident()] = dict(mem.seen)
    cpu1 = None if pinned else cgroup_cpu_seconds()
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    labels = summarize(samples, base, wall)
    ru_mib = float(_maxrss_mib(ru))
    return {
        "ok": bool(status.get("ok")) and not killed["why"],
        "censored": bool(status.get("oom")) and not killed["why"],
        "error": killed["why"] or status.get("error", "" if status else "no status (killed?)"),
        "wall_s": float(wall),
        "device_total_mib": float(total_mib),
        "device_name": status.get("device_name", ""),
        "n_gpus_visible": len(base),
        "base_mem_mib": float(sum(base)),
        **labels,
        "torch_max_reserved_mib": float(status.get("torch_max_reserved_mib") or 0.0),
        "torch_max_allocated_mib": float(status.get("torch_max_allocated_mib") or 0.0),
        "mean_cpu_cores": float((cpu1 - cpu0) / wall) if cpu0 is not None and cpu1 is not None and wall > 0
        else float((ru.ru_utime + ru.ru_stime) / wall) if wall > 0 else 0.0,
        "n_samples": len(samples),
        "host_ru_maxrss_mib": ru_mib,
        "host_tree_peak_mib": float(mem.peak_mib),
        "leftover_procs": int(leftover),
        "stale_procs": int(stale),
        "result": status.get("result"),
    }


def measure_gpu_run(harness_code: str, inputs: list[dict], seed: int, timeout_s: float = GPU_RUN_TIMEOUT_S,
                    gpus: list[int] | None = None, host_guard_mib: float | None = HOST_GUARD_MIB) -> dict:
    with tempfile.TemporaryDirectory(prefix="rt3g-") as d:
        workdir = Path(d)
        t0 = time.monotonic()
        paths, sizes, meta = prepare_inputs(inputs, workdir, seed)
        prep_s = time.monotonic() - t0
        out = run_gpu_workload(harness_code, paths, workdir, timeout_s, gpus=gpus, host_guard_mib=host_guard_mib)
    out.update(input_bytes=sizes, input_meta=meta, prep_s=prep_s)
    return out


__all__ = ["GUARD_MIB", "HOST_GUARD_MIB", "SLOT_CORES", "TreeMemory", "kill_tree", "measure_gpu_run", "measure_many",
           "measure_run", "run_gpu_workload", "run_workload", "slot_cpus"]
