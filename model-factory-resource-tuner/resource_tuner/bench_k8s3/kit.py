"""The generator kit: everything a family module (``fam_*.py``) imports.

A family is one function ``make(rng: Random) -> dict`` plus its ``Family`` entry. The dict is
RightSizeCPU's shape (``bench_cpu.workloads``): ``imports`` (module text), ``body`` (the task
function's body, returning a small dict), ``inputs`` (spec dicts), ``knobs`` (hidden; recorded for
slicing only), optional ``helpers`` (module-level code after the imports: a process pool pickles
its worker by name) and ``preamble`` (lines before the imports: thread caps that must be set before
a library loads). No ``func_name``: ``workloads`` draws it, and the environment's name, from a
neutral pool so no family's name is ever in the code a model reads.

Conventions this kit encodes (the tests hold every family to them):

- CPU families: pools of at most 6 (``POOLS``; a measurement slot is 7 pinned cores), declared in
  a form ``bench_cpu.features.declared_pools`` parses (``max_workers=k``, ``n_jobs=k``,
  ``set_num_threads(k)``, ``os.environ["OMP_NUM_THREADS"] = "k"`` in a preamble, ...); every
  pool explicitly sized (an unsized pool follows ``os.process_cpu_count()``: 7 in the slot, 16 on
  a node). ``Family.cores`` gives the effective demand of nested pools (processes x threads).
- Every family reads ``TIME_BUDGET_S`` (``budget``) and repeats a pass until it is spent
  (``loop``). A pass must reach the peak by a bound in the code (a ``range(N)`` literal, the
  input's length), never by elapsed time, and drop what it accumulated at its end, so the label
  does not move with node speed or the co-tenant slot (r3 M5 / M7).
- Work scales with the input: a family whose peak is set by literals reads a work list (episodes,
  prompts, items) and derives its work from its length (r3 M4).
- No network, no row counts as literals, no CUDA tokens in CPU code (``bench_all.features.
  CUDA_TOKENS``: write ``torch.device("cpu")`` inline, never ``device = ...``), a CUDA token in GPU
  code, no Kubernetes tokens, imports only from the image (``envs.CPU_MODULES`` / ``GPU_MODULES``
  + the stdlib), including inside code strings run in subprocesses.
- Async orchestration lives in a module-level ``async def`` and is driven from the body with
  ``ASYNC_DRIVE`` (a one-shot thread running ``asyncio.run``): valid in the Flyte task (an event
  loop is running there), in the harness and in the Kubernetes twin.
- An LLM call is ``chat_client()``'s ``client.complete(messages)``: it serializes the request (what
  a real client does), then waits ``latency_ms`` (the call's cost is latency, not CPU) and returns
  ``reply_words`` deterministic words. Agentic families measure orchestration, not inference.

Pure logic: no flyte.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from random import Random

from ..bench.workloads import Family as _BenchFamily
from ..bench.workloads import _floats, _log_uniform, _norm_ppf, _strs, array, col

CATEGORIES = ("agentic", "rl", "data", "gpu")
NOVELTY = ("familiar", "new_library")

#: H-2's ``big`` profile: pools stop at 6 (7 pinned cores a slot), 30-60 s budgets.
POOLS = (1, 2, 2, 3, 4, 4, 6, 6)
BUDGETS = (30, 45, 60)
#: RightSizeGPU big's budgets.
GPU_BUDGETS = (45, 60, 90)
MAX_POOL = 6


@dataclass(frozen=True)
class Family(_BenchFamily):
    """``bench.workloads.Family`` (``name, memory_driver, make, packages, size_range, notes``)
    plus the addendum's tags, all fixed before any measurement:

    - ``category``: agentic | rl | data | gpu (the fold draw stratifies on it);
    - ``process_tree``: the workload runs more than one process at a time (the tree label
      matters; the pilot gate checks tree > ru_maxrss);
    - ``novelty``: ``familiar`` (only libraries and API tokens k8s-2 training already has) or
      ``new_library``;
    - ``gpu``: measured on the GPU harness (T4, climbing to an L40S);
    - ``reserve``: only used if an active family fails the pilot gates (``workloads.RESERVE``);
    - ``estimate``: knobs -> rough peak GiB at 1x (generators resample above a cap; the smoke
      test runs the family's cheapest task);
    - ``cores``: knobs -> effective cores of nested pools (default: the largest pool knob).
    """

    category: str = "data"
    process_tree: bool = False
    novelty: str = "familiar"
    gpu: bool = False
    reserve: bool = False
    estimate: Callable[[dict], float] | None = None
    cores: Callable[[dict], int] | None = None

    def effective_cores(self, knobs: dict) -> int:
        if self.cores is not None:
            return int(self.cores(knobs))
        return int(max([v for k, v in knobs.items() if k in POOL_KNOBS and isinstance(v, int)] or [1]))


#: Knob names that carry a pool size.
POOL_KNOBS = ("threads", "processes", "workers", "readers", "jobs", "pool")


def budget(rng: Random, gpu: bool = False) -> str:
    return f'TIME_BUDGET_S = float(os.environ.get("TIME_BUDGET_S", "{rng.choice(GPU_BUDGETS if gpu else BUDGETS)}"))'


def loop(lines: list[str], counter: str = "passes") -> list[str]:
    """`lines` repeated until the time budget is spent (``bench_cpu.workloads._loop``)."""
    return ["t0 = time.monotonic()", f"{counter} = 0", "while time.monotonic() - t0 < TIME_BUDGET_S:",
            *[f"    {line}" for line in lines], f"    {counter} += 1"]


def indent(lines: list[str], n: int = 4) -> list[str]:
    return [" " * n + ln for ln in lines]


def table(name: str, fmt: str, rows: int, columns: list[dict], scales: bool = True, **extra) -> dict:
    """``bench.workloads.table`` with the addendum's table keys (``inputs`` module docstring)."""
    return {"name": name, "fmt": fmt, "rows": int(rows), "columns": columns, "scales": scales, **extra}


def log_uniform(rng: Random, lo: float, hi: float) -> float:
    return _log_uniform(rng, lo, hi)


def resample(rng: Random, draw: Callable[[Random], dict], estimate: Callable[[dict], float], cap_gib: float,
             tries: int = 200) -> dict:
    """Knobs from `draw` until `estimate` <= `cap_gib` (the last draw if none fits)."""
    k = draw(rng)
    for _ in range(tries):
        if estimate(k) <= cap_gib:
            return k
        k = draw(rng)
    return k


#: Drive a module-level coroutine from a (sync) body: valid in the Flyte task, harness and twin.
ASYNC_DRIVE = "with ThreadPoolExecutor(max_workers=1) as loop_thread:\n    {out} = loop_thread.submit(asyncio.run, {call}).result()"

_WORDS = ("the", "result", "shows", "that", "value", "of", "table", "is", "within", "range", "for", "each",
          "record", "and", "summary", "next")

def chat_client(with_async: bool = False) -> str:
    """The chat client agentic families call (module-level helper text; needs ``json`` and
    ``time``, and ``asyncio`` `with_async`). ``client.complete(messages)`` /
    ``await client.acomplete(messages)``."""
    out = f'''WORDS = {_WORDS!r}


class ChatClient:
    """A chat-completions client: each call serializes its request and waits for the reply."""

    def __init__(self, latency_ms, reply_words):
        self.latency_s, self.reply_words, self.calls = latency_ms / 1000, reply_words, 0

    def _reply(self, request):
        self.calls += 1
        k = self.calls + len(request)
        return " ".join(WORDS[(k + 7 * i) % len(WORDS)] for i in range(self.reply_words))

    def complete(self, messages):
        request = json.dumps({{"model": "assistant", "messages": messages}})
        time.sleep(self.latency_s)
        return self._reply(request)'''
    if with_async:
        out += '''

    async def acomplete(self, messages):
        request = json.dumps({"model": "assistant", "messages": messages})
        await asyncio.sleep(self.latency_s)
        return self._reply(request)'''
    return out


def gib(n_bytes: float) -> float:
    return n_bytes / 2**30


__all__ = [
    "ASYNC_DRIVE",
    "BUDGETS",
    "CATEGORIES",
    "GPU_BUDGETS",
    "MAX_POOL",
    "NOVELTY",
    "POOLS",
    "POOL_KNOBS",
    "Family",
    "_floats",
    "_norm_ppf",
    "_strs",
    "array",
    "budget",
    "chat_client",
    "col",
    "gib",
    "indent",
    "log_uniform",
    "loop",
    "math",
    "resample",
    "table",
]
