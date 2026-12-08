"""Agentic families (CPU): orchestration memory and CPU around a chat client whose cost is latency.

The design (r4 §3) lists seven: ``agent_context``, ``agent_fanout``, ``agent_sandbox``,
``agent_memory_store``, ``eval_harness``, ``agent_local_infer``, ``synth_data_pipeline``.
``agent_context`` is the reference implementation the others follow. Each family's time model
(``*_seconds``) keeps one pass at 2x under ``PASS_LIMIT_S`` on the cluster; draws that do not fit
are resampled. Where a work count (tasks, seeds, items) decides both the pass time and the peak, it
is set from a pass time drawn log-uniform below the limit (``_fill``): rt3-pilot-1 showed that a
uniform count filtered by the time model keeps only small draws (agent_context, agent_fanout,
synth_data_pipeline and eval_harness never left the ~160 MiB floor ``ru_maxrss`` inherits on the
cluster).

``agent_context`` (history_growth): a multi-turn agent loop per task of a JSONL work list. Each
turn re-serializes the conversation into a request (``client.complete``), appends the reply and a
tool result (a document from the task's record, up to ~50k words, rendered as JSON text, parsed
back into objects, or as a text page), and optionally checkpoints the conversation (the whole of
it each turn, its last two messages, or nothing). A truncation window (the last messages) and a
clip (long tool results cut to a prefix) bound what is sent, not what is kept. Episodes run on a
thread pool (the client waits, so threads overlap their latency); what each episode returns (every
checkpoint, the final conversation, or a score) is kept until the pass ends. Memory: episodes x
the retained part, quadratic in turns with full checkpoints; CPU: one core at most (serialization
under the GIL), the rest is waiting. The task count is the input's row count, so the peak scales
with the input unless only scores are kept.

``agent_fanout`` (task_fanout): a planner fans a JSONL work list out to asyncio sub-agents
(``client.acomplete``), each holding its own history (its task's documents re-serialized, then
replies and tool results over a few turns). Where concurrency is bounded decides memory: every task
created at once with its context built up front (N contexts), every task created at once with the
semaphore inside (N small frames, `concurrency` live histories), or a fixed set of workers pulling
tasks from the file as they go (`concurrency` histories, the work list never materialized).
Tool results are documents rendered as JSON or as text pages. Results are kept (every final
transcript, N of them) or reduced into an aggregate. CPU: one event loop thread. The peak scales
with the task count except for gated workers that keep nothing.

``agent_sandbox`` (interpreter_count): tool calls run generated analysis code (numpy or pandas on
the task's own npy / Parquet input) in child interpreters, `workers` at a time from a thread pool:
a fresh ``sys.executable -c`` per call, or long-lived workers fed code over a pipe whose namespace
is either kept between calls (the previous call's frame is still alive while the next loads) or
reset. Memory: concurrent interpreters x (imports + the snippet's working set, which scales with
the input), so the tree label, not ``ru_maxrss``, sees it. CPU: up to `workers` single-threaded
children (BLAS pinned to one thread in the child environment, pyarrow ``use_threads=False``).

``agent_memory_store`` (index_structure): an agent's vector memory over an npy of embeddings: numpy
brute force (fp32: a query batch x N score matrix plus ``argpartition``'s int64 copy; the store
normalized in place, into a copy, or into a copy with the original released) or fp16 storage
scanned in fp32 chunks; faiss ``IndexFlatIP``, ``IndexIVFFlat`` (k-means on a sample) or
``IndexHNSWFlat`` (graph links per vector), added in one shot or in batches (vector regrowth).
Threads: an ``OMP_NUM_THREADS`` / ``OPENBLAS_NUM_THREADS`` preamble (and
``faiss.omp_set_num_threads``). The peak scales with the vector count throughout.

``eval_harness`` (retention): items (JSONL, with test cases) x samples from the client, each
sample's code exec-scored in a process pool (fork or spawn) against a numpy reference over the
item's cases; either every transcript (prompt, completion, program, per-case trace) is kept and
written as one report, or scores stream to a JSONL file. The scoring processes hold the eval set
(``pd.read_json``): each worker loads its own copy (spawned workers import numpy and pandas), or
the parent loads it once before a fork pool and the workers share it; kept as the frame (case
dicts as Python objects: fork copies the pages whose refcounts change) or as an int64 array per
item. Memory: items x samples x transcript when kept (scales with the input), plus the workers'
interpreters and eval sets: the process tree, which rt3-pilot-1 never saw above ``ru_maxrss``
while workers held nothing; CPU: the pool.

``agent_local_infer`` (prefill_reuse): a random-init torch decoder on CPU as the agent's local
model, replaying a chat log (the input) and answering its last few messages: one KV cache for the
whole conversation, each message prefilled once, or a fresh cache and a full re-prefill of the
history every turn (attention naive, materializing heads x ctx^2 scores, or SDPA; logits for every
position or the last). Memory: re-prefill transients grow with the context, quadratically for
naive attention (the input's message count); reuse holds only the cache. CPU: torch intra-op
threads (``set_num_threads``), busy in prefill GEMMs, mostly idle in decode.

``synth_data_pipeline`` (stage_buffering): seeds (JSONL) -> generated samples (the client, from a
thread pool, prompted with few-shot examples taken from the seed file) -> quality filter -> exact
dedup on the normalized instruction -> JSONL or Parquet output. Each sample is a record with its
prompt and a training text (prompt + response). Either every stage materializes its whole output
(all generations, the filtered list, the dedup dict, the serialized output) or generators run end
to end with a window of seeds in flight, a set of seen keys, and Parquet row groups. Duplicate
structure comes from a Zipf topic column. Memory: all generations (seeds x samples x the training
text: the prompt's length sets it) vs a window plus unique keys; CPU: one core.
"""

from __future__ import annotations

import re
from random import Random

from .kit import (
    ASYNC_DRIVE,
    POOLS,
    Family,
    array,
    budget,
    chat_client,
    col,
    gib,
    indent,
    log_uniform,
    loop,
    resample,
    table,
)


#: Bytes a word costs: input text (``inputs``' Zipf ``w<id>`` words) and the client's replies.
_DOC_WORD_B = 3.8
_REPLY_WORD_B = 5.4


def _ctx_sizes(k: dict) -> tuple[float, float]:
    """(tool result, reply) bytes: one document rendered (JSON or text), one reply."""
    return _DOC_WORD_B * k["body_words"] + 90, _REPLY_WORD_B * k["reply_words"]


def _ctx_request(k: dict) -> float:
    """Bytes serialized into one request (the window and the clip bound what is sent)."""
    d, r = _ctx_sizes(k)
    sent_tool = min(d, k["clip"]) if k["clip"] else d
    turns = k["turns"]
    msgs = (turns + 1) / 2 * 2 if k["window"] is None else min(k["window"], turns + 1)
    return msgs / 2 * (sent_tool + r) + 300


def _agent_context_estimate(k: dict) -> float:
    """Rough peak at 1x: tasks x the kept part of each episode, plus the parsed work list and the
    live episodes (each holds its conversation and the request being serialized)."""
    d, r = _ctx_sizes(k)
    turns, pair = k["turns"], d + r + 330  # one turn: the reply and the tool result (+ dicts)
    saved = {"full": turns * (turns + 1) / 2 * pair, "delta": turns * pair, "none": 0.0}[k["checkpoints"]]
    per_episode = {"checkpoints": saved, "final": turns * pair, "scores": 0.0}[k["retain"]]
    work = k["n_tasks"] * k["docs"] * (d + 420)
    live = k["workers"] * (turns * pair * 2 + saved)
    return gib(k["n_tasks"] * per_episode * 1.1 + work + live) + 0.06


def _agent_context_seconds(k: dict) -> float:
    """One pass at 2x (laptop seconds x ``SLOW_NODE``): the client's latency overlapped across the
    workers, plus serialization, rendering and reply generation under the GIL (one core)."""
    d, r = _ctx_sizes(k)
    turns, pair = k["turns"], d + r
    n = 2 * k["n_tasks"]
    calls = n * turns
    saved = {"full": turns * (turns + 1) / 2 * pair, "delta": turns * pair, "none": 0.0}[k["checkpoints"]]
    escaped = k["tool_format"] == "json" and not k["tool_parse"]  # JSON text inside JSON: every quote escaped
    rate = 0.8e9 if escaped else 1.6e9
    render = calls * d * ((1 / 0.8e9 + (1 / 1.5e9 if k["tool_parse"] else 0.0)) if k["tool_format"] == "json"
                          else 1 / 4e9)
    # checkpoints serialize at ~60% of the request rate: each is a fresh, ever larger string to allocate
    serial = n * (turns * _ctx_request(k) / rate + saved / (0.6 * rate))
    cpu = serial + render + calls * (k["reply_words"] * 1.5e-7 + 40e-6)
    return SLOW_NODE * cpu + _sleeps(calls, k["latency_ms"], k["workers"])


def _draw_context(rng: Random) -> dict:
    fmt = rng.choice(["json", "text"])
    clip = rng.choice([None, None, 2000, 8000])
    k = {"workers": rng.choice(POOLS), "turns": rng.choice([6, 12, 24, 36]), "latency_ms": rng.choice([0.25, 0.5, 1]),
         "reply_words": rng.choice([20, 80, 300]), "window": rng.choice([None, None, 4, 8]), "clip": clip,
         "checkpoints": rng.choice(["full", "full", "delta", "none"]),
         "retain": rng.choice(["checkpoints", "checkpoints", "final", "final", "scores"]), "tool_format": fmt, "tool_parse": fmt == "json" and clip is None and rng.random() < 0.4,
         "docs": rng.choice([2, 4, 8]), "body_words": rng.choice([2000, 8000, 20000, 50000]),
         "prompt_len": rng.choice([64, 256])}
    # the task count from the pass time; the work list (tasks x docs x a document) stays under ~0.5 GB
    cap = 5e8 / (k["docs"] * _ctx_sizes(k)[0])
    return _fill(rng, k, "n_tasks", _agent_context_seconds, MIN_ROWS, max(MIN_ROWS, min(3000, cap)),
                 target=(3.0, 0.75 * PASS_LIMIT_S))


def _agent_context(rng: Random) -> dict:
    # a tighter time limit: the pass model ran up to ~1.3x low on the container's measured passes
    k = resample(rng, _draw_context,
                 _fit(_agent_context_estimate, _agent_context_seconds, 0.8 * PASS_LIMIT_S, FLOOR_GIB), 4.0)
    turns, window, clip, checkpoints, retain = k["turns"], k["window"], k["clip"], k["checkpoints"], k["retain"]
    sent = "messages" if window is None else f"messages[:2] + messages[2:][-{window}:]"
    if clip:
        sent = f"clipped({sent}, {clip})"
    episode = ["def run_episode(task):",
               '    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["prompt"]}]',
               "    saved = []",
               f"    for turn in range({turns}):",
               f"        reply = client.complete({sent})",
               '        doc = task["documents"][turn % len(task["documents"])]']
    if k["tool_format"] == "json":
        episode.append("        raw = json.dumps(doc)  # the tool's response")
    else:
        episode.append('        raw = f"# {doc[\'title\']}\\n\\n{doc[\'body\']}\\n\\nrelevance: {doc[\'score\']:.3f}"  # the tool\'s response')
    episode += ['        messages.append({"role": "assistant", "content": reply})',
                f'        messages.append({{"role": "tool", "content": {"json.loads(raw)" if k["tool_parse"] else "raw"}}})']
    if checkpoints == "full":
        episode.append("        saved.append(json.dumps(messages))")
    elif checkpoints == "delta":
        episode.append("        saved.append(json.dumps(messages[-2:]))")
    episode.append({"checkpoints": "    return saved", "final": "    return messages",
                    "scores": "    return sum(len(m['content']) for m in messages if m['role'] == 'assistant')"}[retain])
    body = [budget(rng), f"client = ChatClient(latency_ms={k['latency_ms']}, reply_words={k['reply_words']})", *episode,
            "with open(tasks_path) as f:", "    work = [json.loads(line) for line in f]",
            f"with ThreadPoolExecutor(max_workers={k['workers']}) as pool:",
            *indent(loop(["kept = list(pool.map(run_episode, work))", "n_kept = len(kept)", "del kept"])),
            'return {"passes": passes, "episodes": len(work)}']
    h = ['SYSTEM = "You are a research assistant. Answer from the documents the search tool returns."', "", "", chat_client()]
    if clip:  # long tool results are cut in the request, kept whole in the history
        h += ["", "", "def clipped(messages, limit):",
              '    return [{"role": m["role"], "content": m["content"][:limit]} if m["role"] == "tool" else m for m in messages]']
    helpers = "\n".join(h)
    k["n_tasks"] = _clear_rows(k["n_tasks"], helpers, "\n".join(body))
    nest = {"field": "documents", "len": k["docs"],
            "columns": [col("title", "str", len=24), col("body", "text", words=k["body_words"], vocab=20_000),
                        col("score", "f64")]}
    inputs = [table("tasks", "jsonl", k["n_tasks"], [col("task_id", "i64", distinct=1 << 40),
                                                     col("prompt", "str", len=k["prompt_len"])], nest=nest)]
    return {"imports": "import json\nimport os\nimport time\nfrom concurrent.futures import ThreadPoolExecutor",
            "helpers": helpers, "body": "\n".join(body), "inputs": inputs, "knobs": k}


# ── shared ──────────────────────────────────────────────────────────────

_INT = re.compile(r"(?<![\w.])(\d+)(?![\w.])")
#: One pass at 2x must fit well inside the shortest budget (a pass that starts at the end of the
#: budget runs to completion; the pilot gate allows a 50% overrun): 40% of the 30 s budget. The
#: ``*_seconds`` models are calibrated to single 2x passes on an M-series laptop (round 26) times
#: ``SLOW_NODE``, the cluster's slowdown measured in the pilot (rt3-pilot-1: passes 1.5-3x longer).
PASS_LIMIT_S = 12.0
SLOW_NODE = 2.5


def _clear_rows(rows: int, *texts: str) -> int:
    """`rows` moved off every integer literal in the code (no row count as a literal)."""
    lits = {int(x) for t in texts for x in _INT.findall(t)}
    while rows in lits:
        rows += 1
    return rows


#: Least 1x estimate the rescaled families accept: every CPU run's ru_maxrss sits on a ~160 MiB
#: floor on the cluster, so a smaller task's 0.5x run would not leave it.
FLOOR_GIB = 0.3


def _fit(estimate, seconds, limit_s: float = PASS_LIMIT_S, floor_gib: float = 0.0):
    """`estimate` for draws whose pass fits the time limit at 2x and whose peak is at least
    `floor_gib`, else infinite (``resample``)."""
    def fit(k: dict) -> float:
        e = estimate(k)
        return e if seconds(k) <= limit_s and e >= floor_gib else float("inf")
    return fit


#: Work lists start at this many rows: ``scale_input`` floors a run's rows at 64, so a smaller list
#: would make the 0.5x run (and, under 32 rows, the 2x run) the same 64-row input.
MIN_ROWS = 140


def _sleeps(calls: float, latency_ms: float, overlap: float) -> float:
    """Wall seconds of `calls` client waits overlapped `overlap` at a time (a sleep overshoots:
    ~1.5x + 0.1 ms measured in a container; not scaled by ``SLOW_NODE``, it is not CPU)."""
    return calls * (1.5 * latency_ms + 0.1) / 1000 / overlap


def _fill(rng: Random, k: dict, key: str, seconds, lo: float, hi: float, target=(1.5, 0.85 * PASS_LIMIT_S)) -> dict:
    """`k[key]` (a work count the pass time is linear in) set so the 2x pass takes a log-uniform
    share of the limit, clamped to [`lo`, `hi`]: a uniform draw of the count filtered by the time
    model keeps mostly the small, cheap draws, and the memory drivers would then rarely matter."""
    k[key] = 1000
    per = seconds(k) / 1000
    k[key] = int(min(hi, max(lo, log_uniform(rng, *target) / per)))
    return k


# ── agent_fanout ────────────────────────────────────────────────────────


def _fanout_sizes(k: dict) -> tuple[float, float, float, float]:
    doc = _DOC_WORD_B * k["body_words"] + 80
    task = k["docs"] * (doc + 420) + k["prompt_len"] + 700  # the parsed record
    ctx = k["docs"] * (doc + 260) + k["prompt_len"] + 600  # system + prompt + documents re-serialized
    grown = k["turns"] * (_REPLY_WORD_B * k["reply_words"] + doc + 380)  # replies and tool results
    return doc, task, ctx, grown


def _agent_fanout_estimate(k: dict) -> float:
    _, task, ctx, grown = _fanout_sizes(k)
    n, live = k["n_tasks"], min(k["n_tasks"], k["concurrency"])
    work = (live if k["create"] == "gated" else n) * task
    # a live history: its messages, plus the request being serialized (about as large)
    state = {"prebuilt": n * ctx + live * (grown + ctx), "eager": live * (2 * ctx + grown) + n * 2500,
             "gated": live * (2 * ctx + grown)}[k["create"]]
    kept = n * (ctx + grown) if k["retain"] == "transcripts" else 0.0
    return gib(work + state + kept) + 0.04


def _agent_fanout_seconds(k: dict) -> float:
    """One pass at 2x: the event loop's CPU (parsing, serialization of every request, tool results,
    replies; ``SLOW_NODE``) plus the client's waits overlapped `concurrency` at a time."""
    doc, _, ctx, grown = _fanout_sizes(k)
    n, turns = 2 * k["n_tasks"], k["turns"]
    calls = n * turns
    step = grown / turns
    requests = turns * ctx + turns * (turns - 1) / 2 * step
    kept = ctx + grown if k["retain"] == "transcripts" else 0.0
    json_docs = k["tool_format"] == "json"  # JSON text inside each request: every quote escaped
    serial = (n * (requests + kept) / (0.8e9 if json_docs else 1.6e9)
              + n * k["docs"] * doc * (1 + turns / k["docs"]) / (1.6e9 if json_docs else 4e9))
    cpu = serial + n * k["docs"] * doc / 1.5e9 + calls * (k["reply_words"] * 1.5e-7 + 35e-6) + n * 100e-6
    return SLOW_NODE * cpu + _sleeps(calls, k["latency_ms"], min(k["concurrency"], n))


def _draw_fanout(rng: Random) -> dict:
    k = {"docs": rng.choice([2, 4, 8]), "body_words": rng.choice([1000, 4000, 12000, 30000]),
         "tool_format": rng.choice(["json", "text"]),
         "prompt_len": rng.choice([64, 256]), "turns": rng.choice([2, 3, 4, 6]), "reply_words": rng.choice([20, 100, 400]),
         "latency_ms": rng.choice([0.5, 1, 2]), "concurrency": rng.choice([8, 16, 32, 64, 128, 256]),
         "create": rng.choice(["prebuilt", "eager", "gated"]),
         "retain": rng.choice(["transcripts", "transcripts", "aggregate"])}
    # the task count from the pass time; the work list stays under ~0.5 GB
    cap = 5e8 / _fanout_sizes(k)[1]
    return _fill(rng, k, "n_tasks", _agent_fanout_seconds, 300, min(30000, cap), target=(3.0, 0.85 * PASS_LIMIT_S))


def _agent_fanout(rng: Random) -> dict:
    k = resample(rng, _draw_fanout, _fit(_agent_fanout_estimate, _agent_fanout_seconds, floor_gib=FLOOR_GIB), 4.0)
    c = k["concurrency"]
    if k["retain"] == "transcripts":
        finish = ["    return json.dumps(messages)"]
    else:
        finish = ['    totals["agents"] += 1', '    totals["chars"] += sum(len(m["content"]) for m in messages)',
                  "    return None"]
    h = ['SYSTEM = "You are a sub-agent of a planner. Complete the assigned step from the documents provided."',
         "", "", chat_client(with_async=True), "", "",
         "def render(doc):", (
             "    return json.dumps(doc)" if k["tool_format"] == "json" else
             '    return f"# {doc[\'title\']}\\n\\n{doc[\'body\']}\\n\\nrelevance: {doc[\'score\']:.3f}"'), "", "",
         "def build_context(task):",
         '    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["prompt"]}]',
         '    for doc in task["documents"]:',
         '        messages.append({"role": "tool", "content": render(doc)})',
         "    return messages", "", "",
         "async def converse(messages, task, client):",
         f"    for turn in range({k['turns']}):",
         "        reply = await client.acomplete(messages)",
         '        messages.append({"role": "assistant", "content": reply})',
         '        doc = task["documents"][turn % len(task["documents"])]',
         '        messages.append({"role": "tool", "content": render(doc)})',
         "    return messages", "", ""]
    totals = '    totals = {"agents": 0, "chars": 0}'
    summary = ('    return {"agents": len(results), "kept": sum(r is not None for r in results), '
               '"chars": totals["chars"]}')
    load = ["    with open(path) as f:", "        work = [json.loads(line) for line in f]"]
    if k["create"] == "prebuilt":  # every sub-agent's context is built when its task is created
        h += ["async def sub_agent(messages, task, client, sem, totals):", "    async with sem:",
              "        messages = await converse(messages, task, client)", *finish, "", "",
              "async def run_agents(path, client):", *load, f"    sem = asyncio.Semaphore({c})", totals,
              "    results = await asyncio.gather(",
              "        *[sub_agent(build_context(task), task, client, sem, totals) for task in work])", summary]
    elif k["create"] == "eager":  # every task created at once, the semaphore inside
        h += ["async def sub_agent(task, client, sem, totals):", "    async with sem:",
              "        messages = await converse(build_context(task), task, client)", *finish, "", "",
              "async def run_agents(path, client):", *load, f"    sem = asyncio.Semaphore({c})", totals,
              "    results = await asyncio.gather(*[sub_agent(task, client, sem, totals) for task in work])", summary]
    else:  # a fixed set of workers pulls tasks from the file as it goes
        h += ["async def sub_agent(task, client, totals):",
              "    messages = await converse(build_context(task), task, client)", *finish, "", "",
              "async def run_agents(path, client):", totals, "    results = []", "",
              "    async def worker(work):", "        for task in work:",
              "            results.append(await sub_agent(task, client, totals))", "",
              "    with open(path) as f:", "        work = (json.loads(line) for line in f)",
              f"        await asyncio.gather(*[worker(work) for _ in range({c})])", summary]
    drive = ASYNC_DRIVE.format(out="summary", call="run_agents(tasks_path, client)").split("\n")
    body = [budget(rng), f"client = ChatClient(latency_ms={k['latency_ms']}, reply_words={k['reply_words']})",
            *loop(drive), 'return {"passes": passes, "agents": summary["agents"], "kept": summary["kept"]}']
    helpers = "\n".join(h)
    k["n_tasks"] = _clear_rows(k["n_tasks"], helpers, "\n".join(body))
    nest = {"field": "documents", "len": k["docs"],
            "columns": [col("title", "str", len=24), col("body", "text", words=k["body_words"], vocab=20_000),
                        col("score", "f64")]}
    inputs = [table("tasks", "jsonl", k["n_tasks"], [col("task_id", "i64", distinct=1 << 40),
                                                     col("prompt", "str", len=k["prompt_len"])], nest=nest)]
    return {"imports": "import asyncio\nimport json\nimport os\nimport time\nfrom concurrent.futures import ThreadPoolExecutor",
            "helpers": helpers, "body": "\n".join(body), "inputs": inputs, "knobs": k}


# ── agent_sandbox ───────────────────────────────────────────────────────

_NP_OPS = {
    "cov": ["out = np.cov(a, rowvar=False)", "result = float(out.trace())"],
    "sort": ["out = np.sort(a, axis=0)", "result = float(out[0].sum())"],
    "percentile": ["out = np.percentile(a, [5, 50, 95], axis=0)", "result = float(out.sum())"],
    "zscore": ["out = (a - a.mean(axis=0)) / a.std(axis=0)", "result = float(np.abs(out).max())"],
}
_PD_OPS = {
    "groupby": ['out = df.groupby("key", observed=True).agg(["mean", "std", "max"])', "result = int(out.shape[0])"],
    "sort": ['out = df.sort_values(["key", col])', "result = float(out[col].iloc[0])"],
    "describe": ["out = df.describe(percentiles=[0.05, 0.5, 0.95])", "result = float(out.iloc[1, 0])"],
    "join": ['means = df.groupby("key", observed=True)[col].mean().rename("mean")', 'out = df.join(means, on="key")',
             'out["dev"] = out[col] - out["mean"]', 'result = float(out["dev"].abs().max())'],
}
#: Working-set multiples of the bytes a snippet loads (load + the op's temporaries), and the
#: resident cost of an interpreter with the snippet's imports (MiB, Linux).
_OP_MULT = {"cov": 2.2, "sort": 2.2, "percentile": 2.4, "zscore": 3.2, "groupby": 2.4, "describe": 2.6,
            "join": 3.6}
_PD_SORT_MULT = 3.4
_CHILD_MIB = {"numpy": 32.0, "numpy+pandas": 105.0, "pandas": 115.0}


def _sandbox_ws(k: dict) -> float:
    cols = 1 if k["subset"] else k["n_cols"]
    ws = k["rows"] * cols * 8 + (k["rows"] * 4 if k["lib"] == "pandas" else 0)
    mult = _PD_SORT_MULT if (k["lib"], k["op"]) == ("pandas", "sort") else _OP_MULT[k["op"]]
    return ws, mult


def _sandbox_child(k: dict) -> str:
    return "pandas" if k["lib"] == "pandas" else ("numpy+pandas" if k["extra_import"] else "numpy")


def _agent_sandbox_estimate(k: dict) -> float:
    ws, mult = _sandbox_ws(k)
    live = min(k["workers"], k["calls"])
    held = ws * (mult + (1.0 if k["mode"] == "persistent" and k["state"] == "keep" else 0.0))
    return gib(live * (held + _CHILD_MIB[_sandbox_child(k)] * 2**20)) + 0.04


def _agent_sandbox_seconds(k: dict) -> float:
    ws, mult = _sandbox_ws(k)
    start = {"numpy": 0.15, "numpy+pandas": 0.7, "pandas": 0.7}[_sandbox_child(k)]
    per_call = 2 * ws * mult / 2.5e8 + (start if k["mode"] == "fresh" else 0.0)
    rounds = -(-k["calls"] // k["workers"])
    return SLOW_NODE * (rounds * per_call + (start if k["mode"] == "persistent" else 0.0)) / 2


def _draw_sandbox(rng: Random) -> dict:
    lib = rng.choice(["numpy", "pandas"])
    mode = rng.choice(["fresh", "fresh", "persistent"])
    return {"workers": rng.choice(POOLS), "mode": mode, "state": rng.choice(["keep", "reset"]) if mode == "persistent" else None,
            "lib": lib, "extra_import": lib == "numpy" and rng.random() < 0.5,
            "op": rng.choice(sorted(_NP_OPS if lib == "numpy" else _PD_OPS)),
            "rows": int(log_uniform(rng, 1.5e5, 2.5e6)), "n_cols": rng.choice([4, 8, 16]),
            "subset": lib == "pandas" and rng.random() < 0.4, "groups": rng.choice([100, 2000, 50000]),
            "calls": rng.choice([8, 12, 16, 24])}


def _agent_sandbox(rng: Random) -> dict:
    k = resample(rng, _draw_sandbox, _fit(_agent_sandbox_estimate, _agent_sandbox_seconds), 4.5)
    if k["lib"] == "numpy":
        snippet = ["import numpy as np", *(["import pandas as pd"] if k["extra_import"] else []),
                   "a = np.load(args[0])", *_NP_OPS[k["op"]]]
    else:
        read = ('df = pd.read_parquet(args[0], columns=["key", col], use_threads=False)' if k["subset"]
                else "df = pd.read_parquet(args[0], use_threads=False)")
        snippet = ["import pandas as pd", f'col = "v%d" % (int(args[1]) % {k["n_cols"]})', read, *_PD_OPS[k["op"]]]
    h = ['CHILD_ENV = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}',
         'SNIPPET = """' + "\n".join(snippet) + '\n"""']
    n, calls = k["workers"], k["calls"]
    if k["mode"] == "fresh":  # a new interpreter per tool call
        h += ['PROGRAM = """import json', "import sys", "args = sys.argv[1:]", '""" + SNIPPET + """print(json.dumps({"result": result}))',
              '"""', "", "",
              "def run_tool(path, call):",
              '    done = subprocess.run([sys.executable, "-c", PROGRAM, path, str(call)], capture_output=True, text=True,',
              "                          env=CHILD_ENV, timeout=300, check=True)",
              '    return json.loads(done.stdout.splitlines()[-1])["result"]']
        work = [f"results = list(pool.map(run_tool, [data_path] * {calls}, range({calls})))"]
        imports = "import json\nimport os\nimport subprocess\nimport sys\nimport time\nfrom concurrent.futures import ThreadPoolExecutor"
    else:  # long-lived interpreters, one namespace each, fed code over a pipe
        reset = ["    namespace = {}"] if k["state"] == "reset" else []
        h += ['WORKER = """import json', "import sys", "namespace = {}", "for line in sys.stdin:",
              "    message = json.loads(line)", *reset, '    namespace["args"] = message["args"]',
              '    exec(message["code"], namespace)', '    print(json.dumps({"result": namespace["result"]}), flush=True)',
              '"""', "", "",
              "def start_workers(n):",
              "    idle = queue.Queue()",
              '    workers = [subprocess.Popen([sys.executable, "-c", WORKER], stdin=subprocess.PIPE, stdout=subprocess.PIPE,',
              "                                text=True, env=CHILD_ENV) for _ in range(n)]",
              "    for w in workers:", "        idle.put(w)", "    return workers, idle", "", "",
              "def run_tool(idle, path, call):",
              "    worker = idle.get()", "    try:",
              '        worker.stdin.write(json.dumps({"code": SNIPPET, "args": [path, str(call)]}) + "\\n")',
              "        worker.stdin.flush()", "        line = worker.stdout.readline()",
              "    finally:", "        idle.put(worker)", '    return json.loads(line)["result"]']
        work = [f"workers, idle = start_workers({n})",
                f"results = list(pool.map(lambda call: run_tool(idle, data_path, call), range({calls})))",
                "for w in workers:", "    w.stdin.close()", "    w.wait()"]
        imports = ("import json\nimport os\nimport queue\nimport subprocess\nimport sys\nimport time\n"
                   "from concurrent.futures import ThreadPoolExecutor")
    body = [budget(rng), f"with ThreadPoolExecutor(max_workers={n}) as pool:", *indent(loop(work)),
            'return {"passes": passes, "calls": len(results)}']
    helpers = "\n".join(h)
    k["rows"] = _clear_rows(k["rows"], helpers, "\n".join(body))
    if k["lib"] == "numpy":
        inputs = [array("data", [k["rows"], k["n_cols"]], "float64")]
    else:
        cols = [col("key", "cat", distinct=k["groups"])] + [col(f"v{i}", "f64") for i in range(k["n_cols"])]
        inputs = [table("data", "parquet", k["rows"], cols)]
    return {"imports": imports, "helpers": helpers, "body": "\n".join(body), "inputs": inputs, "knobs": k}


# ── agent_memory_store ──────────────────────────────────────────────────


def _store_estimate(k: dict) -> float:
    n, d = k["n_vectors"], k["dim"]
    x = n * d * 4
    qb = min(k["query_batch"], k["n_queries"])
    queries = k["n_queries"] * d * 4
    ix = k["index"]
    if ix == "numpy32":
        build = 2 * x if k["normalize"] != "inplace" else x
        # scores (fp32) + argpartition's int64 indices; the kept top-k slice is a view, so the
        # previous batch's index array is still alive while the next one is built
        search = (2 * x if k["normalize"] == "copy" else x) + qb * n * 20
        peak = max(build, search)
    elif ix == "numpy16":
        peak = max(2.5 * x, x / 2 + (0 if k["release"] else x) + qb * k["chunk"] * 16 + k["chunk"] * d * 4)
    elif ix == "flat":
        peak = x + x * (1.9 if k["add"] == "batched" else 1.0)
    elif ix == "ivf":
        peak = x + x * (1.5 if k["add"] == "batched" else 1.0) + n * 8 + min(n, 40 * k["nlist"]) * d * 4
    else:
        peak = x + x * (1.5 if k["add"] == "batched" else 1.0) + n * (k["m"] * 2 * 4 * 1.15 + 48)
    base = 0.07 if ix in ("numpy32", "numpy16") else 0.11
    return gib(peak + queries) + base


def _store_seconds(k: dict) -> float:
    """One pass at 2x: GEMM flops at ~25 GFLOP/s a thread, the rest single-threaded."""
    n, d, t = 2 * k["n_vectors"], k["dim"], k["threads"]
    nq, gemm = k["n_queries"], 25e9 * t ** 0.85
    ix = k["index"]
    load = n * d * 4 / 1.5e9
    if ix in ("numpy32", "numpy16"):
        rank = nq * n * (4e-9 if ix == "numpy32" else 1.2e-9)
        conv = (nq / k["query_batch"]) * n * d * 1.5e-9 if ix == "numpy16" else 0.0
        return SLOW_NODE * (load + 2 * nq * n * d / gemm + rank + conv)
    if ix == "flat":
        return SLOW_NODE * 1.15 * (load + 2 * nq * n * d / (gemm if k["query_batch"] >= 20 else 6e9 * t ** 0.85))
    if ix == "ivf":  # faiss k-means and assignment run at ~4x the generic GEMM rate
        train = 25 * min(n, 40 * k["nlist"]) * k["nlist"] * d * 2 / (4 * gemm)
        assign = n * k["nlist"] * d * 2 / (4 * gemm)
        search = nq * k["nprobe"] * (n / k["nlist"]) * d * 2 / (6e9 * t ** 0.85)
        return SLOW_NODE * (load + train + assign + search)
    build = n * k["ef_construction"] * k["m"] * d * 2 * 1.2 / (4e9 * t ** 0.85)
    return SLOW_NODE * 1.25 * (load + build + nq * k["ef_search"] * k["m"] * d * 2 / (4e9 * t ** 0.85))


def _draw_store(rng: Random) -> dict:
    ix = rng.choice(["numpy32", "numpy16", "flat", "ivf", "hnsw"])
    lo, hi = (2e4, 2e5) if ix == "hnsw" else (1e5, 1.5e6)
    numpy = ix in ("numpy32", "numpy16")
    return {"threads": rng.choice(POOLS), "index": ix, "dim": rng.choice([64, 128, 256, 384, 768]),
            "n_vectors": int(log_uniform(rng, lo, hi)), "n_queries": rng.choice([256, 1024, 4096]),
            "query_batch": rng.choice([16, 128, 1024]), "k": rng.choice([5, 10, 50]),
            "normalize": rng.choice(["inplace", "copy", "copy_release"]) if ix == "numpy32" else None,
            "release": rng.random() < 0.5 if ix == "numpy16" else None,
            "chunk": rng.choice([16384, 131072]) if ix == "numpy16" else None,
            "add": None if numpy else rng.choice(["oneshot", "batched"]),
            "add_batch": None if numpy else rng.choice([10000, 50000]),
            "nlist": rng.choice([64, 256, 1024]) if ix == "ivf" else None,
            "nprobe": rng.choice([4, 16]) if ix == "ivf" else None,
            "m": rng.choice([16, 32]) if ix == "hnsw" else None,
            "ef_construction": rng.choice([40, 80]) if ix == "hnsw" else None,
            "ef_search": rng.choice([32, 64]) if ix == "hnsw" else None}


def _agent_memory_store(rng: Random) -> dict:
    k = resample(rng, _draw_store, _fit(_store_estimate, _store_seconds), 4.0)
    t, ix, nq, qb, top = k["threads"], k["index"], k["n_queries"], k["query_batch"], k["k"]
    src = "store" if ix == "numpy32" else "X"
    noise = [f"picks = rng.integers(0, {src}.shape[0], {nq})",
             (f"queries = {src}[picks] + np.float32(0.01) * rng.standard_normal((len(picks), {src}.shape[1]), "
              "dtype=np.float32)")]
    h = ["def search_pass(path, rng):", "    X = np.load(path)"]
    if ix == "numpy32":
        h += {"inplace": ["    X /= np.linalg.norm(X, axis=1, keepdims=True)", "    store = X"],
              "copy": ["    store = X / np.linalg.norm(X, axis=1, keepdims=True)"],
              "copy_release": ["    store = X / np.linalg.norm(X, axis=1, keepdims=True)", "    del X"]}[k["normalize"]]
        h += indent(noise) + ["    hits = 0", f"    for i in range(0, len(queries), {qb}):",
                              f"        scores = queries[i:i + {qb}] @ store.T",
                              f"        top = np.argpartition(scores, -{top}, axis=1)[:, -{top}:]",
                              f"        hits += int((top == picks[i:i + {qb}, None]).any(axis=1).sum())", "    return hits"]
        imports = "import os\nimport time\nimport numpy as np"
    elif ix == "numpy16":
        ch = k["chunk"]
        h += ["    X /= np.linalg.norm(X, axis=1, keepdims=True)", "    store = X.astype(np.float16)", *indent(noise),
              *(["    del X"] if k["release"] else []), "    hits = 0",
              f"    for i in range(0, len(queries), {qb}):", f"        batch = queries[i:i + {qb}]",
              f"        best = np.full((len(batch), {top}), -np.inf, dtype=np.float32)",
              f"        best_ids = np.zeros((len(batch), {top}), dtype=np.int64)",
              f"        for j in range(0, store.shape[0], {ch}):",
              f"            scores = batch @ store[j:j + {ch}].astype(np.float32).T",
              "            cand = np.concatenate([best, scores], axis=1)",
              "            ids = np.concatenate([best_ids, np.broadcast_to(np.arange(j, j + scores.shape[1]), scores.shape)], axis=1)",
              f"            keep = np.argpartition(cand, -{top}, axis=1)[:, -{top}:]",
              "            best = np.take_along_axis(cand, keep, axis=1)",
              "            best_ids = np.take_along_axis(ids, keep, axis=1)",
              f"        hits += int((best_ids == picks[i:i + {qb}, None]).any(axis=1).sum())", "    return hits"]
        imports = "import os\nimport time\nimport numpy as np"
    else:
        h += ["    faiss.normalize_L2(X)"]
        if ix == "flat":
            h += ["    index = faiss.IndexFlatIP(X.shape[1])"]
        elif ix == "ivf":
            nl = k["nlist"]
            h += [f"    nlist = max(1, min({nl}, X.shape[0] // 40))",
                  "    quantizer = faiss.IndexFlatIP(X.shape[1])",
                  "    index = faiss.IndexIVFFlat(quantizer, X.shape[1], nlist, faiss.METRIC_INNER_PRODUCT)",
                  "    index.train(X[rng.choice(X.shape[0], min(X.shape[0], 40 * nlist), replace=False)])",
                  f"    index.nprobe = {k['nprobe']}"]
        else:
            h += [f"    index = faiss.IndexHNSWFlat(X.shape[1], {k['m']}, faiss.METRIC_INNER_PRODUCT)",
                  f"    index.hnsw.efConstruction = {k['ef_construction']}", f"    index.hnsw.efSearch = {k['ef_search']}"]
        if k["add"] == "batched":
            h += [f"    for i in range(0, X.shape[0], {k['add_batch']}):", f"        index.add(X[i:i + {k['add_batch']}])"]
        else:
            h += ["    index.add(X)"]
        h += [*indent(noise), "    del X", "    hits = 0", f"    for i in range(0, len(queries), {qb}):",
              f"        _, found = index.search(queries[i:i + {qb}], {top})",
              f"        hits += int((found == picks[i:i + {qb}, None]).any(axis=1).sum())", "    return hits"]
        imports = "import os\nimport time\nimport faiss\nimport numpy as np"
    body = [budget(rng), *([f"faiss.omp_set_num_threads({t})"] if ix not in ("numpy32", "numpy16") else []),
            "rng = np.random.default_rng(7)", *loop(["hits = search_pass(memories_path, rng)"]),
            'return {"passes": passes, "hits": hits}']
    preamble = f'import os\nos.environ["OMP_NUM_THREADS"] = "{t}"\nos.environ["OPENBLAS_NUM_THREADS"] = "{t}"'
    helpers = "\n".join(h)
    k["n_vectors"] = _clear_rows(k["n_vectors"], helpers, "\n".join(body), preamble)
    return {"imports": imports, "preamble": preamble, "helpers": helpers, "body": "\n".join(body),
            "inputs": [array("memories", [k["n_vectors"], k["dim"]], "float32")], "knobs": k}


# ── eval_harness ────────────────────────────────────────────────────────


#: A scoring process (MiB): a spawned interpreter with numpy and pandas imported (anonymous memory,
#: Linux), or what a forked worker writes of its own.
_EVAL_SPAWN_MIB = 45.0
_EVAL_FORK_MIB = 8.0


def _eval_state(k: dict) -> tuple[float, float]:
    """(held, loading) bytes of the eval set in one process: per-item case arrays or the frame
    (case dicts as Python objects); ``read_json`` materializes the frame either way."""
    n, c = k["n_items"], k["cases"]
    frame = n * (c * 300 + k["prompt_len"] + 600)
    held = frame if k["state"] == "frame" else n * (c * 16 + 330)
    return held, frame * 1.6


def _eval_estimate(k: dict) -> float:
    n, s, c, p = k["n_items"], k["samples"], k["cases"], k["processes"]
    held, loading = _eval_state(k)
    items = n * (k["prompt_len"] + 500 + c * 260)
    jobs = n * s * 260
    kept = n * s * (_REPLY_WORD_B * k["reply_words"] + 900 + c * 100) if k["retain"] == "transcripts" else 0.0
    parent = items + jobs + kept + (held + loading if k["load"] == "parent" else 0.0)
    if k["load"] == "parent":  # forked over the parent's eval set: frame pages copied as refcounts change
        workers = p * (_EVAL_FORK_MIB * 2**20 + (held if k["state"] == "frame" else 0.1 * held))
    else:
        base = (_EVAL_SPAWN_MIB if k["start"] == "spawn" else _EVAL_FORK_MIB) * 2**20
        workers = p * (base + held + loading)
    return gib(parent + workers) + 0.04


def _eval_seconds(k: dict) -> float:
    """One pass at 2x: the parent samples (the client's latency is serial), builds jobs and
    transcripts and unpickles results; the pool runs exec + the cases (+ the numpy reference)."""
    n, s, c, p = 2 * k["n_items"], k["samples"], k["cases"], k["processes"]
    gen = n * (s * k["reply_words"] * 0.9e-7 + s * 6e-6 + 40e-6)
    score = n * s * (30e-6 + c * (k["loop"] * 35e-9 + 1.6e-6)) / p
    ipc = n * s * (c * 0.4e-6 + 20e-6)
    report = n * s * (_REPLY_WORD_B * k["reply_words"] + c * 90) / 3e8 if k["retain"] == "transcripts" else n * s * 3e-6
    return SLOW_NODE * (gen + score + ipc + report) + _sleeps(n, k["latency_ms"], 1)


def _draw_eval(rng: Random) -> dict:
    start = rng.choice(["fork", "spawn"])
    k = {"processes": rng.choice(POOLS), "start": start, "load": rng.choice(["parent", "worker"]) if start == "fork" else "worker",
         "state": rng.choice(["frame", "arrays"]), "retain": rng.choice(["transcripts", "scores"]),
         "samples": rng.choice([1, 4, 8, 16]), "cases": rng.choice([8, 32, 96]), "loop": rng.choice([20, 50, 200]),
         "reply_words": rng.choice([100, 400, 1500]), "prompt_len": rng.choice([128, 512, 2048]),
         "latency_ms": rng.choice([0.1, 0.25, 0.5])}
    return _fill(rng, k, "n_items", _eval_seconds, 400, 40000, target=(3.0, 0.85 * PASS_LIMIT_S))


def _eval_harness(rng: Random) -> dict:
    k = resample(rng, _draw_eval, _fit(_eval_estimate, _eval_seconds, floor_gib=FLOOR_GIB), 4.0)
    s, r, p = k["samples"], k["reply_words"], k["processes"]
    if k["state"] == "frame":  # the frame as read: case dicts stay Python objects
        load = ['    STATE = pd.read_json(path, lines=True).set_index("item_id")']
        cases = ['    ab = np.array([[c["a"], c["b"]] for c in STATE.at[item_id, "cases"]], dtype=np.int64)']
    else:  # one int64 array per item
        load = ["    items = pd.read_json(path, lines=True)",
                '    STATE = {iid: np.array([[c["a"], c["b"]] for c in cases], dtype=np.int64)',
                '             for iid, cases in zip(items["item_id"].tolist(), items["cases"])}']
        cases = ["    ab = STATE[item_id]"]
    h = ['SYSTEM = "Write a Python function solve(a, b) for the task. Reply with code only."', "", "", chat_client(), "", "",
         f"LOOP = {k['loop']}",
         'TEMPLATE = "def solve(a, b):\\n    total = 0\\n    for i in range(a % {loop}):\\n        total += (i * b) % {mod}\\n    return total\\n"',
         "STATE = None  # the eval set, as a scoring process holds it", "", "",
         "def load_items(path):", "    global STATE", *load, "", "",
         "def reference(a, b):", "    i = np.arange(LOOP)", "    return ((i * b[:, None]) % 7 * (i < (a % LOOP)[:, None])).sum(axis=1)",
         "", "",
         "def score(job):", "    item_id, sample, program = job", *cases, "    namespace = {}", "    exec(program, namespace)",
         '    solve = namespace["solve"]', "    got = np.array([solve(a, b) for a, b in ab.tolist()])",
         "    want = reference(ab[:, 0], ab[:, 1])",
         '    trace = [f"solve({a}, {b}) = {g}, expected {w}" for (a, b), g, w in zip(ab.tolist(), got.tolist(), want.tolist())]',
         "    return item_id, sample, int((got == want).sum()), trace"]
    gen = ["jobs = []", *(["transcripts = []"] if k["retain"] == "transcripts" else []), "for item in items:",
           '    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": item["prompt"]}]',
           "    words = client.complete(messages).split()", f"    for s in range({s}):",
           '        program = TEMPLATE.format(loop=LOOP, mod=(7, 7, 5, 3)[(item["item_id"] + s) % 4])',
           '        jobs.append((item["item_id"], s, program))']
    if k["retain"] == "transcripts":  # every sample's transcript, kept for the report
        gen += [f"        completion = \" \".join(words[s * {r}:(s + 1) * {r}])",
                '        transcripts.append({"item_id": item["item_id"], "sample": s, "prompt": item["prompt"],',
                '                            "completion": completion, "program": program})',
                "with tempfile.TemporaryDirectory() as out_dir:",
                "    for rec, (_, _, passed, trace) in zip(transcripts, pool.map(score, jobs, chunksize=max(1, len(jobs) // 64))):",
                '        rec["passed"] = passed', '        rec["trace"] = trace',
                '    with open(os.path.join(out_dir, "report.json"), "w") as out:',
                "        json.dump(transcripts, out)",
                'solved = sum(rec["passed"] == len(rec["trace"]) for rec in transcripts)', "del transcripts, jobs"]
    else:  # scores streamed to a file as they come back
        gen += ["solved = 0", "with tempfile.TemporaryDirectory() as out_dir:",
                '    with open(os.path.join(out_dir, "scores.jsonl"), "w") as out:',
                "        for item_id, s, passed, trace in pool.map(score, jobs, chunksize=max(1, len(jobs) // 64)):",
                '            out.write(json.dumps({"item_id": item_id, "sample": s, "passed": passed}) + "\\n")',
                "            solved += passed == len(trace)", "del jobs"]
    ctx = f'mp_context=multiprocessing.get_context("{k["start"]}")'
    if k["load"] == "parent":  # loaded once, before the fork: the workers share it
        pool = ["load_items(items_path)", f"with ProcessPoolExecutor(max_workers={p}, {ctx}) as pool:"]
    else:  # every worker loads its own copy
        pool = [f"with ProcessPoolExecutor(max_workers={p}, {ctx}, initializer=load_items, initargs=(items_path,)) as pool:"]
    body = [budget(rng), f"client = ChatClient(latency_ms={k['latency_ms']}, reply_words={s * r})",
            "with open(items_path) as f:", "    items = [json.loads(line) for line in f]",
            *pool, *indent(loop(gen)), 'return {"passes": passes, "solved": solved}']
    helpers = "\n".join(h)
    k["n_items"] = _clear_rows(k["n_items"], helpers, "\n".join(body))
    nest = {"field": "cases", "len": k["cases"], "columns": [col("a", "i64", distinct=1_000_000), col("b", "i64", distinct=100)]}
    inputs = [table("items", "jsonl", k["n_items"], [col("item_id", "i64", distinct=1 << 40),
                                                     col("prompt", "str", len=k["prompt_len"])], nest=nest)]
    imports = ("import json\nimport multiprocessing\nimport os\nimport tempfile\nimport time\n"
               "from concurrent.futures import ProcessPoolExecutor\nimport numpy as np\nimport pandas as pd")
    return {"imports": imports, "helpers": helpers, "body": "\n".join(body), "inputs": inputs, "knobs": k}


# ── agent_local_infer ───────────────────────────────────────────────────


def _infer_ctx(k: dict, factor: float = 1.0) -> int:
    return int(k["n_msgs"] * factor * (k["words"] + 1) + k["turns"] * k["gen"])


def _infer_peak(k: dict, factor: float) -> float:
    """Peak GiB with the chat log scaled by `factor` (the re-prefill transients are quadratic in it)."""
    w, v, layers, heads = k["width"], k["vocab"], k["layers"], k["width"] // 64
    ctx = _infer_ctx(k, factor)
    params = (v * w + layers * (12 * w * w + 13 * w)) * 4
    kv = layers * 2 * ctx * w * 4
    if k["reuse"]:
        chunk = k["words"] + 2
        act = chunk * v * 4 * (1 if k["logits"] == "all" else 0) + heads * chunk * ctx * 4 * 4
    else:
        # naive: scores, the scaled copy, the masked copy and the softmax (~38 B per head x ctx^2
        # measured); SDPA from position 0 is causal without a mask (the flash kernel, linear)
        attn = heads * ctx * ctx * 40 if k["attention"] == "naive" else ctx * w * 4 * 6
        act = ctx * w * 4 * 12 + attn + (ctx * v * 4 * 2 if k["logits"] == "all" else v * 4)
    return gib(params + kv + act) + 0.3


def _infer_estimate(k: dict) -> float:
    """The 1x-equivalent peak: at least the 1x peak, and 2x this covers the 2x peak (quadratic)."""
    return max(_infer_peak(k, 1.0), _infer_peak(k, 2.0) / 2)


def _infer_seconds(k: dict) -> float:
    w, v, layers, t = k["width"], k["vocab"], k["layers"], k["threads"]
    ctx = _infer_ctx(k, 2.0)
    rate = 40e9 * t ** 0.8
    per_tok = layers * 24 * w * w
    decode = k["turns"] * k["gen"] * (layers * 0.25e-3 + (per_tok + 2 * v * w + layers * 4 * ctx * w) / 15e9)
    if k["reuse"]:
        msgs = 2 * k["n_msgs"]
        prefill = (ctx * per_tok + layers * 2 * ctx * ctx * w) / rate + msgs * layers * 1.2e-3
        logits = ctx * 2 * v * w / rate if k["logits"] == "all" else 0.0
        return SLOW_NODE * (prefill + logits + decode)
    attn_rate = rate if k["attention"] == "sdpa" else rate / 2
    one = ctx * per_tok / rate + layers * 4 * ctx * ctx * w / attn_rate
    one += ctx * 2 * v * w / rate if k["logits"] == "all" else 0.0
    return SLOW_NODE * (k["turns"] * one + decode) / 1.5


def _draw_infer(rng: Random) -> dict:
    return {"threads": rng.choice(POOLS), "reuse": rng.random() < 0.5, "attention": rng.choice(["naive", "sdpa"]),
            "logits": rng.choice(["all", "last"]), "width": rng.choice([128, 256, 384]), "layers": rng.choice([2, 4]),
            "vocab": rng.choice([8192, 16384, 32768]), "gen": rng.choice([16, 32, 64]), "turns": rng.choice([2, 4, 8]),
            "words": rng.choice([3, 6, 10]), "n_msgs": int(log_uniform(rng, 128, 400))}


def _agent_local_infer(rng: Random) -> dict:
    k = resample(rng, _draw_infer, _fit(_infer_estimate, _infer_seconds), 4.5)
    heads, w = k["width"] // 64, k["width"]
    last = "True" if k["logits"] == "last" else "False"
    if k["attention"] == "naive":
        attn = ["        scores = (q @ keys.transpose(-2, -1)) / math.sqrt(q.shape[-1])", "        if t > 1:",
                "            mask = torch.ones(t, pos + t, dtype=torch.bool).tril(pos)",
                '            scores = scores.masked_fill(~mask, float("-inf"))', "        y = scores.softmax(-1) @ values"]
    else:
        attn = ["        if pos == 0:",
                "            y = torch.nn.functional.scaled_dot_product_attention(q, keys, values, is_causal=t > 1)",
                "        else:",
                "            mask = torch.ones(t, pos + t, dtype=torch.bool).tril(pos) if t > 1 else None",
                "            y = torch.nn.functional.scaled_dot_product_attention(q, keys, values, attn_mask=mask)"]
    h = ["class Block(torch.nn.Module):", "    def __init__(self, width, heads):", "        super().__init__()",
         "        self.heads = heads", "        self.norm1 = torch.nn.LayerNorm(width)",
         "        self.qkv = torch.nn.Linear(width, 3 * width)", "        self.proj = torch.nn.Linear(width, width)",
         "        self.norm2 = torch.nn.LayerNorm(width)",
         ("        self.mlp = torch.nn.Sequential(torch.nn.Linear(width, 4 * width), torch.nn.GELU(), "
          "torch.nn.Linear(4 * width, width))"), "",
         "    def forward(self, x, cache, pos):", "        b, t, width = x.shape",
         "        q, k, v = self.qkv(self.norm1(x)).view(b, t, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4)",
         "        cache[0, :, :, pos:pos + t] = k", "        cache[1, :, :, pos:pos + t] = v",
         "        keys, values = cache[0, :, :, :pos + t], cache[1, :, :, :pos + t]", *attn,
         "        x = x + self.proj(y.transpose(1, 2).reshape(b, t, width))", "        return x + self.mlp(self.norm2(x))",
         "", "",
         "class LocalModel(torch.nn.Module):", "    def __init__(self, vocab, width, heads, layers):",
         "        super().__init__()", "        self.heads, self.width = heads, width",
         "        self.embed = torch.nn.Embedding(vocab, width)",
         "        self.blocks = torch.nn.ModuleList([Block(width, heads) for _ in range(layers)])",
         "        self.norm = torch.nn.LayerNorm(width)", "        self.head = torch.nn.Linear(width, vocab, bias=False)",
         "        self.head.weight = self.embed.weight", "",
         "    def new_cache(self, length):",
         "        return torch.zeros(len(self.blocks), 2, 1, self.heads, length, self.width // self.heads)", "",
         "    def forward(self, ids, cache, pos, last_only):", "        x = self.embed(ids)",
         "        for block, layer_cache in zip(self.blocks, cache):", "            x = block(x, layer_cache, pos)",
         "        if last_only:", "            x = x[:, -1:]", "        return self.head(self.norm(x))", "", "",
         "def generate(model, cache, pos, token):", "    reply = [token]",
         f"    for _ in range({k['gen'] - 1}):",
         "        logits = model(torch.tensor([[reply[-1]]]), cache, pos, True)", "        pos += 1",
         "        reply.append(int(logits[0, -1].argmax()))", "    return reply, pos", "", ""]
    if k["reuse"]:  # one cache for the conversation: each message is prefilled once
        h += ["def converse(model, history, turns):",
              f"    cache = model.new_cache(sum(len(m) for m in history + turns) + len(turns) * {k['gen'] + 1})",
              "    pos = 0", "    for message in history:",
              f"        model(torch.tensor([message]), cache, pos, {last})", "        pos += len(message)",
              "    produced, pending = 0, []", "    for message in turns:", "        ids = torch.tensor([pending + message])",
              f"        logits = model(ids, cache, pos, {last})", "        pos += ids.shape[1]",
              "        reply, pos = generate(model, cache, pos, int(logits[0, -1].argmax()))",
              "        pending = reply[-1:]", "        produced += len(reply)", "    return produced"]
    else:  # every turn re-prefills the whole conversation into a fresh cache
        h += ["def converse(model, history, turns):", "    context = [token for m in history for token in m]",
              "    produced = 0", "    for message in turns:", "        context += message",
              f"        cache = model.new_cache(len(context) + {k['gen']})",
              f"        logits = model(torch.tensor([context]), cache, 0, {last})",
              "        reply, _ = generate(model, cache, len(context), int(logits[0, -1].argmax()))",
              "        context += reply", "        produced += len(reply)", "        del cache, logits", "    return produced"]
    body = [budget(rng), f"torch.set_num_threads({k['threads']})", "torch.manual_seed(0)",
            f"model = LocalModel({k['vocab']}, {w}, {heads}, {k['layers']}).eval()",
            "with open(chat_path) as f:",
            f"    messages = [[0] + [int(word[1:]) % {k['vocab']} for word in json.loads(line)[\"text\"].split()] for line in f]",
            f"history, turns = messages[:-{k['turns']}], messages[-{k['turns']}:]",
            "with torch.inference_mode():", *indent(loop(["produced = converse(model, history, turns)"])),
            'return {"passes": passes, "produced": produced}']
    helpers = "\n".join(h)
    k["n_msgs"] = _clear_rows(k["n_msgs"], helpers, "\n".join(body))
    inputs = [table("chat", "jsonl", k["n_msgs"], [col("role", "cat", distinct=3),
                                                   col("text", "text", words=k["words"], vocab=30_000)])]
    return {"imports": "import json\nimport math\nimport os\nimport time\nimport torch", "helpers": helpers,
            "body": "\n".join(body), "inputs": inputs, "knobs": k}


# ── synth_data_pipeline ─────────────────────────────────────────────────

_TEMPLATES = ("Explain {topic} to a beginner.", "List three facts about {topic}.",
              "Write a short story that involves {topic}.", "Compare {topic} with a related idea.",
              "Give step-by-step instructions about {topic}.", "Answer a common question about {topic}.")


def _synth_sizes(k: dict) -> tuple[float, float, float]:
    """(prompt, response, record) bytes: the few-shot prompt (shared by a seed's samples), one
    sample's response, one record (its dict, strings and the training text: prompt + response)."""
    seed = _DOC_WORD_B * k["seed_words"]
    prompt = 90 + k["shots"] * (seed + 2) + seed
    resp = _REPLY_WORD_B * k["words"]
    rec = 2 * resp + prompt + 3 * 90 + 900
    return prompt, resp, rec


def _synth_estimate(k: dict) -> float:
    n, s = k["n_seeds"], k["samples"]
    prompt, resp, rec = _synth_sizes(k)
    uniq = min(n * s, k["topics"] * k["variants"])
    line = rec - 900 + 2 * prompt  # a row as JSON or Arrow: every string field again
    if k["mode"] == "buffered":
        seeds = n * (_DOC_WORD_B * k["seed_words"] + 600)
        recs = n * s * (rec + 3 * 8) + n * prompt + uniq * 120
        out = uniq * line * (1.0 if k["fmt"] == "jsonl" else 1.3)
        return gib(seeds + recs + out) + 0.05
    # the window's results are consumed as the pool yields them: a few seeds per worker are alive
    live = min(n, k["window"], 4 * k["workers"])
    group = min(k["row_group"], uniq) * (rec + 1.5 * line) if k["fmt"] == "parquet" else 0.0
    return gib(live * (s * rec + prompt) + uniq * 160 + group) + 0.05


def _synth_seconds(k: dict) -> float:
    """One pass at 2x: generation waits overlapped by the pool, plus the pipeline under the GIL:
    requests, replies, records (the training text copies the prompt), filter, dedup, output."""
    n, s, w = 2 * k["n_seeds"], k["samples"], k["words"]
    prompt, resp, rec = _synth_sizes(k)
    uniq = min(n * s, k["topics"] * k["variants"])
    per_seed = prompt / 1.6e9 + s * w * 1.8e-7 + s * (8e-6 + (prompt + 2 * resp) / 4e9 + resp / 1e9)
    out = uniq * (rec + 2 * prompt) / (3e8 if k["fmt"] == "jsonl" else 6e8)
    cpu = n * (per_seed + 30e-6) + out
    return SLOW_NODE * cpu + _sleeps(n, k["latency_ms"], k["workers"])


def _draw_synth(rng: Random) -> dict:
    mode = rng.choice(["buffered", "buffered", "streaming"])
    fmt = rng.choice(["jsonl", "parquet"])
    k = {"workers": rng.choice(POOLS), "mode": mode, "fmt": fmt, "samples": rng.choice([4, 8, 16, 32]),
         "words": rng.choice([30, 100, 300]), "seed_words": rng.choice([16, 48, 120]), "shots": rng.choice([16, 48, 128]),
         "topics": rng.choice([50, 500, 5000]), "zipf_a": rng.choice([1.2, 1.6]), "variants": rng.choice([2, 4, 6]),
         "latency_ms": rng.choice([0.25, 0.5, 1]), "window": rng.choice([32, 256, 2048]) if mode == "streaming" else None,
         "row_group": rng.choice([1000, 10000]) if (mode, fmt) == ("streaming", "parquet") else None}
    return _fill(rng, k, "n_seeds", _synth_seconds, 800, 60000, target=(3.0, 0.85 * PASS_LIMIT_S))


def _synth_data_pipeline(rng: Random) -> dict:
    k = resample(rng, _draw_synth, _fit(_synth_estimate, _synth_seconds, floor_gib=FLOOR_GIB), 4.0)
    s, w, v = k["samples"], k["words"], k["variants"]
    templates = ", ".join(repr(t) for t in _TEMPLATES[:v])
    h = ['SYSTEM = "Generate diverse training examples for the instruction. One example per paragraph."',
         f"TEMPLATES = ({templates},)", 'BANNED = re.compile(r"\\b(?:as an ai|i cannot)\\b")', "", "", chat_client(), "", "",
         "def few_shot(path, shots):", "    with open(path) as f:",
         '        return "\\n\\n".join(json.loads(line)["instruction"] for line in itertools.islice(f, shots))', "", "",
         "def generate(seed, client, examples):",
         '    prompt = f"{SYSTEM}\\n\\nExamples:\\n{examples}\\n\\nInstruction: {seed[\'instruction\']}"',
         '    words = client.complete([{"role": "user", "content": prompt}]).split()', "    out = []", f"    for j in range({s}):",
         f'        response = " ".join(words[j * {w}:(j + 1) * {w}])',
         '        instruction = TEMPLATES[(seed["seed_id"] + j) % len(TEMPLATES)].format(topic=seed["topic"])',
         '        out.append({"seed_id": seed["seed_id"], "topic": seed["topic"], "instruction": instruction,',
         '                    "response": response, "prompt": prompt,',
         '                    "text": f"{prompt}\\n\\n### Response\\n{response}"})', "    return out", "", "",
         "def keep(record):", '    record["key"] = " ".join(record["instruction"].lower().split())',
         f'    return len(record["response"]) >= {int(w * 4.6)} and not BANNED.search(record["response"])', "", ""]
    gen = f"lambda seed: generate(seed, client, examples)"
    if k["mode"] == "buffered":  # each stage materializes its whole output before the next starts
        h += ["def run_pipeline(path, out_dir, client, pool):", f"    examples = few_shot(path, {k['shots']})",
              "    with open(path) as f:", "        seeds = [json.loads(line) for line in f]",
              f"    generated = [r for batch in pool.map({gen}, seeds) for r in batch]",
              "    filtered = [r for r in generated if keep(r)]", "    unique = {}", "    for r in filtered:",
              '        unique.setdefault(r["key"], r)', "    rows = list(unique.values())"]
        if k["fmt"] == "jsonl":
            h += ['    with open(os.path.join(out_dir, "data.jsonl"), "w") as out:',
                  '        out.write("\\n".join(json.dumps(r) for r in rows))']
        else:
            h += ['    pq.write_table(pa.Table.from_pylist(rows), os.path.join(out_dir, "data.parquet"))']
        h += ["    return len(rows)"]
    else:  # generators end to end: a window of seeds in flight, a set of keys for dedup
        h += ["def run_pipeline(path, out_dir, client, pool):", f"    examples = few_shot(path, {k['shots']})",
              "    seen = set()", "    written = 0"]
        if k["fmt"] == "jsonl":
            h += ['    with open(path) as f, open(os.path.join(out_dir, "data.jsonl"), "w") as out:',
                  "        seeds = (json.loads(line) for line in f)", "        while True:",
                  f"            window = list(itertools.islice(seeds, {k['window']}))", "            if not window:",
                  "                break",
                  f"            for batch in pool.map({gen}, window):",
                  "                for r in batch:", '                    if keep(r) and r["key"] not in seen:',
                  '                        seen.add(r["key"])', '                        out.write(json.dumps(r) + "\\n")',
                  "                        written += 1", "    return written"]
        else:
            h += ["    writer, buffer = None, []", "    with open(path) as f:",
                  "        seeds = (json.loads(line) for line in f)", "        while True:",
                  f"            window = list(itertools.islice(seeds, {k['window']}))", "            if not window:",
                  "                break",
                  f"            for batch in pool.map({gen}, window):",
                  "                for r in batch:", '                    if keep(r) and r["key"] not in seen:',
                  '                        seen.add(r["key"])', "                        buffer.append(r)",
                  f"                if len(buffer) >= {k['row_group']}:",
                  "                    table = pa.Table.from_pylist(buffer)",
                  '                    writer = writer or pq.ParquetWriter(os.path.join(out_dir, "data.parquet"), table.schema)',
                  "                    writer.write_table(table)", "                    written += len(buffer)",
                  "                    buffer = []", "    if buffer:", "        table = pa.Table.from_pylist(buffer)",
                  '        writer = writer or pq.ParquetWriter(os.path.join(out_dir, "data.parquet"), table.schema)',
                  "        writer.write_table(table)", "        written += len(buffer)", "    if writer:",
                  "        writer.close()", "    return written"]
    body = [budget(rng), f"client = ChatClient(latency_ms={k['latency_ms']}, reply_words={s * w})",
            f"with ThreadPoolExecutor(max_workers={k['workers']}) as pool:",
            *indent(loop(["with tempfile.TemporaryDirectory() as out_dir:",
                          "    written = run_pipeline(seeds_path, out_dir, client, pool)"])),
            'return {"passes": passes, "written": written}']
    helpers = "\n".join(h)
    k["n_seeds"] = _clear_rows(k["n_seeds"], helpers, "\n".join(body))
    cols = [col("seed_id", "i64", distinct=1 << 40), col("topic", "cat", distinct=k["topics"], dist="zipf", a=k["zipf_a"]),
            col("instruction", "text", words=k["seed_words"], vocab=20_000), col("persona", "str", len=16)]
    imports = "import itertools\nimport json\nimport os\nimport re\nimport tempfile\nimport time\nfrom concurrent.futures import ThreadPoolExecutor"
    if k["fmt"] == "parquet":
        imports += "\nimport pyarrow as pa\nimport pyarrow.parquet as pq"
    return {"imports": imports, "helpers": helpers, "body": "\n".join(body),
            "inputs": [table("seeds", "jsonl", k["n_seeds"], cols)], "knobs": k}


FAMILIES: tuple[Family, ...] = (
    Family("agent_context", "history_growth", _agent_context, (), size_range=(0.5, 2.0), category="agentic",
           process_tree=False, novelty="familiar", estimate=_agent_context_estimate,
           # serialization holds the GIL: one core whatever the pool
           cores=lambda k: 1),
    Family("agent_fanout", "task_fanout", _agent_fanout, (), size_range=(0.5, 2.0), category="agentic",
           process_tree=False, novelty="familiar", estimate=_agent_fanout_estimate,
           # one event loop thread
           cores=lambda k: 1),
    Family("agent_sandbox", "interpreter_count", _agent_sandbox, ("numpy", "pandas", "pyarrow"), size_range=(0.5, 2.0),
           category="agentic", process_tree=True, novelty="familiar", estimate=_agent_sandbox_estimate,
           cores=lambda k: min(k["workers"], k["calls"])),
    Family("agent_memory_store", "index_structure", _agent_memory_store, ("numpy", "faiss"), size_range=(0.5, 2.0),
           category="agentic", process_tree=False, novelty="new_library", estimate=_store_estimate),
    Family("eval_harness", "retention", _eval_harness, ("numpy", "pandas"), size_range=(0.5, 2.0), category="agentic",
           process_tree=True, novelty="familiar", estimate=_eval_estimate),
    Family("agent_local_infer", "prefill_reuse", _agent_local_infer, ("torch",), size_range=(0.5, 2.0),
           category="agentic", process_tree=False, novelty="familiar", estimate=_infer_estimate),
    Family("synth_data_pipeline", "stage_buffering", _synth_data_pipeline, ("pyarrow",), size_range=(0.5, 2.0),
           category="agentic", process_tree=False, novelty="familiar", estimate=_synth_estimate,
           # generation threads wait on the client; the pipeline itself holds the GIL
           cores=lambda k: 1),
)
