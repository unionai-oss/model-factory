"""Agentic families (CPU): orchestration memory and CPU around a chat client whose cost is latency.

The design (r4 §3) lists seven: ``agent_context``, ``agent_fanout``, ``agent_sandbox``,
``agent_memory_store``, ``eval_harness``, ``agent_local_infer``, ``synth_data_pipeline``.
``agent_context`` is the reference implementation the others follow.

``agent_context`` (history_growth): a multi-turn agent loop per task of a JSONL work list. Each
turn re-serializes the conversation into a request (``client.complete``), appends the reply and a
tool result (a document from the task's record, as JSON text or parsed back into objects), and
optionally checkpoints the conversation (the whole of it each turn, its last two messages, or
nothing). A truncation window bounds what is sent, not what is kept. Episodes run on a thread pool
(the client waits, so threads overlap their latency); what each episode returns (every checkpoint,
the final transcript, or a score) is kept until the pass ends. Memory: episodes x the retained
part, quadratic in turns with full checkpoints, with parsed tool output costing Python objects;
CPU: one core at most (serialization under the GIL), the rest is waiting. The task count is the
input's row count, so the peak scales with the input unless only scores are kept.
"""

from __future__ import annotations

from random import Random

from .kit import (
    POOLS,
    Family,
    budget,
    chat_client,
    col,
    gib,
    indent,
    log_uniform,
    loop,
    table,
)


def _agent_context_estimate(k: dict) -> float:
    """Rough retained bytes at 1x: tasks x the kept part of each episode, plus the parsed tasks."""
    msg = 6.5 * (k["body_words"] + k["reply_words"]) + 200
    turns = k["turns"]
    per_episode = {"checkpoints": {"full": turns * (turns + 1) / 2 * 2 * msg, "delta": turns * 2 * msg,
                                   "none": 2 * turns * msg},
                   "final": {"full": 4 * turns * msg, "delta": 4 * turns * msg, "none": 2 * turns * msg},
                   "scores": {"full": 0.0, "delta": 0.0, "none": 0.0}}[k["retain"]][k["checkpoints"]]
    per_episode *= 2.5 if k["tool_parse"] else 1.0
    tasks = k["n_tasks"] * k["docs"] * 7 * k["body_words"] * 1.6
    return gib(k["n_tasks"] * per_episode + tasks + k["workers"] * turns * turns * msg) + 0.05


def _agent_context(rng: Random) -> dict:
    workers = rng.choice(POOLS)
    turns = rng.choice([6, 12, 18, 24])
    latency = rng.choice([2, 4, 8])
    while turns * latency > 120 and latency > 1:  # a pass stays inside the budget at 1 worker
        latency //= 2
    reply_words = rng.choice([40, 200, 800])
    window = rng.choice([None, None, 4, 8])
    checkpoints = rng.choice(["full", "delta", "none"])
    retain = rng.choice(["checkpoints", "final", "scores"])
    tool_parse = rng.random() < 0.4
    n_tasks = int(log_uniform(rng, 20, 80))
    docs = rng.choice([4, 8, 16])
    body_words = rng.choice([60, 300, 1200])
    prompt_len = rng.choice([64, 256])
    episode = ["def run_episode(task):",
               '    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task["prompt"]}]',
               "    saved = []",
               f"    for turn in range({turns}):"]
    if window is None:
        episode.append("        reply = client.complete(messages)")
    else:
        episode.append(f"        reply = client.complete(messages[:2] + messages[2:][-{window}:])")
    episode += ['        doc = task["documents"][turn % len(task["documents"])]',
                "        raw = json.dumps(doc)  # the tool's response",
                '        messages.append({"role": "assistant", "content": reply})',
                f'        messages.append({{"role": "tool", "content": {"json.loads(raw)" if tool_parse else "raw"}}})']
    if checkpoints == "full":
        episode.append("        saved.append(json.dumps(messages))")
    elif checkpoints == "delta":
        episode.append("        saved.append(json.dumps(messages[-2:]))")
    episode.append({"checkpoints": "    return saved", "final": "    return json.dumps(messages)",
                    "scores": "    return sum(len(m['content']) for m in messages if m['role'] == 'assistant')"}[retain])
    body = [budget(rng), f"client = ChatClient(latency_ms={latency}, reply_words={reply_words})", *episode,
            "with open(tasks_path) as f:", "    work = [json.loads(line) for line in f]",
            f"with ThreadPoolExecutor(max_workers={workers}) as pool:",
            *indent(loop(["kept = list(pool.map(run_episode, work))", "n_kept = len(kept)", "del kept"])),
            'return {"passes": passes, "episodes": len(work)}']
    helpers = ['SYSTEM = "You are a research assistant. Answer from the documents the search tool returns."',
               "", "", chat_client()]
    nest = {"field": "documents", "len": docs,
            "columns": [col("title", "str", len=24), col("body", "text", words=body_words, vocab=20_000),
                        col("score", "f64")]}
    inputs = [table("tasks", "jsonl", n_tasks, [col("task_id", "i64", distinct=1 << 40),
                                                col("prompt", "str", len=prompt_len)], nest=nest)]
    knobs = {"workers": workers, "turns": turns, "latency_ms": latency, "reply_words": reply_words, "window": window,
             "checkpoints": checkpoints, "retain": retain, "tool_parse": tool_parse, "n_tasks": n_tasks, "docs": docs,
             "body_words": body_words}
    return {"imports": "import json\nimport os\nimport time\nfrom concurrent.futures import ThreadPoolExecutor",
            "helpers": "\n".join(helpers), "body": "\n".join(body), "inputs": inputs, "knobs": knobs}


FAMILIES: tuple[Family, ...] = (
    Family("agent_context", "history_growth", _agent_context, (), size_range=(0.5, 2.0), category="agentic",
           process_tree=False, novelty="familiar", estimate=_agent_context_estimate,
           # serialization holds the GIL: one core whatever the pool
           cores=lambda k: 1),
)
