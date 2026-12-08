"""RL families (CPU), plus the reserves ``rl_vector_env`` and ``des_simulation``.

The design (r4 §3) lists four: ``rl_replay_buffer`` (lazy_commit), ``rl_ppo`` (phase_alternation),
``mcts_selfplay`` (tree_growth), ``evolution_strategies`` (population); reserves ``rl_vector_env``
(per_process) and ``des_simulation`` (queue_growth). Every family reads a work list (episodes,
environments, games, a dataset, levels, arrivals) and derives its peak from the list's length, capped
by literals in the code; a pass rebuilds its state and drops it at the end (r3 M4 / M5).

``rl_replay_buffer`` (lazy_commit): a DQN-style numpy replay buffer filled from an episode list, then
Q-learning updates of a small numpy network on minibatches drawn from it. The buffer is allocated at
its full capacity (a literal) with ``np.zeros`` / ``np.empty`` (virtual only: pages are committed as
transitions are written, so the peak tracks min(steps run, capacity)) or ``np.full`` (committed up
front). Steps run = the episode lengths summed, capped by ``MAX_STEPS``. Observations are 84x84-style
frames (uint8 or float32; stacks stored with a duplicated next stack, stacks with next indexed, or
single frames with stacks rebuilt at sample time) or state vectors (float32 / float64, next
duplicated or indexed). Optional prioritized replay: a sum-tree of 2 x capacity float64. CPU: the
fill is one core; the Q update is BLAS (``OPENBLAS_NUM_THREADS`` preamble).

``rl_ppo`` (phase_alternation): PPO on CPU with torch. A rollout phase steps ``len(envs)`` cart-pole
style physics environments for ``N_STEPS`` (in process, batched over numpy or a Python loop over
environment objects; or in ``max_workers`` subprocess workers over Pipes, started by fork, spawn or
forkserver: spawned workers re-import the module, torch included), storing obs / actions / log-probs /
values; a learner phase runs epochs x minibatches of the clipped objective with
``torch.set_num_threads(k)``. Memory: N_STEPS x n_envs x obs storage, the learner's tensors (views or
copies) and, under spawn / forkserver, one torch interpreter per worker.

``mcts_selfplay`` (tree_growth): AlphaZero-style self-play of connect-k on an R x C board (with or
without gravity), ``len(games)`` games in lock step so leaf evaluations batch through a numpy
policy/value network; ``SIMS`` simulations per move, at most ``MAX_MOVES`` moves. Nodes are Python
objects (``__dict__``, children created eagerly at expansion: sims x branching objects), ``__slots__``
objects (eager too) or flat preallocated numpy arrays per game (one row per expanded node, lazily
committed). With tree reuse the chosen child's subtree survives the move (the flat pool keeps every
row of the game). Memory: games x nodes x node size; CPU: one core.

``evolution_strategies`` (population): OpenAI-ES on a regression task read from an npy input, an MLP
policy (params from the layer spec), ``POP`` members (antithetic pairs or not) evaluated in a
``ProcessPoolExecutor(max_workers=k)`` started by fork / spawn / forkserver. Noise is a population x
params matrix pickled to the workers in chunks, a shared noise table passed as an initializer
argument (inherited by fork, one pickled copy per worker otherwise), or regenerated from seeds. The
data reaches a worker as an initializer argument (same rule), by ``np.load`` in each worker (a copy
each) or memory-mapped (shared page cache). Memory: the workers' copies; CPU: the pool.

``rl_vector_env`` (per_process, reserve): subprocess vector environments, ``max_workers`` processes
stepping ``len(levels)`` grid levels that render image (uint8) or vector observations; observations
come back pickled through a Pipe or written into one ``SharedMemory`` block (kept <= 64 MiB at 2x,
r3 m5); the environment dynamics are numpy or a small torch model (torch then loads in every
spawned worker). The parent keeps the rollout (steps x envs x obs) or only running statistics.

``des_simulation`` (queue_growth, reserve): a heapq discrete-event simulation of a c-server queue
fed by an arrival list (gaps and work from the input; ``MAX_ARRIVALS`` caps it). Utilization
rho = mean service / (servers x mean gap) is a literal: at rho >= 1 the waiting line grows
~ n (1 - 1/rho), below 1 it stays short. Jobs are dicts, tuples or ``__slots__`` objects in a FIFO
deque or a priority heap; arrivals are scheduled lazily or all preloaded into the event heap; the
event log is retained (dicts or tuples per event) or aggregated. Category ``rl`` because it lives in
this module (``workloads`` checks a module's category); mechanism-wise it is a systems family.
"""

from __future__ import annotations

import math
import re
from itertools import pairwise
from random import Random

from .kit import (
    POOLS,
    Family,
    array,
    budget,
    col,
    gib,
    indent,
    log_uniform,
    loop,
    resample,
    table,
)

#: Generators resample knobs whose estimated 1x peak exceeds this (2x stays under the 10 GiB guard).
CAP_GIB = 4.4
#: ... or whose estimated pass time (seconds, one core of a c5-class node) exceeds this.
CAP_PASS_S = 14.0

_START = ("fork", "spawn", "forkserver")
#: RSS of an interpreter after importing (GiB): numpy, numpy + pandas, + torch.
_PY_NP, _PY_PD, _PY_TORCH = 0.03, 0.08, 0.33


def _int_literals(*texts: str) -> set[int]:
    return {int(m.replace("_", "")) for t in texts for m in re.findall(r"(?<![\w.])\d[\d_]*(?![\w.])", t)}


def _dodge(rows: int, *texts: str) -> int:
    """`rows`, moved off any integer literal in the code (no row count appears as a literal)."""
    lits = _int_literals(*texts)
    while rows in lits:
        rows += 1
    return rows


def _within(estimate, secs, cap_gib: float = CAP_GIB, cap_s: float = CAP_PASS_S):
    """An estimate for ``resample``: the memory estimate, or infinity when a pass runs too long."""
    return lambda k: estimate(k) if secs(k) <= cap_s else float("inf")


def _read_table(name: str, fmt: str, columns: list[str]) -> list[str]:
    """Lines reading `columns` of a parquet / jsonl table into numpy arrays named after them."""
    if fmt == "parquet":
        return [f"frame = pd.read_parquet({name}_path, columns={columns!r})",
                *[f'{c} = frame["{c}"].to_numpy()' for c in columns], "del frame"]
    return [f"with open({name}_path) as f:", "    records = [json.loads(line) for line in f]",
            *[f'{c} = np.array([r["{c}"] for r in records])' for c in columns], "del records"]


# ── rl_replay_buffer ────────────────────────────────────────────────────

_ITEM = {"uint8": 1, "float32": 4, "float64": 8}


def _replay_slot_bytes(k: dict) -> float:
    it = _ITEM[k["dtype"]]
    if k["obs"] == "pixels":
        frame = k["side"] ** 2 * it
        per = {"stacked": 2 * k["stack"] * frame, "indexed": k["stack"] * frame, "frames": frame + 4}[k["storage"]]
    else:
        per = (2 if k["storage"] == "dup" else 1) * k["dim"] * it
    return per + 13 + (16 if k["per"] else 0)


def _replay_steps(k: dict) -> float:
    return min(k["n_eps"] * (k["mean_len"] + 0.5), k["max_steps"])


def _replay_estimate(k: dict) -> float:
    filled = k["capacity"] if k["alloc"] == "full" else min(_replay_steps(k), k["capacity"])
    it = _ITEM[k["dtype"]]
    longest = 2 * k["mean_len"]
    if k["obs"] == "pixels":  # one episode's frames and stacks (and their float copy)
        temp = longest * k["side"] ** 2 * (1 + it + (k["stack"] * it if k["storage"] != "frames" else 0))
        feat = k["stack"] * len(range(0, k["side"], 4)) ** 2
    else:
        temp, feat = longest * k["dim"] * (8 + it), k["dim"]
    net = (feat * k["hidden"] + k["hidden"] * k["n_actions"]) * 4 * 3 + k["batch"] * (feat + k["hidden"]) * 4 * 6
    return gib(filled * _replay_slot_bytes(k) + temp + net) + _PY_PD


def _replay_secs(k: dict) -> float:
    steps = _replay_steps(k)
    if k["obs"] == "pixels":
        write = steps * k["side"] ** 2 * _ITEM[k["dtype"]] * (k["stack"] * 2 if k["storage"] != "frames" else 2)
        feat = k["stack"] * len(range(0, k["side"], 4)) ** 2
    else:
        write, feat = steps * k["dim"] * 16, k["dim"]
    fill = write / 2.5e9 + k["n_eps"] * 40e-6 + (steps * 0.15e-6 if k["per"] else 0.0)
    if k["alloc"] == "full":
        fill += k["capacity"] * _replay_slot_bytes(k) / 3e9
    flops = k["updates"] * k["batch"] * feat * k["hidden"] * 8
    return fill + flops / (2.5e10 * k["threads"] ** 0.8) + k["updates"] * 300e-6


def _replay_draw(rng: Random) -> dict:
    obs = "pixels" if rng.random() < 0.55 else "vector"
    k = {"obs": obs, "threads": rng.choice(POOLS), "capacity": 2 ** rng.randint(15, 21),
         "alloc": rng.choice(["zeros", "zeros", "zeros", "empty", "empty", "full"]), "per": rng.random() < 0.35,
         "updates": rng.choice([64, 128, 256, 512]), "batch": rng.choice([32, 64, 128, 256]),
         "hidden": rng.choice([128, 256, 512]), "n_actions": rng.choice([4, 6, 18]),
         "mean_len": rng.choice([100, 250, 500, 1000]), "fmt": rng.choice(["parquet", "jsonl"])}
    if obs == "pixels":
        k.update(side=rng.choice([42, 64, 84]), stack=rng.choice([2, 4, 4]),
                 storage=rng.choice(["stacked", "indexed", "frames"]), dtype=rng.choice(["uint8", "uint8", "float32"]))
    else:
        k.update(dim=rng.choice([17, 64, 376]), storage=rng.choice(["dup", "indexed"]),
                 dtype=rng.choice(["float32", "float64"]), side=None, stack=None, capacity=2 ** rng.randint(18, 22))
    # steps from the input: some tasks stay below capacity (lazy commit visible), some wrap it
    fill = log_uniform(rng, 0.06, 0.45) if rng.random() < 0.75 else log_uniform(rng, 0.6, 2.0)
    # >= 128 episodes, so the input scales at the 0.5x band (``scale_input`` floors a table at 64 rows)
    steps = fill * k["capacity"]
    k["n_eps"] = max(128, int(steps / k["mean_len"]))
    k["mean_len"] = max(16, int(steps / k["n_eps"]))
    k["max_steps"] = int(k["capacity"] * rng.choice([0.5, 1, 1, 2, 4]))
    return k


def _rl_replay_buffer(rng: Random) -> dict:
    k = resample(rng, _replay_draw, _within(_replay_estimate, _replay_secs), CAP_GIB)
    dt = k["dtype"]
    alloc = {"zeros": "np.zeros({shape}, dtype=np.{dt})", "empty": "np.empty({shape}, dtype=np.{dt})",
             "full": "np.full({shape}, 0, dtype=np.{dt})"}[k["alloc"]]

    def buf(shape: str, dtype: str) -> str:
        return alloc.format(shape=shape, dt=dtype)

    pix = k["obs"] == "pixels"
    head = [budget(rng), f"CAPACITY = {k['capacity']:_}", f"MAX_STEPS = {k['max_steps']:_}",
            f"N_ACTIONS, BATCH, UPDATES, HIDDEN = {k['n_actions']}, {k['batch']}, {k['updates']}, {k['hidden']}",
            "GAMMA, LR = 0.99, 1e-3"]
    if pix:
        head += [f"SIDE, STACK = {k['side']}, {k['stack']}", "FEAT = STACK * len(range(0, SIDE, 4)) ** 2"]
        obs_shape = "(CAPACITY, SIDE, SIDE)" if k["storage"] == "frames" else "(CAPACITY, STACK, SIDE, SIDE)"
    else:
        head += [f"DIM = {k['dim']}", "FEAT = DIM"]
        obs_shape = "(CAPACITY, DIM)"
    head += _read_table("episodes", k["fmt"], ["length", "seed"])
    head += ["lengths = length + 1", "rng = np.random.default_rng(0)"]
    if pix:
        scale = "" if dt == "uint8" else ".astype(np.float32) * np.float32(1 / 255)"
        head += ["", "def episode_frames(erng, n):",
                 "    base = erng.integers(0, 256, (SIDE + 31, SIDE), dtype=np.uint8)",
                 "    view = np.lib.stride_tricks.sliding_window_view(base, SIDE, axis=0).transpose(0, 2, 1)",
                 f"    return view[np.arange(n) % 32]{scale}"]
        feats = ("def features(o):", "    return o[:, :, ::4, ::4].reshape(len(o), -1).astype(np.float32)"
                 + (" * np.float32(1 / 255)" if dt == "uint8" else ""))
    else:
        head += ["", "def episode_frames(erng, n):",
                 f"    return np.cumsum(erng.standard_normal((n, DIM)), axis=0).astype(np.{dt})"]
        feats = ("def features(o):", "    return o.astype(np.float32)")
    head += ["", *feats]
    if k["per"]:
        head += ["", "def tree_update(tree, slots, prio):", "    i = slots + CAPACITY", "    tree[i] = prio",
                 "    i = np.unique(i // 2)", "    while True:", "        tree[i] = tree[2 * i] + tree[2 * i + 1]",
                 "        if i[0] == 1:", "            break", "        i = np.unique(i // 2)",
                 "", "def tree_sample(tree, size):", "    u = rng.random(BATCH) * tree[1]",
                 "    i = np.ones(BATCH, dtype=np.int64)", "    while i[0] < CAPACITY:", "        left = tree[2 * i]",
                 "        right = u > left", "        u = np.where(right, u - left, u)", "        i = 2 * i + right",
                 "    return np.minimum(i - CAPACITY, size - 1)"]
    # ── the pass: allocate, fill from the episodes, train, drop ──
    p = ["", "def run_pass():",
         "    W1 = (rng.standard_normal((FEAT, HIDDEN)) / np.sqrt(FEAT)).astype(np.float32)",
         "    W2 = (rng.standard_normal((HIDDEN, N_ACTIONS)) / np.sqrt(HIDDEN)).astype(np.float32)"]
    p.append(f"    obs_buf = {buf(obs_shape, dt)}")
    dup = k["storage"] in ("stacked", "dup")
    if dup:
        p.append(f"    next_buf = {buf(obs_shape, dt)}")
    p += [f"    actions = {buf('CAPACITY', 'int64')}", f"    rewards = {buf('CAPACITY', 'float32')}",
          f"    dones = {buf('CAPACITY', 'bool_')}"]
    if k["storage"] == "frames":
        p.append(f"    offsets = {buf('CAPACITY', 'int32')}")
    if k["per"]:
        p += [f"    tree = {buf('2 * CAPACITY', 'float64')}", "    max_prio = 1.0"]
    p += ["    steps = 0", "    for n, s in zip(lengths.tolist(), seed.tolist()):", "        if steps >= MAX_STEPS:",
          "            break", "        n = min(n, MAX_STEPS - steps)", "        erng = np.random.default_rng(s)",
          "        frames = episode_frames(erng, n + 1)", "        slots = (steps + np.arange(n)) % CAPACITY"]
    if pix and k["storage"] != "frames":
        p += ["        back = np.maximum(np.arange(n + 1)[:, None] - np.arange(STACK - 1, -1, -1), 0)",
              "        stacks = frames[back]", "        obs_buf[slots] = stacks[:-1]"]
        if dup:
            p.append("        next_buf[slots] = stacks[1:]")
        p.append("        del stacks")
    elif k["storage"] == "frames":
        p += ["        obs_buf[slots] = frames[:-1]", "        offsets[slots] = np.arange(n)"]
    else:
        p.append("        obs_buf[slots] = frames[:-1]")
        if dup:
            p.append("        next_buf[slots] = frames[1:]")
    p += ["        actions[slots] = erng.integers(0, N_ACTIONS, n)",
          "        rewards[slots] = erng.standard_normal(n)", "        dones[slots] = np.arange(n) == n - 1"]
    if k["per"]:
        p.append("        tree_update(tree, slots, max_prio)")
    p += ["        steps += n", "    size = min(steps, CAPACITY)", "    loss = 0.0", "    for _ in range(UPDATES):"]
    p.append("        idx = tree_sample(tree, size)" if k["per"] else "        idx = rng.integers(0, size, BATCH)")
    if k["storage"] == "frames":
        p += ["        k = np.arange(STACK - 1, -1, -1)[None, :]",
              "        obs = obs_buf[(idx[:, None] - np.minimum(k, offsets[idx][:, None])) % CAPACITY]",
              "        nxt = obs_buf[((idx + 1)[:, None] - np.minimum(k, offsets[idx][:, None] + 1)) % CAPACITY]"]
    elif dup:
        p += ["        obs, nxt = obs_buf[idx], next_buf[idx]"]
    else:
        p += ["        obs, nxt = obs_buf[idx], obs_buf[(idx + 1) % CAPACITY]"]
    p += ["        x, x2 = features(obs), features(nxt)", "        h = np.maximum(x @ W1, 0)", "        q = h @ W2",
          "        q2 = (np.maximum(x2 @ W1, 0) @ W2).max(axis=1)",
          "        target = rewards[idx] + GAMMA * np.where(dones[idx], 0.0, q2)", "        rows = np.arange(BATCH)",
          "        td = np.clip(q[rows, actions[idx]] - target, -1, 1)", "        gq = np.zeros_like(q)",
          "        gq[rows, actions[idx]] = td / BATCH", "        gh = (gq @ W2.T) * (h > 0)",
          "        W2 -= LR * (h.T @ gq)", "        W1 -= LR * (x.T @ gh)", "        loss += float(np.mean(td ** 2))"]
    if k["per"]:
        p += ["        prio = np.abs(td) + 1e-3", "        tree_update(tree, idx, prio)",
              "        max_prio = max(max_prio, float(prio.max()))"]
    p.append("    return loss / UPDATES")
    body = head + p + ["", *loop(["loss = run_pass()"]), 'return {"passes": passes, "loss": loss}']
    body_text = "\n".join(body)
    preamble = f'import os\nos.environ["OPENBLAS_NUM_THREADS"] = "{k["threads"]}"'
    rows = _dodge(k["n_eps"], body_text, preamble)
    k["n_eps"] = rows
    cols = [col("episode_id", "i64", distinct=1 << 40), col("length", "i32", distinct=2 * k["mean_len"]),
            col("seed", "i64", distinct=1 << 31), col("return", "f32")]
    imports = "import os\nimport time\nimport numpy as np\nimport pandas as pd"
    if k["fmt"] == "jsonl":
        imports = "import json\n" + imports
    return {"imports": imports, "preamble": preamble, "body": body_text,
            "inputs": [table("episodes", k["fmt"], rows, cols)], "knobs": k}


# ── rl_ppo ──────────────────────────────────────────────────────────────

_PPO_ENVS = '''class BatchEnv:
    """Cart-pole physics batched over numpy arrays, one row per environment."""

    def __init__(self, params, seed):
        self.rng = np.random.default_rng(seed)
        self.mass, self.length, self.friction = (np.exp(0.2 * params[:, j]).astype(np.float64) for j in range(3))
        self.proj = np.random.default_rng(0).standard_normal((4, OBS_DIM)).astype(np.float32)
        self.state = self.rng.uniform(-0.05, 0.05, (len(params), 4))
        self.t = np.zeros(len(params), dtype=np.int64)

    def observe(self):
        return np.tanh(self.state.astype(np.float32) @ self.proj)

    def step(self, actions):
        force = (actions - (N_ACTIONS - 1) / 2) * 4.0
        x, v, th, w = self.state.T.copy()
        for _ in range(SUBSTEPS):
            acc = (force - self.friction * v + self.mass * self.length * w * w * np.sin(th)) / (1.0 + self.mass)
            alpha = (9.8 * np.sin(th) - np.cos(th) * acc) / self.length
            x, v = x + DT * v, v + DT * acc
            th, w = th + DT * w, w + DT * alpha
        self.state = np.stack([x, v, th, w], axis=1)
        self.t += 1
        done = (np.abs(x) > 2.4) | (np.abs(th) > 0.8) | (self.t >= HORIZON)
        n = int(done.sum())
        if n:
            self.state[done] = self.rng.uniform(-0.05, 0.05, (n, 4))
            self.t[done] = 0
        return self.observe(), np.cos(th).astype(np.float32), done


class Pendulum:
    """One cart-pole, stepped with scalar math."""

    def __init__(self, row, rng):
        self.rng = rng
        self.mass, self.length, self.friction = (math.exp(0.2 * float(p)) for p in row)
        self.reset()

    def reset(self):
        self.x, self.v, self.th, self.w = (float(u) for u in self.rng.uniform(-0.05, 0.05, 4))
        self.t = 0

    def step(self, action):
        force = (action - (N_ACTIONS - 1) / 2) * 4.0
        for _ in range(SUBSTEPS):
            acc = (force - self.friction * self.v + self.mass * self.length * self.w * self.w * math.sin(self.th)) / (
                1.0 + self.mass)
            alpha = (9.8 * math.sin(self.th) - math.cos(self.th) * acc) / self.length
            self.x, self.v = self.x + DT * self.v, self.v + DT * acc
            self.th, self.w = self.th + DT * self.w, self.w + DT * alpha
        self.t += 1
        reward = math.cos(self.th)
        done = abs(self.x) > 2.4 or abs(self.th) > 0.8 or self.t >= HORIZON
        if done:
            self.reset()
        return reward, done


class LoopEnv:
    """A list of environment objects stepped one by one."""

    def __init__(self, params, seed):
        rng = np.random.default_rng(seed)
        self.envs = [Pendulum(row, rng) for row in params.tolist()]
        self.proj = np.random.default_rng(0).standard_normal((4, OBS_DIM)).astype(np.float32)

    def observe(self):
        state = np.array([(e.x, e.v, e.th, e.w) for e in self.envs], dtype=np.float32)
        return np.tanh(state @ self.proj)

    def step(self, actions):
        out = [e.step(a) for e, a in zip(self.envs, actions.tolist())]
        rewards = np.array([r for r, _ in out], dtype=np.float32)
        return self.observe(), rewards, np.array([d for _, d in out])'''

_PPO_SUBPROC = '''def env_worker(conn, params, seed):
    envs = ENV(params, seed)
    conn.send(envs.observe())
    while True:
        actions = conn.recv()
        if actions is None:
            break
        conn.send(envs.step(actions))
    conn.close()


class SubprocVecEnv:
    """Environments split over worker processes, one Pipe each."""

    def __init__(self, params, max_workers, start):
        ctx = mp.get_context(start)
        self.parts = np.array_split(np.arange(len(params)), max_workers)
        self.conns, self.procs = [], []
        for i, part in enumerate(self.parts):
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=env_worker, args=(child, params[part], i), daemon=True)
            proc.start()
            child.close()
            self.conns.append(parent)
            self.procs.append(proc)
        self.last = np.concatenate([c.recv() for c in self.conns])

    def observe(self):
        return self.last

    def step(self, actions):
        for c, part in zip(self.conns, self.parts):
            c.send(actions[part])
        obs, rewards, dones = zip(*[c.recv() for c in self.conns])
        self.last = np.concatenate(obs)
        return self.last, np.concatenate(rewards), np.concatenate(dones)

    def close(self):
        for c in self.conns:
            c.send(None)
        for p in self.procs:
            p.join()'''

_PPO_MODEL = '''class ActorCritic(torch.nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.Linear(OBS_DIM, hidden), torch.nn.Tanh(),
                                        torch.nn.Linear(hidden, hidden), torch.nn.Tanh())
        self.pi = torch.nn.Linear(hidden, N_ACTIONS)
        self.v = torch.nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)'''


def _ppo_samples(k: dict) -> float:
    return k["n_steps"] * k["n_envs"]


def _ppo_estimate(k: dict) -> float:
    b = _ppo_samples(k)
    storage = b * (k["obs_dim"] * 4 + 28)
    learner = b * (k["obs_dim"] * 4 + 20) * (1 if k["to_tensor"] == "tensor" else 0) + b * 12
    mb = b / k["minibatches"]
    acts = mb * (k["obs_dim"] + 6 * k["hidden"] + 4 * 3) * 4 * 2
    workers = 0.0
    if k["mode"] == "subproc":
        per = _PY_TORCH if k["start"] != "fork" else 0.02
        workers = k["workers"] * per + gib(k["n_envs"] * (k["obs_dim"] * 8 + 200))
    return gib(storage + learner + acts) + workers + _PY_TORCH + 0.05


def _ppo_secs(k: dict) -> float:
    n, t = k["n_envs"], k["n_steps"]
    params = k["obs_dim"] * k["hidden"] + k["hidden"] ** 2 + k["hidden"] * (k["n_actions"] + 1)
    if k["env"] == "looped":
        env = n * t * (2.5e-6 + k["substeps"] * 1.4e-6) / (k["workers"] if k["mode"] == "subproc" else 1)
    else:
        env = t * k["substeps"] * 25e-6 + n * t * k["substeps"] * 30e-9
    pipe = t * 80e-6 * k["workers"] if k["mode"] == "subproc" else 0.0
    forward = t * 150e-6 + n * t * params * 2 / 1.5e10
    learn = k["epochs"] * (_ppo_samples(k) * params * 6 / (1.2e10 * k["threads"] ** 0.7)
                           + k["minibatches"] * 1.5e-3)
    return env + pipe + forward + learn


def _ppo_draw(rng: Random) -> dict:
    mode = rng.choice(["inproc", "subproc"])
    k = {"mode": mode, "workers": rng.choice([2, 2, 3, 4, 4, 6]) if mode == "subproc" else 1,
         "start": rng.choice(_START) if mode == "subproc" else None, "threads": rng.choice(POOLS),
         "env": rng.choice(["batched", "looped"]), "obs_dim": rng.choice([8, 32, 128, 384]),
         "hidden": rng.choice([64, 128, 256]), "n_steps": rng.choice([64, 128, 256, 512]),
         "epochs": rng.choice([2, 4, 10]), "minibatches": rng.choice([4, 8, 32]),
         "substeps": rng.choice([1, 4, 16]), "n_actions": rng.choice([3, 5, 9]),
         "to_tensor": rng.choice(["from_numpy", "tensor"]), "fmt": rng.choice(["parquet", "jsonl"])}
    k["n_envs"] = int(log_uniform(rng, 128, 2048))
    return k


def _rl_ppo(rng: Random) -> dict:
    k = resample(rng, _ppo_draw, _within(_ppo_estimate, _ppo_secs), CAP_GIB)
    env_cls = "BatchEnv" if k["env"] == "batched" else "LoopEnv"
    consts = (f"OBS_DIM, N_ACTIONS, SUBSTEPS, HORIZON, DT = {k['obs_dim']}, {k['n_actions']}, {k['substeps']}, 200, "
              "0.02")
    helpers = [consts, "", "", _PPO_ENVS, f"\n\nENV = {env_cls}", "", "", _PPO_MODEL]
    if k["mode"] == "subproc":
        helpers += ["", "", _PPO_SUBPROC]
    conv = "torch.from_numpy" if k["to_tensor"] == "from_numpy" else "torch.tensor"
    body = [budget(rng), f"N_STEPS, EPOCHS, MINIBATCHES = {k['n_steps']}, {k['epochs']}, {k['minibatches']}",
            "GAMMA, LAM, CLIP = 0.99, 0.95, 0.2", *_read_table("envs", k["fmt"], ["mass", "length", "friction"]),
            "params = np.stack([mass, length, friction], axis=1).astype(np.float32)"]
    if k["mode"] == "subproc":
        body.append(f'vec = SubprocVecEnv(params, max_workers={k["workers"]}, start="{k["start"]}")')
    else:
        body.append("vec = ENV(params, 0)")
    body += [f"torch.set_num_threads({k['threads']})", "torch.manual_seed(0)",
             f"model = ActorCritic({k['hidden']})", "opt = torch.optim.Adam(model.parameters(), lr=3e-4)",
             "n = len(params)", "",
             "def rollout(obs):",
             "    obs_buf = np.zeros((N_STEPS, n, OBS_DIM), dtype=np.float32)",
             "    act_buf = np.zeros((N_STEPS, n), dtype=np.int64)",
             "    logp_buf, val_buf, rew_buf, done_buf = (np.zeros((N_STEPS, n), dtype=np.float32) for _ in range(4))",
             "    for t in range(N_STEPS):", "        with torch.no_grad():",
             "            logits, value = model(torch.from_numpy(obs))",
             "            dist = torch.distributions.Categorical(logits=logits)", "            a = dist.sample()",
             "        obs_buf[t], act_buf[t] = obs, a.numpy()",
             "        logp_buf[t], val_buf[t] = dist.log_prob(a).numpy(), value.numpy()",
             "        obs, rew_buf[t], done_buf[t] = vec.step(a.numpy())", "    with torch.no_grad():",
             "        last = model(torch.from_numpy(obs))[1].numpy()", "    adv = np.zeros_like(rew_buf)",
             "    gae = np.zeros(n, dtype=np.float32)", "    for t in reversed(range(N_STEPS)):",
             "        nxt = last if t == N_STEPS - 1 else val_buf[t + 1]", "        live = 1.0 - done_buf[t]",
             "        delta = rew_buf[t] + GAMMA * nxt * live - val_buf[t]",
             "        gae = delta + GAMMA * LAM * live * gae", "        adv[t] = gae",
             "    return obs, (obs_buf, act_buf, logp_buf, adv, adv + val_buf)", "",
             "def learn(batch):",
             f"    obs, act, logp, adv, ret = ({conv}(x.reshape(N_STEPS * n, *x.shape[2:])) for x in batch)",
             "    adv = (adv - adv.mean()) / (adv.std() + 1e-8)", "    size = (N_STEPS * n) // MINIBATCHES",
             "    for _ in range(EPOCHS):", "        perm = torch.randperm(N_STEPS * n)",
             "        for i in range(MINIBATCHES):", "            j = perm[i * size : (i + 1) * size]",
             "            logits, value = model(obs[j])",
             "            dist = torch.distributions.Categorical(logits=logits)",
             "            ratio = torch.exp(dist.log_prob(act[j]) - logp[j])",
             "            clipped = torch.clamp(ratio, 1 - CLIP, 1 + CLIP) * adv[j]",
             "            pg = -torch.min(ratio * adv[j], clipped).mean()",
             "            loss = pg + 0.5 * ((value - ret[j]) ** 2).mean() - 0.01 * dist.entropy().mean()",
             "            opt.zero_grad()", "            loss.backward()", "            opt.step()",
             "    return loss.item()", "", "obs = vec.observe()"]
    work = ["obs, batch = rollout(obs)", "loss = learn(batch)", "del batch"]
    if k["mode"] == "subproc":
        body += ["try:", *indent(loop(work)), "finally:", "    vec.close()"]
    else:
        body += loop(work)
    body.append('return {"passes": passes, "loss": loss}')
    body_text, helper_text = "\n".join(body), "\n".join(helpers)
    k["n_envs"] = _dodge(k["n_envs"], body_text, helper_text)
    imports = "import math\nimport os\nimport time\nimport numpy as np\nimport pandas as pd\nimport torch"
    if k["mode"] == "subproc":
        imports = "import math\nimport multiprocessing as mp\nimport os\nimport time\nimport numpy as np\n" \
                  "import pandas as pd\nimport torch"
    if k["fmt"] == "jsonl":
        imports = "import json\n" + imports
    cols = [col("env_id", "i64", distinct=1 << 40), col("mass", "f32"), col("length", "f32"), col("friction", "f32")]
    return {"imports": imports, "helpers": helper_text, "body": body_text,
            "inputs": [table("envs", k["fmt"], k["n_envs"], cols)], "knobs": k}


# ── mcts_selfplay ───────────────────────────────────────────────────────

_GAME = '''def legal(board):
    return np.flatnonzero(board[0] == 0) if GRAVITY else np.flatnonzero(board.ravel() == 0)


def play(board, move, player):
    if GRAVITY:
        r, c = ROWS - 1 - int(np.argmax(board[::-1, move] == 0)), move
    else:
        r, c = divmod(move, COLS)
    board[r, c] = player
    return r, c


def wins(board, r, c, player):
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        n = 1
        for s in (1, -1):
            rr, cc = r + s * dr, c + s * dc
            while 0 <= rr < ROWS and 0 <= cc < COLS and board[rr, cc] == player:
                n += 1
                rr, cc = rr + s * dr, cc + s * dc
        if n >= K:
            return True
    return False


class Net:
    """A random-init policy/value network, evaluated on a batch of leaves."""

    def __init__(self, hidden):
        g = np.random.default_rng(0)
        self.w1 = (g.standard_normal((ROWS * COLS, hidden)) / np.sqrt(ROWS * COLS)).astype(np.float32)
        self.wp = (g.standard_normal((hidden, N_MOVES)) / np.sqrt(hidden)).astype(np.float32)
        self.wv = (g.standard_normal(hidden) / np.sqrt(hidden)).astype(np.float32)

    def __call__(self, boards):
        h = np.tanh(boards @ self.w1)
        return h @ self.wp, np.tanh(h @ self.wv)


def priors(logits, moves):
    p = np.exp(logits[moves] - logits[moves].max())
    return p / p.sum()


class Game:
    def __init__(self, opening):
        self.board = np.zeros((ROWS, COLS), dtype=np.int8)
        self.player, self.moves, self.done = 1, 0, False
        first = legal(self.board)
        play(self.board, int(first[opening % len(first)]), 1)
        self.player = -1
        self.root = self.tree = None'''

_NODE_OBJECTS = '''class Node:
    def __init__(self, prior):
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.children = {}'''

_NODE_SLOTS = '''class Node:
    __slots__ = ("prior", "visits", "value_sum", "children")

    def __init__(self, prior):
        self.prior = prior
        self.visits = 0
        self.value_sum = 0.0
        self.children = None'''

_SEARCH_OBJECTS = '''def new_root():
    return Node(1.0)


def expanded(tree, node):
    return bool(node.children)


def select(tree, node):
    sq = math.sqrt(node.visits + 1)
    best, best_score = None, -1e9
    for move, child in node.children.items():
        q = child.value_sum / child.visits if child.visits else 0.0
        score = q + C_PUCT * child.prior * sq / (1 + child.visits)
        if score > best_score:
            best, best_score = (move, child), score
    return best


def expand(tree, node, moves, p):
    node.children = {m: Node(q) for m, q in zip(moves.tolist(), p.tolist())}


def backup(tree, root, path, z):
    for node, _move, child in reversed(path):
        child.visits += 1
        child.value_sum += z
        z = -z
    root.visits += 1


def visit_counts(tree, root):
    counts = np.zeros(N_MOVES, dtype=np.float32)
    for m, child in root.children.items():
        counts[m] = child.visits
    return counts


def advance(tree, root, move):
    return root.children.get(move) if REUSE and root.children else None'''

_SEARCH_FLAT = '''class Tree:
    """One game's nodes as rows of preallocated arrays (row 0 is the first root)."""

    def __init__(self):
        self.N = np.zeros((MAX_NODES, N_MOVES), dtype=np.float32)
        self.W = np.zeros((MAX_NODES, N_MOVES), dtype=np.float32)
        self.P = np.zeros((MAX_NODES, N_MOVES), dtype=np.float32)
        self.child = np.zeros((MAX_NODES, N_MOVES), dtype=np.int32)
        self.is_expanded = np.zeros(MAX_NODES, dtype=bool)
        self.size = 1


def new_root():
    return 0


def expanded(tree, node):
    return bool(tree.is_expanded[node])


def select(tree, node):
    n = tree.N[node]
    q = np.where(n > 0, tree.W[node] / np.maximum(n, 1), 0.0)
    score = q + C_PUCT * tree.P[node] * math.sqrt(n.sum() + 1) / (1 + n)
    move = int(np.argmax(np.where(tree.P[node] > 0, score, -np.inf)))
    child = int(tree.child[node, move])
    if child == 0 and tree.size < MAX_NODES:
        child = tree.size
        tree.child[node, move] = child
        tree.size += 1
    return move, child


def expand(tree, node, moves, p):
    tree.P[node, moves] = p
    tree.is_expanded[node] = True


def backup(tree, root, path, z):
    for node, move, _child in reversed(path):
        tree.N[node, move] += 1
        tree.W[node, move] += z
        z = -z


def visit_counts(tree, root):
    return tree.N[root].copy()


def advance(tree, root, move):
    child = int(tree.child[root, move]) if REUSE else 0
    return child if child else None'''

#: Python object bytes per node (measured, CPython 3.12): __dict__ objects with an empty children dict,
#: __slots__ objects (children None until expanded); plus the parent's dict entry.
_NODE_BYTES = {"objects": 330.0, "slots": 150.0}


def _mcts_branch(k: dict) -> int:
    return k["cols"] if k["gravity"] else k["rows"] * k["cols"]


def _mcts_moves(k: dict) -> int:
    return min(k["max_moves"], k["rows"] * k["cols"] - 1)


def _mcts_nodes_per_game(k: dict) -> float:
    """Nodes alive per game at the peak: one search, or the reused subtree plus one search."""
    b = _mcts_branch(k) * 0.8
    expanded_nodes = k["sims"] * (1 + (min(_mcts_moves(k), 8) * 0.35 if k["reuse"] else 0))
    if k["repr"] == "flat":
        rows = k["sims"] * (_mcts_moves(k) if k["reuse"] else 1)
        return rows  # rows touched
    return expanded_nodes * b


def _mcts_estimate(k: dict) -> float:
    b = _mcts_branch(k)
    if k["repr"] == "flat":
        per_game = _mcts_nodes_per_game(k) * (16 * b + 1)
    else:
        per_game = _mcts_nodes_per_game(k) * (_NODE_BYTES[k["repr"]] + 40)
    examples = _mcts_moves(k) * (k["rows"] * k["cols"] + 4 * b + 300)
    return gib(k["games"] * (per_game + examples)) + _PY_PD


def _mcts_secs(k: dict) -> float:
    b = _mcts_branch(k)
    depth = 2 + math.log(k["sims"]) / math.log(max(2.0, b ** 0.5))
    if k["repr"] == "flat":
        sim = depth * 34e-6 + 35e-6
    else:
        sim = depth * (b * 0.18e-6 + 4e-6) + b * (0.55e-6 if k["repr"] == "objects" else 0.45e-6) + 25e-6
    sims = k["games"] * _mcts_moves(k) * k["sims"]
    evals = _mcts_moves(k) * k["sims"] * (30e-6 + k["games"] * k["rows"] * k["cols"] * k["hidden"] * 4e-10)
    return sims * sim + evals


def _mcts_draw(rng: Random) -> dict:
    gravity = rng.random() < 0.5
    k = {"gravity": gravity, "rows": rng.choice([6, 7, 9]) if gravity else rng.choice([6, 7, 9, 11]),
         "cols": rng.choice([7, 9, 11]), "k": rng.choice([4, 5]), "sims": rng.choice([32, 64, 128, 256, 400]),
         "reuse": rng.random() < 0.5, "repr": rng.choice(["objects", "slots", "flat"]),
         "max_moves": rng.choice([3, 4, 6, 8, 12, 20]), "hidden": rng.choice([32, 64, 128]),
         "fmt": rng.choice(["parquet", "jsonl"])}
    k["games"] = int(log_uniform(rng, 128, 1024))
    return k


def _mcts_selfplay(rng: Random) -> dict:
    k = resample(rng, _mcts_draw, _within(_mcts_estimate, _mcts_secs), CAP_GIB)
    flat = k["repr"] == "flat"
    consts = (f"ROWS, COLS, K, GRAVITY = {k['rows']}, {k['cols']}, {k['k']}, {k['gravity']}\n"
              f"N_MOVES = {'COLS' if k['gravity'] else 'ROWS * COLS'}\n"
              f"SIMS, MAX_MOVES, REUSE, C_PUCT = {k['sims']}, {k['max_moves']}, {k['reuse']}, 1.5")
    if flat:
        consts += "\nMAX_NODES = SIMS * MAX_MOVES + 2" if k["reuse"] else "\nMAX_NODES = SIMS + 2"
    node = {"objects": _NODE_OBJECTS, "slots": _NODE_SLOTS, "flat": ""}[k["repr"]]
    search = _SEARCH_FLAT if flat else _SEARCH_OBJECTS
    if k["repr"] == "slots":
        search = search.replace("return bool(node.children)", "return node.children is not None")
    helpers = [consts, "", "", _GAME, "", "", *([node, "", ""] if node else []), search]
    new_tree = "Tree()" if flat else "None"
    body = [budget(rng), *_read_table("games", k["fmt"], ["opening"]), f"net = Net({k['hidden']})", "",
            "def search_all(live):",
            "    for g in live:",
            "        if g.root is None:",
            f"            g.tree, g.root = {new_tree}, new_root()",
            "    for _ in range(SIMS):",
            "        leaves = []",
            "        for g in live:",
            "            board, player, node, path, z = g.board.copy(), g.player, g.root, [], None",
            "            while expanded(g.tree, node):",
            "                move, child = select(g.tree, node)",
            "                r, c = play(board, move, player)",
            "                path.append((node, move, child))",
            "                if wins(board, r, c, player):",
            "                    z = 1.0",
            "                    break",
            "                if not (board == 0).any():",
            "                    z = 0.0",
            "                    break",
            "                player, node = -player, child",
            "            leaves.append((g, node, board, player, path, z))",
            "        todo = [leaf for leaf in leaves if leaf[5] is None]",
            "        if todo:",
            "            logits, values = net(np.stack([b.ravel() * p for _, _, b, p, _, _ in todo]).astype(np.float32))",
            "            for (g, node, board, player, path, _), lg, v in zip(todo, logits, values.tolist()):",
            "                moves = legal(board)",
            "                expand(g.tree, node, moves, priors(lg, moves))",
            "                if path:",
            "                    backup(g.tree, g.root, path, -v)",
            "        for g, node, board, player, path, z in leaves:",
            "            if z is not None:",
            "                backup(g.tree, g.root, path, z)", "",
            "def play_games():",
            "    games = [Game(int(o)) for o in opening.tolist()]",
            "    examples = []",
            "    for _ in range(MAX_MOVES):",
            "        live = [g for g in games if not g.done]",
            "        if not live:",
            "            break",
            "        search_all(live)",
            "        for g in live:",
            "            counts = visit_counts(g.tree, g.root)",
            "            move = int(np.argmax(counts))",
            "            examples.append((g.board.copy(), g.player, counts / max(1.0, counts.sum())))",
            "            r, c = play(g.board, move, g.player)",
            "            g.moves += 1",
            "            if wins(g.board, r, c, g.player) or not (g.board == 0).any():",
            "                g.done = True",
            "                g.root = g.tree = None",
            "                continue",
            "            g.root, g.player = advance(g.tree, g.root, move), -g.player"]
    body += ["    return len(examples)", "", *loop(["n_examples = play_games()"]),
             'return {"passes": passes, "examples": n_examples}']
    body_text, helper_text = "\n".join(body), "\n".join(helpers)
    k["games"] = _dodge(k["games"], body_text, helper_text)
    imports = "import math\nimport os\nimport time\nimport numpy as np\nimport pandas as pd"
    if k["fmt"] == "jsonl":
        imports = "import json\n" + imports
    cols = [col("game_id", "i64", distinct=1 << 40), col("opening", "i32", distinct=1 << 16),
            col("seed", "i64", distinct=1 << 31)]
    return {"imports": imports, "helpers": helper_text, "body": body_text,
            "inputs": [table("games", k["fmt"], k["games"], cols)], "knobs": k}


# ── evolution_strategies ────────────────────────────────────────────────

_ES_HELPERS = '''def shapes():
    dims = (FEAT, *[HIDDEN] * LAYERS, 1)
    return [(a, b) for a, b in zip(dims[:-1], dims[1:])]


N_PARAMS = sum(a * b + b for a, b in shapes())


def forward(theta, X):
    h, i = X, 0
    layers = shapes()
    for j, (a, b) in enumerate(layers):
        W = theta[i : i + a * b].reshape(a, b)
        bias = theta[i + a * b : i + a * b + b]
        i += a * b + b
        h = h @ W + bias
        if j < len(layers) - 1:
            h = np.tanh(h)
    return h[:, 0]


TEACHER = np.random.default_rng(1).standard_normal(FEAT).astype(np.float32) / np.sqrt(FEAT)
STATE = {}


def init_worker(data, noise):
    STATE["X"] = DATA_OPEN(data)
    STATE["noise"] = noise


def member_noise(key):
    NOISE_LOOKUP


def evaluate(task):
    theta, rows, members = task
    X = np.asarray(STATE["X"][rows], dtype=np.float32)
    y = np.tanh(X @ TEACHER)
    out = []
    for key, sign in members:
        eps = member_noise(key)
        out.append(-float(np.mean((forward(theta + SIGMA * sign * eps, X) - y) ** 2)))
    return out'''


def _es_params(k: dict) -> int:
    dims = (k["feat"], *[k["hidden"]] * k["layers"], 1)
    return sum(a * b + b for a, b in pairwise(dims))


def _es_estimate(k: dict) -> float:
    p = _es_params(k)
    data = k["rows"] * k["feat"] * 4
    copies = k["start"] != "fork"
    w = k["workers"]
    # data: parent holds it unless mmap; workers copy it when loaded, or when pickled to them
    parent = data if k["data"] != "mmap" else 0.0
    if k["data"] == "load" or (k["data"] == "initargs" and copies):
        per_worker = data
    elif k["data"] == "mmap":
        per_worker = 0.0
        parent += data  # the shared file pages, counted once
    else:
        per_worker = 0.0
    half = k["pop"] // 2 if k["antithetic"] else k["pop"]
    if k["noise"] == "matrix":
        parent += half * p * 4 * 2  # the matrix and the pickled chunks in flight
        per_worker += half * p * 4 / max(1, k["chunks"]) * 2
    elif k["noise"] == "table":
        parent += k["table"] * 4
        per_worker += k["table"] * 4 if copies else 0.0
    batch = k["batch"] * (k["feat"] + 3 * k["hidden"]) * 4 * 2 + p * 4 * 4
    return gib(parent + w * (per_worker + batch)) + _PY_NP * (w + 1)


def _es_secs(k: dict) -> float:
    p = _es_params(k)
    evals = k["gens"] * k["pop"] * (k["batch"] * p * 2 / 4e9 + p * (8e-9 if k["noise"] == "seed" else 1e-9) + 20e-6)
    noise = k["gens"] * (k["pop"] if k["noise"] != "table" else 0) * p * 6e-9
    start = (1.0 if k["start"] != "fork" else 0.1) + (k["table"] * 8e-9 if k["noise"] == "table" else 0.0)
    return evals / k["workers"] + noise + start + gib(k["rows"] * k["feat"] * 4) * 0.5


def _es_draw(rng: Random) -> dict:
    k = {"workers": rng.choice([2, 2, 3, 4, 4, 6, 6]), "start": rng.choice(_START),
         "feat": rng.choice([16, 32, 64, 128]), "hidden": rng.choice([32, 64, 128, 256]),
         "layers": rng.choice([1, 2]), "pop": rng.choice([32, 64, 128, 256, 512]), "antithetic": rng.random() < 0.7,
         "noise": rng.choice(["matrix", "table", "seed"]), "data": rng.choice(["initargs", "load", "mmap"]),
         "batch": rng.choice([256, 1024, 4096]), "gens": rng.choice([4, 8, 16]),
         "table": 2 ** rng.randint(22, 26), "sigma": rng.choice([0.02, 0.05, 0.1])}
    k["chunks"] = k["workers"] * rng.choice([1, 2, 4])
    k["rows"] = int(log_uniform(rng, 5e4, 1.5e6))
    return k


def _evolution_strategies(rng: Random) -> dict:
    k = resample(rng, _es_draw, _within(_es_estimate, _es_secs), CAP_GIB)
    data_open = {"initargs": "np.asarray", "load": "np.load", "mmap": 'lambda path: np.load(path, mmap_mode="r")'}
    lookup = {"matrix": "return key", "table": "return STATE[\"noise\"][key : key + N_PARAMS]",
              "seed": "return np.random.default_rng(key).standard_normal(N_PARAMS, dtype=np.float32)"}[k["noise"]]
    consts = (f"FEAT, HIDDEN, LAYERS, SIGMA = {k['feat']}, {k['hidden']}, {k['layers']}, {k['sigma']}\n"
              f"DATA_OPEN = {data_open[k['data']]}")
    helpers = consts + "\n\n\n" + _ES_HELPERS.replace("NOISE_LOOKUP", lookup)
    half = "POP // 2" if k["antithetic"] else "POP"
    body = [budget(rng), f"POP, GENERATIONS, BATCH, CHUNKS = {k['pop']}, {k['gens']}, {k['batch']}, {k['chunks']}",
            "LR = 0.05", f"HALF = {half}"]
    if k["data"] == "initargs":
        body.append("data = np.load(data_path)")
        source = "data"
    else:
        source = "data_path"
    body.append('n_rows = np.load(data_path, mmap_mode="r").shape[0]')
    if k["noise"] == "table":
        body.append(f"noise = np.random.default_rng(7).standard_normal({k['table']:_}, dtype=np.float32)")
    else:
        body.append("noise = None")
    body += ["rng = np.random.default_rng(0)", "",
             "def generation(pool, theta):",
             "    rows = np.sort(rng.integers(0, n_rows, BATCH))"]
    if k["noise"] == "matrix":
        body += ["    eps = rng.standard_normal((HALF, N_PARAMS), dtype=np.float32)", "    keys = list(eps)"]
    elif k["noise"] == "table":
        body += ["    keys = rng.integers(0, len(noise) - N_PARAMS, HALF).tolist()"]
    else:
        body += ["    keys = rng.integers(0, 2**31, HALF).tolist()"]
    if k["antithetic"]:
        body.append("    members = [(key, s) for key in keys for s in (1.0, -1.0)]")
    else:
        body.append("    members = [(key, 1.0) for key in keys]")
    body += ["    parts = [members[i::CHUNKS] for i in range(CHUNKS)]",
             "    scores = list(pool.map(evaluate, [(theta, rows, part) for part in parts]))",
             "    fitness = np.zeros(len(members), dtype=np.float32)",
             "    for i, s in enumerate(scores):", "        fitness[i::CHUNKS] = s",
             "    ranks = (np.argsort(np.argsort(fitness)) / (len(members) - 1) - 0.5).astype(np.float32)",
             "    grad = np.zeros(N_PARAMS, dtype=np.float32)",
             "    for (key, sign), w in zip(members, ranks.tolist()):"]
    if k["noise"] == "matrix":
        body.append("        grad += (sign * w) * key")
    elif k["noise"] == "table":
        body.append("        grad += (sign * w) * noise[key : key + N_PARAMS]")
    else:
        body.append("        grad += (sign * w) * np.random.default_rng(key).standard_normal(N_PARAMS, dtype=np.float32)")
    body += ["    return theta + LR / (len(members) * SIGMA) * grad, float(fitness.max())", "",
             "def evolve(pool):",
             "    theta = np.random.default_rng(3).standard_normal(N_PARAMS).astype(np.float32) * 0.1",
             "    best = 0.0", "    for _ in range(GENERATIONS):", "        theta, best = generation(pool, theta)",
             "    return best", "",
             f'ctx = mp.get_context("{k["start"]}")',
             (f"with ProcessPoolExecutor(max_workers={k['workers']}, mp_context=ctx, initializer=init_worker, "
              f"initargs=({source}, noise)) as pool:"),
             *indent(loop(["best = evolve(pool)"])), 'return {"passes": passes, "best": best}']
    body_text = "\n".join(body)
    k["rows"] = _dodge(k["rows"], body_text, helpers)
    imports = ("import multiprocessing as mp\nimport os\nimport time\nfrom concurrent.futures import "
               "ProcessPoolExecutor\nimport numpy as np")
    return {"imports": imports, "helpers": helpers, "body": body_text,
            "inputs": [array("data", [k["rows"], k["feat"]], "float32")], "knobs": k}


# ── rl_vector_env (reserve) ─────────────────────────────────────────────

_VEC_HELPERS = '''def make_level(seed, difficulty):
    g = np.random.default_rng(seed)
    terrain = g.integers(0, 256, (MAP, MAP, CHANNELS), dtype=np.uint8)
    return {"terrain": terrain, "pos": g.integers(0, MAP - VIEW, 2), "rng": g, "hard": float(difficulty)}


def render(level, out):
    y, x = level["pos"]
    out[:] = OBSERVE(level["terrain"][y : y + VIEW, x : x + VIEW])


def step_level(level, action, model):
    moves = ((0, 1), (1, 0), (0, -1), (-1, 0))
    level["pos"] = np.clip(level["pos"] + moves[action % 4], 0, MAP - VIEW - 1)
    reward = float(level["terrain"][level["pos"][0], level["pos"][1], 0]) / 255 - level["hard"]
    DYNAMICS
    return reward


def env_worker(conn, rows, lo, hi, shm_name, n_total):
    LOAD_MODEL
    levels = [make_level(int(s), d) for s, d in rows]
    if shm_name is None:
        obs = np.zeros((hi - lo, *OBS_SHAPE), dtype=OBS_DTYPE)
    else:
        shm = shared_memory.SharedMemory(name=shm_name)
        obs = np.ndarray((n_total, *OBS_SHAPE), dtype=OBS_DTYPE, buffer=shm.buf)[lo:hi]
    for i, level in enumerate(levels):
        render(level, obs[i])
    conn.send(None if shm_name else obs)
    while True:
        actions = conn.recv()
        if actions is None:
            break
        rewards = np.array([step_level(lv, a, model) for lv, a in zip(levels, actions.tolist())], dtype=np.float32)
        for i, level in enumerate(levels):
            render(level, obs[i])
        conn.send((None if shm_name else obs, rewards))
    del obs
    if shm_name is not None:
        shm.close()
    conn.close()'''


def _vec_obs_bytes(k: dict) -> int:
    return k["view"] ** 2 * k["channels"] if k["obs"] == "image" else k["view"] * 4


def _vec_estimate(k: dict) -> float:
    n, ob = k["n_envs"], _vec_obs_bytes(k)
    per_proc = _PY_TORCH if (k["dynamics"] == "torch" and k["start"] != "fork") else _PY_NP + 0.01
    levels = n * k["map"] ** 2 * k["channels"]
    rollout = k["steps"] * n * ob if k["keep"] == "rollout" else 0.0
    pipe = n * ob * 3 if k["transport"] == "pipe" else n * ob
    parent = _PY_TORCH if k["dynamics"] == "torch" else _PY_NP
    return gib(levels + rollout + pipe) + k["workers"] * per_proc + parent


def _vec_secs(k: dict) -> float:
    n = k["n_envs"]
    per_env = 9e-6 + (25e-6 if k["dynamics"] == "torch" else 0.0) + _vec_obs_bytes(k) * 1e-10
    pipe = 60e-6 * k["workers"] + (n * _vec_obs_bytes(k) / 2e9 if k["transport"] == "pipe" else 0.0)
    start = k["workers"] * (1.5 if (k["start"] != "fork" and k["dynamics"] == "torch") else 0.3)
    return k["steps"] * (n * per_env / k["workers"] + pipe) + start + n * k["map"] ** 2 * k["channels"] / 5e8


def _vec_draw(rng: Random) -> dict:
    obs = rng.choice(["image", "vector"])
    k = {"workers": rng.choice([2, 2, 3, 4, 4, 6, 6]), "start": rng.choice(_START),
         "transport": rng.choice(["shm", "pipe"]), "obs": obs, "dynamics": rng.choice(["numpy", "numpy", "torch"]),
         "keep": rng.choice(["rollout", "stats"]), "steps": rng.choice([128, 256, 512]),
         "map": rng.choice([128, 256, 512]), "fmt": rng.choice(["parquet", "jsonl"])}
    if obs == "image":
        k.update(view=rng.choice([32, 48, 64, 84]), channels=3)
    else:
        k.update(view=rng.choice([16, 64]), channels=1)
    k["n_envs"] = int(log_uniform(rng, 128, 768))
    if k["transport"] == "shm":  # the block stays <= 64 MiB at 2x (Kubernetes' default /dev/shm)
        k["n_envs"] = min(k["n_envs"], int(30 * 2**20 / _vec_obs_bytes(k)))
    return k


def _rl_vector_env(rng: Random) -> dict:
    k = resample(rng, _vec_draw, _within(_vec_estimate, _vec_secs), CAP_GIB)
    image = k["obs"] == "image"
    torch_dyn = k["dynamics"] == "torch"
    consts = [f"MAP, VIEW, CHANNELS = {k['map']}, {k['view']}, {k['channels']}"]
    if image:
        consts += ["OBS_SHAPE, OBS_DTYPE = (VIEW, VIEW, CHANNELS), np.uint8", "OBSERVE = np.asarray"]
    else:
        consts += ["OBS_SHAPE, OBS_DTYPE = (VIEW,), np.float32",
                   "def OBSERVE(patch):\n    return patch.mean(axis=(1, 2), dtype=np.float32) / 255"]
    helpers = _VEC_HELPERS
    if torch_dyn:
        helpers = helpers.replace("    DYNAMICS\n", "    with torch.no_grad():\n"
                                  "        h = model(torch.from_numpy(level[\"terrain\"][level[\"pos\"][0], :, 0]"
                                  ".astype(np.float32) / 255))\n"
                                  "    reward += float(h.mean())\n")
        helpers = helpers.replace("    LOAD_MODEL\n", "    torch.set_num_threads(1)\n    torch.manual_seed(0)\n"
                                  "    model = torch.nn.Sequential(torch.nn.Linear(MAP, 256), torch.nn.Tanh(), "
                                  "torch.nn.Linear(256, MAP))\n")
    else:
        helpers = helpers.replace("    DYNAMICS\n", "").replace("    LOAD_MODEL\n", "    model = None\n")
    helpers = "\n".join(consts) + "\n\n\n" + helpers
    shm = k["transport"] == "shm"
    body = [budget(rng), f"STEPS = {k['steps']}", *_read_table("levels", k["fmt"], ["seed", "difficulty"]),
            "rows = list(zip(seed.tolist(), difficulty.tolist()))", "n = len(rows)",
            f'ctx = mp.get_context("{k["start"]}")']
    if shm:
        body += ["obs_bytes = int(np.prod(OBS_SHAPE)) * np.dtype(OBS_DTYPE).itemsize",
                 "block = shared_memory.SharedMemory(create=True, size=n * obs_bytes)",
                 "shared = np.ndarray((n, *OBS_SHAPE), dtype=OBS_DTYPE, buffer=block.buf)"]
    body += [f"parts = split_envs(n, max_workers={k['workers']})", "conns, procs = [], []",
             "for part in parts:", "    parent, child = ctx.Pipe()",
             "    lo, hi = int(part[0]), int(part[-1]) + 1",
             f"    args = (child, rows[lo:hi], lo, hi, {'block.name' if shm else 'None'}, n)",
             "    proc = ctx.Process(target=env_worker, args=args, daemon=True)", "    proc.start()",
             "    child.close()", "    conns.append(parent)", "    procs.append(proc)",
             "for c in conns:", "    c.recv()", "rng = np.random.default_rng(0)", "",
             "def collect():"]
    if k["keep"] == "rollout":
        body.append("    traj = np.zeros((STEPS, n, *OBS_SHAPE), dtype=OBS_DTYPE)")
    body += ["    total = np.zeros(n, dtype=np.float64)", "    for t in range(STEPS):",
             "        actions = rng.integers(0, 4, n)", "        for c, part in zip(conns, parts):",
             "            c.send(actions[part])", "        replies = [c.recv() for c in conns]"]
    body.append("        obs = shared" if shm else "        obs = np.concatenate([o for o, _ in replies])")
    body.append("        total += np.concatenate([r for _, r in replies])")
    if k["keep"] == "rollout":
        body.append("        traj[t] = obs")
    else:
        body.append("        total += obs.reshape(n, -1).mean(axis=1)")
    body += ["    return float(total.mean())", "", "try:", *indent(loop(["score = collect()"])), "finally:",
             "    for c in conns:", "        c.send(None)", "    for p in procs:", "        p.join()"]
    if shm:
        body += ["    del shared", "    block.close()", "    block.unlink()"]
    body.append('return {"passes": passes, "score": score}')
    body_text = "\n".join(body)
    helpers += "\n\n\ndef split_envs(n, max_workers):\n    return np.array_split(np.arange(n), max_workers)"
    k["n_envs"] = _dodge(k["n_envs"], body_text, helpers)
    imports = ("import multiprocessing as mp\nimport os\nimport time\nfrom multiprocessing import shared_memory\n"
               "import numpy as np\nimport pandas as pd")
    if torch_dyn:
        imports += "\nimport torch"
    if k["fmt"] == "jsonl":
        imports = "import json\n" + imports
    cols = [col("level_id", "i64", distinct=1 << 40), col("seed", "i64", distinct=1 << 31), col("difficulty", "f32")]
    return {"imports": imports, "helpers": helpers, "body": body_text,
            "inputs": [table("levels", k["fmt"], k["n_envs"], cols)], "knobs": k}


# ── des_simulation (reserve) ────────────────────────────────────────────

_JOB_BYTES = {"dict": 420.0, "tuple": 190.0, "slots": 170.0}
_LOG_BYTES = {"dicts": 2 * 330.0, "tuples": 2 * 130.0, "aggregate": 0.0}


def _des_arrivals(k: dict) -> float:
    return min(k["n_arrivals"], k["max_arrivals"])


def _des_estimate(k: dict) -> float:
    n = _des_arrivals(k)
    rho = k["rho"]
    waiting = n * max(0.0, 1 - 1 / rho) + (2000 if rho >= 0.95 else 50)
    queue = waiting * (_JOB_BYTES[k["job"]] + 40)
    preload = n * (120 + _JOB_BYTES[k["job"]]) if k["schedule"] == "preload" else 0.0
    log = n * _LOG_BYTES[k["log"]]
    frame = k["n_arrivals"] * 4 * 8 * 3
    return gib(queue + preload + log + frame) + _PY_PD


def _des_secs(k: dict) -> float:
    per = 4e-6 + (1.5e-6 if k["queue"] == "priority" else 0.0) + (1e-6 if k["log"] == "dicts" else 0.0)
    return _des_arrivals(k) * per * 2 + k["n_arrivals"] * 0.5e-6


def _des_draw(rng: Random) -> dict:
    k = {"servers": rng.choice([1, 2, 4, 8]), "rho": rng.choice([0.6, 0.9, 1.05, 1.2, 1.5, 2.0]),
         "queue": rng.choice(["fifo", "priority"]), "job": rng.choice(["dict", "tuple", "slots"]),
         "log": rng.choice(["dicts", "tuples", "aggregate"]), "schedule": rng.choice(["lazy", "preload"]),
         "max_arrivals": rng.choice([400_000, 800_000, 1_600_000]), "fmt": rng.choice(["parquet", "csv"])}
    k["n_arrivals"] = int(log_uniform(rng, 5e4, 1.2e6))
    return k


def _des_simulation(rng: Random) -> dict:
    k = resample(rng, _des_draw, _within(_des_estimate, _des_secs), CAP_GIB)
    mean_service = round(k["rho"] * k["servers"], 3)
    prio = k["queue"] == "priority"
    if k["job"] == "dict":
        make_job = '{"id": i, "arrive": now, "work": work[i] * MEAN_SERVICE, "priority": int(priority[i]), ' \
                   '"customer": customer[i]}'
        get = {"work": 'job["work"]', "arrive": 'job["arrive"]', "priority": 'job["priority"]'}
    elif k["job"] == "tuple":
        make_job = "(i, now, work[i] * MEAN_SERVICE, int(priority[i]), customer[i])"
        get = {"work": "job[2]", "arrive": "job[1]", "priority": "job[3]"}
    else:
        make_job = "Job(i, now, work[i] * MEAN_SERVICE, int(priority[i]), customer[i])"
        get = {"work": "job.work", "arrive": "job.arrive", "priority": "job.priority"}
    helpers = ""
    if k["job"] == "slots":
        helpers = ('class Job:\n    __slots__ = ("id", "arrive", "work", "priority", "customer")\n\n'
                   "    def __init__(self, id, arrive, work, priority, customer):\n"
                   "        self.id, self.arrive, self.work = id, arrive, work\n"
                   "        self.priority, self.customer = priority, customer")
    body = [budget(rng), f"SERVERS, MEAN_SERVICE = {k['servers']}, {mean_service}",
            f"MAX_ARRIVALS = {k['max_arrivals']:_}"]
    if k["fmt"] == "parquet":
        body.append("frame = pd.read_parquet(arrivals_path)")
    else:
        body.append("frame = pd.read_csv(arrivals_path)")
    body += ["frame = frame.head(MAX_ARRIVALS)",
             'gap = -np.log((frame["gap"].to_numpy() + 1) / 1e6)',
             'work = (-np.log((frame["work"].to_numpy() + 1) / 1e6)).tolist()',
             'priority = frame["priority"].to_numpy()', 'customer = frame["customer"].tolist()',
             "arrive_at = np.cumsum(gap).tolist()", "del frame, gap", "", "def simulate():",
             "    events, seq = [], 0"]
    if k["schedule"] == "preload":
        body += ["    for i, t in enumerate(arrive_at):", "        events.append((t, i, 0, i))", "    seq = len(arrive_at)",
                 "    heapq.heapify(events)"]
    else:
        body += ["    heapq.heappush(events, (arrive_at[0], 0, 0, 0))", "    seq = 1"]
    body.append("    waiting = []" if prio else "    waiting = deque()")
    body += ["    busy, served, longest, wait_sum = 0, 0, 0, 0.0"]
    if k["log"] != "aggregate":
        body.append("    log = []")
    body += ["    while events:", "        now, _, kind, i = heapq.heappop(events)", "        if kind == 0:",
             f"            job = {make_job}"]
    if k["schedule"] == "lazy":
        body += ["            if i + 1 < len(arrive_at):",
                 "                heapq.heappush(events, (arrive_at[i + 1], seq, 0, i + 1))", "                seq += 1"]
    body += ["            if busy < SERVERS:", "                busy += 1",
             f"                heapq.heappush(events, (now + {get['work']}, seq, 1, job))", "                seq += 1",
             "            else:"]
    body.append(f"                heapq.heappush(waiting, ({get['priority']}, i, job))" if prio
                else "                waiting.append(job)")
    body.append("            longest = max(longest, len(waiting))")
    if k["log"] == "dicts":
        body.append('            log.append({"t": now, "event": "arrive", "job": i, "queue": len(waiting)})')
    elif k["log"] == "tuples":
        body.append("            log.append((now, 0, i, len(waiting)))")
    body += ["        else:", "            job = i", "            served += 1",
             f"            wait_sum += now - {get['arrive']}"]
    if k["log"] == "dicts":
        body.append('            log.append({"t": now, "event": "depart", "job": job, "busy": busy})')
    elif k["log"] == "tuples":
        body.append("            log.append((now, 1, job, busy))")
    body += ["            if waiting:",
             "                job = heapq.heappop(waiting)[2]" if prio else "                job = waiting.popleft()",
             f"                heapq.heappush(events, (now + {get['work']}, seq, 1, job))", "                seq += 1",
             "            else:", "                busy -= 1", "    return served, longest, wait_sum / max(1, served)", "",
             *loop(["served, longest, mean_wait = simulate()"]),
             'return {"passes": passes, "served": served, "longest": longest, "mean_wait": mean_wait}']
    body_text = "\n".join(body)
    k["n_arrivals"] = _dodge(k["n_arrivals"], body_text, helpers)
    imports = "import heapq\nimport os\nimport time\nfrom collections import deque\nimport numpy as np\nimport pandas as pd"
    cols = [col("arrival_id", "i64", distinct=1 << 40), col("gap", "i32", distinct=1_000_000),
            col("work", "i32", distinct=1_000_000), col("priority", "i32", distinct=8), col("customer", "str", len=12)]
    out = {"imports": imports, "body": body_text, "inputs": [table("arrivals", k["fmt"], k["n_arrivals"], cols)],
           "knobs": k}
    if helpers:
        out["helpers"] = helpers
    return out


FAMILIES: tuple[Family, ...] = (
    Family("rl_replay_buffer", "lazy_commit", _rl_replay_buffer, ("numpy", "pandas", "pyarrow"),
           size_range=(0.5, 2.0), category="rl", process_tree=False, novelty="familiar", estimate=_replay_estimate),
    # process_tree False: about half the tasks step their environments in process (the tag drives the
    # pilot gate "tree > ru_maxrss on most runs", which in-process tasks cannot pass); the tree label
    # still applies to every run.
    Family("rl_ppo", "phase_alternation", _rl_ppo, ("numpy", "pandas", "pyarrow", "torch"), size_range=(0.5, 2.0),
           category="rl", process_tree=False, novelty="familiar", estimate=_ppo_estimate),
    Family("mcts_selfplay", "tree_growth", _mcts_selfplay, ("numpy", "pandas", "pyarrow"), size_range=(0.5, 2.0),
           category="rl", process_tree=False, novelty="familiar", estimate=_mcts_estimate, cores=lambda k: 1),
    Family("evolution_strategies", "population", _evolution_strategies, ("numpy",), size_range=(0.5, 2.0),
           category="rl", process_tree=True, novelty="familiar", estimate=_es_estimate),
    Family("rl_vector_env", "per_process", _rl_vector_env, ("numpy", "pandas", "pyarrow", "torch"),
           size_range=(0.5, 2.0), category="rl", process_tree=True, novelty="familiar", reserve=True,
           estimate=_vec_estimate),
    Family("des_simulation", "queue_growth", _des_simulation, ("numpy", "pandas", "pyarrow"), size_range=(0.5, 2.0),
           category="rl", process_tree=False, novelty="familiar", reserve=True, estimate=_des_estimate,
           cores=lambda k: 1),
)
