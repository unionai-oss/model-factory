"""Round 25, G-15: the decision model under leave-family-out (LOFO).

O-11 (``offline_lofo``) held out each of the 33 ``source:family`` groups for the trees and
the rules. The decision model (``jev-pointer``) is out-of-family only on the 7 unseen
families, because k8s-2 trained it on the other 26. G-15 puts it on the 33-family footing:

- **Folds.** The 26 training families are dealt into 5 folds, balanced by row count
  (``make_folds``: longest-processing-time first over a seeded shuffle, seed 1). Fold k's
  model trains with the k8s-2 recipe (``factory.K8S_ARM_KNOBS``: Qwen3-1.7B LoRA, pointer
  head, 3,072 tokens, one epoch, ``per_source=5000``, seed 1) on the training split of the
  families in no fold but its own complement -- the 7 unseen families are never in any
  training set (they have no training rows), so the k8s-2 model is "fold 0" and every one of
  the 33 families is held out by exactly one model (``held_by``).
- **Training** runs in short, resumable chunks on a T4 (``train_chunk``: the same batches,
  optimizer, schedule and RNG as ``policy.train_supervised``, checkpointed between tasks),
  so a spot reclaim costs one chunk, not a 7-hour run.
- **Read-out.** Each fold model's logits on (i) the validation rows of its training
  families, (ii) every row of its held-out families (all splits) and (iii) the unseen
  families' rows. Temperatures and the paper's no-GPU threshold are fit on (i) only
  (``finalize``). No held-out row is ever a validation row (``eval_rows`` relabels them).
- **Scoring** (``score_world``, CPU): per model, the trees and rules refit on its training
  families (the paper's protocol minus the fold), the decision model's read-outs (the
  paper's decoder; ``joint-emp`` fitted on (i)), the pools at every weight, the gates
  (inner x outer x signal x q) and the history routers, each summarized per held-out
  family. Selection across configurations (pool weight, gate, router, deployment) happens
  offline by inner LOFO (``selection_set``): for family f only other families' rows, scored
  by a model that never trained on f.

``paper/scripts/g15.py`` launches the tasks and analyzes the output.
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import hashlib
import json
import math
import os
import tempfile
import time
from random import Random

import flyte
import flyte.io
import numpy as np

from ..bench import hybrid
from ..bench.common import read_rows
from ..bench.envs import bench_gpu_image, bench_image
from ..bench.llm_arms import TrainConfig, config_dict
from ..config import cluster_env_vars
from . import arms, dataset, gating, grid, policy, recal, scoring, stations
from . import g_track, offline_decode as od, offline_lofo as ol
from . import paper  # noqa: F401  (offline_decode imports it inside a function; the bundler ships static imports)

N_FOLDS = 5
FOLD_SEED = 1
#: The k8s-2 recipe (``factory.K8S_ARM_KNOBS``).
PER_SOURCE = 5000
MAX_LEN = 3072
MODEL = "Qwen/Qwen3-1.7B"
SEED = 1
N_CHUNKS = 6
#: The k8s-2 model is fold 0: it held out the 7 unseen families.
K2 = 0
HELD_SPLIT = "held"
PARTS = ("main", "unseen")


def family_of(r: dict) -> str:
    return f"{r['source']}:{r['family']}"


# ── folds ───────────────────────────────────────────────────────────────


def family_counts(rows: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in rows:
        if dataset.usable(r):
            f = family_of(r)
            out[f] = out.get(f, 0) + 1
    return out


def unseen_families(rows: list[dict]) -> list[str]:
    return sorted({family_of(r) for r in rows if dataset.usable(r) and r["split"] == "ood"})


def make_folds(counts: dict[str, int], unseen: list[str] | set[str], k: int = N_FOLDS,
               seed: int = FOLD_SEED) -> list[list[str]]:
    """The training families in `k` folds balanced by row count: largest first (ties in a
    ``Random(seed)`` order), each to the fold with the fewest rows so far (ties: fewer families
    of its source, then the lower fold). Deterministic; every training family in exactly one."""
    fams = sorted(f for f in counts if f not in set(unseen))
    order = list(fams)
    Random(seed).shuffle(order)
    order.sort(key=lambda f: -counts[f])  # stable: the shuffle breaks ties
    folds: list[list[str]] = [[] for _ in range(k)]
    tot = [0] * k
    for f in order:
        src = f.split(":")[0]
        j = min(range(k), key=lambda j: (tot[j], sum(x.split(":")[0] == src for x in folds[j]), j))
        folds[j].append(f)
        tot[j] += counts[f]
    return [sorted(x) for x in folds]


def fold_plan(rows: list[dict], k: int = N_FOLDS, seed: int = FOLD_SEED) -> dict:
    """{"unseen": [...], "folds": [[...] x k], "held": {model: held families}} where model 0 is
    the k8s-2 model (held: the unseen families) and model j >= 1 is fold j - 1's."""
    unseen = unseen_families(rows)
    folds = make_folds(family_counts(rows), unseen, k, seed)
    return {"unseen": unseen, "folds": folds, "held": {K2: unseen, **{j + 1: f for j, f in enumerate(folds)}}}


def held_by(plan: dict) -> dict[str, int]:
    """family -> the one model that held it out (its LOFO prediction)."""
    out: dict[str, int] = {}
    for m, fams in plan["held"].items():
        for f in fams:
            if f in out:
                raise ValueError(f"{f} held out by models {out[f]} and {m}")
            out[f] = int(m)
    return out


def training_families(plan: dict, model: int) -> list[str]:
    """The families model `model` trained on (and tunes on): neither unseen nor its held-out fold."""
    excl = set(plan["unseen"]) | set(plan["held"][model])
    return sorted({f for fs in plan["folds"] for f in fs} - excl)


def out_of_family(plan: dict, model: int) -> list[str]:
    """Every family `model` never trained on: its held-out fold and the unseen families."""
    return sorted(set(plan["held"][model]) | set(plan["unseen"]))


def selection_set(plan: dict, target: str, strict: bool = True) -> list[tuple[int, str]]:
    """(model, family) pairs whose out-of-family rows choose the configuration deployed on
    `target`. ``strict``: only models that never trained on `target` and families other than
    it -- for a training family, its own model on the rest of its fold and the unseen
    families; for an unseen family (no model trained on it), every other family under the
    model that held it out. ``strict=False``: every other family under its own model."""
    hb = held_by(plan)
    m = hb[target]
    if not strict or target in plan["unseen"]:
        return [(hb[f], f) for f in sorted(hb) if f != target]
    return [(m, f) for f in out_of_family(plan, m) if f != target]


def fold_train_rows(rows: list[dict], held: list[str], per_source: int = PER_SOURCE) -> list[dict]:
    """``stations.train_all_policy``'s training rows with the held-out families removed:
    the training split of the other families, ``dataset.balanced(..., per_source)``."""
    hs = set(held)
    pool = [r for r in dataset.by_split(rows)["train"] if family_of(r) not in hs]
    return dataset.balanced(pool, per_source)


def eval_rows(rows: list[dict], held: list[str], part: str) -> list[dict]:
    """The rows a fold model reads. ``main``: the validation rows of its training families
    (split ``val``: what temperatures and thresholds are fit on) and every usable row of its
    held-out families, relabelled ``split = "held"`` (``orig_split`` keeps the original) so no
    held-out row can be taken for a validation row. ``unseen``: the unseen families' rows."""
    hs = set(held)
    out = []
    for r in rows:
        if not dataset.usable(r):
            continue
        f = family_of(r)
        if part == "main":
            if f in hs:
                out.append({**r, "split": HELD_SPLIT, "orig_split": r["split"]})
            elif r["split"] == "val":
                out.append(r)
        elif part == "unseen":
            if r["split"] == "ood" and f not in hs:
                out.append(r)
        else:
            raise ValueError(part)
    return out


def ids_hash(rows: list[dict]) -> str:
    return hashlib.sha256("\n".join(r["run_id"] for r in rows).encode()).hexdigest()[:16]


# ── resumable supervised training ───────────────────────────────────────


def train_config(seed: int = SEED) -> TrainConfig:
    return TrainConfig(model_name=MODEL, epochs=1, head="pointer", bench="all", max_len=MAX_LEN, seed=seed)


def sup_plan(lengths: list[int], cfg: TrainConfig) -> list[tuple[int, int, list[int]]]:
    """``policy.train_supervised``'s batches, in order: (epoch, index in epoch, item indices).
    One ``default_rng(cfg.seed)`` shuffles each epoch's length-sorted batches, as there."""
    rng = np.random.default_rng(cfg.seed)
    plan = []
    for epoch in range(cfg.epochs):
        for i, b in enumerate(policy._batches(list(range(len(lengths))), cfg.batch_size, key=lambda k: lengths[k],
                                              shuffle_rng=rng)):
            plan.append((epoch, i, list(b)))
    return plan


def total_steps(n: int, cfg: TrainConfig) -> int:
    return cfg.epochs * math.ceil(n / cfg.batch_size / cfg.grad_accum)


def chunk_bounds(plan: list[tuple[int, int, list[int]]], n_chunks: int, grad_accum: int) -> list[int]:
    """Batch positions splitting `plan` into `n_chunks` near-equal chunks, each boundary at the
    start of a gradient-accumulation group (so no accumulated gradient crosses a chunk)."""
    n = len(plan)
    ok = [p for p in range(n) if plan[p][1] % grad_accum == 0] + [n]
    out = [0]
    for c in range(1, n_chunks):
        target = round(c * n / n_chunks)
        b = min(ok, key=lambda p: (abs(p - target), p))
        out.append(max(b, out[-1]))
    out.append(n)
    return out


def train_chunk(tok, model, head, items: list[tuple], plan, cfg: TrainConfig, lo: int, hi: int,
                state: dict | None = None, log=print) -> dict:
    """Batches ``plan[lo:hi]`` of ``policy.train_supervised`` (same loss, optimizer, schedule,
    clipping, scaler and RNG), resumed from `state` (the previous chunk's return value) and
    returning the state after ``hi``. A full-plan chunk equals ``train_supervised``."""
    import torch

    params = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": cfg.lr_lora},
              {"params": head.parameters(), "lr": cfg.lr_head}]
    opt = torch.optim.AdamW(params, weight_decay=0.0)
    steps = total_steps(len(items), cfg)
    sched = policy._schedule(opt, steps, cfg.warmup_frac)
    scaler = policy._scaler()
    if state is not None:
        n_opt = sum(len(g["params"]) for g in opt.param_groups)
        if n_opt != state["n_params"]:
            raise ValueError(f"train_chunk: {n_opt} trainable tensors, the state has {state['n_params']}")
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        if state.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        step, running, history = state["step"], list(state["running"]), list(state["history"])
        if state["pos"] != lo:
            raise ValueError(f"train_chunk: the state ends at batch {state['pos']}, not {lo}")
    else:
        step, running, history = 0, [], []
    last_of_epoch = {}
    for p, (epoch, i, _b) in enumerate(plan):
        last_of_epoch[epoch] = p
    model.train()
    for p in range(lo, hi):
        epoch, i, idx = plan[p]
        batch = [items[k] for k in idx]
        x, mask = policy._pad([b[0] for b in batch], tok.pad_token_id)
        with policy._autocast():
            H, last = policy._answer_states(model, x.to(policy._device()), mask.to(policy._device()))
        logits = head(H, last)
        loss = 0.0
        for a, lg in enumerate(logits):
            y = torch.tensor([b[1 + a] for b in batch], device=policy._device())
            if (y >= 0).any():
                loss = loss + torch.nn.functional.cross_entropy(lg, y, ignore_index=-1)
        scaler.scale(loss / cfg.grad_accum).backward()
        running.append(float(loss.detach()))
        if (i + 1) % cfg.grad_accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([q for g in params for q in g["params"]], 1.0)
            scaler.step(opt), scaler.update(), sched.step(), opt.zero_grad(set_to_none=True)
            step += 1
            if step % 20 == 0:
                log(f"[sup] epoch {epoch} step {step}/{steps} loss {np.mean(running[-40:]):.4f}")
        if p == last_of_epoch[epoch]:
            history.append({"epoch": epoch, "loss": float(np.mean(running))})
            running = []
    model.eval()
    return {"opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "step": step, "running": running, "history": history, "pos": hi,
            "n_params": sum(len(g["params"]) for g in opt.param_groups)}


def sup_items(tok, train: list[dict], cfg: TrainConfig) -> list[tuple]:
    ids = policy._ids(tok, train, cfg)
    return [(ids[i], *policy.labels(r)) for i, r in enumerate(train)]


# ── calibration (fit on the training families' validation rows only) ───


def calibrate_fold(rows_by_id: dict[str, dict], run_ids: list[str], lgs: list[np.ndarray],
                   held: list[str]) -> tuple[list[float], float, list[np.ndarray], list[int]]:
    """``stations._policy_predictions``'s temperatures and no-GPU threshold, fit on the
    validation rows of the training families among `run_ids` (never a held-out family's)."""
    hs = set(held)
    val = [i for i, rid in enumerate(run_ids)
           if rows_by_id[rid]["split"] == "val" and family_of(rows_by_id[rid]) not in hs]
    val_rows = [rows_by_id[run_ids[i]] for i in val]
    temps = policy.calibrate([z[val] for z in lgs], val_rows)
    P = policy.probs(lgs, temps)
    val_prob = {run_ids[i]: [P[0][i], P[1][i], P[2][i]] for i in val}
    thr = min(arms.GPU_THRESHOLDS, key=lambda t: scoring.score(val_rows, stations._decode(val_prob, t))["regret"])
    return temps, float(thr), P, val


# ── environments ────────────────────────────────────────────────────────

_ENV = {**cluster_env_vars(), "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
#: T4 (fp16 + GradScaler: ``llm_arms._amp_dtype`` checks the device capability). On demand: the
#: demo cluster has no spot GPU nodepool (rt-g15-train-a: "infeasible ... among its spot
#: nodepools"); the short resumable chunks are what limit a lost node's cost.
g15_train_env = flyte.TaskEnvironment(
    name="rt-g15-train",
    image=bench_gpu_image,
    resources=flyte.Resources(cpu=3, memory="13Gi", gpu="T4:1", disk="80Gi", shm="auto"),
    env_vars=_ENV,
    interruptible=False,
)
g15_env = flyte.TaskEnvironment(
    name="rt-g15",
    image=bench_image,
    resources=flyte.Resources(cpu=2, memory="8Gi"),
    env_vars=cluster_env_vars(),
    depends_on=[g15_train_env],
)
#: Chunks, logits and calibrations are cached by their inputs (a relaunch resumes where a
#: failed run stopped); bump the version when what they compute changes.
G15_CACHE = flyte.Cache(behavior="override", version_override="g15-v1")


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ── tasks: training ─────────────────────────────────────────────────────


@g15_train_env.task(retries=4, cache=G15_CACHE, report=False, timeout=flyte.Timeout(max_runtime=4 * 3600))
async def g15_chunk(corpus: flyte.io.File, held: list[str], chunk: int, n_chunks: int = N_CHUNKS,
                    state: flyte.io.Dir | None = None, seed: int = SEED) -> flyte.io.Dir:
    """Chunk `chunk` of `n_chunks` of the fold model's supervised training (``train_chunk``):
    ``model/`` (``stations._save``'s layout), ``trainer.pt`` (the resume state) and ``meta.json``."""
    import torch

    rows = await read_rows(corpus)
    train = fold_train_rows(rows, held)
    cfg = train_config(seed)
    t0 = time.time()
    if chunk == 0:
        torch.manual_seed(cfg.seed)
        tok, model, head = policy.build(cfg)
        st, prev = None, {}
    else:
        local = await state.download()
        with open(os.path.join(local, "meta.json")) as f:
            prev = json.load(f)
        if prev["train_ids"] != ids_hash(train) or prev["chunk"] != chunk - 1:
            raise ValueError(f"g15_chunk: state is chunk {prev['chunk']} of another draw")
        tok, model, head, _cfg = g_track._load_trainable(local, prev)
        st = torch.load(os.path.join(local, "trainer.pt"), map_location="cpu", weights_only=False)
    items = sup_items(tok, train, cfg)
    plan = sup_plan([len(x[0]) for x in items], cfg)
    bounds = chunk_bounds(plan, n_chunks, cfg.grad_accum)
    _log(f"chunk {chunk}/{n_chunks}: batches {bounds[chunk]}..{bounds[chunk + 1]} of {len(plan)}, "
         f"{len(train)} rows, load {time.time() - t0:.0f}s")
    t1 = time.time()
    st = train_chunk(tok, model, head, items, plan, cfg, bounds[chunk], bounds[chunk + 1], st, log=_log)
    out = tempfile.mkdtemp(prefix="g15-")
    os.rename(stations._save(tok, model, head), os.path.join(out, "model"))
    torch.save(st, os.path.join(out, "trainer.pt"))
    meta = {"arm": "jev-pointer-g15", "config": config_dict(cfg), "held": list(held), "n_train": len(train),
            "per_source": PER_SOURCE, "train_platforms": "all", "train_ids": ids_hash(train),
            "by_source": {f"{s}/{p}": sum(r["source"] == s and dataset.platform_of(r) == p for r in train)
                          for s in dataset.SOURCES for p in ("flyte", "k8s")},
            "chunk": chunk, "n_chunks": n_chunks, "bounds": bounds, "steps": st["step"], "loss": st["history"],
            "chunk_s": [*prev.get("chunk_s", []), time.time() - t1],
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=float)
    return await flyte.io.Dir.from_local(out)


@g15_train_env.task(retries=4, cache=G15_CACHE, report=False, timeout=flyte.Timeout(max_runtime=4 * 3600))
async def g15_logits(corpus: flyte.io.File, model_dir: flyte.io.Dir, held: list[str], part: str) -> flyte.io.File:
    """The fold model's raw logits on ``eval_rows(rows, held, part)``, as an npz."""
    rows = await read_rows(corpus)
    ev = eval_rows(rows, held, part)
    local = await model_dir.download()
    with open(os.path.join(local, "meta.json")) as f:
        meta = json.load(f)
    tok, model, head, cfg = stations._load_policy(local, meta)
    t0 = time.time()
    lgs = policy.logits(tok, model, head, ev, cfg)
    _log(f"{part}: {len(ev)} rows in {time.time() - t0:.0f}s")
    path = os.path.join(tempfile.mkdtemp(prefix="g15l-"), f"logits-{part}.npz")
    np.savez_compressed(path, run_id=np.array([r["run_id"] for r in ev]), z0=lgs[0], z1=lgs[1], z2=lgs[2],
                        seconds=np.array(time.time() - t0))
    return await flyte.io.File.from_local(path)


@g15_env.task(retries=2, cache=G15_CACHE, report=False)
async def g15_finalize(corpus: flyte.io.File, model_dir: flyte.io.Dir, logits: list[flyte.io.File],
                       held: list[str]) -> flyte.io.Dir:
    """Temperatures and the no-GPU threshold on the training families' validation rows
    (``calibrate_fold``); every row's calibrated distributions as ``probs.npz`` + ``meta.json``."""
    rows = {r["run_id"]: r for r in await read_rows(corpus)}
    ids, zs = [], [[], [], []]
    secs = []
    for lf in logits:
        z = np.load(await lf.download())
        ids += [str(x) for x in z["run_id"]]
        for a in range(3):
            zs[a].append(z[f"z{a}"])
        secs.append(float(z["seconds"]))
    lgs = [np.concatenate(x) for x in zs]
    temps, thr, P, val = await asyncio.to_thread(calibrate_fold, rows, ids, lgs, held)
    with open(os.path.join(await model_dir.download(), "meta.json")) as f:
        meta = json.load(f)
    meta.update(temperatures=temps, gpu_threshold=thr, n_val=len(val), n_read=len(ids), logits_s=secs,
                model_dir=model_dir.path)
    out = tempfile.mkdtemp(prefix="g15f-")
    np.savez_compressed(os.path.join(out, "probs.npz"), run_id=np.array(ids), PM=P[0].astype(np.float32),
                        PC=P[1].astype(np.float32), PG=P[2].astype(np.float32))
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=float)
    return await flyte.io.Dir.from_local(out)


async def _fold_chain(corpus: flyte.io.File, held: list[str], n_chunks: int, seed: int) -> flyte.io.Dir:
    state = None
    for c in range(n_chunks):
        state = await g15_chunk(corpus=corpus, held=held, chunk=c, n_chunks=n_chunks, state=state, seed=seed)
    logits = [await g15_logits(corpus=corpus, model_dir=state, held=held, part=p) for p in PARTS]
    return await g15_finalize(corpus=corpus, model_dir=state, logits=logits, held=held)


@g15_env.task(retries=1, report=False)
async def g15_train(corpus: flyte.io.File, folds: list[int], n_chunks: int = N_CHUNKS,
                    seed: int = SEED) -> list[flyte.io.Dir]:
    """Train and read the fold models `folds` (1..5) concurrently, one chain each:
    ``n_chunks`` training chunks, two logit passes, the calibration. One GPU action per fold
    at a time. A failed fold fails the run after the others finish; a relaunch resumes from
    the cache."""
    rows = await read_rows(corpus)
    plan = fold_plan(rows)
    _log(f"plan: {json.dumps(plan['folds'])}")
    res = await asyncio.gather(*[_fold_chain(corpus, plan["held"][k], n_chunks, seed) for k in folds],
                               return_exceptions=True)
    bad = {k: repr(r)[:500] for k, r in zip(folds, res) if isinstance(r, BaseException)}
    if bad:
        raise RuntimeError(f"g15_train: folds failed: {bad}")
    return list(res)


# ── scoring (CPU) ───────────────────────────────────────────────────────

#: Gate members and signals (G-15's LM gates; ``gating.GATE_QS`` for q).
GATE_INNER = ("pool-val|paper", "pool-val|joint-emp", "dec|joint-emp", "trees")
GATE_OUTER = ("rules-sized", "dec|joint-emp", "dec|paper")
GATE_SIGNALS = ("knn", "knn-numeric", "js")
ROUTER_X = ("dec|paper", "dec|joint-emp", "dec|joint-emp@theta", "pool-val|paper", "pool-val|joint-emp", "trees")
SLICES = ("all", "k8s", "flyte", "all/cold", "all/warm")


def ratio_row(row: dict, calibration: str) -> tuple[np.ndarray, float]:
    """``ol.ratio_tensor`` under `calibration`: (cost of every request / the cheapest request's,
    the cheapest cost / the label request's). The cheapest is read off the tensor, ties to the
    smaller request as ``scoring.cheapest_action``."""
    row = dict(row)
    a0 = (0, 0, 1) if row["source"] == "gpu" else (0, 0, grid.NO_GPU)
    row[scoring._ckey("_cheapest", calibration)] = a0
    c0 = max(scoring.cost(row, *a0, calibration=calibration).cost, 1e-9)
    V = scoring.reward_tensor(row, calibration=calibration) * c0
    if row["source"] == "gpu":
        a = (0, 0, int(np.argmin(V[0, 0, :])))
    else:
        m, c = np.unravel_index(int(np.argmin(V[:, :, grid.NO_GPU])), V.shape[:2])
        a = (int(m), int(c), grid.NO_GPU)
    mn = max(float(V[a]), 1e-9)
    return (V / mn).astype(np.float32), mn / max(scoring.oracle_cost(row, calibration), 1e-9)


_CAL_ROWS: list[dict] = []
_CAL = "k8s-2"


def _ratio_chunk(ii: list[int]):
    out = [ratio_row(_CAL_ROWS[i], _CAL) for i in ii]
    return np.stack([x[0] for x in out]), np.array([x[1] for x in out])


def fill_tensors(P: ol.Prep, calibration: str, workers: int = 8) -> None:
    """Every prep row's ratio tensor and label factor under `calibration` (in place)."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    global _CAL_ROWS, _CAL
    _CAL_ROWS, _CAL = P.rows, calibration
    chunks = [list(range(s, min(s + 500, len(P.rows)))) for s in range(0, len(P.rows), 500)]
    if workers <= 1:
        parts = [_ratio_chunk(c) for c in chunks]
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as ex:
            parts = list(ex.map(_ratio_chunk, chunks))
    P.T = np.concatenate([p[0] for p in parts]).astype(np.float32)
    P.lf = np.concatenate([p[1] for p in parts])
    P.tpos = np.arange(len(P.rows))


def joint_best(PM, PC, PG, tc: np.ndarray, tg: np.ndarray, chunk: int = 1024) -> tuple[np.ndarray, ...]:
    """``recal.JointEmp.best`` with given tables: (best request, best no-GPU, best GPU), flat."""
    n = len(PM)
    a_all, a_no, a_yes = (np.empty(n, dtype=np.int64) for _ in range(3))
    for s in range(0, n, chunk):
        e = slice(s, s + chunk)
        E = od.expected_ratio(PM[e], PC[e], PG[e], tc, tg, chunk=chunk)
        a_all[e] = np.argmin(E, axis=1)
        a_no[e] = recal._NO[np.argmin(E[:, recal._NO], axis=1)]
        a_yes[e] = recal._YES[np.argmin(E[:, recal._YES], axis=1)]
    return a_all, a_no, a_yes


def _cols(pk: np.ndarray) -> tuple:
    pk = np.asarray(pk)
    return pk[:, 0], pk[:, 1], pk[:, 2]


def summarize(P: ol.Prep, idx: np.ndarray, pick) -> dict[str, list]:
    """slice -> [pods, sum of cost ratios] (``SLICES``)."""
    r = ol.ratios(P, idx, *pick)
    plat, cold = P.platform[idx], P.cold[idx]
    masks = {"all": np.ones(len(idx), bool), "k8s": plat == "k8s", "flyte": plat == "flyte",
             "all/cold": cold, "all/warm": ~cold}
    return {k: [int(m.sum()), round(float(r[m].sum()), 4)] for k, m in masks.items() if m.any()}


def model_world(P: ol.Prep, plan: dict, model: int, probs: dict[str, tuple], thr_meta: float, pool,
                calibration: str, log=_log) -> dict:
    """Every configuration of one model, summarized per out-of-family family.

    `probs`: run_id -> (pm, pc, pg) of the decision model, for (at least) the validation rows
    of its training families and every row of its out-of-family families."""
    t0 = time.time()
    train_f = set(training_families(plan, model))
    oof = out_of_family(plan, model)
    infam = np.isin(P.fam, sorted(train_f))
    fit = P.idx(infam & (P.split == "train"))
    tune = P.idx(infam & (P.split == "val"))
    E = P.idx(np.isin(P.fam, oof))
    assert not np.isin(P.fam[np.concatenate([fit, tune])], oof).any()
    Q = np.concatenate([tune, E])
    nT = len(tune)
    sT, sE = np.arange(nT), np.arange(nT, len(Q))
    st = ol.fit_rules_all(P, fit, tune)
    state = ol.fit_trees(P, fit, pool)
    TP = ol.tree_probs(state, P.X[Q])
    Dt = ol.decode_vec(*TP)
    th = list(arms.GPU_THRESHOLDS)
    t_trees = th[ol._argmin([ol.regret(P, tune, ol.decoded_pick(ol.take(Dt, sT), x), ol.OBJ_KNOBS) for x in th])]
    missing = [P.rows[i]["run_id"] for i in Q if P.rows[i]["run_id"] not in probs]
    if missing:
        raise ValueError(f"model {model}: {len(missing)} rows without decision probs, e.g. {missing[:3]}")
    LP = tuple(np.stack([np.asarray(probs[P.rows[i]["run_id"]][a], dtype=np.float64) for i in Q]) for a in range(3))
    LP = tuple(od.normalize(x) for x in LP)
    # joint-emp: tables from the training families' validation rows, under the calibration
    tc_syn, tg_syn = recal.synthetic_tables(calibration)
    tc, tg, emp = od.empirical_tables(P.T[P.tpos[tune]], [P.rows[i] for i in tune], list(range(nT)), tc_syn, tg_syn)
    tc, tg = tc.astype(np.float32), tg.astype(np.float32)

    def jbest(A):
        return joint_best(*A, tc, tg)

    def jtheta(best, pnone):
        """joint-emp@theta: theta on the tuning rows, cheapest-request regret, ties to higher theta."""
        bestT = tuple(x[sT] for x in best)
        reg = [(ol.regret(P, tune, _cols(recal.joint_picks(bestT, pnone[sT], t))), -t, t) for t in od.THETAS]
        t = min(reg)[2]
        return recal.joint_picks(best, pnone, t), t

    picks: dict[str, tuple] = {}  # over Q
    knobs: dict = {"t_trees": t_trees, "rules": st["readable"], "emp_cells": emp, "thr_meta": thr_meta}
    picks["static"] = ol.static_picks(P, Q, st)
    picks["rules"] = ol.rules_picks(P, Q, st["static"], st["rules_k"])
    picks["rules-sized"] = ol.sized_picks(P, Q, st)
    picks["trees"] = ol.decoded_pick(Dt, t_trees)
    picks["trees-argmax"] = Dt["am"]
    tb = jbest(TP)
    picks["trees|joint-emp"] = _cols(recal.joint_picks(tb, None, None))
    # the decision model
    picks["dec|paper@meta"] = _cols(od.decode_stations(*LP, thr_meta))
    # the paper's decoder with theta re-tuned on the tuning rows (cheapest-request regret)
    reg =[(ol.regret(P, tune, _cols(od.decode_stations(*(x[sT] for x in LP), t))), -t, t) for t in arms.GPU_THRESHOLDS]
    t_dec = min(reg)[2]
    knobs["t_dec"] = t_dec
    picks["dec|paper"] = _cols(od.decode_stations(*LP, t_dec))
    picks["dec|argmax"] = _cols(od.decode_argmax(*LP))
    db = jbest(LP)
    picks["dec|joint-emp"] = _cols(recal.joint_picks(db, None, None))
    pk, knobs["t_dec_joint"] = jtheta(db, LP[2][:, 0])
    picks["dec|joint-emp@theta"] = _cols(pk)
    # pools at every weight; the paper's (w, theta on the tuning rows) and joint-emp's (w on them)
    val_paper, val_joint = [], []
    for w in hybrid.POOL_WEIGHTS:
        Pw = tuple(ol.log_pool_vec(a, b, w) for a, b in zip(TP, LP))
        Dp = ol.decode_vec(*Pw)
        for t in arms.GPU_THRESHOLDS:
            picks[f"pool|w={w}|t={t}"] = ol.decoded_pick(Dp, t)
            val_paper.append((ol.regret(P, tune, tuple(x[sT] for x in picks[f"pool|w={w}|t={t}"]), ol.OBJ_KNOBS), -w,
                              w, t))
        picks[f"pool|w={w}|argmax"] = Dp["am"]
        picks[f"pool|w={w}|joint-emp"] = _cols(recal.joint_picks(jbest(Pw), None, None))
        val_joint.append((ol.regret(P, tune, tuple(x[sT] for x in picks[f"pool|w={w}|joint-emp"])), -w, w))
    _r, _nw, w_p, t_p = min(val_paper)
    _r, _nw, w_j = min(val_joint)
    knobs.update(pool_val_paper={"w": w_p, "t": t_p}, pool_val_joint={"w": w_j})
    picks["pool-val|paper"] = picks[f"pool|w={w_p}|t={t_p}"]
    picks["pool-val|joint-emp"] = picks[f"pool|w={w_j}|joint-emp"]
    # signals: kNN on the training rows (index) with thresholds on the tuning rows; JS(trees, decision)
    sig = {s: ol.knn_dist(P, fit, Q, s == "knn-numeric") for s in ("knn", "knn-numeric")}
    sig["js"] = ol.disagreement_vec(TP, LP)
    knobs["auroc_tune_vs_oof"] = {s: gating.auroc(v[sT].tolist(), v[sE].tolist()) for s, v in sig.items()}
    sent = {}
    for s, v in sig.items():
        for q in gating.GATE_QS:
            fl = v > float(np.quantile(v[sT], q))
            sent[f"{s}@{q}"] = fl
            for inner in GATE_INNER:
                for outer in GATE_OUTER:
                    if inner != outer:
                        picks[f"gate|{inner}|{outer}|{s}|q={q}"] = ol._where(fl, picks[outer], picks[inner])
    for x in ROUTER_X:
        picks[f"router|{x}"] = ol._where(P.cold[Q], picks[x], picks["rules-sized"])
    for inner in GATE_INNER:
        for outer in GATE_OUTER:
            if inner != outer:
                g = picks[f"gate|{inner}|{outer}|knn|q=0.95"]
                picks[f"router|gate|{inner}|{outer}|knn|q=0.95"] = ol._where(P.cold[Q], g, picks["rules-sized"])
    # per out-of-family family
    fams = {}
    famE = P.fam[E]
    for f in oof:
        sel = np.flatnonzero(famE == f)
        if not len(sel):
            continue
        idx = E[sel]
        pos = sE[sel]
        cfg = {k: summarize(P, idx, tuple(np.asarray(x)[pos] for x in v)) for k, v in picks.items()}
        fams[f] = {"configs": cfg, "sent": {k: float(v[pos].mean()) for k, v in sent.items()},
                   "n": int(len(idx))}
    knobs["seconds"] = round(time.time() - t0, 1)
    log(f"model {model} ({calibration}): {len(picks)} configs on {len(fams)} families, {knobs['seconds']}s; "
        f"rules-sized {_mean(fams, 'rules-sized'):.3f} dec|joint-emp {_mean(fams, 'dec|joint-emp'):.3f}")
    return {"model": model, "held": plan["held"][model], "knobs": knobs, "families": fams,
            "n_fit": int(len(fit)), "n_tune": int(nT), "n_eval": int(len(E))}


def _mean(fams: dict, key: str) -> float:
    n = sum(v["configs"][key]["all"][0] for v in fams.values())
    s = sum(v["configs"][key]["all"][1] for v in fams.values())
    return s / max(n, 1) - 1


def read_fold_probs(path: str) -> tuple[dict[str, tuple], None]:
    z = np.load(path)
    return {str(r): (a, b, c) for r, a, b, c in zip(z["run_id"], z["PM"], z["PC"], z["PG"])}, None


def read_k2_probs(path: str) -> tuple[dict[str, tuple], float]:
    """The k8s-2 seed-1 decision model's stored distributions (``rt-paper-probs-k2s1``) and threshold."""
    import pyarrow.parquet as pq

    t = pq.read_table(path, columns=["variant", "run_id", "threshold", "probs"],
                      filters=[("variant", "=", "jev-pointer")]).to_pydict()
    out = {rid: tuple(np.asarray(x) for x in json.loads(p)) for rid, p in zip(t["run_id"], t["probs"])}
    return out, float(t["threshold"][0])


def score_world(rows: list[dict], models: dict[int, tuple[dict, float]], calibration: str,
                workers: int = 8, log=_log) -> dict:
    rows = [r for r in rows if dataset.usable(r)]
    plan = fold_plan(rows)
    P = ol.build_prep(rows, tensor_mask=lambda r: False, log=log)
    t0 = time.time()
    fill_tensors(P, calibration, workers)
    log(f"tensors ({calibration}) {P.T.shape} in {time.time() - t0:.0f}s")
    out = {"calibration": calibration, "plan": plan, "models": {}}
    with ol.make_pool(workers) as pool:
        for m in sorted(models):
            probs, thr = models[m]
            out["models"][str(m)] = model_world(P, plan, m, probs, thr, pool, calibration, log)
    return out


@g15_env.task(report=False)
async def g15_score(corpus: flyte.io.File, k2_probs: flyte.io.File, fold_dirs: list[flyte.io.Dir],
                    folds: list[int], calibration: str = "k8s-2") -> str:
    """Every configuration of every model (k8s-2 = 0, folds 1..5), per out-of-family family,
    under `calibration`; inline gzipped JSON, base64."""
    rows = await read_rows(corpus)
    models: dict[int, tuple[dict, float]] = {K2: read_k2_probs(await k2_probs.download())}
    for k, d in zip(folds, fold_dirs):
        local = await d.download()
        with open(os.path.join(local, "meta.json")) as f:
            meta = json.load(f)
        probs, _ = read_fold_probs(os.path.join(local, "probs.npz"))
        models[int(k)] = (probs, float(meta["gpu_threshold"]))
    out = await asyncio.to_thread(score_world, rows, models, calibration)
    return base64.b64encode(gzip.compress(json.dumps(out, default=float).encode())).decode()


def _b64(out: dict) -> str:
    return base64.b64encode(gzip.compress(json.dumps(out, default=float).encode())).decode()


def _unb64(s: str) -> dict:
    return json.loads(gzip.decompress(base64.b64decode(s)))


def merge_scores(parts: list[dict]) -> dict:
    """One `score_world` output from per-model ones (same calibration and plan)."""
    out = {"calibration": parts[0]["calibration"], "plan": parts[0]["plan"], "models": {}}
    for p in parts:
        assert p["calibration"] == out["calibration"]
        out["models"].update(p["models"])
    return out


#: Spot CPU (on-demand CPU pools sit at their limits). Reclaims killed every attempt of the
#: monolithic g15_score (rt-g15-score-k8s-2, ~15 min); one cached task per model loses ~4 min.
SCORE_RES = flyte.Resources(cpu=8, memory="24Gi")


@g15_env.task(report=False, retries=6, cache=G15_CACHE, timeout=flyte.Timeout(max_runtime=3600))
async def g15_score_model(corpus: flyte.io.File, probs: flyte.io.File | None, model_dir: flyte.io.Dir | None,
                          model: int, calibration: str = "k8s-2") -> str:
    """`g15_score` for one model: `probs` (the k8s-2 parquet) for model 0, else the fold's `model_dir`."""
    rows = await read_rows(corpus)
    if model == K2:
        loaded = read_k2_probs(await probs.download())
    else:
        local = await model_dir.download()
        with open(os.path.join(local, "meta.json")) as f:
            meta = json.load(f)
        loaded = (read_fold_probs(os.path.join(local, "probs.npz"))[0], float(meta["gpu_threshold"]))
    out = await asyncio.to_thread(score_world, rows, {int(model): loaded}, calibration)
    return _b64(out)


@g15_env.task(report=False, retries=1)
async def g15_score_split(corpus: flyte.io.File, k2_probs: flyte.io.File, fold_dirs: list[flyte.io.Dir],
                          folds: list[int], calibration: str = "k8s-2") -> str:
    """`g15_score` fanned out over models (one spot task each, cached), merged."""
    task = g15_score_model.override(resources=SCORE_RES, interruptible=True)
    calls = [task(corpus, k2_probs, None, K2, calibration)]
    calls += [task(corpus, None, d, int(k), calibration) for k, d in zip(folds, fold_dirs)]
    parts = await asyncio.gather(*calls)
    return _b64(merge_scores([_unb64(p) for p in parts]))


__all__ = ["g15_chunk", "g15_logits", "g15_finalize", "g15_train", "g15_score", "g15_score_model",
           "g15_score_split", "merge_scores", "make_folds", "fold_plan",
           "selection_set", "eval_rows", "fold_train_rows", "train_chunk"]
