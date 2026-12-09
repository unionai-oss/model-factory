"""Round 26, k8s-3: the training and analysis tasks (r4-design §5). Launched by ``k8s3_train.py``.

Why a driver and not the factory: ``rightsize-k8s-bench`` reads its corpus from the ``rt-*bench``
sources through ``join_corpora``, fits gbt-dist on features v1, draws the LM rows with
``balanced`` and trains every platform ablation. k8s-3 needs its own corpus (``train.join``), tree
features v3, the held budget with the process_pool exclusion, and the ``ood3`` split. Doing that
through the factory means editing its stations, which re-pins k8s-2's graph (CLAUDE.md:
``factory deploy`` pins station versions; a new partition *key* on ``rt-k8sbench-*`` is rejected).
So these tasks are their own (``rt3-train-*`` envs) and call the k8s-2 code as functions:
nothing in ``bench_all`` or ``bench_private`` is edited, no factory or artifact is touched.

    k8s3_join            stored k8s-2 corpus + rt3-corpus -> fold k's corpus (``train.join``)
    k8s3_plan            counts of a corpus (row counts to chunk the LM read-outs; the draw)
    k8s3_eval_file       a corpus's evaluated rows (for the H-2 scorer tasks)
    k8s3_cpu_arm         static / rules / rules-sized (bench_all.arms), gbt-dist / gbt-dist-rm on
                         features v3 (all training rows / rows-matched); arm dirs in the stations' layout
    k8s3_chunk           the decision model, chunk c of n (T4, on demand, resumable: G-15's
                         ``train_chunk``), on ``train.lm_train_rows`` (the held budget)
    k8s3_logits          a decision model's raw logits on rows [lo, hi) of ``lm_eval_rows`` (T4)
    k8s3_finalize        temperatures + no-GPU threshold on the fold's val rows -> an arm dir
                         (``stations._policy_predictions`` exactly)
    k8s3_rl              RL from the supervised model (``stations.rl_all_policy``'s recipe; L4)
    k8s3_pool / _gate    ``stations.pool_all`` / ``gate_all`` over the fold's arms (on the view)
    k8s3_g9              G-9 trees (residual on rules-sized), novelty scale and joint-emp tables
                         from the recipe's val rows, frozen q 0.9 / kappa 0.3 at read-out
    k8s3_reference_picks the k8s-2 side: stored seed-1 models (H-2's ``private_lm`` /
                         ``private_gbt`` / ``private_g9``) + v3 refits, per-pod requests
    k8s3_fold_aggregate  a fold's read-outs scored (both calibrations, tree and ru_maxrss labels):
                         per-family sums only
    k8s3_curve           the trees' family-count learning curve, one k at a time
    k8s3_report          the pooled pre-registered analysis (``analysis.report``), inline JSON
    k8s3_reference / k8s3_fold / k8s3_train_all    drivers

Caches are keyed on the inputs and a hash of the modules each stage computes with (CLAUDE.md:
``cache="auto"`` would hash only the task body); bump ``VERSION`` when a task body changes what
it computes.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import time

import flyte
import flyte.io
import numpy as np
import pandas as pd

from ..bench.arms import DIST_QUANTILES, quantiles_to_cell_probs
from ..bench.common import read_rows, write_parquet
from ..bench.envs import bench_gpu_image, bench_image
from ..bench.hybrid import ANCHOR
from ..bench.llm_arms import config_dict
from ..bench.versioning import _hash
from ..bench_all import arms as all_arms
from ..bench_all import dataset as all_dataset
from ..bench_all import g8_g9, g15, g_track, gating, offline_lofo, policy, scoring
from ..bench_all import offline_decode as od
from ..bench_all import stations as all_stations
from ..bench_private import score
from ..bench_private import score_stations as ss
from ..config import cluster_env_vars
from . import analysis, train
from . import features as feat3

VERSION = "v1"
_GPU_SOURCES = ("bench_k8s3/train", "bench_all/policy", "bench_all/prompting", "bench_all/g15", "bench_all/g_track",
                "bench_all/stations", "bench_all/dataset", "bench_all/scoring", "llm_arms")
_CPU_SOURCES = ("bench_k8s3/train", "bench_k8s3/features", "bench_all/features", "bench_all/arms", "bench_all/g8_g9",
                "bench_all/offline_lofo", "bench_all/scoring", "bench_all/k8s", "bench_all/dataset",
                "bench_all/offline_decode", "bench_all/gating", "bench_all/stations", "arms")
_AGG_SOURCES = (*_CPU_SOURCES, "bench_k8s3/analysis", "bench_private/score", "bench_private/score_stations")
GPU_CACHE = flyte.Cache(behavior="override", version_override=f"k8s3-train-{VERSION}-{_hash(*_GPU_SOURCES)}")
CPU_CACHE = flyte.Cache(behavior="override", version_override=f"k8s3-cpu-{VERSION}-{_hash(*_CPU_SOURCES)}")
AGG_CACHE = flyte.Cache(behavior="override", version_override=f"k8s3-agg-{VERSION}-{_hash(*_AGG_SOURCES)}")

_GPU_ENV = {**cluster_env_vars(), "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
#: Supervised chunks and read-outs: T4 (g4dn.xlarge, <= 3 CPU / 13Gi), on demand -- there is no
#: spot T4 pool, so an interruptible T4 task never schedules (CLAUDE.md).
T4_RESOURCES = flyte.Resources(cpu=3, memory="13Gi", gpu="T4:1", disk="80Gi", shm="auto")
t4_train_env = flyte.TaskEnvironment(name="rt3-train-t4", image=bench_gpu_image, resources=T4_RESOURCES,
                                     env_vars=_GPU_ENV, interruptible=False)
#: RL: one L4 task (k8s-2's trainer shape, ``bench_all.envs``; about 3.6 L4-h).
l4_train_env = flyte.TaskEnvironment(
    name="rt3-train-l4", image=bench_gpu_image,
    resources=flyte.Resources(cpu=6, memory="26Gi", gpu="L4:1", disk="80Gi", shm="auto"),
    env_vars={**_GPU_ENV, "RSA_GPU": "L4:1"}, interruptible=False)
#: CPU: spot, cached, max_runtime near the expected duration so a stranded attempt retries.
cpu_env = flyte.TaskEnvironment(name="rt3-train-cpu", image=bench_image,
                                resources=flyte.Resources(cpu=8, memory="24Gi", disk="40Gi"),
                                env_vars=cluster_env_vars(), interruptible=True)
driver_env = flyte.TaskEnvironment(
    name="rt3-train-driver", image=bench_image, resources=flyte.Resources(cpu=2, memory="8Gi"),
    env_vars=cluster_env_vars(),
    depends_on=[t4_train_env, l4_train_env, cpu_env, ss.private_lm_env, ss.private_score_env])

N_CHUNKS = 6
LM_CHUNK = 3000
#: GPU actions in flight per driver (the project runs ~30 actions at once).
GPU_CONCURRENCY = 8
CPU_ARMS = ("static", "rules", "rules-sized", "gbt-dist", "gbt-dist-rm")
TREE_ARMS = ("gbt-dist", "gbt-dist-rm")
EVAL_SPLITS = ("val", "test", "ood")  # the view's: ``ood`` includes ``ood3``


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _workers() -> int:
    return os.cpu_count() or 2


async def _file(rows: list[dict], name: str) -> flyte.io.File:
    return await flyte.io.File.from_local(write_parquet(rows, name))


def _npz(prefix: str, **arrays) -> str:
    path = os.path.join(tempfile.mkdtemp(prefix=prefix), "out.npz")
    np.savez_compressed(path, **arrays)
    return path


def _round(x, nd: int = 6):
    """Floats rounded (the inline JSON outputs stay small)."""
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, nd) for v in x]
    return x


# ── features and trees (v1 or v3) ───────────────────────────────────────


def _feat_chunk(args) -> np.ndarray:
    ii, version = args
    names = feat3.feature_names(version)
    out = np.zeros((len(ii), len(names)), dtype=np.float32)
    for j, i in enumerate(ii):
        f = feat3.row_features(g8_g9._ROWS[i], version)
        out[j] = [f.get(n, 0.0) for n in names]
    return out


def feature_matrix(rows: list[dict], version: str = "v3", workers: int = 1) -> np.ndarray:
    """``features.row_features(row, version)`` per row, in forked workers (``g8_g9.parallel``)."""
    if not rows:
        return np.zeros((0, len(feat3.feature_names(version))), dtype=np.float32)
    return g8_g9.parallel(_feat_chunk, rows, workers, extra=version).astype(np.float32)


def fit_gbt(train_rows: list[dict], X: np.ndarray, workers: int) -> dict:
    """``arms.fit_gbt_dist``'s estimators on a given feature matrix, fit in spawned workers
    (``offline_lofo._fit_job``; ``score_stations.fit_gbt_dist`` without its v1 matrix)."""
    gpu = np.array([r["source"] == "gpu" for r in train_rows])
    d = tempfile.mkdtemp(prefix="k3gbt-")
    p_all, p_cpu, p_gpu = (os.path.join(d, f"{k}.npz") for k in ("all", "cpu", "gpu"))
    np.savez(p_all, X=X, y=gpu)
    np.savez(p_cpu, X=X[~gpu], y_mem=np.log2([r["need_mib"] for r in train_rows if r["source"] != "gpu"]),
             y_cpu=np.log2([max(r["need_cores"], 0.05) for r in train_rows if r["source"] != "gpu"]))
    np.savez(p_gpu, X=X[gpu], y_gpu=np.log2([max(r["peak_gpu_gib"], 0.1) for r in train_rows if r["source"] == "gpu"]))
    jobs = [(p_all, "clf", None)] + [(p, k, q) for p, k in ((p_cpu, "mem"), (p_cpu, "cpu"), (p_gpu, "gpu"))
                                     for q in DIST_QUANTILES]
    state: dict = {"levels": list(DIST_QUANTILES), "mem": {}, "cpu": {}, "gpu": {}, "threshold": 0.5}
    pool = offline_lofo.make_pool(workers)
    try:
        for kind, q, model in pool.map(offline_lofo._fit_job, jobs):
            if kind == "clf":
                state["clf"] = model
            else:
                state[kind][q] = model
    finally:
        pool.shutdown()
    for k in ("mem", "cpu", "gpu"):
        state[k] = [state[k][q] for q in DIST_QUANTILES]
    return state


def gbt_distributions(state: dict, rows: list[dict], X: np.ndarray) -> dict[str, tuple]:
    """``arms.distributions`` on a given feature matrix."""
    levels = np.array(state["levels"])
    p_gpu = state["clf"].predict_proba(X)[:, 1] if len(X) else np.zeros(0)
    Q = {k: np.stack([m.predict(X) for m in state[k]], axis=1) if len(X) else None for k in ("mem", "cpu", "gpu")}
    out = {}
    for i, r in enumerate(rows):
        pm = quantiles_to_cell_probs(Q["mem"][i], levels, all_arms._MEM_EDGES)
        pc = quantiles_to_cell_probs(Q["cpu"][i], levels, all_arms._CPU_EDGES)
        pg = quantiles_to_cell_probs(Q["gpu"][i], levels, all_arms._GPU_EDGES)
        out[r["run_id"]] = (pm, pc, np.concatenate([[1.0 - p_gpu[i]], p_gpu[i] * pg]))
    return out


def fit_predict_gbt(train_rows: list[dict], val: list[dict], ev: list[dict], version: str,
                    workers: int) -> tuple[dict, dict[str, dict]]:
    """gbt-dist on features `version`: fit on `train_rows`, the no-GPU threshold tuned on `val`
    (``arms.fit_gbt_dist``), decoded on `ev` (``arms.decode_all``: requests and distributions)."""
    X = feature_matrix([*train_rows, *val, *ev], version, workers)
    nt, nv = len(train_rows), len(val)
    state = fit_gbt(train_rows, X[:nt], workers)
    pv = gbt_distributions(state, val, X[nt:nt + nv])
    state["threshold"] = all_arms._tune(all_arms.GPU_THRESHOLDS, lambda t: all_arms.decode_all(pv, t), val)
    return state, all_arms.decode_all(gbt_distributions(state, ev, X[nt + nv:]), state["threshold"])


def g9_arrays(train_rows: list[dict], val: list[dict], ev: list[dict], rs_knobs: dict, version: str,
              workers: int, log=_log, keep: dict | None = None) -> dict:
    """``score_stations.g9_arrays`` on features `version` (no gate signal): G-9 trees' final model
    on `train_rows`, the residual quantiles, P(GPU), kNN distance and rule of every `ev` row, and the
    novelty scale ``ref`` = the q-0.9 kNN distance of `val` (re-derived per training set).
    ``keep`` (a dict) receives the fitted state (``state``), the training rows' features
    (``X_train``, the novelty index) and the `ev` rows' (``X_eval``): ``fold_models.fit_fold_g9``."""
    t0 = time.time()
    rows = [*train_rows, *val, *ev]
    tr = np.arange(len(train_rows))
    va = np.arange(len(train_rows), len(train_rows) + len(val))
    evi = np.arange(len(train_rows) + len(val), len(rows))
    X = feature_matrix(rows, version, workers)
    log(f"g9 features {X.shape} {time.time() - t0:.0f}s")
    res_all = np.full((len(rows), 3), np.nan)
    res_all[tr] = np.array([g8_g9.residual_targets(r, rs_knobs) for r in train_rows])
    is_gpu = np.array([r["source"] == "gpu" for r in rows])
    pool = offline_lofo.make_pool(workers)
    try:
        st = g8_g9.fit_residual(X, res_all, is_gpu, tr, pool)
    finally:
        pool.shutdown()
    if keep is not None:
        keep.update(state=st, X_train=X[tr], X_eval=X[evi])
    Q, pg = g8_g9.predict_residual(st, X[evi])
    d = g8_g9.knn(X, tr, np.concatenate([evi, va]))
    d_ev, d_va = d[: len(evi)], d[len(evi):]
    rv = [g8_g9.rule_values(r, rs_knobs) for r in ev]
    log(f"g9 fit and read-out {time.time() - t0:.0f}s")
    return {"run_id": np.array([r["run_id"] for r in ev]), "rule": np.array([x[:3] for x in rv], dtype=float),
            "rule_gpu": np.array([x[3] for x in rv], dtype=float),
            "rule_l2": np.array([g8_g9.rule_log2(r, rs_knobs) for r in ev]), "Q0": Q[0], "Q1": Q[1], "Q2": Q[2],
            "p_gpu": pg, "knn": d_ev, "ref": np.array(float(np.quantile(d_va, score.G9_Q))),
            "levels": np.array(DIST_QUANTILES)}


def joint_tables(val: list[dict], workers: int, cals=score.CALIBRATIONS) -> dict[str, np.ndarray]:
    """joint-emp tables (``offline_decode.empirical_tables``) of the validation pods, per calibration."""
    tc_syn, tg_syn = od.synthetic_tables()
    out = {}
    for cal in cals:
        Rv = g8_g9.parallel(g8_g9._tensor_chunk_cal, val, workers, 500, cal)
        tc, tg, info = od.empirical_tables(Rv, val, list(range(len(val))), tc_syn, tg_syn)
        out[f"tc|{cal}"], out[f"tg|{cal}"] = tc, tg
        _log(f"tables {cal}: {info}")
        del Rv
    return out


# ── corpus tasks ────────────────────────────────────────────────────────


@cpu_env.task(report=False, cache=CPU_CACHE, retries=3, timeout=flyte.Timeout(max_runtime=2 * 3600))
async def k8s3_join(k8s2_corpus: flyte.io.File, add_corpus: flyte.io.File, fold: int) -> flyte.io.File:
    """Fold `fold`'s k8s-3 corpus (``train.join``; -1: the reference corpus)."""
    k2, add = await asyncio.gather(read_rows(k8s2_corpus), read_rows(add_corpus))
    rows = train.join(k2, add, fold)
    _log(json.dumps(train.join_summary(rows), default=float)[:4000])
    return await _file(rows, f"k8s3-fold{fold}.parquet")


@cpu_env.task(report=False, cache=CPU_CACHE, retries=3, timeout=flyte.Timeout(max_runtime=3600))
async def k8s3_plan(corpus: flyte.io.File, per_source: int = train.PER_SOURCE, within: str = "family") -> str:
    """A corpus's counts (inline JSON): the LM read-out's rows, the evaluated rows, the LM draw."""
    rows = await read_rows(corpus)
    _draw, summary = train.lm_train_rows(rows, per_source, within=within)
    return json.dumps({**train.join_summary(rows), "n_lm_eval": len(train.lm_eval_rows(rows)),
                       "n_eval": len(train.eval_rows(rows)),
                       "n_add_eval": sum(r.get("origin") == train.ORIGIN_ADD for r in train.eval_rows(rows)),
                       "lm_draw": summary}, default=float)


@cpu_env.task(report=False, cache=CPU_CACHE, retries=3, timeout=flyte.Timeout(max_runtime=3600))
async def k8s3_eval_file(corpus: flyte.io.File, origin: str = "") -> flyte.io.File:
    """The evaluated rows (``train.eval_rows``), optionally of one origin, as their own corpus:
    the H-2 scorer's tasks read every usable row of the file they are given."""
    rows = [r for r in train.eval_rows(await read_rows(corpus)) if not origin or r.get("origin") == origin]
    return await _file(rows, f"eval-{origin or 'all'}.parquet")


# ── the fold's arms ─────────────────────────────────────────────────────


@cpu_env.task(report=False, cache=CPU_CACHE, retries=3, timeout=flyte.Timeout(max_runtime=4 * 3600))
async def k8s3_cpu_arm(corpus: flyte.io.File, arm: str, recipe: str = "k8s3", features: str = "v3") -> flyte.io.Dir:
    """One CPU arm on the recipe's view, read out on its val / test / ood rows (``ood3`` included):
    ``static`` / ``rules`` / ``rules-sized`` (``bench_all.arms``), ``gbt-dist`` (every training
    row) / ``gbt-dist-rm`` (k8s-2's training row count per source x platform) on tree features
    `features`. The stations' arm-dir layout (``stations._write_arm``)."""
    if arm not in CPU_ARMS:
        raise ValueError(f"arm {arm!r} not in {CPU_ARMS}")
    rows = await read_rows(corpus)
    _v, sp = train.fit_sets(rows, recipe)
    ev = [r for s in EVAL_SPLITS for r in sp[s]]
    t0 = time.time()
    if arm in TREE_ARMS:
        tr = train.tree_train_rows(rows, recipe, rows_matched=arm.endswith("-rm"))
        state, preds = await asyncio.to_thread(fit_predict_gbt, tr, sp["val"], ev, features, _workers())
        meta = {"knobs": {"threshold": state["threshold"]}, "features": features, "n_train": len(tr),
                "rows_matched": arm.endswith("-rm"),
                "by_source": {f"{s}/{p}": sum(r["source"] == s and train.platform_of(r) == p for r in tr)
                              for s in all_dataset.SOURCES for p in ("flyte", "k8s")}}
    else:
        fit, predict = all_arms.ARMS[arm]
        state = await asyncio.to_thread(fit, sp["train"], sp["val"])
        preds = predict(state, ev)
        meta = {"knobs": all_stations.knobs(state), "n_train": len(sp["train"])}
    meta.update(arm=arm, recipe=recipe, n_val=len(sp["val"]), n_eval=len(ev), seconds=time.time() - t0)
    _log(json.dumps({k: v for k, v in meta.items() if k != "knobs"}, default=float))
    return await all_stations._write_arm(all_stations._pred_table(arm, preds, {r["run_id"]: r["split3"] for r in ev}),
                                         meta)


@t4_train_env.task(report=False, cache=GPU_CACHE, retries=4, timeout=flyte.Timeout(max_runtime=4 * 3600))
async def k8s3_chunk(corpus: flyte.io.File, chunk: int, n_chunks: int = N_CHUNKS, state: flyte.io.Dir | None = None,
                     seed: int = train.SEED, per_source: int = train.PER_SOURCE, within: str = "family") -> flyte.io.Dir:
    """Chunk `chunk` of `n_chunks` of the k8s-3 decision model's supervised training (G-15's
    ``train_chunk``: chained chunks are ``policy.train_supervised``), k8s-2's recipe (Qwen3-1.7B
    LoRA, pointer head, 3,072 tokens, one epoch, seed 1) on ``train.lm_train_rows`` (the held
    budget, process_pool excluded). ``model/``, ``trainer.pt`` (the resume state), ``meta.json``."""
    import torch

    rows = await read_rows(corpus)
    tr, summary = train.lm_train_rows(rows, per_source, within=within)
    cfg = g15.train_config(seed)
    t0 = time.time()
    if chunk == 0:
        torch.manual_seed(cfg.seed)
        tok, model, head = policy.build(cfg)
        st, prev = None, {}
    else:
        local = await state.download()
        with open(os.path.join(local, "meta.json")) as f:
            prev = json.load(f)
        if prev["train_ids"] != g15.ids_hash(tr) or prev["chunk"] != chunk - 1:
            raise ValueError(f"k8s3_chunk: the state is chunk {prev['chunk']} of another draw")
        tok, model, head, _cfg = g_track._load_trainable(local, prev)
        st = torch.load(os.path.join(local, "trainer.pt"), map_location="cpu", weights_only=False)
    items = g15.sup_items(tok, tr, cfg)
    plan = g15.sup_plan([len(x[0]) for x in items], cfg)
    bounds = g15.chunk_bounds(plan, n_chunks, cfg.grad_accum)
    _log(f"chunk {chunk}/{n_chunks}: batches {bounds[chunk]}..{bounds[chunk + 1]} of {len(plan)}, {len(tr)} rows "
         f"({json.dumps(summary['by'])}), load {time.time() - t0:.0f}s")
    t1 = time.time()
    st = g15.train_chunk(tok, model, head, items, plan, cfg, bounds[chunk], bounds[chunk + 1], st, log=_log)
    out = tempfile.mkdtemp(prefix="k3c-")
    os.rename(all_stations._save(tok, model, head), os.path.join(out, "model"))
    torch.save(st, os.path.join(out, "trainer.pt"))
    meta = {"arm": "jev-pointer", "config": config_dict(cfg), "n_train": len(tr), "per_source": per_source,
            "within": within, "train_platforms": "all", "train_ids": g15.ids_hash(tr), "draw": summary,
            "chunk": chunk, "n_chunks": n_chunks, "bounds": bounds, "steps": st["step"], "loss": st["history"],
            "chunk_s": [*prev.get("chunk_s", []), time.time() - t1],
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=float)
    return await flyte.io.Dir.from_local(out)


@t4_train_env.task(report=False, cache=GPU_CACHE, retries=4, timeout=flyte.Timeout(max_runtime=4 * 3600))
async def k8s3_logits(corpus: flyte.io.File, model_dir: flyte.io.Dir, lo: int, hi: int) -> flyte.io.File:
    """A decision model's raw logits on ``train.lm_eval_rows(rows)[lo:hi]`` (npz)."""
    rows = train.lm_eval_rows(await read_rows(corpus))[lo:hi]
    local = await model_dir.download()
    with open(os.path.join(local, "meta.json")) as f:
        meta = json.load(f)
    tok, model, head, cfg = all_stations._load_policy(local, meta)
    t0 = time.time()
    lgs = policy.logits(tok, model, head, rows, cfg)
    _log(f"{meta.get('arm')}: {len(rows)} rows in {time.time() - t0:.0f}s")
    return await flyte.io.File.from_local(_npz("k3l-", run_id=np.array([r["run_id"] for r in rows]), z0=lgs[0],
                                               z1=lgs[1], z2=lgs[2], seconds=np.array(time.time() - t0)))


def finalize(eval_rows: list[dict], ids: list[str], lgs: list[np.ndarray], arm: str) -> tuple[list[dict], dict]:
    """``stations._policy_predictions`` on precomputed logits: temperatures per axis and the no-GPU
    threshold fit on the val rows (the view's: k8s-2 val + the training folds' addendum val),
    every row decoded two ways (the station's decoder, argmax). Returns (prediction table, knobs)."""
    by_id = {r["run_id"]: r for r in eval_rows}
    val_idx = [i for i, rid in enumerate(ids) if by_id[rid]["split"] == "val"]
    val_rows = [by_id[ids[i]] for i in val_idx]
    temps = policy.calibrate([z[val_idx] for z in lgs], val_rows)
    P = policy.probs(lgs, temps)
    prob = {rid: [P[0][i], P[1][i], P[2][i]] for i, rid in enumerate(ids)}
    val_prob = {r["run_id"]: prob[r["run_id"]] for r in val_rows}
    thr = min(all_arms.GPU_THRESHOLDS,
              key=lambda t: scoring.score(val_rows, all_stations._decode(val_prob, t))["regret"])
    split_of = {rid: by_id[rid].get("split3", by_id[rid]["split"]) for rid in ids}
    table = (all_stations._pred_table(arm, all_stations._decode(prob, thr), split_of)
             + all_stations._pred_table(f"{arm}-argmax", all_stations._argmax(prob), split_of))
    return table, {"temperatures": temps, "gpu_threshold": float(thr), "n_val": len(val_rows), "n_read": len(ids)}


@cpu_env.task(report=False, cache=GPU_CACHE, retries=3, timeout=flyte.Timeout(max_runtime=2 * 3600))
async def k8s3_finalize(corpus: flyte.io.File, model_dir: flyte.io.Dir, logits: list[flyte.io.File],
                        arm: str) -> flyte.io.Dir:
    """``finalize`` -> an arm dir (predictions + meta, the model left where it is: ``model_dir``)."""
    ev = train.lm_eval_rows(await read_rows(corpus))
    ids, zs = [], [[], [], []]
    for lf in logits:
        z = np.load(await lf.download())
        ids += [str(x) for x in z["run_id"]]
        for a in range(3):
            zs[a].append(z[f"z{a}"])
    if ids != [r["run_id"] for r in ev]:
        raise ValueError(f"k8s3_finalize: the logits cover {len(ids)} rows, not the {len(ev)} evaluated rows in order")
    table, kn = await asyncio.to_thread(finalize, ev, ids, [np.concatenate(x) for x in zs], arm)
    with open(await od._arm_file(model_dir, "meta.json")) as f:
        meta = json.load(f)
    meta.update(kn, arm=arm, model_dir=model_dir.path)
    _log(json.dumps({k: meta[k] for k in ("temperatures", "gpu_threshold", "n_val", "n_read")}, default=float))
    return await all_stations._write_arm(table, meta)


@l4_train_env.task(report=False, cache=GPU_CACHE, retries=1, timeout=flyte.Timeout(max_runtime=10 * 3600))
async def k8s3_rl(corpus: flyte.io.File, base_dir: flyte.io.Dir, prompts: int = 6000, k_samples: int = 16,
                  kl_beta: float = 0.05) -> flyte.io.Dir:
    """``stations.rl_all_policy``'s RL phase from the k8s-3 supervised model: prompts are
    ``balanced(fresh, prompts // 3) + balanced(seen, prompts // 3)`` where seen = the supervised
    draw (``train.lm_train_rows``, checked against the model's ``train_ids``) and fresh = the rest
    of the view's training rows (process_pool excluded). Saves ``model/`` + ``meta.json``."""
    local = await base_dir.download()
    with open(os.path.join(local, "meta.json")) as f:
        base_meta = json.load(f)
    rows = await read_rows(corpus)
    _v, sp = train.fit_sets(rows)
    seen_rows, _ = train.lm_train_rows(rows, int(base_meta["per_source"]), within=base_meta.get("within", "family"))
    if g15.ids_hash(seen_rows) != base_meta["train_ids"]:
        raise ValueError("k8s3_rl: the supervised model was trained on another draw")
    seen = {r["run_id"] for r in seen_rows}
    fresh = [r for r in sp["train"] if r["run_id"] not in seen]
    pool = (all_dataset.balanced(fresh, prompts // 3)
            + all_dataset.balanced([r for r in sp["train"] if r["run_id"] in seen], prompts // 3))
    tok, model, head, cfg = g_track._load_trainable(local, base_meta)
    rl_cfg = policy.RLConfig(prompts=prompts, k_samples=k_samples, kl_beta=kl_beta, seed=cfg.seed)
    _log(f"RL: {len(pool)} prompt rows ({len(fresh)} fresh training rows), {k_samples} samples")
    t0 = time.time()
    curve = policy.train_rl(tok, model, head, pool, cfg, rl_cfg, log=_log)
    out = tempfile.mkdtemp(prefix="k3rl-")
    os.rename(all_stations._save(tok, model, head), os.path.join(out, "model"))
    meta = {"arm": "rl-pointer", "base_arm": "jev-pointer", "config": config_dict(cfg), "rl": rl_cfg.__dict__,
            "rl_s": time.time() - t0, "curve": curve, "n_pool": len(pool), "n_fresh": len(fresh),
            "per_source": base_meta["per_source"], "base_train_ids": base_meta["train_ids"]}
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, default=float)
    return await flyte.io.Dir.from_local(out)


async def _arm_tables(dirs: list[flyte.io.Dir]) -> tuple[dict, dict, dict]:
    """(variant -> run_id -> distributions, variant -> run_id -> request, variant -> its arm's meta)."""
    probs, decoded, metas = {}, {}, {}
    for d in dirs:
        _local, preds, meta = await all_stations._read_arm(d)
        probs.update(all_stations._probs_of(preds))
        decoded.update(all_stations._decoded_of(preds))
        for v in preds["variant"].unique():
            metas[v] = meta
    return probs, decoded, metas


@cpu_env.task(report=False, cache=CPU_CACHE, retries=3, timeout=flyte.Timeout(max_runtime=2 * 3600))
async def k8s3_pool(corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir], rl_dir: flyte.io.Dir) -> flyte.io.Dir:
    """``stations.pool_all`` (gbt-dist x each decision model, weight and threshold tuned on val) on
    the view. `arm_dirs`: gbt-dist and jev-pointer (not gbt-dist-rm: it would be pooled as a member)."""
    rows = [r for r in train.view(await read_rows(corpus)) if train.usable(r)]
    probs, _dec, _metas = await _arm_tables([*arm_dirs, rl_dir])
    if ANCHOR not in probs:
        raise ValueError(f"k8s3_pool: no {ANCHOR!r} among the arms")
    table, knobs = await asyncio.to_thread(all_stations.pool_all, rows, probs)
    _log(json.dumps(knobs, default=float))
    return await all_stations._write_arm(table, {"arm": "pool", "anchor": ANCHOR, "knobs": knobs})


@cpu_env.task(report=False, cache=CPU_CACHE, retries=3, timeout=flyte.Timeout(max_runtime=3 * 3600))
async def k8s3_gate(corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir], rl_dir: flyte.io.Dir,
                    pool_dir: flyte.io.Dir, inner: str = "pool-rl-pointer-argmax", outer: str = "rl-pointer",
                    member: str = "rl-pointer") -> flyte.io.Dir:
    """``stations.gate_all`` (the novelty gate: kNN signal on features v1 against the view's
    training rows, threshold at the val quantile) on the view."""
    rows = [r for r in train.view(await read_rows(corpus)) if train.usable(r)]
    probs, decoded, metas = await _arm_tables([*arm_dirs, rl_dir, pool_dir])
    table, knobs = await asyncio.to_thread(all_stations.gate_all, rows, probs, decoded, metas, inner, outer, member)
    return await all_stations._write_arm(table, {"arm": "gate", **knobs})


@cpu_env.task(report=False, cache=CPU_CACHE, retries=3, timeout=flyte.Timeout(max_runtime=6 * 3600))
async def k8s3_g9(corpus: flyte.io.File, rs_dir: flyte.io.Dir, recipe: str = "k8s3", features: str = "v3",
                  rows_matched: bool = False) -> flyte.io.File:
    """G-9 trees for a recipe (``g9_arrays``: the residual on its rules-sized arm's knobs, fit on its
    training rows -- every one, or rows-matched -- on features `features`), read out on the
    evaluated rows, with the recipe's val joint-emp tables per calibration."""
    rows = await read_rows(corpus)
    v, sp = train.fit_sets(rows, recipe)
    tr = train.tree_train_rows(rows, recipe, rows_matched)
    ev = train.eval_rows(v)
    with open(await od._arm_file(rs_dir, "meta.json")) as f:
        rs_meta = json.load(f)
    if rs_meta.get("arm") != "rules-sized":
        raise ValueError(f"k8s3_g9: {rs_meta.get('arm')!r} is not the rules-sized arm")
    out = await asyncio.to_thread(g9_arrays, tr, sp["val"], ev, rs_meta["knobs"], features, _workers())
    out.update(await asyncio.to_thread(joint_tables, sp["val"], _workers()))
    out["info"] = np.array(json.dumps({"recipe": recipe, "features": features, "rows_matched": rows_matched,
                                       "n_train": len(tr), "n_val": len(sp["val"]), "n_eval": len(ev),
                                       "ref": float(out["ref"])}))
    return await flyte.io.File.from_local(_npz("k3g9-", **out))


# ── the k8s-2 side (fold-independent) ───────────────────────────────────


def _stored_probs(df: pd.DataFrame, variant: str, ids: list[str]) -> dict[str, list[np.ndarray]]:
    sub = df[(df["variant"] == variant) & df["run_id"].isin(set(ids))]
    return {rid: [np.asarray(x, dtype=float) for x in json.loads(js)] for rid, js in zip(sub["run_id"], sub["probs"])}


def _stack(ids: list[str], *sources: dict) -> tuple[np.ndarray, ...]:
    """[PM, PC, PG] per id from the first source that has it (dicts of run_id -> 3 arrays)."""
    P = [[], [], []]
    for rid in ids:
        src = next((s for s in sources if rid in s), None)
        if src is None:
            raise ValueError(f"no distribution for {rid}")
        for a in range(3):
            P[a].append(np.asarray(src[rid][a], dtype=float))
    return tuple(np.stack(x) for x in P)


def _lm_dict(files: list[dict]) -> dict[str, list[np.ndarray]]:
    out = {}
    for f in files:
        for i, rid in enumerate(f["run_id"]):
            out[str(rid)] = [f["P0"][i], f["P1"][i], f["P2"][i]]
    return out


def _arm_preds(table: pd.DataFrame, variant: str, ids: list[str], with_probs: bool = False):
    """(requests [n, 3], distributions or None) of one variant, aligned to ids (all must be present)."""
    sub = table[table["variant"] == variant].set_index("run_id")
    missing = [rid for rid in ids if rid not in sub.index]
    if missing:
        raise ValueError(f"{variant}: {len(missing)} evaluated rows not predicted (e.g. {missing[:3]})")
    sub = sub.loc[ids]
    picks = sub[["mem_idx", "cpu_idx", "gpu_idx"]].to_numpy(dtype=int)
    if not with_probs:
        return picks, None
    P = [[], [], []]
    for js in sub["probs"]:
        for a, x in enumerate(json.loads(js)):
            P[a].append(np.asarray(x, dtype=float))
    return picks, tuple(np.stack(x) for x in P)


@cpu_env.task(report=False, cache=AGG_CACHE, retries=3, timeout=flyte.Timeout(max_runtime=4 * 3600))
async def k8s3_reference_picks(ref_eval: flyte.io.File, arm_dirs: list[flyte.io.Dir], trees: flyte.io.File,
                               gbt: flyte.io.File, g9: flyte.io.File, lm_jev: list[flyte.io.File],
                               lm_rl: list[flyte.io.File], gbt_v3: flyte.io.Dir, g9_v3: flyte.io.File) -> flyte.io.File:
    """The k8s-2 seed-1 approaches' requests on every evaluated row of the reference corpus (k8s-2
    test / unseen and every addendum row), per calibration (``analysis.reference_picks``). The
    decision models' distributions: stored predictions on k8s-2 rows, ``private_lm`` on addendum
    rows. Also the k8s-2 validation pods' joint-emp tables (``tc|<cal>``, ``tg|<cal>``)."""
    ev = await read_rows(ref_eval)
    ids = [r["run_id"] for r in ev]
    m = await ss._metas(arm_dirs)
    metas = {k: v[1] for k, v in m.items()}
    stored_tab = {}
    for arm in ("jev-pointer", "rl-pointer"):
        df = pd.read_parquet(await od._arm_file(m[arm][0], "predictions.parquet"), columns=["variant", "run_id", "probs"])
        stored_tab[arm] = _stored_probs(df, arm, ids)
    lj = _lm_dict([ss._load(await f.download()) for f in lm_jev])
    lr = _lm_dict([ss._load(await f.download()) for f in lm_rl])
    gb, gz, tz = ss._load(await gbt.download()), ss._load(await g9.download()), ss._load(await trees.download())
    g3 = ss._load(await g9_v3.download())
    _l, v3_preds, v3_meta = await all_stations._read_arm(gbt_v3)
    pv3, Pv3 = _arm_preds(v3_preds, "gbt-dist", ids, with_probs=True)
    probs = {"gbt-dist": ss._align(ids, gb), "jev-pointer": _stack(ids, stored_tab["jev-pointer"], lj),
             "rl-pointer": _stack(ids, stored_tab["rl-pointer"], lr), "gbt-dist-v3": Pv3}
    stored = {"gbt-dist": ss._align(ids, gb, ("picks",))[0].astype(int), "gbt-dist-v3": pv3}
    for arm in ("static", "rules", "rules-sized"):
        pred = all_arms.ARMS[arm][1](metas[arm]["knobs"], ev)
        stored[arm] = np.array([[pred[i][k] for k in ("mem_idx", "cpu_idx", "gpu_idx")] for i in ids], dtype=int)
    pk, gk = metas["pool"]["knobs"], metas["gate"]
    kn = {"w_jev": float(pk["pool-jev-pointer"]["w_trees"]), "w_rl": float(pk["pool-rl-pointer"]["w_trees"]),
          "thr_rl": float(metas["rl-pointer"]["gpu_threshold"]),
          "gate_tau": float(gk["signals"][gating.GATE_SIGNAL]["q"][f"{gating.GATE_PREFIX}{gating.GATE_SIGNAL}-q95"]["tau"]),
          "gate_signal": ss._align(ids, gz, ("gate_signal",))[0]}
    tk = ("rule", "rule_gpu", "rule_l2", "Q0", "Q1", "Q2", "p_gpu", "knn")
    info = json.loads(str(tz["info"]))
    trees_v1 = {**dict(zip(tk, ss._align(ids, gz, tk))), "ref": float(info["ref"][str(score.G9_Q)]),
                "levels": np.array(DIST_QUANTILES)}
    trees_v3 = {**dict(zip(tk, ss._align(ids, g3, tk))), "ref": float(g3["ref"]), "levels": np.array(DIST_QUANTILES)}
    tables = {cal: (gz[f"tc|{cal}"], gz[f"tg|{cal}"]) for cal in score.CALIBRATIONS}
    picks = analysis.reference_picks(probs, stored, trees_v1, trees_v3, kn, float(metas["jev-pointer"]["gpu_threshold"]),
                                     tables)
    out = {"run_id": np.array(ids), **{f"{cal}|{a}": p for cal, by in picks.items() for a, p in by.items()},
           **{f"tc|{cal}": t[0] for cal, t in tables.items()}, **{f"tg|{cal}": t[1] for cal, t in tables.items()},
           "info": np.array(json.dumps({"n": len(ids), "lm_from_stored": {a: len(v) for a, v in stored_tab.items()},
                                        "lm_from_private_lm": {"jev-pointer": len(lj), "rl-pointer": len(lr)},
                                        "g9_ref_v1": trees_v1["ref"], "g9_ref_v3": trees_v3["ref"],
                                        "gbt_v3_threshold": v3_meta.get("knobs", {}).get("threshold"),
                                        "knobs": {k: v for k, v in kn.items() if k != "gate_signal"}}, default=float))}
    _log(str(out["info"]))
    return await flyte.io.File.from_local(_npz("k3ref-", **out))


# ── scoring a fold ──────────────────────────────────────────────────────


def score_picks(rows: list[dict], picks: dict[str, np.ndarray], cal: str, workers: int,
                masks: dict[str, np.ndarray], fam) -> dict:
    """Every approach's per-pod ratio (``reward_tensor``) and first-attempt outcome (``scoring.cost``)
    under `cal`, the two cost paths checked against each other, summed per family (``family_stats``)."""
    R = g8_g9.parallel(g8_g9._tensor_chunk_cal, rows, workers, 500, cal)
    mc = ss.min_costs(rows, R, cal)
    ratio, first = {}, {}
    for a, p in picks.items():
        r = od.ratios_of(R, p)
        c, ok = ss.outcomes(rows, p, cal, workers)
        dev = float(np.max(np.abs(c / mc - r) / np.maximum(r, 1e-9))) if len(r) else 0.0
        if dev > 1e-3:
            raise AssertionError(f"{a} {cal}: reward_tensor and cost disagree by {dev:.2e}")
        ratio[a], first[a] = r, ok
    del R
    return analysis.family_stats(masks, fam, ratio, first, mc)


def fold_scores(ev: list[dict], picks: dict[str, dict[str, np.ndarray]], workers: int) -> dict:
    """cal -> label -> slice -> family stats; the ru_maxrss label re-scores the addendum rows only
    (same requests: ``train.ru_maxrss_rows`` changes no model input)."""
    fam = np.array([train.family_key(r) for r in ev])
    cols = ([r.get("origin") for r in ev], [train.split3(r) for r in ev], [train.platform_of(r) for r in ev],
            [int(r.get("run_idx") or 0) for r in ev])
    masks = analysis.group_masks(*cols)
    add = np.flatnonzero(np.array([r.get("origin") == train.ORIGIN_ADD for r in ev]))
    raw_rows = train.ru_maxrss_rows([ev[i] for i in add])
    raw_masks = {k: m[add] for k, m in masks.items() if k.split("/")[0] in analysis.RAW_GROUPS}
    out: dict = {}
    for cal, by in picks.items():
        out[cal] = {"tree": score_picks(ev, by, cal, workers, masks, fam)}
        if len(add):
            out[cal]["ru_maxrss"] = score_picks(raw_rows, {a: p[add] for a, p in by.items()}, cal, workers, raw_masks,
                                                fam[add])
        _log(f"scored {cal}")
    return out


@cpu_env.task(report=False, cache=AGG_CACHE, retries=3, timeout=flyte.Timeout(max_runtime=6 * 3600))
async def k8s3_fold_aggregate(corpus: flyte.io.File, fold: int, arm_dirs: list[flyte.io.Dir], g9: flyte.io.File,
                              g9_rm: flyte.io.File | None, reference: flyte.io.File) -> flyte.io.File:
    """Fold `fold`'s read-outs (``analysis.fold_picks``: its arms, pool, gate, G-9) and the k8s-2
    side (``reference``) on the fold's evaluated rows (k8s-2 test / unseen, the training folds'
    addendum test, the held-out families), scored per calibration and label: per-family sums
    only (``analysis.family_stats``), as JSON."""
    rows = await read_rows(corpus)
    ev = train.eval_rows(rows)
    ids = [r["run_id"] for r in ev]
    tables_raw = {}
    fixed, probs = {}, {}
    for d in arm_dirs:
        _l, preds, _m = await all_stations._read_arm(d)
        for v in preds["variant"].unique():
            if v in analysis.FOLD_FIXED and v not in fixed:
                fixed[v], P = _arm_preds(preds, v, ids, with_probs=v in analysis.FOLD_JOINT)
                if P is not None:
                    probs[v] = P
    missing = sorted(set(analysis.FOLD_FIXED) - set(fixed))
    if missing:
        _log(f"fold {fold}: approaches missing {missing}")
    g9s = {}
    for name, f in (("g9-trees", g9), ("g9-trees-rm", g9_rm)):
        if f is None:
            continue
        z = ss._load(await f.download())
        tk = ("rule", "rule_gpu", "rule_l2", "Q0", "Q1", "Q2", "p_gpu", "knn")
        g9s[name] = {**dict(zip(tk, ss._align(ids, z, tk))), "ref": float(z["ref"]), "levels": z["levels"]}
        if name == "g9-trees":
            tables_raw = {cal: (z[f"tc|{cal}"], z[f"tg|{cal}"]) for cal in score.CALIBRATIONS}
    ref = ss._load(await reference.download())
    k2_tables = {cal: (ref[f"tc|{cal}"], ref[f"tg|{cal}"]) for cal in score.CALIBRATIONS}
    picks = analysis.fold_picks(fixed, probs, g9s, tables_raw, k2_tables)
    rix = {str(r): i for i, r in enumerate(ref["run_id"])}
    j = np.array([rix[rid] for rid in ids])
    for cal in score.CALIBRATIONS:
        for key in ref:  # ss._load returns a dict, not an NpzFile
            if key.startswith(f"{cal}|"):
                picks[cal][key.split("|", 1)[1]] = ref[key][j].astype(int)
    t0 = time.time()
    stats = await asyncio.to_thread(fold_scores, ev, picks, _workers())
    held = sorted({train.family_key(r) for r in ev if train.split3(r) == train.HELDOUT})
    counts = {sl: int(m.sum()) for sl, m in analysis.group_masks(
        [r.get("origin") for r in ev], [train.split3(r) for r in ev], [train.platform_of(r) for r in ev],
        [int(r.get("run_idx") or 0) for r in ev]).items()}
    out = {"fold": fold, "heldout_families": held, "approaches": sorted(picks[score.PRIMARY_CAL]),
           "stats": stats, "counts": {"pods": counts, "missing_approaches": missing},
           "knobs": {"g9_ref": {k: v["ref"] for k, v in g9s.items()}}, "seconds": time.time() - t0}
    path = os.path.join(tempfile.mkdtemp(prefix="k3agg-"), f"fold{fold}.json")
    with open(path, "w") as f:
        json.dump(_round(out), f, default=float)
    return await flyte.io.File.from_local(path)


# ── the trees' learning curve ───────────────────────────────────────────


def curve_points(rows: list[dict], k: int, draws: int, rows_fixed: bool, workers: int, cal: str = score.PRIMARY_CAL,
                 log=_log) -> list[dict]:
    """gbt-dist (v3) trained on k8s-2's training rows (process_pool excluded) + the training rows of
    `k` random addendum training families (``train.family_subsets``), its threshold and joint-emp
    tables on k8s-2's val + those families' val, read out on the fold's held-out families:
    per-family sums per draw (``analysis.family_stats``, held-out slices)."""
    _v, sp = train.fit_sets(rows)
    held = [r for r in sp["ood"] if r["split3"] == train.HELDOUT]
    fams = train.training_add_families(rows)
    subsets = train.family_subsets(fams, sizes=(k,), draws=draws)  # k is capped at the families there are
    trn, val = sp["train"], sp["val"]
    X = feature_matrix([*trn, *val, *held], "v3", workers)
    Xt, Xv, Xh = X[: len(trn)], X[len(trn): len(trn) + len(val)], X[len(trn) + len(val):]
    Rv = g8_g9.parallel(g8_g9._tensor_chunk_cal, val, workers, 500, cal)
    Rh = g8_g9.parallel(g8_g9._tensor_chunk_cal, held, workers, 500, cal)
    mc = ss.min_costs(held, Rh, cal)
    tc_syn, tg_syn = od.synthetic_tables()
    fam = np.array([train.family_key(r) for r in held])
    masks = {f"new-heldout/{p}": m for p, m in score.slice_masks([train.platform_of(r) for r in held],
                                                                [int(r.get("run_idx") or 0) for r in held]).items()}
    targets = train.rows_matched_targets(rows)
    out = []
    for kk, d, keep in subsets:
        ks = set(keep)
        ti = [i for i, r in enumerate(trn) if r.get("origin") != train.ORIGIN_ADD or train.family_key(r) in ks]
        if rows_fixed:
            pick = {r["run_id"] for r in train.budget_draw([trn[i] for i in ti], targets)}
            ti = [i for i in ti if trn[i]["run_id"] in pick]
        vi = [i for i, r in enumerate(val) if r.get("origin") != train.ORIGIN_ADD or train.family_key(r) in ks]
        tr_rows, va_rows = [trn[i] for i in ti], [val[i] for i in vi]
        state = fit_gbt(tr_rows, Xt[ti], workers)
        pv = gbt_distributions(state, va_rows, Xv[vi])
        state["threshold"] = all_arms._tune(all_arms.GPU_THRESHOLDS, lambda t, pv=pv: all_arms.decode_all(pv, t), va_rows)
        ph = gbt_distributions(state, held, Xh)
        dec = all_arms.decode_all(ph, state["threshold"])
        P = tuple(np.stack([ph[r["run_id"]][a] for r in held]) for a in range(3))
        tc, tg, _info = od.empirical_tables(Rv, val, vi, tc_syn, tg_syn)
        picks = {"gbt-dist": np.array([[dec[r["run_id"]][x] for x in ("mem_idx", "cpu_idx", "gpu_idx")] for r in held]),
                 "gbt-dist|joint-emp": score.joint(P, (tc, tg))}
        ratio, first = {}, {}
        for a, p in picks.items():
            ratio[a] = od.ratios_of(Rh, p)
            first[a] = ss.outcomes(held, p, cal, workers)[1]
        out.append({"k": kk, "draw": d, "families": keep, "n_train": len(ti), "n_val": len(vi),
                    "threshold": state["threshold"],
                    "stats": analysis.family_stats(masks, fam, ratio, first, mc)})
        log(f"curve k={kk} draw={d}: {len(ti)} training rows")
    return out


@cpu_env.task(report=False, cache=CPU_CACHE, retries=3, timeout=flyte.Timeout(max_runtime=8 * 3600))
async def k8s3_curve(corpus: flyte.io.File, k: int, draws: int = train.CURVE_DRAWS,
                     rows_fixed: bool = False) -> flyte.io.File:
    """One point (all its draws) of the trees' family-count learning curve (``curve_points``)."""
    rows = await read_rows(corpus)
    pts = await asyncio.to_thread(curve_points, rows, k, draws, rows_fixed, _workers())
    fold = next((int(r["fold"]) for r in rows if r.get("heldout") and r.get("origin") == train.ORIGIN_ADD), -1)
    path = os.path.join(tempfile.mkdtemp(prefix="k3cur-"), f"curve-k{k}.json")
    with open(path, "w") as f:
        json.dump(_round({"fold": fold, "k": k, "rows_fixed": rows_fixed, "points": pts}), f, default=float)
    return await flyte.io.File.from_local(path)


@cpu_env.task(report=False, retries=2, timeout=flyte.Timeout(max_runtime=2 * 3600))
async def k8s3_report(fold_aggs: list[flyte.io.File], curves: list[flyte.io.File] | None = None) -> str:
    """The pooled pre-registered analysis (``analysis.report``) as inline JSON (aggregates only)."""
    folds = []
    for f in fold_aggs:
        with open(await f.download()) as fh:
            folds.append(json.load(fh))
    pts: dict[int, dict] = {}
    for f in curves or []:
        with open(await f.download()) as fh:
            c = json.load(fh)
        pts.setdefault(int(c["fold"]), {"fold": c["fold"], "points": []})["points"] += c["points"]
    rep = await asyncio.to_thread(analysis.report, folds, list(pts.values()) or None)
    return json.dumps(_round(rep, 5), default=float)


# ── drivers ─────────────────────────────────────────────────────────────


def _bounds(n: int, chunk: int = LM_CHUNK) -> list[tuple[int, int]]:
    return [(lo, min(lo + chunk, n)) for lo in range(0, n, chunk)]


async def _read_out(corpus: flyte.io.File, model_dir: flyte.io.Dir, n: int, arm: str, gpu: asyncio.Semaphore) -> flyte.io.Dir:
    async def one(lo, hi):
        async with gpu:
            return await k8s3_logits(corpus=corpus, model_dir=model_dir, lo=lo, hi=hi)

    logits = await asyncio.gather(*(one(lo, hi) for lo, hi in _bounds(n)))
    return await k8s3_finalize(corpus=corpus, model_dir=model_dir, logits=list(logits), arm=arm)


async def _decision_models(corpus: flyte.io.File, n_lm: int, gpu: asyncio.Semaphore, n_chunks: int, seed: int,
                           rl_on_t4: bool) -> tuple[flyte.io.Dir, flyte.io.Dir]:
    state = None
    for c in range(n_chunks):
        async with gpu:
            state = await k8s3_chunk(corpus=corpus, chunk=c, n_chunks=n_chunks, state=state, seed=seed)
    rl_task = (k8s3_rl.override(resources=T4_RESOURCES, env_vars={**_GPU_ENV, "RSA_GPU": "T4:1"}, retries=1,
                                timeout=flyte.Timeout(max_runtime=12 * 3600)) if rl_on_t4 else k8s3_rl)

    async def rl():
        async with gpu:
            model = await rl_task(corpus=corpus, base_dir=state)
        return await _read_out(corpus, model, n_lm, "rl-pointer", gpu)

    return tuple(await asyncio.gather(_read_out(corpus, state, n_lm, "jev-pointer", gpu), rl()))


async def run_fold(k8s2_corpus: flyte.io.File, add_corpus: flyte.io.File, fold: int, reference,
                   gpu: asyncio.Semaphore, n_chunks: int = N_CHUNKS, seed: int = train.SEED, curve: bool = True,
                   curve_draws: int = train.CURVE_DRAWS, rl_on_t4: bool = False) -> dict:
    """One fold end to end; `reference` is the reference picks File or an awaitable of it."""
    corpus = await k8s3_join(k8s2_corpus=k8s2_corpus, add_corpus=add_corpus, fold=fold)
    plan = json.loads(await k8s3_plan(corpus=corpus))
    _log(f"fold {fold}: {plan['n_lm_eval']} LM read-out rows, {plan['n_eval']} evaluated; held out "
         f"{plan['heldout_families']}; LM draw {json.dumps(plan['lm_draw']['by'])}")
    curves = [asyncio.ensure_future(k8s3_curve(corpus=corpus, k=k, draws=curve_draws)) for k in train.CURVE_SIZES] \
        if curve else []
    cpu_arms = asyncio.ensure_future(asyncio.gather(*(k8s3_cpu_arm(corpus=corpus, arm=a) for a in CPU_ARMS)))
    lm = asyncio.ensure_future(_decision_models(corpus, plan["n_lm_eval"], gpu, n_chunks, seed, rl_on_t4))
    arms = dict(zip(CPU_ARMS, await cpu_arms))
    g9 = asyncio.ensure_future(asyncio.gather(k8s3_g9(corpus=corpus, rs_dir=arms["rules-sized"]),
                                              k8s3_g9(corpus=corpus, rs_dir=arms["rules-sized"], rows_matched=True)))
    jev, rl = await lm
    pool = await k8s3_pool(corpus=corpus, arm_dirs=[arms["gbt-dist"], jev], rl_dir=rl)
    gate = await k8s3_gate(corpus=corpus, arm_dirs=[arms["gbt-dist"], jev], rl_dir=rl, pool_dir=pool)
    g9_all, g9_rm = await g9
    ref = reference if isinstance(reference, flyte.io.File) else await reference
    agg = await k8s3_fold_aggregate(corpus=corpus, fold=fold, arm_dirs=[*arms.values(), jev, rl, pool, gate],
                                    g9=g9_all, g9_rm=g9_rm, reference=ref)
    cs = list(await asyncio.gather(*curves)) if curves else []
    return {"fold": fold, "corpus": corpus.path, "aggregate": agg.path, "curves": [c.path for c in cs],
            "arms": {**{a: d.path for a, d in arms.items()}, "jev-pointer": jev.path, "rl-pointer": rl.path,
                     "pool": pool.path, "gate": gate.path}, "g9": g9_all.path, "g9_rm": g9_rm.path, "plan": plan}


async def run_reference(k8s2_corpus: flyte.io.File, add_corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir],
                        trees: flyte.io.File, gpu: asyncio.Semaphore, on_demand: bool = False) -> tuple[flyte.io.File, dict]:
    """The k8s-2 side once: the reference corpus, the stored models' distributions on the addendum
    rows (``private_lm``), the frozen v1 trees (``private_gbt`` / ``private_g9``: k8s-2 training
    rows, k8s-2 val tables), the v3 refits on k8s-2's rows, and the per-pod requests."""
    ref = await k8s3_join(k8s2_corpus=k8s2_corpus, add_corpus=add_corpus, fold=train.REFERENCE)
    ref_eval, add_eval, plan = await asyncio.gather(k8s3_eval_file(corpus=ref), k8s3_eval_file(corpus=ref, origin="add"),
                                                    k8s3_plan(corpus=ref))
    plan = json.loads(plan)
    metas = await ss._metas(arm_dirs)
    missing = [a for a in ("static", "rules", "rules-sized", "gbt-dist", "pool", "gate", *ss.LM_MODELS) if a not in metas]
    if missing:
        raise ValueError(f"reference: k8s-2 arm directories missing {missing}; have {sorted(metas)}")

    def cpu(t):
        return t.override(interruptible=False) if on_demand else t

    async def lm(arm):
        async def one(lo, hi):
            async with gpu:
                return await ss.private_lm(corpus=add_eval, model_dir=metas[arm][0], lo=lo, hi=hi)

        return list(await asyncio.gather(*(one(lo, hi) for lo, hi in _bounds(plan["n_add_eval"], ss.LM_CHUNK))))

    gbt, g9, lm_jev, lm_rl, gbt_v3 = await asyncio.gather(
        cpu(ss.private_gbt)(eval_corpus=ref_eval, k8s_corpus=k8s2_corpus, arm_dirs=arm_dirs),
        cpu(ss.private_g9)(eval_corpus=ref_eval, k8s_corpus=k8s2_corpus, arm_dirs=arm_dirs),
        lm("jev-pointer"), lm("rl-pointer"),
        cpu(k8s3_cpu_arm)(corpus=ref, arm="gbt-dist", recipe="k8s2"))
    g9_v3 = await cpu(k8s3_g9)(corpus=ref, rs_dir=metas["rules-sized"][0], recipe="k8s2")
    picks = await k8s3_reference_picks(ref_eval=ref_eval, arm_dirs=arm_dirs, trees=trees, gbt=gbt, g9=g9,
                                       lm_jev=lm_jev, lm_rl=lm_rl, gbt_v3=gbt_v3, g9_v3=g9_v3)
    return picks, {"reference": picks.path, "ref_corpus": ref.path, "ref_eval": ref_eval.path, "gbt_v1": gbt.path,
                   "g9_v1": g9.path, "gbt_v3": gbt_v3.path, "g9_v3": g9_v3.path, "plan": plan}


DRIVER_TIMEOUT = flyte.Timeout(max_runtime=48 * 3600)


@driver_env.task(report=False, timeout=DRIVER_TIMEOUT)
async def k8s3_reference(k8s2_corpus: flyte.io.File, add_corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir],
                         trees: flyte.io.File, on_demand: bool = False) -> str:
    """The k8s-2 side (``run_reference``) alone; returns the paths (inline JSON)."""
    _picks, out = await run_reference(k8s2_corpus, add_corpus, arm_dirs, trees, asyncio.Semaphore(GPU_CONCURRENCY),
                                      on_demand)
    return json.dumps(out, default=float)


@driver_env.task(report=False, timeout=DRIVER_TIMEOUT)
async def k8s3_fold(k8s2_corpus: flyte.io.File, add_corpus: flyte.io.File, fold: int, reference: flyte.io.File,
                    curve: bool = True, curve_draws: int = train.CURVE_DRAWS, n_chunks: int = N_CHUNKS,
                    seed: int = train.SEED, rl_on_t4: bool = False) -> str:
    """One fold (``run_fold``) against a reference run's picks; returns the paths (inline JSON)."""
    out = await run_fold(k8s2_corpus, add_corpus, fold, reference, asyncio.Semaphore(GPU_CONCURRENCY), n_chunks, seed,
                         curve, curve_draws, rl_on_t4)
    return json.dumps(out, default=float)


@driver_env.task(report=False, timeout=DRIVER_TIMEOUT)
async def k8s3_train_all(k8s2_corpus: flyte.io.File, add_corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir],
                         trees: flyte.io.File, folds: list[int] | None = None, curve: bool = True,
                         curve_draws: int = train.CURVE_DRAWS, n_chunks: int = N_CHUNKS, seed: int = train.SEED,
                         rl_on_t4: bool = False, on_demand: bool = False) -> str:
    """The reference and every fold concurrently (the folds' aggregates wait for the reference),
    then the pooled report. Returns {"report": ..., "folds": [...], "reference": {...}} inline."""
    gpu = asyncio.Semaphore(GPU_CONCURRENCY)
    folds = list(range(train.N_FOLDS)) if folds is None else folds
    ref_task = asyncio.ensure_future(run_reference(k8s2_corpus, add_corpus, arm_dirs, trees, gpu, on_demand))

    async def ref_file():
        return (await asyncio.shield(ref_task))[0]

    res = await asyncio.gather(*(run_fold(k8s2_corpus, add_corpus, k, ref_file(), gpu, n_chunks, seed, curve,
                                          curve_draws, rl_on_t4) for k in folds), return_exceptions=True)
    _picks, ref_out = await ref_task
    bad = {k: repr(r)[:500] for k, r in zip(folds, res) if isinstance(r, BaseException)}
    if bad:
        raise RuntimeError(f"k8s3_train_all: folds failed: {bad} (a relaunch resumes from the caches)")
    rep = await k8s3_report(fold_aggs=[flyte.io.File.from_existing_remote(r["aggregate"]) for r in res],
                            curves=[flyte.io.File.from_existing_remote(c) for r in res for c in r["curves"]])
    return json.dumps({"report": json.loads(rep), "folds": res, "reference": ref_out}, default=float)


__all__ = ["k8s3_chunk", "k8s3_cpu_arm", "k8s3_curve", "k8s3_eval_file", "k8s3_finalize", "k8s3_fold",
           "k8s3_fold_aggregate", "k8s3_g9", "k8s3_gate", "k8s3_join", "k8s3_logits", "k8s3_plan", "k8s3_pool",
           "k8s3_reference", "k8s3_reference_picks", "k8s3_report", "k8s3_rl", "k8s3_train_all"]
