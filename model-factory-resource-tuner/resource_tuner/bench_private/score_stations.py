"""H-2's sealed scorer, the tasks. Per-pod rows, probabilities and requests stay in the cluster;
``score_private`` returns (and publishes as ``rt-private-score``) aggregates only.

    score_private        driver: the four children below, then the aggregates
      private_lm         a frozen decision model's calibrated distributions on the evaluated
                         rows (T4, on demand: there is no spot T4 pool), in chunks, cached
      private_gbt        ``gbt-dist`` refit on k8s-2's training rows with ``arms.fit_gbt_dist``'s
                         estimators (deterministic: ``random_state=0``; its arm stores predictions,
                         not models) and its stored threshold, read out on the evaluated rows
      private_g9         G-9 trees' final model refit on k8s-2's training rows exactly as
                         ``g8_g9.g9_trees_run`` fit it; the evaluated rows' rule, residual
                         quantiles, P(GPU) and kNN distance; the gate's kNN signal; the k8s-2
                         validation pods' joint-emp tables per calibration
      private_aggregate  the frozen read-outs (``score.frozen_picks``), every pod's cost under both
                         calibrations, and ``score.aggregate``

``dry_run=n`` evaluates n k8s-2 test runs (and their Job twins) instead of the private corpus,
and adds reproduction checks against the stored k8s-2 predictions and ``rt-g9-trees-2``: the
pipeline is validated before the one look, on rows that are not private.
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

from ..bench.arms import DIST_QUANTILES, quantiles_to_cell_probs
from ..bench.common import read_rows
from ..bench.envs import bench_gpu_image, bench_image
from ..bench_all import arms as all_arms
from ..bench_all import dataset as all_dataset
from ..bench_all import features, g8_g9, gating, grid, offline_lofo, policy, scoring
from ..bench_all import offline_decode as od
from ..bench_all import paper  # noqa: F401  (offline_decode imports it inside a function)
from ..bench_all import stations as all_stations
from ..bench_all.k8s import SUFFIX
from ..config import cluster_env_vars
from . import score
from .stations import private_env, publish_private

_ENV = {**cluster_env_vars(), "TOKENIZERS_PARALLELISM": "false", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
#: LM inference: T4 on demand (an interruptible T4 never schedules: no spot T4 pool).
private_lm_env = flyte.TaskEnvironment(
    name="rt-private-lm",
    image=bench_gpu_image,
    resources=flyte.Resources(cpu=3, memory="13Gi", gpu="T4:1", disk="80Gi", shm="auto"),
    env_vars=_ENV,
    interruptible=False,
)
#: CPU scoring on spot; every step is cached, and max_runtime turns a stranded attempt into a retry.
private_score_env = flyte.TaskEnvironment(
    name="rt-private-score",
    image=bench_image,
    resources=flyte.Resources(cpu=8, memory="24Gi", disk="40Gi"),
    env_vars=cluster_env_vars(),
    interruptible=True,
)
private_driver_env = flyte.TaskEnvironment(
    name="rt-private-driver",
    image=bench_image,
    resources=flyte.Resources(cpu=2, memory="8Gi"),
    env_vars=cluster_env_vars(),
    depends_on=[private_lm_env, private_score_env, private_env],
)
#: Bump when what a step computes changes (a relaunch otherwise resumes from the cache).
CACHE = flyte.Cache(behavior="override", version_override="h2-score-v2")
SMALL = flyte.Resources(cpu=3, memory="12Gi", disk="40Gi")
LM_CHUNK = 1500
LM_MODELS = ("jev-pointer", "rl-pointer")
DRY_SEED = 0


def _log(msg: str) -> None:
    print(msg, flush=True)


# ── the evaluated rows ──────────────────────────────────────────────────


def eval_rows(rows: list[dict], dry_run: int = 0) -> list[dict]:
    """The rows scored: every usable private row (corpus order), or for a dry run ``dry_run``
    k8s-2 test Flyte runs (seeded) and their usable Job twins."""
    if not dry_run:
        return [r for r in rows if all_dataset.usable(r)]
    ok = {r["run_id"]: r for r in rows if all_dataset.usable(r) and r["split"] == "test"}
    flyte_ids = sorted(rid for rid, r in ok.items() if all_dataset.platform_of(r) == "flyte" and r["source"] == "cpu")
    pick = np.random.default_rng(DRY_SEED).choice(len(flyte_ids), min(dry_run, len(flyte_ids)), replace=False)
    out = []
    for i in sorted(pick.tolist()):
        out.append(ok[flyte_ids[i]])
        if flyte_ids[i] + SUFFIX in ok:
            out.append(ok[flyte_ids[i] + SUFFIX])
    return out


async def _metas(arm_dirs: list[flyte.io.Dir]) -> dict[str, tuple[flyte.io.Dir, dict]]:
    """arm name -> (its directory, its meta.json); the meta file only."""
    out = {}
    for d in arm_dirs:
        with open(await od._arm_file(d, "meta.json")) as f:
            meta = json.load(f)
        out[meta.get("arm", "")] = (d, meta)
    return out


def _save(path: str, **arrays) -> str:
    np.savez_compressed(path, **arrays)
    return path


def _load(path: str) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


# ── children ────────────────────────────────────────────────────────────


@private_lm_env.task(report=False, cache=CACHE, retries=2, timeout=flyte.Timeout(max_runtime=4 * 3600))
async def private_lm(corpus: flyte.io.File, model_dir: flyte.io.Dir, lo: int, hi: int, dry_run: int = 0) -> flyte.io.File:
    """A frozen decision model's distributions (its stored val temperatures) on eval rows [lo, hi)."""
    import torch

    rows = eval_rows(await read_rows(corpus), dry_run)[lo:hi]
    local = await model_dir.download()
    with open(os.path.join(local, "meta.json")) as f:
        meta = json.load(f)
    tok, model, head, cfg = all_stations._load_policy(local, meta)
    t0 = time.time()
    with torch.no_grad():
        P = policy.probs(policy.logits(tok, model, head, rows, cfg), meta["temperatures"])
    _log(f"{meta['arm']}: {len(rows)} rows in {time.time() - t0:.0f}s")
    path = os.path.join(tempfile.mkdtemp(prefix="h2lm-"), "probs.npz")
    return await flyte.io.File.from_local(_save(path, run_id=np.array([r["run_id"] for r in rows]),
                                                P0=P[0].astype(np.float32), P1=P[1].astype(np.float32),
                                                P2=P[2].astype(np.float32), seconds=np.array(time.time() - t0)))


def feature_matrix(rows: list[dict], workers: int) -> np.ndarray:
    """``arms._matrix`` (which calls ``row_features`` once per feature: hours on k8s-2's train
    rows), computed once per row in forked workers."""
    return g8_g9.parallel(g8_g9._feat_chunk, rows, workers).astype(np.float32)


def gbt_predict(state: dict, rows: list[dict], X: np.ndarray) -> dict[str, dict]:
    """``arms.predict_gbt_dist`` with the rows' feature matrix given (``arms.distributions``' body)."""
    levels = np.array(state["levels"])
    p_gpu = state["clf"].predict_proba(X)[:, 1]
    Q = {k: np.stack([m.predict(X) for m in state[k]], axis=1) for k in ("mem", "cpu", "gpu")}
    probs = {}
    for i, r in enumerate(rows):
        pm = quantiles_to_cell_probs(Q["mem"][i], levels, all_arms._MEM_EDGES)
        pc = quantiles_to_cell_probs(Q["cpu"][i], levels, all_arms._CPU_EDGES)
        pg_cells = quantiles_to_cell_probs(Q["gpu"][i], levels, all_arms._GPU_EDGES)
        probs[r["run_id"]] = (pm, pc, np.concatenate([[1.0 - p_gpu[i]], p_gpu[i] * pg_cells]))
    return all_arms.decode_all(probs, state["threshold"])


def fit_gbt_dist(train: list[dict], threshold: float, workers: int) -> dict:
    """``arms.fit_gbt_dist``'s state on ``train``, its 58 models fit in parallel worker processes
    (``offline_lofo._fit_job``: the same estimators, one OpenMP thread each), with the stored
    no-GPU threshold instead of re-tuning it on val (it is a frozen knob)."""
    X = feature_matrix(train, workers)
    gpu = np.array([r["source"] == "gpu" for r in train])
    d = tempfile.mkdtemp(prefix="h2gbt-")
    p_all, p_cpu, p_gpu = (os.path.join(d, f"{k}.npz") for k in ("all", "cpu", "gpu"))
    np.savez(p_all, X=X, y=gpu)
    np.savez(p_cpu, X=X[~gpu], y_mem=np.log2([r["need_mib"] for r in train if r["source"] != "gpu"]),
             y_cpu=np.log2([max(r["need_cores"], 0.05) for r in train if r["source"] != "gpu"]))
    np.savez(p_gpu, X=X[gpu], y_gpu=np.log2([max(r["peak_gpu_gib"], 0.1) for r in train if r["source"] == "gpu"]))
    jobs = [(p_all, "clf", None)] + [(p, k, q) for p, k in ((p_cpu, "mem"), (p_cpu, "cpu"), (p_gpu, "gpu"))
                                     for q in DIST_QUANTILES]
    state: dict = {"levels": list(DIST_QUANTILES), "mem": {}, "cpu": {}, "gpu": {}, "threshold": float(threshold)}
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


@private_score_env.task(report=False, cache=CACHE, retries=6, timeout=flyte.Timeout(max_runtime=2 * 3600))
async def private_gbt(eval_corpus: flyte.io.File, k8s_corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir],
                      dry_run: int = 0) -> flyte.io.File:
    """``gbt-dist`` refit on k8s-2's training rows (``fit_gbt_dist``) and read out on the
    evaluated rows: its stored decode (stored threshold) and its distributions."""
    splits = all_dataset.by_split(await read_rows(k8s_corpus))
    ev = eval_rows(await read_rows(eval_corpus), dry_run)
    metas = await _metas(arm_dirs)
    stored = metas["gbt-dist"][1].get("knobs", {})
    t0 = time.time()
    workers = os.cpu_count() or 2
    state = await asyncio.to_thread(fit_gbt_dist, splits["train"], float(stored["threshold"]), workers)
    pred = gbt_predict(state, ev, await asyncio.to_thread(feature_matrix, ev, workers))
    check = {"stored_knobs": stored, "fit_s": time.time() - t0, "n_train": len(splits["train"])}
    _log(json.dumps(check, default=float))
    P = [np.stack([np.asarray(pred[r["run_id"]]["probs"][a], dtype=float) for r in ev]) for a in range(3)]
    picks = np.array([[pred[r["run_id"]][k] for k in ("mem_idx", "cpu_idx", "gpu_idx")] for r in ev], dtype=int)
    path = os.path.join(tempfile.mkdtemp(prefix="h2gbt-"), "gbt.npz")
    return await flyte.io.File.from_local(_save(path, run_id=np.array([r["run_id"] for r in ev]), picks=picks,
                                                P0=P[0], P1=P[1], P2=P[2], check=np.array(json.dumps(check, default=float))))


def g9_arrays(train: list[dict], val: list[dict], ev: list[dict], rs_knobs: dict, workers: int, log=_log) -> dict:
    """G-9 trees' final model (``g9_trees_run``: every k8s-2 training row; novelty against the
    train index) on the evaluated rows, the validation rows' kNN distances, and the gate's signal."""
    t0 = time.time()
    rows = [*train, *val, *ev]
    tr = np.arange(len(train))
    va = np.arange(len(train), len(train) + len(val))
    evi = np.arange(len(train) + len(val), len(rows))
    X = g8_g9.parallel(g8_g9._feat_chunk, rows, workers)
    log(f"features {X.shape} {time.time() - t0:.0f}s")
    res = np.array([g8_g9.residual_targets(r, rs_knobs) for r in train])
    res_all = np.full((len(rows), 3), np.nan)
    res_all[tr] = res
    is_gpu = np.array([r["source"] == "gpu" for r in rows])
    pool = offline_lofo.make_pool(workers)
    try:
        st = g8_g9.fit_residual(X, res_all, is_gpu, tr, pool)
    finally:
        pool.shutdown()
    log(f"residual fit {time.time() - t0:.0f}s")
    Q, pg = g8_g9.predict_residual(st, X[evi])
    d = g8_g9.knn(X, tr, np.concatenate([evi, va]))
    d_ev, d_va = d[: len(evi)], d[len(evi):]
    rv = [g8_g9.rule_values(r, rs_knobs) for r in ev]
    # the gate's signal (``stations.gate_signals_of``: ``gating.novelty_knn`` over train + evaluated rows)
    gr = [*train, *[{**r, "split": "eval"} for r in ev]]
    feats = {r["run_id"]: features.row_features(r) for r in gr}
    sig = gating.novelty_knn(gr, feats)
    log(f"knn and gate signal {time.time() - t0:.0f}s")
    return {"run_id": np.array([r["run_id"] for r in ev]), "rule": np.array([x[:3] for x in rv], dtype=float),
            "rule_gpu": np.array([x[3] for x in rv], dtype=float),
            "rule_l2": np.array([g8_g9.rule_log2(r, rs_knobs) for r in ev]), "Q0": Q[0], "Q1": Q[1], "Q2": Q[2],
            "p_gpu": pg, "knn": d_ev, "ref_recomputed": np.array(float(np.quantile(d_va, score.G9_Q))),
            "gate_signal": np.array([sig[r["run_id"]] for r in ev])}


@private_score_env.task(report=False, cache=CACHE, retries=6, timeout=flyte.Timeout(max_runtime=4 * 3600))
async def private_g9(eval_corpus: flyte.io.File, k8s_corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir],
                     dry_run: int = 0) -> flyte.io.File:
    """``g9_arrays`` plus the joint-emp tables (k8s-2 validation pods, per calibration)."""
    splits = all_dataset.by_split(await read_rows(k8s_corpus))
    ev = eval_rows(await read_rows(eval_corpus), dry_run)
    metas = await _metas(arm_dirs)
    rs_knobs = metas["rules-sized"][1]["knobs"]
    workers = os.cpu_count() or 2
    out = await asyncio.to_thread(g9_arrays, splits["train"], splits["val"], ev, rs_knobs, workers)
    tc_syn, tg_syn = od.synthetic_tables()
    val = splits["val"]
    for cal in score.CALIBRATIONS:
        Rv = await asyncio.to_thread(g8_g9.parallel, g8_g9._tensor_chunk_cal, val, workers, 500, cal)
        tc, tg, info = od.empirical_tables(Rv, val, list(range(len(val))), tc_syn, tg_syn)
        out[f"tc|{cal}"], out[f"tg|{cal}"] = tc, tg
        _log(f"tables {cal}: {info}")
        del Rv
    path = os.path.join(tempfile.mkdtemp(prefix="h2g9-"), "g9.npz")
    return await flyte.io.File.from_local(_save(path, **out))


# ── the aggregate ───────────────────────────────────────────────────────

_JOBS: list = []


def _cost_chunk(args) -> list[tuple[float, bool]]:
    lo, hi, cal = args
    return [(o.cost, bool(o.first_ok)) for o in
            (scoring.cost(row, int(m), int(c), int(g), calibration=cal) for row, (m, c, g) in _JOBS[lo:hi])]


def outcomes(rows: list[dict], picks: np.ndarray, cal: str, workers: int) -> tuple[np.ndarray, np.ndarray]:
    """Every pod's ``scoring.cost`` (cost, first attempt fits) at its request, in forked workers."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    global _JOBS
    _JOBS = list(zip(rows, picks.tolist()))
    chunks = [(s, min(s + 500, len(rows)), cal) for s in range(0, len(rows), 500)]
    if workers <= 1:
        res = [x for ch in chunks for x in _cost_chunk(ch)]
    else:
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("fork")) as ex:
            res = [x for part in ex.map(_cost_chunk, chunks) for x in part]
    return np.array([x[0] for x in res]), np.array([x[1] for x in res])


def min_costs(rows: list[dict], R: np.ndarray, cal: str) -> np.ndarray:
    """min_cost = cost(any request) / its ratio (``reward_tensor`` divides by ``min_cost``)."""
    out = np.empty(len(rows))
    for i, r in enumerate(rows):
        a0 = (0, 0, 1) if r["source"] == "gpu" else (0, 0, grid.NO_GPU)
        out[i] = scoring.cost(r, *a0, calibration=cal).cost / max(float(R[i][a0]), 1e-12)
    return out


def _align(ids: list[str], f: dict, keys=("P0", "P1", "P2")) -> tuple[np.ndarray, ...]:
    ix = {str(r): i for i, r in enumerate(f["run_id"])}
    j = np.array([ix[r] for r in ids])
    return tuple(np.asarray(f[k][j], dtype=float) for k in keys)


def _lm_concat(files: list[dict]) -> dict:
    return {k: np.concatenate([f[k] for f in files]) for k in ("run_id", "P0", "P1", "P2")}


def score_rows(ev: list[dict], gbt: dict, g9: dict, lm: dict[str, dict], metas: dict, trees_ref: float,
               workers: int, nboot: int = score.B) -> tuple[dict, dict]:
    """(aggregates, the picks by calibration) for the evaluated rows. Picks stay in the task."""
    ids = [r["run_id"] for r in ev]
    probs = {"gbt-dist": _align(ids, gbt), "jev-pointer": _align(ids, lm["jev-pointer"]),
             "rl-pointer": _align(ids, lm["rl-pointer"])}
    stored = {"gbt-dist": _align(ids, gbt, ("picks",))[0].astype(int)}
    for arm in ("static", "rules", "rules-sized"):
        pred = all_arms.ARMS[arm][1](metas[arm]["knobs"], ev)
        stored[arm] = np.array([[pred[i][k] for k in ("mem_idx", "cpu_idx", "gpu_idx")] for i in ids], dtype=int)
    pk = metas["pool"]["knobs"]
    gk = metas["gate"]
    kn = {"w_jev": float(pk["pool-jev-pointer"]["w_trees"]), "w_rl": float(pk["pool-rl-pointer"]["w_trees"]),
          "thr_rl": float(metas["rl-pointer"]["gpu_threshold"]),
          "gate_tau": float(gk["signals"][gating.GATE_SIGNAL]["q"][f"{gating.GATE_PREFIX}{gating.GATE_SIGNAL}-q95"]["tau"]),
          "gate_signal": _align(ids, g9, ("gate_signal",))[0]}
    tk = ("rule", "rule_gpu", "rule_l2", "Q0", "Q1", "Q2", "p_gpu", "knn")
    trees = dict(zip(tk, _align(ids, g9, tk)))
    trees.update(ref=trees_ref, levels=np.array(DIST_QUANTILES))
    tables = {cal: (g9[f"tc|{cal}"], g9[f"tg|{cal}"]) for cal in score.CALIBRATIONS}
    picks = score.frozen_picks(probs, stored, trees, kn, tables)
    per, mc = {}, {}
    for cal in score.CALIBRATIONS:
        R = g8_g9.parallel(g8_g9._tensor_chunk_cal, ev, workers, 500, cal)
        mc[cal] = min_costs(ev, R, cal)
        per[cal] = {}
        for a, p in picks[cal].items():
            r = od.ratios_of(R, p)
            c, ok = outcomes(ev, p, cal, workers)
            # the two cost paths must agree (reward_tensor vs cost / min_cost)
            dev = float(np.max(np.abs(c / mc[cal] - r) / np.maximum(r, 1e-9)))
            if dev > 1e-3:
                raise AssertionError(f"{a} {cal}: reward_tensor and cost disagree by {dev:.2e}")
            per[cal][a] = (r, ok)
        del R
    fam = [score.family_key(r) for r in ev]
    agg = score.aggregate(per, mc, fam, [all_dataset.platform_of(r) for r in ev],
                          [int(r.get("run_idx") or 0) for r in ev], nboot)
    agg["knobs"] = {k: v for k, v in kn.items() if k != "gate_signal"}
    agg["gate_share_novel"] = float(np.mean(kn["gate_signal"] > kn["gate_tau"]))
    s = g8_g9.shrinkage(g8_g9.novelty(trees["knn"], trees_ref), score.G9_KAPPA)
    agg["g9_mean_shrinkage"] = float(np.mean(s))
    agg["g9_share_novel"] = float(np.mean(s < 1))
    return agg, picks


@private_score_env.task(report=False, cache=CACHE, retries=6, timeout=flyte.Timeout(max_runtime=3 * 3600))
async def private_aggregate(eval_corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir], trees: flyte.io.File,
                            gbt: flyte.io.File, g9: flyte.io.File, lm_jev: list[flyte.io.File],
                            lm_rl: list[flyte.io.File], dry_run: int = 0) -> str:
    """``score_rows`` -> aggregates JSON (dry run: plus reproduction checks against stored picks)."""
    import pandas as pd

    t0 = time.time()
    ev = eval_rows(await read_rows(eval_corpus), dry_run)
    m = await _metas(arm_dirs)
    metas = {k: v[1] for k, v in m.items()}
    tz = _load(await trees.download())
    info = json.loads(str(tz["info"]))
    trees_ref = float(info["ref"][str(score.G9_Q)])
    sel = g8_g9.parse_select(info)[1]
    gb, gz = _load(await gbt.download()), _load(await g9.download())
    lm = {"jev-pointer": _lm_concat([_load(await f.download()) for f in lm_jev]),
          "rl-pointer": _lm_concat([_load(await f.download()) for f in lm_rl])}
    workers = os.cpu_count() or 2
    agg, picks = await asyncio.to_thread(score_rows, ev, gb, gz, lm, metas, trees_ref, workers)
    fams = sorted({score.family_key(r) for r in ev})
    agg["counts"] = {"rows": len(ev), "families": fams,
                     "by_family_platform": {f"{f}/{p}": sum(1 for r in ev if score.family_key(r) == f
                                                          and all_dataset.platform_of(r) == p)
                                            for f in fams for p in ("flyte", "k8s")}}
    agg["frozen"] = {"g9_selection_stored": list(sel), "g9_ref_stored": trees_ref,
                     "g9_ref_recomputed": float(gz["ref_recomputed"]), "gbt_check": json.loads(str(gb["check"]))}
    agg["dry_run"] = dry_run
    if dry_run:
        # reproduction: the same read-outs from the stored k8s-2 predictions / rt-g9-trees-2 arrays
        ids = [r["run_id"] for r in ev]
        ix = {rid: i for i, rid in enumerate(ids)}
        want = {"rules-sized": "rules-sized", "rules": "rules", "static": "static", "gbt-dist": "gbt-dist",
                "gate-rl-pointer": "gate-rl-pointer", "rl-pointer-argmax": "rl-pointer-argmax"}
        stored_probs: dict = {}
        rep: dict = {}
        for _arm, (d, _meta) in m.items():
            df = pd.read_parquet(await od._arm_file(d, "predictions.parquet"),
                                 columns=["variant", "run_id", "mem_idx", "cpu_idx", "gpu_idx", "probs"])
            df = df[df["run_id"].isin(ix)]
            for v, gr in df.groupby("variant"):
                if v in ("jev-pointer", "rl-pointer"):
                    P = [np.zeros((len(ev), k)) for k in policy.SIZES]
                    for rid, js in zip(gr["run_id"], gr["probs"]):
                        for a, x in zip(P, json.loads(js)):
                            a[ix[rid]] = x
                    stored_probs[v] = P
                if v in want.values():
                    arr = np.full((len(ev), 3), -1)
                    arr[gr["run_id"].map(ix).to_numpy()] = gr[["mem_idx", "cpu_idx", "gpu_idx"]].to_numpy(dtype=int)
                    for a, sv in want.items():
                        if sv == v:
                            ok = (arr >= 0).all(1)
                            rep[f"{a} == stored"] = float((arr[ok] == picks["k8s-2"][a][ok]).all(1).mean())
                            rep[f"{a} stored coverage"] = float(ok.mean())
        for v, P in stored_probs.items():
            mine = _align(ids, lm[v])
            rep[f"{v} probs max abs diff vs stored"] = float(max(np.abs(a - b).max() for a, b in zip(mine, P)))
            rep[f"{v} argmax == stored-probs argmax"] = float(
                (od.decode_argmax(*mine) == od.decode_argmax(*P)).all(1).mean())
        ti = {str(r): i for i, r in enumerate(tz["run_id"])}
        have = [i for i, r in enumerate(ids) if r in ti]
        j = np.array([ti[ids[i]] for i in have])
        for k in ("Q0", "Q1", "Q2", "p_gpu", "knn", "rule_l2"):
            mine = _align([ids[i] for i in have], gz, (k,))[0]
            rep[f"g9 {k} max abs diff vs rt-g9-trees-2"] = float(np.nanmax(np.abs(mine - tz[k][j])))
        st = {k: tz[k][j] for k in ("rule", "rule_gpu", "rule_l2", "Q0", "Q1", "Q2", "p_gpu", "knn")}
        st.update(ref=trees_ref, levels=tz["levels"])
        tab = (gz["tc|k8s-2"], gz["tg|k8s-2"])
        stored_g9 = score.joint(score.g9_probs(st), tab)
        rep["g9-trees == from stored arrays"] = float((stored_g9 == picks["k8s-2"]["g9-trees"][np.array(have)]).all(1).mean())
        rep["g9 rows found in trees.npz"] = len(have)
        agg["reproduction"] = rep
    agg["seconds"] = time.time() - t0
    return json.dumps(agg, default=float)


# ── the driver ──────────────────────────────────────────────────────────


@private_driver_env.task(report=False, timeout=flyte.Timeout(max_runtime=12 * 3600))
async def score_private(eval_corpus: flyte.io.File, k8s_corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir],
                        trees: flyte.io.File, dry_run: int = 0, publish: bool = True, on_demand: bool = False,
                        small: bool = False) -> str:
    """The sealed scorer: aggregates only (published as ``rt-private-score`` unless a dry run).
    ``on_demand``: the CPU steps off spot (the spot c5.4xlarge pool can sit full for an hour,
    e.g. while H-2's own measurement holds it). ``small``: 3 CPU / 12 GiB, a shape that fits beside
    the measurement pods."""
    def cpu(t):
        kw = {}
        if on_demand:
            kw["interruptible"] = False
        if small:
            kw["resources"] = SMALL
        return t.override(**kw) if kw else t

    metas = await _metas(arm_dirs)
    missing = [a for a in ("static", "rules", "rules-sized", "gbt-dist", "pool", "gate", *LM_MODELS) if a not in metas]
    if missing:
        raise ValueError(f"score_private: arm directories missing {missing}; have {sorted(metas)}")
    n = len(eval_rows(await read_rows(eval_corpus), dry_run))
    _log(f"{n} rows to score")
    bounds = [(lo, min(lo + LM_CHUNK, n)) for lo in range(0, n, LM_CHUNK)]
    lm_tasks = {a: [private_lm(corpus=eval_corpus, model_dir=metas[a][0], lo=lo, hi=hi, dry_run=dry_run)
                    for lo, hi in bounds] for a in LM_MODELS}
    gbt_t = cpu(private_gbt)(eval_corpus=eval_corpus, k8s_corpus=k8s_corpus, arm_dirs=arm_dirs, dry_run=dry_run)
    g9_t = cpu(private_g9)(eval_corpus=eval_corpus, k8s_corpus=k8s_corpus, arm_dirs=arm_dirs, dry_run=dry_run)
    res = await asyncio.gather(gbt_t, g9_t, *lm_tasks["jev-pointer"], *lm_tasks["rl-pointer"])
    gbt, g9 = res[0], res[1]
    k = len(bounds)
    lm_jev, lm_rl = list(res[2:2 + k]), list(res[2 + k:])
    out = await cpu(private_aggregate)(eval_corpus=eval_corpus, arm_dirs=arm_dirs, trees=trees, gbt=gbt, g9=g9,
                                  lm_jev=lm_jev, lm_rl=lm_rl, dry_run=dry_run)
    if publish and not dry_run:
        path = os.path.join(tempfile.mkdtemp(prefix="h2s-"), "score.json")
        with open(path, "w") as f:
            f.write(out)
        await publish_private(f=await flyte.io.File.from_local(path), name="rt-private-score",
                              description="H-2 private holdout: the sealed scorer's aggregates (no per-pod rows)")
    return out
