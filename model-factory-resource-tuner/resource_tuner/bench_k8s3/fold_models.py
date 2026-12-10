"""The k8s-3 fold models' fitted state, as artifacts.

Round 26's ``rt3-train-2`` fit every fold's trees (``k8s3_cpu_arm``, ``gbt-dist``) and G-9 residual
trees (``k8s3_g9``) but kept only their read-outs. These tasks refit them -- the same code, rows and
features (v3); the fits are deterministic -- check the refit against what ``rt3-train-2`` stored, and
publish the fitted state only when it matches:

  ``rt3-trees-fold<k>``  gbt-dist on fold k: ``model.skops`` + ``fit.json``
  ``rt3-g9-fold<k>``     G-9 on fold k: ``model.skops``, ``knn_index.npz``, ``joint_tables.npz`` + ``fit.json``

Each is a ``kind="model"`` artifact (a Dir) that ``bench_all.hub.release`` reads to stage the
``k8s3-fold-<k>`` branches of ``unionai/rightsize-trees`` and ``unionai/rightsize-residual-trees``
(``hub_release.py --release k8s-3``). Launch: ``python bench_k8s3_fold_models.py``.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile

import flyte
import flyte.artifacts as artifacts
import flyte.io
import numpy as np
import pandas as pd

from ..bench.arms import DIST_QUANTILES
from ..bench.common import read_rows
from ..bench_all import g8_g9, gating, hub_residual, prompting
from ..bench_all.hub import hub_image
from ..bench_all import offline_decode as od
from ..bench_private import score as h2score
from ..config import cluster_env_vars
from . import features as feat3
from . import train
from . import train_stations as ts

RECIPE, FEATURES = "k8s3", "v3"
TREES, G9 = "rt3-trees-fold{fold}", "rt3-g9-fold{fold}"
#: G-9's refit must reproduce rt3-train-2's arrays to this (absolute; they are float64 log2 values)
G9_ATOL = 1e-6

#: rt3-train-cpu's shape, on demand: a ~1 h fit is reclaimed by spot (k8s-2 stage-5's refit, three times)
fold_env = flyte.TaskEnvironment(name="rt3-fold-models", image=hub_image,  # bench_image + skops
                                 resources=flyte.Resources(cpu=8, memory="24Gi", disk="40Gi"),
                                 env_vars=cluster_env_vars(), interruptible=False)
fold_driver_env = flyte.TaskEnvironment(name="rt3-fold-models-driver", image=hub_image,
                                        resources=flyte.Resources(cpu=1, memory="2Gi"),
                                        env_vars=cluster_env_vars(), depends_on=[fold_env])


def _workers() -> int:
    return os.cpu_count() or 2


def heldout_families(rows: list[dict]) -> list[str]:
    """The fold's held-out addendum families (``train.family_key``), sorted."""
    return sorted({train.family_key(r) for r in rows if r.get("origin") == train.ORIGIN_ADD and r.get("heldout")})


def picks_agreement(refit: dict, published: pd.DataFrame, variant: str) -> tuple[int, int]:
    """(requests equal to the published arm's, requests compared): ``refit`` is ``arms.decode_all``'s."""
    keys = ("mem_idx", "cpu_idx", "gpu_idx")
    part = published[published["variant"] == variant].drop_duplicates("run_id")
    pub = {rid: tuple(int(x) for x in t) for rid, *t in part[["run_id", *keys]].itertuples(index=False)}
    same = sum(tuple(int(p[k]) for k in keys) == pub.get(rid) for rid, p in refit.items())
    return same, len(refit)


def g9_check(t: dict, keep: dict, published: dict) -> dict:
    """The refit's arrays (``t``) against ``k8s3_g9``'s stored ones: max abs difference per array."""
    if list(t["run_id"]) != list(published["run_id"]):
        raise ValueError("the refit's evaluated rows are not rt3-train-2's")
    out = {f"max_abs_{k}": float(np.abs(np.asarray(t[k], dtype=float) - np.asarray(published[k], dtype=float)).max())
           for k in ("Q0", "Q1", "Q2", "p_gpu", "knn", "ref", "rule_l2", "rule_gpu")}
    out["n_eval"] = len(t["run_id"])
    out["n_train"] = int(len(keep["X_train"]))
    return out


def residual_config(t: dict, knobs: dict, fold: int, heldout: list[str], n_train: int) -> dict:
    """``hub_residual.RightSizeResidual``'s config for a fold (``hub.stage_residual``'s, on v3 features)."""
    return {"approach": "g9-trees", "fold": fold, "recipe": RECIPE, "features_version": FEATURES,
            "features": feat3.feature_names(FEATURES), "levels": [float(x) for x in t["levels"]],
            "edges": [list(map(float, e)) for e in g8_g9.EDGES], "kappa": float(h2score.G9_KAPPA),
            "ref_quantile": float(h2score.G9_Q), "ref": float(t["ref"]), "knn_k": int(gating.KNN_K),
            "sd_floor": float(gating.SD_FLOOR), "calibrations": list(h2score.CALIBRATIONS),
            "options": {k: list(o) for k, o in zip(prompting.KEYS, prompting.OPTIONS)}, "rule_knobs": knobs,
            "n_train": n_train, "heldout_families": heldout}


@fold_env.task(cache="auto", report=False, timeout=flyte.Timeout(max_runtime=4 * 3600), produces_artifacts=True)
async def fit_fold_trees(corpus: flyte.io.File, published: flyte.io.Dir, fold: int) -> flyte.io.Dir:
    """gbt-dist on fold `fold`'s corpus, as ``k8s3_cpu_arm`` fit it; published as ``rt3-trees-fold<k>``
    only if it reproduces every request of ``published`` (that fold's ``gbt-dist`` arm dir)."""
    import skops.io

    rows = await read_rows(corpus)
    _v, sp = train.fit_sets(rows, RECIPE)
    ev = [r for s in ts.EVAL_SPLITS for r in sp[s]]
    tr = train.tree_train_rows(rows, RECIPE)
    state, refit = await asyncio.to_thread(ts.fit_predict_gbt, tr, sp["val"], ev, FEATURES, _workers())
    pub = pd.read_parquet(os.path.join(await published.download(), "predictions.parquet"))
    same, n = picks_agreement(refit, pub, "gbt-dist")
    if same != n:
        raise ValueError(f"fold {fold}: the refit matches {same}/{n} of rt3-train-2's gbt-dist requests")
    root = tempfile.mkdtemp(prefix="rt3-trees-")
    skops.io.dump({k: state[k] for k in ("clf", "mem", "cpu", "gpu")}, os.path.join(root, "model.skops"))
    fit = {"approach": "gbt-dist", "fold": fold, "recipe": RECIPE, "features_version": FEATURES,
           "features": feat3.feature_names(FEATURES), "levels": list(DIST_QUANTILES),
           "gpu_threshold": float(state["threshold"]),
           "targets": {"mem": "log2(memory need, MiB)", "cpu": "log2(busiest-15 s cores, floor 0.05)",
                       "gpu": "log2(peak GPU memory, GiB, floor 0.1)"},
           "options": {k: list(o) for k, o in zip(prompting.KEYS, prompting.OPTIONS)},
           "n_train": len(tr), "heldout_families": heldout_families(rows),
           "refit_matches_published": same / max(1, n), "n_eval": n}
    with open(os.path.join(root, "fit.json"), "w") as f:
        json.dump(fit, f, indent=2)
    return artifacts.new(await flyte.io.Dir.from_local(root), artifacts.Metadata(
        name=TREES.format(fold=fold), kind="model",
        description=f"k8s-3 fold {fold}: gbt-dist trees (skops), refit of rt3-train-2, {same}/{n} requests match"))


@fold_env.task(cache="auto", report=False, timeout=flyte.Timeout(max_runtime=4 * 3600), produces_artifacts=True)
async def fit_fold_g9(corpus: flyte.io.File, rs_dir: flyte.io.Dir, published: flyte.io.File, fold: int) -> flyte.io.Dir:
    """G-9 on fold `fold`'s corpus, as ``k8s3_g9`` fit it (every training row); published as
    ``rt3-g9-fold<k>`` only if its arrays match ``published`` (that fold's ``k8s3_g9`` npz) and the
    shipped inference file (``hub_residual``), loaded from the output, reproduces its joint-emp
    requests on every evaluated pod under every calibration."""
    import skops.io

    rows = await read_rows(corpus)
    v, sp = train.fit_sets(rows, RECIPE)
    tr = train.tree_train_rows(rows, RECIPE)
    ev = train.eval_rows(v)
    with open(os.path.join(await rs_dir.download(), "meta.json")) as f:
        rs_meta = json.load(f)
    if rs_meta.get("arm") != "rules-sized":
        raise ValueError(f"fit_fold_g9: {rs_meta.get('arm')!r} is not the rules-sized arm")
    knobs = rs_meta["knobs"]
    keep: dict = {}
    t = await asyncio.to_thread(ts.g9_arrays, tr, sp["val"], ev, knobs, FEATURES, _workers(), ts._log, keep)
    with np.load(await published.download(), allow_pickle=False) as z:
        pubz = {k: z[k] for k in z.files}
    check = g9_check(t, keep, pubz)
    bad = {k: x for k, x in check.items() if k.startswith("max_abs") and x > G9_ATOL}
    if bad:
        raise ValueError(f"fold {fold}: the G-9 refit differs from rt3-train-2's arrays: {bad}")

    root = tempfile.mkdtemp(prefix="rt3-g9-")
    st = keep["state"]
    skops.io.dump({k: st[k] for k in ("clf", "mem", "cpu", "gpu")}, os.path.join(root, hub_residual.MODEL_FILE))
    np.savez_compressed(os.path.join(root, hub_residual.INDEX_FILE), X_train=keep["X_train"])
    tables = {k: pubz[k] for k in pubz if k.startswith(("tc|", "tg|"))}
    np.savez_compressed(os.path.join(root, hub_residual.TABLES_FILE),
                        **{f"{k[:2]}.{k[3:]}": v for k, v in tables.items()})
    cfg = residual_config(t, knobs, fold, heldout_families(rows), int(len(keep["X_train"])))
    with open(os.path.join(root, hub_residual.CONFIG_FILE), "w") as f:
        json.dump(cfg, f, indent=2, default=float)

    # the shipped inference file against rt3-train-2's own joint-emp requests
    model = await asyncio.to_thread(hub_residual.RightSizeResidual.from_pretrained, root)
    check["max_abs_knn_file"] = float(np.abs(model.knn_distance(keep["X_eval"]) - pubz["knn"]).max())
    P = h2score.g9_probs(pubz)
    for cal in cfg["calibrations"]:
        want = od.decode_joint(od.expected_ratio(*P, tables[f"tc|{cal}"], tables[f"tg|{cal}"]), P[2])
        got = model.request(keep["X_eval"], pubz["rule_l2"], pubz["rule_gpu"], cal)
        check[f"picks_match|{cal}"] = float((got == want).all(1).mean())
    if min(v for k, v in check.items() if k.startswith("picks_match")) < 1.0:
        raise ValueError(f"fold {fold}: rightsize_residual.py does not reproduce rt3-train-2's requests: {check}")
    with open(os.path.join(root, "fit.json"), "w") as f:
        json.dump({**cfg, "check": check}, f, indent=2, default=float)
    np.savez_compressed(os.path.join(root, "picks.npz"), run_id=pubz["run_id"],
                        **{f"picks|{c}": model.request(keep["X_eval"], pubz["rule_l2"], pubz["rule_gpu"], c)
                           for c in cfg["calibrations"]})
    return artifacts.new(await flyte.io.Dir.from_local(root), artifacts.Metadata(
        name=G9.format(fold=fold), kind="model",
        description=f"k8s-3 fold {fold}: G-9 residual trees (skops) + kNN index + joint-emp tables, refit of "
                    f"rt3-train-2; joint-emp requests match on every evaluated pod"))


@fold_driver_env.task(report=False)
async def fit_fold_models(corpora: list[flyte.io.File], trees_arms: list[flyte.io.Dir], rs_arms: list[flyte.io.Dir],
                          g9s: list[flyte.io.File]) -> str:
    """Every fold's trees and G-9 (index = fold), in parallel; returns each artifact's path (JSON)."""
    jobs = [fit_fold_trees(corpus=c, published=a, fold=k) for k, (c, a) in enumerate(zip(corpora, trees_arms))]
    jobs += [fit_fold_g9(corpus=c, rs_dir=r, published=g, fold=k)
             for k, (c, r, g) in enumerate(zip(corpora, rs_arms, g9s))]
    # every fit runs to the end (one failure does not abort the others, which publish on success)
    out = await asyncio.gather(*jobs, return_exceptions=True)
    n = len(corpora)
    names = [TREES.format(fold=k) for k in range(n)] + [G9.format(fold=k) for k in range(n)]
    failed = {nm: repr(o) for nm, o in zip(names, out) if isinstance(o, BaseException)}
    if failed:
        raise RuntimeError(f"fold model fits failed: {json.dumps(failed)}")
    return json.dumps({nm: d.path for nm, d in zip(names, out)})
