"""Publish RightSize Bench and its models to the Hugging Face Hub (round 24).

Everything a release needs lives in the cluster's object store (the corpus,
every arm's predictions, the trained adapters), which the laptop cannot read.
So staging and pushing are Flyte tasks; ``hub_release.py`` resolves a finished
factory run's outputs and launches ``release``. See docs/huggingface-release.md.

What gets published, under https://huggingface.co/unionai:

    dataset  unionai/rightsize-bench                 configs: pods (default), jobs, flyte_tasks,
                                                     features, counterfactual, predictions, leaderboard
    model    unionai/rightsize-decision-qwen3-1.7b   supervised pointer model; seeds 2, 3 on branches
    model    unionai/rightsize-rl-qwen3-1.7b         the same, trained further with GRPO
    model    unionai/rightsize-trees                 gradient-boosted quantile trees (skops)
    model    unionai/rightsize-decision-qwen3-1.7b-{job,flyte}-only   the training-data ablations
    model    unionai/rightsize-residual-trees        G-9: quantile trees of the need relative to a rule (round 25)
    collection  "RightSize Bench v1" grouping all of the above

    dataset  unionai/rightsize-bench-private-holdout the H-2 private holdout: always private, never in the collection

Release ``k8s-3`` adds round 25 (per-pod probabilities, the sim-to-real probe, the leaderboard
under both calibrations, the joint-emp and G-9 read-outs, joint-emp tables in every decision
model) and round 26 (the k8s-3 corpus and leaderboard as dataset configs, and the k8s-3 fold
models as branches ``k8s3-fold-<k>`` of the decision and RL repos).

``stage_*`` build a repository's files in a ``Dir`` and push nothing;
``push`` uploads a staged ``Dir`` with the write token in the
``HF_UNIONAI_WRITE_TOKEN`` secret. Run ``release`` with ``push=False`` first,
read what it staged, then run it again with ``push=True`` (the staging tasks
cache-hit).
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from collections import defaultdict

import flyte
import flyte.io
import numpy as np
import pandas as pd

from ..bench.common import read_rows
from ..bench.scoring import default_cost_matrix
from ..bench_cpu.scoring import hit_matrix as cpu_hit_matrix
from ..bench_gpu.scoring import hit_matrix as gpu_hit_matrix
from ..bench_k8s3 import features as k8s3_features
from ..bench_private import score as h2score
from . import arms as all_arms
from . import counterfactual, dataset, features, g8_g9, gating, grid, hub_cards, hub_pointer, hub_residual, k8s
from . import offline_decode as od
from . import offline_lofo, prompting, scoring
from .envs import allbench_env
from ..bench.envs import bench_gpu_image, bench_image

ORG = os.environ.get("RT_HUB_ORG", "unionai")
DATASET_REPO = f"{ORG}/rightsize-bench"
#: arm -> model repo. The trees repo holds a refit of ``gbt-dist`` (its arm keeps no fitted state).
MODEL_REPOS = {
    "jev-pointer": f"{ORG}/rightsize-decision-qwen3-1.7b",
    "rl-pointer": f"{ORG}/rightsize-rl-qwen3-1.7b",
    "gbt-dist": f"{ORG}/rightsize-trees",
    "jev-pointer-k8s": f"{ORG}/rightsize-decision-qwen3-1.7b-job-only",
    "jev-pointer-flyte": f"{ORG}/rightsize-decision-qwen3-1.7b-flyte-only",
}
RESIDUAL_REPO = f"{ORG}/rightsize-residual-trees"
#: The H-2 private holdout. Pushed private whatever the release's ``private`` says, and never added
#: to the (public) collection: the paper promises these families are not released.
PRIVATE_REPO = f"{ORG}/rightsize-bench-private-holdout"
#: renamed by hand from "RightSize Bench" after the k8s-2 push; ``make_collection`` finds it by this title
COLLECTION_TITLE = "RightSize Bench v1"
#: The write token's secret: a fine-grained token with write access to the org's repos.
WRITE_TOKEN_SECRET = "HF_UNIONAI_WRITE_TOKEN"

#: Corpus split -> Hub split.
HUB_SPLITS = {"train": "train", "val": "validation", "test": "test", "ood": "unseen", "ood3": "heldout"}
PLATFORM_DIR = {"flyte": "flyte", "k8s": "job"}
#: The approaches the paper reports, in its order (``paper/scripts/tables.py``).
REPORTED = ("static", "rules", "rules-sized", "zeroshot-27b", "zeroshot-27b-json", "gbt-dist", "gbt-dist-k8s",
            "gbt-dist-flyte", "jev-pointer", "jev-pointer-argmax", "jev-pointer-k8s", "jev-pointer-k8s-argmax",
            "jev-pointer-flyte", "jev-pointer-flyte-argmax", "jev-pointer-flyte-adapt", "rl-pointer",
            "rl-pointer-argmax", "pool-jev-pointer", "pool-jev-pointer-argmax", "pool-jev-pointer-k8s",
            "pool-jev-pointer-flyte", "pool-jev-pointer-flyte-adapt", "pool-rl-pointer", "pool-rl-pointer-argmax",
            "gate-rl-pointer", "gate-knn-raw-q95", "gate-knn-numeric-q95", "gate-js-q50")
#: Round 25: the expected-cost read-out over joint requests (O-12) of every arm with a distribution,
#: and G-9's residual trees, read out the same way. Their picks depend on the calibration.
JOINT_ARMS = ("gbt-dist", "jev-pointer", "jev-pointer-k8s", "jev-pointer-flyte", "rl-pointer", "pool-jev-pointer")
JOINT = tuple(f"{a}|joint-emp" for a in JOINT_ARMS)
REPORTED = REPORTED + JOINT + ("g9-trees",)
CALIBRATIONS = scoring.CALIBRATIONS

hub_image = bench_image.with_pip_packages("huggingface_hub>=1.1,<2", "skops>=0.13", "safetensors>=0.6")
hub_gpu_image = bench_gpu_image.with_pip_packages("huggingface_hub>=1.1,<2", "safetensors>=0.6")
#: interruptible: the on-demand CPU pools sit at their limits on demo.hosted (CLAUDE.md); spot admits.
hub_env = flyte.TaskEnvironment(
    name="rt-hub",
    image=hub_image,
    resources=flyte.Resources(cpu=4, memory="24Gi", disk="60Gi"),
    interruptible=True,
)
#: CPU only: it loads each decision model once to check that the published inference code reproduces its predictions.
hub_model_env = flyte.TaskEnvironment(
    name="rt-hub-model",
    image=hub_gpu_image,
    resources=flyte.Resources(cpu=4, memory="16Gi", disk="40Gi"),  # Qwen3-1.7B in fp32 is ~7 GiB
    secrets=[flyte.Secret(key="HUGGINGFACE_TOKEN", as_env_var="HF_TOKEN")],  # read-only: the base model
    interruptible=True,
)
hub_push_env = flyte.TaskEnvironment(
    name="rt-hub-push",
    image=hub_image,
    resources=flyte.Resources(cpu=2, memory="4Gi", disk="60Gi"),
    secrets=[flyte.Secret(key=WRITE_TOKEN_SECRET, as_env_var="HF_TOKEN")],
    interruptible=True,  # a reclaimed upload retries (retries=2); upload_folder is idempotent per commit
)
hub_release_env = flyte.TaskEnvironment(
    name="rt-hub-release",
    image=hub_image,
    resources=flyte.Resources(cpu=2, memory="4Gi", disk="60Gi"),  # it reads every arm's meta.json
    # on demand: the driver waits hours on its children; a reclaim restarts it (rt-hub-k8s-2-stage-5)
    interruptible=False,
    depends_on=[hub_env, hub_model_env, hub_push_env, allbench_env],
)


# ── the dataset's tables (pure) ─────────────────────────────────────────


def option(axis: int, idx) -> str | None:
    opts = prompting.OPTIONS[axis]
    return opts[int(idx)] if idx is not None and 0 <= int(idx) < len(opts) else None


def pod_record(row: dict) -> dict:
    """One pod as the dataset publishes it. Column names follow the corpus, so
    ``scoring.score(rows, preds)`` runs on the published rows unchanged."""
    msgs = prompting.messages(row)
    platform = dataset.platform_of(row)
    m, c, g = scoring.cheapest_action(row)
    return {
        # identity
        "run_id": row["run_id"], "task_id": row["task_id"], "twin_of": row.get("twin_of") or "",
        "measured_run_id": row.get("twin_of") or row["run_id"],
        "split": HUB_SPLITS[row["split"]], "platform": PLATFORM_DIR[platform], "staging": row.get("staging") or "",
        "run_idx": int(row.get("run_idx") or 0), "n_history": int(row.get("n_history") or 0),
        # what an approach may read
        "task_code": row["task_code"], "manifest": row.get("manifest") or "", "inputs_desc": row["inputs_desc"],
        "input_bytes_json": row.get("input_bytes_json") or "{}", "history_json": row.get("history_json") or "[]",
        "prompt_system": msgs[0]["content"], "prompt_user": msgs[1]["content"],
        # labels: grid cells (-1 where the axis is not scored) and their option strings
        "label_mem": int(row["label_mem"]), "label_cpu": int(row["label_cpu"]), "label_gpu": int(row["label_gpu"]),
        "label_memory": option(0, row["label_mem"]), "label_cpu_cores": option(1, row["label_cpu"]),
        "label_gpu_option": option(2, row["label_gpu"]),
        # the cheapest request under the cost model, and its cost (the regret denominator)
        "cheapest_mem": m, "cheapest_cpu": c, "cheapest_gpu": g,
        "cheapest_cost": scoring.min_cost(row), "label_cost": scoring.oracle_cost(row),
        # the cost simulator's inputs (measured; never shown to an approach)
        "source": row["source"], "family": row["family"], "driver": row.get("driver") or "",
        "unseen_family": row["split"] == "ood",
        "need_mib": _f(row.get("need_mib")), "t_peak_frac": _f(row.get("t_peak_frac")),
        "need_cores": _f(row.get("need_cores")), "mean_cores": _f(row.get("mean_cores")),
        "cpu_series_json": row.get("cpu_series_json") or "[]", "peak_gpu_gib": _f(row.get("peak_gpu_gib")),
        "sharded": bool(row.get("sharded")), "gpu_imbalance": _f(row.get("gpu_imbalance")),
        "wall_s": _f(row.get("wall_s")),
    }


def _f(v) -> float | None:
    if v is None:
        return None
    v = float(v)
    return None if v != v else v


def features_record(row: dict) -> dict:
    f = features.row_features(row)
    return {"run_id": row["run_id"], "split": HUB_SPLITS[row["split"]],
            "platform": PLATFORM_DIR[dataset.platform_of(row)],
            **{n: float(f.get(n, 0.0)) for n in features.feature_names()}}


def counterfactual_rows(rows: list[dict], n_per_split: int = 600) -> list[dict]:
    """The staging counterfactual's renditions (``counterfactual``): each sampled
    first run as a Job under all four stagings."""
    picked = counterfactual.sample_runs(rows, n_per_split)
    out = []
    for r in counterfactual.renditions(rows, picked):
        rec = pod_record(r)
        rec["counterfactual_of"] = r["twin_of"]
        out.append(rec)
    return out


def predictions_table(rows: list[dict], picks: dict[int, dict[str, dict[str, tuple]]],
                      calibration: str = scoring.DEFAULT_CALIBRATION) -> pd.DataFrame:
    """Every reported approach's request per evaluated pod, per seed, with its cost under ``calibration``.

    ``picks[seed][variant][run_id] = (mem_idx, cpu_idx, gpu_idx)``."""
    by_id = {r["run_id"]: r for r in rows}
    recs = []
    for seed, variants in sorted(picks.items()):
        for v in REPORTED:
            for rid, p in (variants.get(v) or {}).items():
                r = by_id.get(rid)
                if r is None:
                    continue
                m, c, g = (int(x) for x in p[:3])
                o = scoring.cost(r, m, c, g, calibration=calibration)
                mc = scoring.min_cost(r, calibration=calibration)
                recs.append({"calibration": calibration, "seed": seed, "approach": v, "run_id": rid,
                             "split": HUB_SPLITS[r["split"]],
                             "platform": PLATFORM_DIR[dataset.platform_of(r)], "source": r["source"],
                             "mem_idx": m, "cpu_idx": c, "gpu_idx": g,
                             "memory": option(0, m), "cpu": option(1, c), "gpu": option(2, g),
                             "cost": o.cost, "cheapest_cost": mc,
                             "label_cost": scoring.oracle_cost(r, calibration=calibration),
                             "regret": o.cost / max(mc, 1e-12) - 1.0,
                             "first_attempt_ok": bool(o.first_ok), "attempts": int(o.attempts)})
    return pd.DataFrame(recs)


def leaderboard_table(preds: pd.DataFrame) -> pd.DataFrame:
    """Mean regret and dollar regret per calibration, seed, approach, split and pod type (against the cheapest request)."""
    keys = [k for k in ("calibration", "seed", "approach", "split", "platform") if k in preds.columns]
    g = preds.groupby(keys)
    out = g.agg(n=("regret", "size"), regret=("regret", "mean"), cost=("cost", "sum"),
                cheapest=("cheapest_cost", "sum"), first_attempt_ok=("first_attempt_ok", "mean")).reset_index()
    out["dollar_regret"] = out["cost"] / out["cheapest"] - 1.0
    return out.drop(columns=["cost", "cheapest"])


def write_split_files(df: pd.DataFrame, root: str, sub: str, by_platform: bool = True) -> list[str]:
    """``data/<sub>/[<platform>/]<split>-00000-of-00001.parquet``."""
    written = []
    keys = ["platform", "split"] if by_platform else ["split"]
    for key, part in df.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        d = os.path.join(root, "data", sub, *key[:-1])
        os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f"{key[-1]}-00000-of-00001.parquet")
        part.reset_index(drop=True).to_parquet(p, index=False, row_group_size=2000)
        written.append(os.path.relpath(p, root))
    return written


async def _arm(d: flyte.io.Dir) -> tuple[str, pd.DataFrame, dict]:
    local = await d.download()
    with open(os.path.join(local, "meta.json")) as f:
        meta = json.load(f)
    return local, pd.read_parquet(os.path.join(local, "predictions.parquet")), meta


def _picks_of(preds: pd.DataFrame) -> dict[str, dict[str, tuple]]:
    out: dict[str, dict[str, tuple]] = defaultdict(dict)
    for v, rid, m, c, g in preds[["variant", "run_id", "mem_idx", "cpu_idx", "gpu_idx"]].itertuples(index=False):
        out[v][rid] = (int(m), int(c), int(g))
    return out


def decoder_config() -> dict:
    """The matrices ``scoring.decode`` reads the decoded read-out with (as ``stations._decode``
    calls it), for ``hub_pointer.decode``: memory by expected cost, CPU and the GPU cell by
    the chance of landing within margin."""
    return {"mem_cost": default_cost_matrix().tolist(), "cpu_hit": cpu_hit_matrix().tolist(),
            "gpu_hit": gpu_hit_matrix().tolist()}


#: A read-out's variant name, and the order that breaks ties (round 25 recommends joint-emp).
READOUTS = {"joint-emp": "{arm}|joint-emp", "decoded": "{arm}", "argmax": "{arm}-argmax"}


def select_readout(rows: list[dict], picks: dict[str, dict[str, tuple]], arm: str) -> tuple[str, dict]:
    """The arm's read-out with the lowest validation regret against the cheapest request, as
    ``paper/scripts/analyze.py`` selects it: (readout, regrets). Ties go to the earlier one in
    ``READOUTS``; a read-out without picks is not a candidate."""
    val = [r for r in rows if r["split"] == "val"]
    reg = {}
    for name, fmt in READOUTS.items():
        v = fmt.format(arm=arm)
        if not picks.get(v):
            continue
        p = {rid: dict(zip(("mem_idx", "cpu_idx", "gpu_idx"), a)) for rid, a in picks[v].items()}
        reg[name] = scoring.score(val, p, oracle="cheapest").get("regret", float("nan"))
    ok = {k: v for k, v in reg.items() if v == v}
    if not ok:
        return "decoded", reg
    return min(ok, key=lambda k: (ok[k], list(READOUTS).index(k))), reg


# ── round 25: joint-emp, G-9, probabilities, the sim-to-real probe (pure) ─


def probs_matrices(preds: pd.DataFrame, variant: str) -> tuple[list[str], tuple[np.ndarray, ...]] | None:
    """(run_ids, (PM, PC, PG)) of ``variant`` from an arm's ``probs`` column (JSON: one list per axis)."""
    if "probs" not in preds.columns:
        return None
    part = preds[(preds["variant"] == variant) & (preds["probs"].fillna("") != "")].drop_duplicates("run_id")
    if part.empty:
        return None
    parsed = [json.loads(x) for x in part["probs"]]
    return list(part["run_id"]), tuple(np.array([p[a] for p in parsed], dtype=float) for a in range(3))


def joint_tables(val: list[dict], workers: int) -> dict[str, np.ndarray]:
    """joint-emp tables (``offline_decode.empirical_tables``) of the validation pods, per calibration:
    ``{"tc|<cal>": [272, 4896], "tg|<cal>": [17, 4896]}``. Cells with fewer than 3 validation pods
    fall back to the k8s-2 synthetic tables in both calibrations, as O-12 and H-2 built them
    (``bench_k8s3.train_stations.joint_tables``)."""
    tc_syn, tg_syn = od.synthetic_tables()
    out = {}
    for cal in CALIBRATIONS:
        R = g8_g9.parallel(g8_g9._tensor_chunk_cal, val, workers, 500, cal)
        out[f"tc|{cal}"], out[f"tg|{cal}"], _info = od.empirical_tables(R, val, list(range(len(val))), tc_syn, tg_syn)
        del R
    return out


def joint_picks(P: tuple[np.ndarray, ...], tables: dict, calibration: str) -> np.ndarray:
    """The joint-emp request per pod [n, 3] (``bench_private.score.joint``)."""
    return od.decode_joint(od.expected_ratio(*P, tables[f"tc|{calibration}"], tables[f"tg|{calibration}"]), P[2])


def load_g9(path: str) -> dict:
    """``rt-g9-trees-2``'s arrays, with the frozen novelty scale ``ref`` (the validation rows'
    0.9-quantile kNN distance, from ``info``) where ``bench_private.score.g9_probs`` reads it."""
    with np.load(path, allow_pickle=False) as z:
        t = {k: z[k] for k in z.files}
    if "ref" not in t:
        t["ref"] = np.array(json.loads(str(t["info"]))["ref"][str(h2score.G9_Q)])
    return t


def probs_records(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """An ``rt-paper-probs-*`` table as the dataset's ``probs`` config publishes it: Hub split and
    pod-type names, the regret denominator named as in ``predictions``, and the distribution as
    one list column per axis instead of a JSON string."""
    out = df.copy()
    out.insert(0, "seed", seed)
    out["split"] = out["split"].map(lambda x: HUB_SPLITS.get(x, x))
    out["platform"] = out["platform"].map(lambda x: PLATFORM_DIR.get(x, x))
    out = out.rename(columns={"variant": "approach", "min_cost": "cheapest_cost"})
    parsed = [json.loads(x) for x in out.pop("probs")]
    for a, name in enumerate(("p_memory", "p_cpu", "p_gpu")):
        out[name] = [p[a] for p in parsed]
    return out


#: The sim-to-real probe's tables (``research_log/2026-12-02-round-25-c1-probe``): config -> CSV.
SIM2REAL = {"sim2real_pods": "c1a-pods.csv", "sim2real_memory": "c1b-runs.csv", "sim2real_cpu": "c1c-runs.csv",
            "sim2real_noise": "c1g-pairs.csv"}


def sim2real_table(df: pd.DataFrame) -> pd.DataFrame:
    """Column names without ``:`` (``sim_ratio:gbt-dist`` -> ``sim_ratio__gbt-dist``) and Hub split names."""
    df = df.rename(columns=lambda c: c.replace(":", "__"))
    if "split" in df.columns:
        df["split"] = df["split"].map(lambda x: HUB_SPLITS.get(x, x))
    return df


# ── round 26: the k8s-3 addendum (pure) ─────────────────────────────────

#: k8s-3 columns beyond the k8s-2 pod record (``bench_k8s3.dataset.EXTRA``).
K8S3_EXTRA = ("fold", "category", "process_tree", "novelty", "label_kind", "peak_rss_mib_raw", "tree_peak_mib",
              "program_hash")


def k8s3_pod_record(row: dict) -> dict:
    rec = pod_record(row)
    for k in K8S3_EXTRA:
        v = row.get(k)
        rec[k] = None if v is None or (isinstance(v, float) and v != v) else v
    return rec


def k8s3_features_record(row: dict) -> dict:
    f = k8s3_features.row_features(row, "v3")
    return {"run_id": row["run_id"], "split": HUB_SPLITS[row["split"]],
            "platform": PLATFORM_DIR[dataset.platform_of(row)],
            **{n: float(f.get(n, 0.0)) for n in k8s3_features.feature_names("v3")}}


_K8S3_METRICS = ("regret", "dollar_regret", "family_mean_regret", "first_attempt_fail", "families", "n")


def k8s3_leaderboard(report: dict) -> pd.DataFrame:
    """``rt3-train-2``'s leaderboards, one row per (calibration, label, group, slice, scope, approach).
    Scope is ``pooled``, ``fold<k>`` or ``stratum:<cpu|gpu>``."""
    recs = []
    for key, lb in report.get("leaderboards", {}).items():
        cal, label, gs = (x.strip() for x in key.split("|"))
        group, _, slc = gs.partition("/")
        scopes = [("pooled", lb.get("pooled") or {})]
        scopes += [(f"fold{k}", v) for k, v in (lb.get("per_fold") or {}).items()]
        scopes += [(f"stratum:{k}", v) for k, v in (lb.get("strata") or {}).items()]
        for scope, by in scopes:
            for approach, m in by.items():
                if isinstance(m, dict):
                    recs.append({"calibration": cal, "label": label, "group": group, "slice": slc, "scope": scope,
                                 "approach": approach, **{k: m.get(k) for k in _K8S3_METRICS}})
    return pd.DataFrame(recs)


def k8s3_tests(report: dict) -> pd.DataFrame:
    """The pre-registered ordered tests (Q-A, Q-B, Q-C): the primary population and every sensitivity."""
    recs = []
    scopes = [("primary", report.get("primary") or {})] + list((report.get("sensitivity") or {}).items())
    for scope, block in scopes:
        for t in block.get("ordered") or []:
            ci = t.get("ci") or [None, None]
            recs.append({"scope": scope, "test": t.get("test"), "a": t.get("a"), "b": t.get("b"), "diff": t.get("diff"),
                         "ci_low": ci[0], "ci_high": ci[1], "p_signflip": t.get("p_signflip"),
                         "confirmed": t.get("confirmed"), "significant": t.get("significant"),
                         "families_below_zero": t.get("families_below_zero"), "n_families": t.get("n_families")})
    return pd.DataFrame(recs)


# ── where each staged repo goes (pure) ──────────────────────────────────


def repo_private(repo_id: str, private: bool) -> bool:
    """The H-2 holdout is private whatever the release asks for."""
    return True if repo_id == PRIVATE_REPO else private


def collection_items(jobs: dict[str, tuple]) -> list[str]:
    """``<type>:<repo>`` for the collection: the dataset first, then the models; never the holdout."""
    repos = [(j[0], j[1]) for j in jobs.values() if j[1] != PRIVATE_REPO]
    items = [f"dataset:{r}" for t, r in repos if t == "dataset"]
    items += [f"model:{r}" for t, r in repos if t == "model"]
    return list(dict.fromkeys(items))


# ── staging tasks ───────────────────────────────────────────────────────


#: on demand: the leaderboard under two calibrations is ~4.5M simulated requests (hours on 4 cores)
@hub_env.task(cache="auto", report=False, timeout=flyte.Timeout(max_runtime=8 * 3600), interruptible=False)
async def stage_decode(corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir], arm_seeds: list[int],
                       g9: flyte.io.File) -> flyte.io.Dir:
    """Round 25's read-outs, which no run stored per pod: the joint-emp tables of the validation
    pods under each calibration (``tables.npz``), and every evaluated pod's joint-emp request for
    each arm with a distribution, per seed and calibration, plus G-9 residual trees' (the frozen
    q 0.9 / kappa 0.3 selection of ``rt-g9-trees-2``, decoded by joint-emp; the same in every seed)
    (``picks.parquet``)."""
    rows = [r for r in await read_rows(corpus) if dataset.usable(r)]
    val = [r for r in rows if r["split"] == "val"]
    workers = os.cpu_count() or 2
    tables = await asyncio.to_thread(joint_tables, val, workers)
    recs: list[pd.DataFrame] = []
    done: set = set()

    def add(seed: int, approach: str, cal: str, ids, picks: np.ndarray) -> None:
        recs.append(pd.DataFrame({"calibration": cal, "seed": seed, "approach": approach, "run_id": list(ids),
                                  "mem_idx": picks[:, 0], "cpu_idx": picks[:, 1], "gpu_idx": picks[:, 2]}))

    for d, seed in zip(arm_dirs, arm_seeds):
        _local, preds, _meta = await _arm(d)
        for arm in JOINT_ARMS:
            got = None if (seed, arm) in done else probs_matrices(preds, arm)
            if got is None:
                continue
            done.add((seed, arm))
            ids, P = got
            for cal in CALIBRATIONS:
                add(seed, f"{arm}|joint-emp", cal, ids, joint_picks(P, tables, cal))
    t = load_g9(await g9.download())
    P9 = h2score.g9_probs(t)
    for cal in CALIBRATIONS:
        p9 = joint_picks(P9, tables, cal)
        for seed in sorted(set(arm_seeds)):
            add(seed, "g9-trees", cal, t["run_id"], p9)
    root = tempfile.mkdtemp(prefix="rt-hub-decode-")
    np.savez_compressed(os.path.join(root, "tables.npz"), **tables)
    picks = pd.concat(recs, ignore_index=True)
    picks.to_parquet(os.path.join(root, "picks.parquet"), index=False)
    counts = picks.groupby(["calibration", "seed", "approach"]).size()
    with open(os.path.join(root, "summary.json"), "w") as f:
        json.dump({"val_pods": len(val), "counts": {"|".join(map(str, k)): int(n) for k, n in counts.items()}}, f, indent=2)
    return await flyte.io.Dir.from_local(root)


def _copy_tree(src: str, dst: str) -> None:
    import shutil

    for d, _, fs in os.walk(src):
        for f in fs:
            p = os.path.join(d, f)
            q = os.path.join(dst, os.path.relpath(p, src))
            os.makedirs(os.path.dirname(q), exist_ok=True)
            shutil.copy(p, q)


#: on demand, like ``stage_decode``: it scores the same ~4.5M requests
@hub_env.task(cache="auto", report=False, timeout=flyte.Timeout(max_runtime=8 * 3600), interruptible=False)
async def stage_dataset(corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir], arm_seeds: list[int],
                        release: str, decode: flyte.io.Dir | None = None, probs: list[flyte.io.File] | None = None,
                        probs_seeds: list[int] | None = None, sim2real: flyte.io.Dir | None = None,
                        k8s3: flyte.io.Dir | None = None) -> flyte.io.Dir:
    """The dataset repo: every usable pod, its tree features, the counterfactual
    renditions, every reported approach's request and cost per seed, the
    leaderboard, each approach's tuned settings, and the card.

    Release k8s-3 adds: the joint-emp and G-9 requests (``decode``, from ``stage_decode``) and every
    request costed under both calibrations (a ``calibration`` column in ``predictions`` and
    ``leaderboard``); the per-pod distributions (``probs``, the ``rt-paper-probs-*`` files); the
    sim-to-real probe (``sim2real``, the committed probe folder); and the k8s-3 configs (``k8s3``,
    from ``stage_k8s3``)."""
    rows = [r for r in await read_rows(corpus) if dataset.usable(r)]
    root = tempfile.mkdtemp(prefix="rt-hub-ds-")
    files: dict[str, list[str]] = {}
    extra: list[dict] = []
    pods = pd.DataFrame([pod_record(r) for r in rows])
    files["pods"] = write_split_files(pods, root, "pods")
    files["features"] = write_split_files(pd.DataFrame([features_record(r) for r in rows]), root, "features")
    cf = pd.DataFrame(counterfactual_rows(rows))
    files["counterfactual"] = write_split_files(cf, root, "counterfactual", by_platform=False)

    picks: dict[int, dict[str, dict[str, tuple]]] = defaultdict(dict)
    os.makedirs(os.path.join(root, "approaches"), exist_ok=True)
    for d, seed in zip(arm_dirs, arm_seeds):
        _local, preds, meta = await _arm(d)
        picks[seed].update(_picks_of(preds))
        with open(os.path.join(root, "approaches", f"seed{seed}-{meta.get('arm', 'arm')}.json"), "w") as f:
            json.dump(meta, f, indent=2, default=float)
    by_cal = {scoring.DEFAULT_CALIBRATION: picks}
    if decode is not None:
        dec = await decode.download()
        jp = pd.read_parquet(os.path.join(dec, "picks.parquet"))
        by_cal = {cal: {seed: dict(v) for seed, v in picks.items()} for cal in CALIBRATIONS}
        for (cal, seed, approach), part in jp.groupby(["calibration", "seed", "approach"]):
            by_cal[cal].setdefault(int(seed), {})[approach] = {
                rid: (int(m), int(c), int(g)) for rid, m, c, g in
                part[["run_id", "mem_idx", "cpu_idx", "gpu_idx"]].itertuples(index=False)}
        _copy_tree(dec, os.path.join(root, "decode"))
    eval_rows = [r for r in rows if r["split"] in ("val", "test", "ood")]
    preds = pd.concat([predictions_table(eval_rows, p, cal) for cal, p in by_cal.items()], ignore_index=True)
    files["predictions"] = write_split_files(preds, root, "predictions", by_platform=False)
    board = leaderboard_table(preds)
    os.makedirs(os.path.join(root, "data", "leaderboard"), exist_ok=True)
    board.to_parquet(os.path.join(root, "data", "leaderboard", "results-00000-of-00001.parquet"), index=False)

    n_probs = 0
    if probs:
        seeds = list(probs_seeds or range(1, len(probs) + 1))
        written = []
        for i, (f, seed) in enumerate(zip(probs, seeds)):
            df = probs_records(pd.read_parquet(await f.download()), seed)
            n_probs += len(df)
            for split, part in df.groupby("split"):
                d = os.path.join(root, "data", "probs")
                os.makedirs(d, exist_ok=True)
                path = os.path.join(d, f"{split}-{i:05d}-of-{len(probs):05d}.parquet")
                part.reset_index(drop=True).to_parquet(path, index=False, row_group_size=2000)
                written.append(os.path.relpath(path, root))
            del df
        files["probs"] = written
    if sim2real is not None:
        src = await sim2real.download()
        for config, csv in SIM2REAL.items():
            df = sim2real_table(pd.read_csv(os.path.join(src, csv)))
            d = os.path.join(root, "data", config)
            os.makedirs(d, exist_ok=True)
            df.to_parquet(os.path.join(d, "probe-00000-of-00001.parquet"), index=False)
            extra.append({"config_name": config, "data_files": [{"split": "probe", "path": f"data/{config}/probe-*.parquet"}]})
        for name in os.listdir(src):
            if not name.endswith(".csv"):
                _copy_tree_file(os.path.join(src, name), os.path.join(root, "sim2real", name))
    k8s3_stats = None
    if k8s3 is not None:
        src = await k8s3.download()
        _copy_tree(src, root)
        with open(os.path.join(src, "k8s3", "stats.json")) as f:
            k8s3_stats = json.load(f)
        extra += k8s3_stats["configs"]

    fam = pods["source"] + ":" + pods["family"]  # duckdb_sql is a family in two corpora
    unseen = sorted(fam[pods["unseen_family"]].unique())
    stats = {"release": release, "pods": len(pods), "runs": int((pods["platform"] == "flyte").sum()),
             "families": int(fam.nunique()),
             "unseen_families": [f"{f.split(':')[1]} ({f.split(':')[0]})" for f in unseen],
             "by_split": {f"{p}/{s}": int(n) for (p, s), n in pods.groupby(["platform", "split"]).size().items()},
             "counterfactual_pods": len(cf), "prediction_rows": len(preds), "seeds": sorted(picks),
             "calibrations": sorted(by_cal), "probs_rows": n_probs, "sim2real": sim2real is not None,
             "k8s3": k8s3_stats, "files": files, "extra_configs": extra}
    with open(os.path.join(root, "README.md"), "w") as f:
        f.write(hub_cards.dataset_card(stats, board))
    with open(os.path.join(root, "release.json"), "w") as f:
        json.dump(stats, f, indent=2)
    return await flyte.io.Dir.from_local(root)


def _copy_tree_file(src: str, dst: str) -> None:
    import shutil

    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy(src, dst)


def _metrics(rows: list[dict], preds: pd.DataFrame, variants: tuple[str, ...]) -> dict:
    """Regret against the cheapest request, by variant, split and pod type."""
    by_id = {r["run_id"]: r for r in rows}
    out: dict = {}
    for v, part in preds[preds["variant"].isin(variants)].groupby("variant"):
        acc: dict = defaultdict(list)
        for rid, m, c, g in part[["run_id", "mem_idx", "cpu_idx", "gpu_idx"]].itertuples(index=False):
            r = by_id.get(rid)
            if r is None or r["split"] not in ("test", "ood", "ood3"):
                continue
            acc[(HUB_SPLITS[r["split"]], PLATFORM_DIR[dataset.platform_of(r)])].append(
                scoring.cost(r, int(m), int(c), int(g)).cost / max(scoring.min_cost(r), 1e-12) - 1.0)
        out[v] = {f"{s}/{p}": {"regret": float(np.mean(x)), "n": len(x)} for (s, p), x in sorted(acc.items())}
    return out


#: on demand: the refit runs ~1 h, and spot reclaimed it twice in a row (rt-hub-k8s-2-stage-5)
@hub_env.task(cache="auto", report=False, timeout=flyte.Timeout(max_runtime=3 * 3600), interruptible=False)
async def stage_trees(corpus: flyte.io.File, published: flyte.io.Dir, release: str) -> flyte.io.Dir:
    """The trees repo: ``gbt-dist`` refit on the same rows (it is deterministic),
    saved with skops, and checked request-for-request against the published arm."""
    import skops.io

    rows = await read_rows(corpus)
    splits = dataset.by_split(rows)
    fit, predict = all_arms.ARMS["gbt-dist"]
    state = fit(splits["train"], splits["val"])
    eval_rows = [r for s in ("val", "test", "ood") for r in splits[s]]
    refit = predict(state, eval_rows)
    _local, preds, meta = await _arm(published)
    pub = _picks_of(preds)["gbt-dist"]
    same = sum(tuple(int(refit[k][x]) for x in ("mem_idx", "cpu_idx", "gpu_idx")) == pub.get(k) for k in refit)
    root = tempfile.mkdtemp(prefix="rt-hub-trees-")
    skops.io.dump({k: state[k] for k in ("clf", "mem", "cpu", "gpu")}, os.path.join(root, "model.skops"))
    cfg = {"release": release, "approach": "gbt-dist", "levels": list(state["levels"]),
           "gpu_threshold": float(state["threshold"]), "features": features.feature_names(),
           "targets": {"mem": "log2(memory need, MiB)", "cpu": "log2(busiest-15 s cores, floor 0.05)",
                       "gpu": "log2(peak GPU memory, GiB, floor 0.1)"},
           "options": {k: list(o) for k, o in zip(prompting.KEYS, prompting.OPTIONS)},
           "n_train": len(splits["train"]), "refit_matches_published": same / max(1, len(refit))}
    with open(os.path.join(root, "rightsize_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    metrics = _metrics(eval_rows, preds, ("gbt-dist",))
    with open(os.path.join(root, "README.md"), "w") as f:
        f.write(hub_cards.trees_card(cfg, metrics))
    if same != len(refit):
        print(f"WARNING: the refit matches {same}/{len(refit)} published requests")
    return await flyte.io.Dir.from_local(root)


@hub_model_env.task(cache="auto", report=False, timeout=flyte.Timeout(max_runtime=3 * 3600))
async def stage_pointer(corpus: flyte.io.File, arm_dir: flyte.io.Dir, release: str, seed: int,
                        verify_n: int = 6, tables: flyte.io.File | None = None, fold: int = -1,
                        heldout: list[str] | None = None) -> flyte.io.Dir:
    """A decision-model repo: the LoRA adapter, the pointer heads as safetensors,
    the calibration, the standalone inference file, and the card. The inference
    file is run on ``verify_n`` validation prompts and compared with the arm's
    own requests under the read-out validation chose (on CPU in fp32, so a near-tie may flip).

    ``tables`` (an npz with ``tc|<cal>`` / ``tg|<cal>``: ``stage_decode``'s, or a k8s-3 fold's
    ``k8s3_g9`` output) adds the joint-emp read-out: the tables ship as ``joint_tables.safetensors``
    and the read-out competes on validation. ``fold`` >= 0 marks a k8s-3 fold model: its arm dir
    (``k8s3_finalize``) holds no adapter, so the adapter is read from ``meta["model_dir"]``, and
    ``corpus`` is that fold's joined corpus."""
    import shutil

    import torch
    from safetensors.torch import save_file

    local, preds, meta = await _arm(arm_dir)
    arm = meta["arm"]
    root = tempfile.mkdtemp(prefix="rt-hub-model-")
    src = os.path.join(local, "model")
    if not os.path.isdir(src):
        src = os.path.join(await flyte.io.Dir.from_existing_remote(meta["model_dir"]).download(), "model")
    for name in os.listdir(src):
        if name.startswith("adapter_"):
            shutil.copy(os.path.join(src, name), root)
    state = torch.load(os.path.join(src, "decision_head.pt"), map_location="cpu")
    save_file({k: v.contiguous() for k, v in state.items()}, os.path.join(root, hub_pointer.HEAD_FILE))
    shutil.copy(hub_pointer.__file__, os.path.join(root, "rightsize_pointer.py"))
    c = meta["config"]
    cfg = {"release": release, "approach": arm, "seed": seed, "base_model": c["model_name"], "max_len": c["max_len"],
           "head_dim": 256, "keys": list(prompting.KEYS), "options": [list(o) for o in prompting.OPTIONS],
           "temperatures": [float(t) for t in meta["temperatures"]], "gpu_threshold": float(meta["gpu_threshold"]),
           "train_platforms": meta.get("train_platforms", "all"), "n_train": meta.get("n_train"),
           "base_arm": meta.get("base_arm"), "rl": meta.get("rl"), "lora": {"r": c.get("lora_r"), "alpha": c.get("lora_alpha")}}
    if fold >= 0:
        cfg.update(fold=fold, heldout_families=list(heldout or []))
    # ship the decoder (round 25, F-10): the read-out validation chose, and what decoding needs
    rows = await read_rows(corpus)
    by_id = {r["run_id"]: r for r in rows}
    all_picks = _picks_of(preds)
    if tables is not None:
        with np.load(await tables.download(), allow_pickle=False) as z:
            tab = {k: z[k] for k in z.files if k.startswith(("tc|", "tg|"))}
        save_file({f"{k[:2]}.{k[3:]}": torch.from_numpy(np.ascontiguousarray(v, dtype=np.float64))
                   for k, v in tab.items()}, os.path.join(root, hub_pointer.TABLES_FILE))
        got = probs_matrices(preds, arm)
        if got is not None:
            ids, P = got
            pj = joint_picks(P, tab, scoring.DEFAULT_CALIBRATION)
            all_picks[f"{arm}|joint-emp"] = {rid: tuple(int(x) for x in p) for rid, p in zip(ids, pj)}
            preds = pd.concat([preds, pd.DataFrame({"variant": f"{arm}|joint-emp", "run_id": ids, "mem_idx": pj[:, 0],
                                                    "cpu_idx": pj[:, 1], "gpu_idx": pj[:, 2]})], ignore_index=True)
        cfg["joint_tables"] = {"file": hub_pointer.TABLES_FILE,
                               "calibrations": sorted({k[3:] for k in tab}),
                               "built_from": "the training corpus's validation pods (k8s-2 synthetic tables below 3 pods)"}
    readout, val_regret = select_readout(rows, all_picks, arm)
    cfg.update(readout=readout, val_regret=val_regret, decoder=decoder_config())
    with open(os.path.join(root, hub_pointer.CONFIG_FILE), "w") as f:
        json.dump(cfg, f, indent=2)

    chosen = all_picks.get(READOUTS[readout].format(arm=arm), {})
    val_ids = sorted(rid for rid in chosen if by_id.get(rid, {}).get("split") == "val")[:: max(1, len(chosen) // 2000)]
    agree, ties, checked = 0, 0, 0
    if verify_n:
        model = hub_pointer.RightSizePointer.from_pretrained(root, device="cpu")
        if readout == "joint-emp":  # a disagreement may be an equally priced request (a tie)
            P_of = dict(zip(ids, zip(*P)))
            tc, tg = (tab[f"{k}|{scoring.DEFAULT_CALIBRATION}"] for k in ("tc", "tg"))
        for rid in val_ids[:verify_n]:
            req = model.request(prompting.messages(by_id[rid]))
            want = chosen[rid]
            got = tuple(prompting.OPTIONS[a].index(req[k]) for a, k in enumerate(prompting.KEYS))
            agree += got == want
            if got != want and readout == "joint-emp":
                E = od.expected_ratio(*(np.asarray(p, dtype=float)[None] for p in P_of[rid]), tc, tg)[0].reshape(
                    tuple(len(o) for o in prompting.OPTIONS))
                ties += bool(abs(float(E[got]) / float(E[want]) - 1) <= hub_pointer.TIE_RTOL)
            checked += 1
    cfg_card = {**cfg, "verify": {"checked": checked, "agree": agree, "ties": ties}}
    metrics = _metrics(rows, preds, (f"{arm}|joint-emp", arm, f"{arm}-argmax"))
    with open(os.path.join(root, "README.md"), "w") as f:
        f.write(hub_cards.pointer_card(cfg_card, metrics))
    return await flyte.io.Dir.from_local(root)


#: on demand: 58 tree models over ~36k rows take about an hour, like ``stage_trees``
@hub_env.task(cache="auto", report=False, timeout=flyte.Timeout(max_runtime=4 * 3600), interruptible=False)
async def stage_residual(corpus: flyte.io.File, rs_dir: flyte.io.Dir, g9: flyte.io.File, decode: flyte.io.Dir,
                         release: str) -> flyte.io.Dir:
    """The residual-trees repo (G-9): its final model refit on the same rows as ``rt-g9-trees-2``
    (every k8s-2 training row; the fit is deterministic), saved with skops; the training rows'
    features (the novelty index); the joint-emp tables; the standalone inference file; the card.
    The inference file itself is checked against ``rt-g9-trees-2``'s stored arrays: its joint-emp
    requests on every evaluated pod, under each calibration."""
    import skops.io

    rows = [r for r in await read_rows(corpus) if dataset.usable(r)]
    _l, _p, rs_meta = await _arm(rs_dir)
    knobs = rs_meta["knobs"]
    workers = os.cpu_count() or 2
    split = np.array([r["split"] for r in rows])
    tr = np.flatnonzero(split == "train")
    evi = np.flatnonzero(np.isin(split, ("val", "test", "ood")))

    def fit() -> tuple:
        X = g8_g9.parallel(g8_g9._feat_chunk, rows, workers)
        res = np.array([g8_g9.residual_targets(r, knobs) for r in rows])
        res[np.setdiff1d(np.arange(len(rows)), tr)] = np.nan
        is_gpu = np.array([r["source"] == "gpu" for r in rows])
        pool = offline_lofo.make_pool(workers)
        try:
            st = g8_g9.fit_residual(X, res, is_gpu, tr, pool)
        finally:
            pool.shutdown()
        return X, st

    X, st = await asyncio.to_thread(fit)
    t = load_g9(await g9.download())
    if list(t["run_id"]) != [rows[i]["run_id"] for i in evi]:
        raise ValueError("rt-g9-trees-2's rows are not this corpus's evaluated rows")
    with np.load(os.path.join(await decode.download(), "tables.npz")) as z:
        tables = {k: z[k] for k in z.files}

    root = tempfile.mkdtemp(prefix="rt-hub-residual-")
    skops.io.dump({k: st[k] for k in ("clf", "mem", "cpu", "gpu")}, os.path.join(root, hub_residual.MODEL_FILE))
    np.savez_compressed(os.path.join(root, hub_residual.INDEX_FILE), X_train=X[tr])
    np.savez_compressed(os.path.join(root, hub_residual.TABLES_FILE),
                        **{f"{k[:2]}.{k[3:]}": v for k, v in tables.items()})
    import shutil

    shutil.copy(hub_residual.__file__, os.path.join(root, "rightsize_residual.py"))
    cfg = {"release": release, "approach": "g9-trees", "features": features.feature_names(),
           "levels": [float(x) for x in st["levels"]], "edges": [list(map(float, e)) for e in g8_g9.EDGES],
           "kappa": float(h2score.G9_KAPPA), "ref_quantile": float(h2score.G9_Q), "ref": float(t["ref"]),
           "knn_k": int(gating.KNN_K), "sd_floor": float(gating.SD_FLOOR), "calibrations": list(CALIBRATIONS),
           "options": {k: list(o) for k, o in zip(prompting.KEYS, prompting.OPTIONS)}, "rule_knobs": knobs,
           "n_train": int(len(tr))}
    with open(os.path.join(root, hub_residual.CONFIG_FILE), "w") as f:
        json.dump(cfg, f, indent=2, default=float)

    # the check: the shipped file, loaded from the staged folder, against rt-g9-trees-2's arrays
    model = await asyncio.to_thread(hub_residual.RightSizeResidual.from_pretrained, root)
    Q, pg = g8_g9.predict_residual(st, X[evi])
    check = {"max_abs_q": float(max(np.abs(Q[a] - t[f"Q{a}"]).max() for a in range(3))),
             "max_abs_p_gpu": float(np.abs(pg - t["p_gpu"]).max()),
             "max_abs_knn": float(np.abs(model.knn_distance(X[evi]) - t["knn"]).max())}
    P9 = h2score.g9_probs(t)
    want_by_cal = {}
    for cal in CALIBRATIONS:
        want = joint_picks(P9, tables, cal)
        got = model.request(X[evi], t["rule_l2"], t["rule_gpu"], cal)
        check[f"picks_match|{cal}"] = float((got == want).all(1).mean())
        want_by_cal[cal] = want
    cfg["check"] = check
    with open(os.path.join(root, hub_residual.CONFIG_FILE), "w") as f:
        json.dump(cfg, f, indent=2, default=float)
    ev_rows = [rows[i] for i in evi]
    w = want_by_cal[scoring.DEFAULT_CALIBRATION]
    preds = pd.DataFrame({"variant": "g9-trees", "run_id": [r["run_id"] for r in ev_rows],
                          "mem_idx": w[:, 0], "cpu_idx": w[:, 1], "gpu_idx": w[:, 2]})
    metrics = _metrics(ev_rows, preds, ("g9-trees",))
    with open(os.path.join(root, "README.md"), "w") as f:
        f.write(hub_cards.residual_card(cfg, metrics))
    print(json.dumps(check))
    return await flyte.io.Dir.from_local(root)


def _copy_model_files(src: str, root: str, skip: tuple[str, ...] = ("fit.json", "picks.npz")) -> None:
    import shutil

    for name in os.listdir(src):
        if name not in skip and os.path.isfile(os.path.join(src, name)):
            shutil.copy(os.path.join(src, name), root)


@hub_env.task(cache="auto", report=False)
async def stage_fold_trees(model: flyte.io.Dir, corpus: flyte.io.File, published: flyte.io.Dir,
                           release: str) -> flyte.io.Dir:
    """A k8s-3 fold's trees repo (branch ``k8s3-fold-<k>`` of the trees repo) from its
    ``rt3-trees-fold<k>`` artifact (``bench_k8s3.fold_models.fit_fold_trees``: the refit, already
    checked against ``rt3-train-2``); its results are that fold's published ``gbt-dist`` requests."""
    src = await model.download()
    with open(os.path.join(src, "fit.json")) as f:
        cfg = {"release": release, **json.load(f)}
    root = tempfile.mkdtemp(prefix="rt-hub-trees-fold-")
    _copy_model_files(src, root)
    with open(os.path.join(root, "rightsize_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    _l, preds, _m = await _arm(published)
    metrics = _metrics(await read_rows(corpus), preds, ("gbt-dist",))
    with open(os.path.join(root, "README.md"), "w") as f:
        f.write(hub_cards.trees_card(cfg, metrics))
    return await flyte.io.Dir.from_local(root)


@hub_env.task(cache="auto", report=False)
async def stage_fold_residual(model: flyte.io.Dir, corpus: flyte.io.File, release: str) -> flyte.io.Dir:
    """A k8s-3 fold's residual-trees repo (branch ``k8s3-fold-<k>``) from its ``rt3-g9-fold<k>``
    artifact (``bench_k8s3.fold_models.fit_fold_g9``: model, kNN index, joint-emp tables, config,
    and the shipped file's requests, already checked against ``rt3-train-2``)."""
    import shutil

    src = await model.download()
    with open(os.path.join(src, "fit.json")) as f:
        fit = json.load(f)
    root = tempfile.mkdtemp(prefix="rt-hub-residual-fold-")
    _copy_model_files(src, root, skip=("fit.json", "picks.npz", hub_residual.CONFIG_FILE))
    shutil.copy(hub_residual.__file__, os.path.join(root, "rightsize_residual.py"))
    cfg = {"release": release, **fit}
    with open(os.path.join(root, hub_residual.CONFIG_FILE), "w") as f:
        json.dump(cfg, f, indent=2, default=float)
    with np.load(os.path.join(src, "picks.npz"), allow_pickle=False) as z:
        ids, w = list(z["run_id"]), z[f"picks|{scoring.DEFAULT_CALIBRATION}"]
    preds = pd.DataFrame({"variant": "g9-trees", "run_id": ids, "mem_idx": w[:, 0], "cpu_idx": w[:, 1],
                          "gpu_idx": w[:, 2]})
    metrics = _metrics(await read_rows(corpus), preds, ("g9-trees",))
    with open(os.path.join(root, "README.md"), "w") as f:
        f.write(hub_cards.residual_card(cfg, metrics))
    return await flyte.io.Dir.from_local(root)


@hub_env.task(cache="auto", report=False, timeout=flyte.Timeout(max_runtime=4 * 3600), interruptible=False)
async def stage_k8s3(runs: flyte.io.File, measured: flyte.io.File, corpus: flyte.io.File, report: flyte.io.File,
                     arm_dirs: list[flyte.io.Dir], arm_folds: list[int]) -> flyte.io.Dir:
    """The k8s-3 addendum's dataset configs, as a folder ``stage_dataset`` merges into the dataset:
    the generated runs and their measurements (``rt3-runs``, ``rt3-measured``), the pods in the
    k8s-2 layout plus k8s-3's columns (``rt3-corpus``), their v3 features, every fold's arm requests
    (``rt3-train-2``), and the pooled report's leaderboards and pre-registered tests."""
    root = tempfile.mkdtemp(prefix="rt-hub-k8s3-")
    files: dict[str, list[str]] = {}
    for name, f in (("k8s3_runs", runs), ("k8s3_measured", measured)):
        df = pd.read_parquet(await f.download())
        df["split"] = df["split"].map(lambda x: HUB_SPLITS.get(x, x))
        files[name] = write_split_files(df, root, name, by_platform=False)
        del df
    rows = [r for r in await read_rows(corpus) if dataset.usable(r)]
    pods = pd.DataFrame([k8s3_pod_record(r) for r in rows])
    files["k8s3_pods"] = write_split_files(pods, root, "k8s3_pods")
    files["k8s3_features"] = write_split_files(pd.DataFrame([k8s3_features_record(r) for r in rows]), root,
                                               "k8s3_features")
    tabs = []
    for d, fold in zip(arm_dirs, arm_folds):
        _local, p, meta = await _arm(d)
        p = p.drop(columns=[c for c in ("raw",) if c in p.columns])
        p.insert(0, "fold", fold)
        p.insert(1, "arm", meta.get("arm", ""))
        p["split"] = p["split"].map(lambda x: HUB_SPLITS.get(x, x))
        tabs.append(p.rename(columns={"variant": "approach"}))
    preds = pd.concat(tabs, ignore_index=True)
    files["k8s3_predictions"] = write_split_files(preds, root, "k8s3_predictions", by_platform=False)
    with open(await report.download()) as f:
        full = json.load(f)
    rep_ = full.get("report", full)
    for name, df in (("k8s3_leaderboard", k8s3_leaderboard(rep_)), ("k8s3_tests", k8s3_tests(rep_))):
        os.makedirs(os.path.join(root, "data", name), exist_ok=True)
        df.to_parquet(os.path.join(root, "data", name, "results-00000-of-00001.parquet"), index=False)
    os.makedirs(os.path.join(root, "k8s3"), exist_ok=True)
    with open(os.path.join(root, "k8s3", "rt3-train-2.json"), "w") as f:
        json.dump(full, f)

    def configs(name: str, platforms: bool = False) -> list[dict]:
        out = [{"config_name": name, "data_files": hub_cards.split_files(files[name], name, "*" if platforms else "")}]
        return out

    cfgs = configs("k8s3_pods", True) + configs("k8s3_features", True) + configs("k8s3_runs") + \
        configs("k8s3_measured") + configs("k8s3_predictions") + [
        {"config_name": n, "data_files": [{"split": "results", "path": f"data/{n}/results-*.parquet"}]}
        for n in ("k8s3_leaderboard", "k8s3_tests")]
    fam = pods["source"] + ":" + pods["family"]
    stats = {"pods": len(pods), "runs": int((pods["platform"] == "flyte").sum()), "families": int(fam.nunique()),
             "folds": {str(k): sorted(v) for k, v in (rep_.get("heldout_families") or {}).items()},
             "by_split": {f"{p}/{s}": int(n) for (p, s), n in pods.groupby(["platform", "split"]).size().items()},
             "prediction_rows": len(preds), "primary": [t for t in (rep_.get("primary") or {}).get("ordered", [])],
             "configs": cfgs, "files": files}
    with open(os.path.join(root, "k8s3", "stats.json"), "w") as f:
        json.dump(stats, f, indent=2, default=float)
    return await flyte.io.Dir.from_local(root)


@hub_env.task(cache="auto", report=False, timeout=flyte.Timeout(max_runtime=2 * 3600))
async def stage_private(runs: flyte.io.File, measured: flyte.io.File, corpus: flyte.io.File,
                        score: flyte.io.File) -> flyte.io.Dir:
    """The H-2 private holdout's repo (always pushed private): its runs, measurements and pods
    exactly as ``rt-private-*`` holds them, the aggregate score, and a card that says why it is private."""
    root = tempfile.mkdtemp(prefix="rt-hub-private-")
    counts = {}
    fams: set = set()
    for name, f in (("runs", runs), ("measured", measured), ("pods", corpus)):
        df = pd.read_parquet(await f.download())
        d = os.path.join(root, "data", name)
        os.makedirs(d, exist_ok=True)
        df.to_parquet(os.path.join(d, "private-00000-of-00001.parquet"), index=False, row_group_size=2000)
        counts[name] = len(df)
        if "family" in df.columns:
            fams |= set(df["family"].dropna().astype(str))
    import shutil

    shutil.copy(await score.download(), os.path.join(root, "score.json"))
    stats = {"counts": counts, "families": sorted(fams), "repo": PRIVATE_REPO}
    with open(os.path.join(root, "README.md"), "w") as f:
        f.write(hub_cards.private_card(stats))
    return await flyte.io.Dir.from_local(root)


# ── pushing ─────────────────────────────────────────────────────────────


@hub_push_env.task(report=False, retries=2, timeout=flyte.Timeout(max_runtime=2 * 3600))
async def push(staged: flyte.io.Dir, repo_id: str, repo_type: str, revision: str = "main", private: bool = True,
               message: str = "", tag: str = "") -> str:
    """Upload a staged repo. Creates the repo (private by default) and the branch
    if needed, and replaces the files a previous push of the same layout wrote.
    ``tag`` (the release, e.g. ``k8s-2``) marks the commit, so a later release
    can move ``main`` while this one stays loadable with ``revision="k8s-2"``."""
    from huggingface_hub import HfApi

    local = await staged.download()
    api = HfApi()
    api.create_repo(repo_id, repo_type=repo_type, private=private, exist_ok=True)
    if revision != "main":
        api.create_branch(repo_id, repo_type=repo_type, branch=revision, exist_ok=True)
    info = api.upload_folder(repo_id=repo_id, repo_type=repo_type, folder_path=local, revision=revision,
                             commit_message=message or f"RightSize Bench {revision}",
                             delete_patterns=["data/**", "approaches/**"] if repo_type == "dataset" else None)
    if tag:
        name = tag if revision == "main" else f"{tag}-{revision}"
        api.create_tag(repo_id, repo_type=repo_type, tag=name, revision=info.oid, exist_ok=True)
    return str(info.commit_url)


def find_collection(collections, title: str):
    """The collection called ``title`` (case-insensitive), or None."""
    return next((c for c in collections if c.title.strip().lower() == title.strip().lower()), None)


@hub_push_env.task(report=False, retries=2)
async def make_collection(items: list[str], private: bool = True) -> str:
    """The collection titled ``COLLECTION_TITLE``: the dataset first, then the models. ``items`` are
    ``<type>:<repo_id>``.

    An existing collection is found by title (``create_collection(exists_ok=True)`` matches the slug made from
    the *original* title, so a renamed collection would be duplicated). A public release makes it public; a
    private push never makes a public collection private."""
    from huggingface_hub import HfApi

    api = HfApi()
    col = find_collection(api.list_collections(owner=ORG, limit=100), COLLECTION_TITLE)
    if col is None:
        col = api.create_collection(title=COLLECTION_TITLE, namespace=ORG, private=private,
                                    description=hub_cards.COLLECTION_DESCRIPTION)
    elif col.private and not private:
        api.update_collection_metadata(col.slug, private=False)
    for it in items:
        kind, repo = it.split(":", 1)
        api.add_collection_item(col.slug, item_id=repo, item_type=kind, note=hub_cards.collection_note(repo),
                                exists_ok=True)
    return f"https://huggingface.co/collections/{col.slug}"


# ── the release ─────────────────────────────────────────────────────────


@hub_release_env.task(report=False)
async def release(corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir], arm_seeds: list[int], release: str = "k8s-2",
                  push_to_hub: bool = False, private: bool = True, ablations: bool = True,
                  g9: flyte.io.File | None = None, probs: list[flyte.io.File] | None = None,
                  probs_seeds: list[int] | None = None, sim2real: flyte.io.Dir | None = None,
                  k8s3_files: list[flyte.io.File] | None = None, k8s3_arm_dirs: list[flyte.io.Dir] | None = None,
                  k8s3_arm_folds: list[int] | None = None, k8s3_fold_corpora: list[flyte.io.File] | None = None,
                  k8s3_fold_tables: list[flyte.io.File] | None = None, k8s3_heldout: str = "{}",
                  private_files: list[flyte.io.File] | None = None,
                  k8s3_tree_models: list[flyte.io.Dir] | None = None,
                  k8s3_g9_models: list[flyte.io.Dir] | None = None) -> str:
    """Stage every repo of a release, and push them when ``push_to_hub``.

    ``arm_dirs`` are every ``fit_all_arm``, ``rl_all_policy``, ``pool_all_arms``
    and ``gate_all_arms`` output of the release's trainings; ``arm_seeds`` gives
    each one's seed. Seed 1 goes to each model repo's ``main``; other seeds to
    branch ``seed-<k>``. Returns a JSON summary: staged paths and, when pushed, commit URLs.

    Release k8s-3's extra inputs (each optional; hub_release.py resolves them):

    - ``g9``: ``rt-g9-trees-2``'s arrays. Adds the joint-emp read-outs, G-9, both calibrations
      (``stage_decode``), joint-emp tables in every decision repo, and the residual-trees repo.
    - ``probs`` / ``probs_seeds``: ``rt-paper-probs-k2s*``, the dataset's ``probs`` config.
    - ``sim2real``: the committed probe folder, the dataset's ``sim2real_*`` configs.
    - ``k8s3_files``: ``rt3-runs``, ``rt3-measured``, ``rt3-corpus`` and the ``rt3-train-2`` report;
      ``k8s3_arm_dirs`` / ``k8s3_arm_folds``: every fold arm; ``k8s3_fold_corpora`` and
      ``k8s3_fold_tables`` (each fold's ``k8s3_g9`` npz) by fold; ``k8s3_heldout``: JSON fold -> families.
      Adds the k8s-3 dataset configs and the fold models (branch ``k8s3-fold-<k>``).
    - ``private_files``: ``rt-private-runs``, ``-measured``, ``-corpus``, ``-score``. Adds the
      holdout repo, which is pushed private whatever ``private`` says and kept out of the collection.
    - ``k8s3_tree_models`` / ``k8s3_g9_models``: the ``rt3-trees-fold<k>`` / ``rt3-g9-fold<k>`` artifacts
      (``bench_k8s3.fold_models``), by fold. Adds branch ``k8s3-fold-<k>`` of the trees and
      residual-trees repos (needs ``k8s3_arm_dirs`` and ``k8s3_fold_corpora``)."""
    metas = await asyncio.gather(*(_arm(d) for d in arm_dirs))
    by_arm = {(meta.get("arm"), seed): d for d, seed, (_l, _p, meta) in zip(arm_dirs, arm_seeds, metas)}
    # stage_decode runs alongside everything that does not need it (trees, k8s-3, the holdout)
    decode_fut = asyncio.ensure_future(stage_decode(corpus, arm_dirs, arm_seeds, g9)) if g9 is not None else None
    k8s3_fut = None
    k8s3_arms = list(zip(k8s3_arm_dirs or [], k8s3_arm_folds or []))
    if k8s3_files:
        runs3, measured3, corpus3, report3 = k8s3_files
        k8s3_fut = asyncio.ensure_future(stage_k8s3(runs3, measured3, corpus3, report3, [d for d, _ in k8s3_arms],
                                                    [f for _, f in k8s3_arms]))

    async def decoded() -> tuple[flyte.io.Dir | None, flyte.io.File | None]:
        if decode_fut is None:
            return None, None
        d = await decode_fut
        return d, flyte.io.File.from_existing_remote(f"{d.path.rstrip('/')}/tables.npz")

    async def dataset_job() -> flyte.io.Dir:
        d, _t = await decoded()
        return await stage_dataset(corpus, arm_dirs, arm_seeds, release, d, probs, probs_seeds, sim2real,
                                   await k8s3_fut if k8s3_fut is not None else None)

    async def residual_job(rs_dir: flyte.io.Dir) -> flyte.io.Dir:
        d, _t = await decoded()
        return await stage_residual(corpus, rs_dir, g9, d, release)

    async def pointer_job(arm_dir: flyte.io.Dir, seed: int) -> flyte.io.Dir:
        _d, t = await decoded()
        return await stage_pointer(corpus, arm_dir, release, seed, tables=t)

    jobs: dict[str, tuple] = {"dataset": ("dataset", DATASET_REPO, "main", dataset_job())}
    if ("gbt-dist", 1) in by_arm:
        jobs["trees"] = ("model", MODEL_REPOS["gbt-dist"], "main", stage_trees(corpus, by_arm[("gbt-dist", 1)], release))
    if decode_fut is not None and ("rules-sized", 1) in by_arm:
        jobs["residual"] = ("model", RESIDUAL_REPO, "main", residual_job(by_arm[("rules-sized", 1)]))
    for arm, repo in MODEL_REPOS.items():
        if arm == "gbt-dist" or (not ablations and arm in ("jev-pointer-k8s", "jev-pointer-flyte")):
            continue
        for seed in sorted({s for a, s in by_arm if a == arm}):
            rev = "main" if seed == 1 else f"seed-{seed}"
            jobs[f"{arm}@{rev}"] = ("model", repo, rev, pointer_job(by_arm[(arm, seed)], seed))
    heldout = json.loads(k8s3_heldout or "{}")
    k3metas = await asyncio.gather(*(_arm(d) for d, _ in k8s3_arms))
    for (d, fold), (_l, _p, meta) in zip(k8s3_arms, k3metas):
        arm = meta.get("arm")
        if arm in ("jev-pointer", "rl-pointer") and k8s3_fold_corpora:
            rev = f"k8s3-fold-{fold}"
            jobs[f"{arm}@{rev}"] = ("model", MODEL_REPOS[arm], rev, stage_pointer(
                k8s3_fold_corpora[fold], d, release, 1, tables=(k8s3_fold_tables or [None] * 3)[fold], fold=fold,
                heldout=heldout.get(str(fold), [])))
    gbt3 = {fold: d for (d, fold), (_l, _p, meta) in zip(k8s3_arms, k3metas) if meta.get("arm") == "gbt-dist"}
    for fold, m in enumerate(k8s3_tree_models or []):
        rev = f"k8s3-fold-{fold}"
        jobs[f"trees@{rev}"] = ("model", MODEL_REPOS["gbt-dist"], rev,
                                stage_fold_trees(m, k8s3_fold_corpora[fold], gbt3[fold], release))
    for fold, m in enumerate(k8s3_g9_models or []):
        rev = f"k8s3-fold-{fold}"
        jobs[f"residual@{rev}"] = ("model", RESIDUAL_REPO, rev, stage_fold_residual(m, k8s3_fold_corpora[fold], release))
    if private_files:
        jobs["private"] = ("dataset", PRIVATE_REPO, "main", stage_private(*private_files))
    staged = dict(zip(jobs, await asyncio.gather(*(j[3] for j in jobs.values()))))
    out = {k: {"repo": j[1], "type": j[0], "revision": j[2], "staged": staged[k].path,
               "private": repo_private(j[1], private)} for k, j in jobs.items()}
    if decode_fut is not None:
        out["decode"] = (await decode_fut).path
    if push_to_hub:
        # main before branches: a branch is cut from the repo's main
        order = sorted(jobs, key=lambda k: jobs[k][2] != "main")
        mains = [k for k in order if jobs[k][2] == "main"]
        urls = await asyncio.gather(*(push(staged[k], jobs[k][1], jobs[k][0], "main", repo_private(jobs[k][1], private),
                                           f"RightSize Bench {release}", release) for k in mains))
        rest = [k for k in order if k not in mains]
        urls += await asyncio.gather(*(push(staged[k], jobs[k][1], jobs[k][0], jobs[k][2],
                                            repo_private(jobs[k][1], private),
                                            f"RightSize Bench {release}, {jobs[k][2]}", release) for k in rest))
        for k, u in zip(mains + rest, urls):
            out[k]["commit"] = u
        out["collection"] = await make_collection(collection_items(jobs), private)
    return json.dumps(out, indent=2)


@hub_env.task(report=False)
async def peek(staged: flyte.io.Dir, files: list[str]) -> str:
    """Some of a staged repo's text files, and its file listing, inline (JSON): for reviewing a dry run from the laptop."""
    local = await staged.download()
    out = {"listing": sorted(os.path.relpath(os.path.join(d, f), local) for d, _, fs in os.walk(local) for f in fs)}
    for f in files:
        p = os.path.join(local, f)
        out[f] = open(p).read()[:200_000] if os.path.exists(p) else None
    return json.dumps(out)
