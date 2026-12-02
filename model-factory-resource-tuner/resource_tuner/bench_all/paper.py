"""Export a finished release for the paper's offline analysis (round 22).

The stations score every arm one way. A paper needs more than that: confidence
intervals that resample tasks (a run, its siblings and its K8s twin are not
independent), the pair metric split by whether the need moved, the cost
model's sensitivity to its penalties, and what left-truncation cuts from a
prompt. All of it is cheap once the laptop has every arm's request per run and
the rows' scoring columns. Those live in the cluster's object store, which the
laptop cannot read, so ``paper_export`` returns them inline: gzipped JSON,
base64.

``scoring`` runs unchanged on the exported rows (they keep every column it
reads), so the offline numbers reproduce the scorecards exactly.
"""

from __future__ import annotations

import base64
import gzip
import json
import re
from random import Random

import flyte
import flyte.io

from ..bench.common import read_rows
from ..bench.scoring import bayes_mem_index
from ..bench_cpu.scoring import decode_index as cpu_decode
from ..bench_gpu.scoring import decode_index as gpu_decode
from .k8s import SUFFIX
from . import dataset, prompting, scoring
from .envs import allbench_env

#: The columns ``scoring`` reads, and the ones the analysis groups by.
SCORE_COLS = ("run_id", "task_id", "twin_of", "split", "platform", "staging", "source", "family", "n_history",
              "need_mib", "t_peak_frac", "need_cores", "mean_cores", "cpu_series_json", "peak_gpu_gib", "sharded",
              "gpu_imbalance", "label_mem", "label_cpu", "label_gpu", "input_bytes_json", "wall_s")
#: Prompts kept whole, per (platform, source, staging), for tokenizing offline.
PROMPTS_PER_CELL = 60
#: Where a prompt's load-bearing lines are, as characters from its end (left
#: truncation keeps the end): a marker cut from a prompt is a marker the model never saw.
MARKERS = ("import boto3", "medium: Memory", "initContainers", "### This run's inputs", "### Job manifest",
           "### Earlier runs", "def ")


def _clean(v):
    if isinstance(v, float) and v != v:
        return None
    if hasattr(v, "item"):
        return v.item()
    return v


def export_rows(rows: list[dict]) -> list[dict]:
    return [{k: _clean(r.get(k)) for k in SCORE_COLS} for r in rows]


def prompt_stats(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Every evaluated prompt's length and marker offsets; a stratified sample whole."""
    stats, cells = [], {}
    for r in rows:
        msgs = prompting.messages(r)
        text = msgs[1]["content"]
        st = {"run_id": r["run_id"], "chars": len(text) + len(msgs[0]["content"]),
              "user_chars": len(text), "from_end": {}}
        for m in MARKERS:
            i = text.find(m)
            if i >= 0:
                st["from_end"][m] = len(text) - i
        stats.append(st)
        cells.setdefault((dataset.platform_of(r), r["source"], r.get("staging") or ""), []).append(r)
    sample = []
    for key in sorted(cells):
        mine = sorted(cells[key], key=lambda r: r["run_id"])
        Random(11).shuffle(mine)
        for r in mine[:PROMPTS_PER_CELL]:
            msgs = prompting.messages(r)
            sample.append({"run_id": r["run_id"], "system": msgs[0]["content"], "user": msgs[1]["content"]})
    return stats, sample


async def _arm_records(d: flyte.io.Dir) -> tuple[list[dict], dict]:
    """An arm directory's ``predictions.parquet`` rows and its ``meta.json``."""
    import os

    import pandas as pd

    local = await d.download()
    with open(os.path.join(local, "meta.json")) as f:
        meta = json.load(f)
    return pd.read_parquet(os.path.join(local, "predictions.parquet")).to_dict("records"), meta


async def _arm_tables(d: flyte.io.Dir) -> tuple[dict, dict]:
    records, meta = await _arm_records(d)
    picks: dict[str, dict] = {}
    for r in records:
        picks.setdefault(r["variant"], {})[r["run_id"]] = [int(r["mem_idx"]), int(r["cpu_idx"]), int(r["gpu_idx"]),
                                                           str(r.get("raw") or "")]
    return picks, meta


# ── round 25 (O-0): every decoded variant's per-pod distributions ────────

#: The ``probs`` part's columns: one row per (variant, run_id). ``probs`` is the arm's
#: JSON ``[P(mem), P(cpu), P(gpu incl. none)]`` (5 decimals, post-temperature); ``cost``
#: is the request's simulated cost (penalties included), ``label_cost`` the label
#: request's (the stations' regret denominator) and ``min_cost`` the cheapest request's
#: (the paper's, round 24).
PROBS_COLS = ("variant", "run_id", "split", "platform", "source", "family", "staging", "mem_idx", "cpu_idx",
              "gpu_idx", "cost", "attempts", "label_cost", "min_cost", "threshold", "probs")


def variant_threshold(variant: str, meta: dict) -> float | None:
    """The no-GPU threshold a decoded variant was decoded with, from its arm's meta:
    a gate adapter's or a pool's own knob, a decision model's ``gpu_threshold``, or
    the trees' fitted ``threshold``. None when the meta does not say."""
    own = meta.get(variant)
    if isinstance(own, dict) and "gpu_threshold" in own:  # gate_all_arms: the adapters
        return float(own["gpu_threshold"])
    kn = meta.get("knobs")
    if isinstance(kn, dict) and isinstance(kn.get(variant), dict) and "gpu_threshold" in kn[variant]:  # pools
        return float(kn[variant]["gpu_threshold"])
    if "gpu_threshold" in meta:  # decision models, RL
        return float(meta["gpu_threshold"])
    if isinstance(kn, dict) and "threshold" in kn:  # trees (``knobs(state)``)
        return float(kn["threshold"])
    return None


def decode_probs(probs_json: str, threshold: float) -> tuple[int, int, int]:
    """A stored distribution decoded the stations' way (``stations._decode``)."""
    pm, pc, pg = json.loads(probs_json)
    return scoring.decode((pm, pc, pg), threshold, cpu_decode, bayes_mem_index, gpu_decode)


def probs_table(rows: list[dict], arms: list[tuple[list[dict], dict]], min_cost: bool = True) -> list[dict]:
    """One row per (decoded variant, evaluated run): the variants whose predictions
    carry ``probs`` (argmax, rules, gates and the hosted arm carry none). The first
    arm to report a (variant, run_id) wins."""
    by_id = {r["run_id"]: r for r in rows}
    out, seen, thresholds = [], set(), {}
    for records, meta in arms:
        for p in records:
            rid, v = p["run_id"], p["variant"]
            if not p.get("probs") or rid not in by_id or (v, rid) in seen:
                continue
            seen.add((v, rid))
            if v not in thresholds:
                thresholds[v] = variant_threshold(v, meta)
            r = by_id[rid]
            m, c, g = int(p["mem_idx"]), int(p["cpu_idx"]), int(p["gpu_idx"])
            o = scoring.cost(r, m, c, g)
            out.append({"variant": v, "run_id": rid, "split": r["split"], "platform": dataset.platform_of(r),
                        "source": r["source"], "family": r.get("family"), "staging": r.get("staging") or "",
                        "mem_idx": m, "cpu_idx": c, "gpu_idx": g, "cost": float(o.cost), "attempts": int(o.attempts),
                        "label_cost": float(scoring.oracle_cost(r)),
                        "min_cost": float(scoring.min_cost(r)) if min_cost else None,
                        "threshold": thresholds[v], "probs": p["probs"]})
    return out


def probs_summary(table: list[dict], rows: list[dict], n_spot: int = 5, seed: int = 0) -> dict:
    """O-0's acceptance: per variant, rows per split against the evaluated rows'
    (``expected``), and the stored pick re-decoded from the stored ``probs`` (all
    rows, as a match rate, and ``n_spot`` random rows in full)."""
    expected: dict[str, int] = {}
    for r in rows:
        expected[r["split"]] = expected.get(r["split"], 0) + 1
    counts: dict[str, dict[str, int]] = {}
    match: dict[str, list[int]] = {}
    for t in table:
        c = counts.setdefault(t["variant"], {})
        c[t["split"]] = c.get(t["split"], 0) + 1
        if t["threshold"] is not None:
            mm = match.setdefault(t["variant"], [0, 0])
            mm[0] += decode_probs(t["probs"], t["threshold"]) == (t["mem_idx"], t["cpu_idx"], t["gpu_idx"])
            mm[1] += 1
    spot = []
    pool = [t for t in table if t["threshold"] is not None]
    for t in Random(seed).sample(pool, min(n_spot, len(pool))):
        spot.append({"variant": t["variant"], "run_id": t["run_id"], "threshold": t["threshold"],
                     "stored": [t["mem_idx"], t["cpu_idx"], t["gpu_idx"]],
                     "decoded": list(decode_probs(t["probs"], t["threshold"]))})
    return {"expected": expected, "counts": counts,
            "count_mismatch": sorted(v for v, c in counts.items() if c != expected),
            "decode_match": {v: m / n for v, (m, n) in match.items()},
            "no_threshold": sorted(v for v in counts if v not in match), "spot": spot}


def train_overlap(rows: list[dict], per_source: int) -> dict:
    """O-17: does ``dataset.balanced(train, per_source)`` draw the same workloads for
    the Flyte rows and their K8s twins? Per source: usable train rows and drawn
    rows per platform, the share of drawn Job rows whose Flyte twin is also drawn
    (by task and by run), whether the two draws are the same permutation, and the
    distinct workloads both platforms' rows add over the Job rows alone."""
    train = [r for r in rows if dataset.usable(r) and r["split"] == "train"]
    drawn = dataset.balanced(train, per_source)
    out: dict = {"per_source": per_source, "n_drawn": len(drawn), "sources": {}}
    for s in dataset.SOURCES:
        pool = {p: [r for r in train if r["source"] == s and dataset.platform_of(r) == p] for p in ("flyte", "k8s")}
        mine = {p: [r for r in drawn if r["source"] == s and dataset.platform_of(r) == p] for p in ("flyte", "k8s")}
        f_task = {r["task_id"] for r in mine["flyte"]}
        k_task = {r["task_id"].removesuffix(SUFFIX) for r in mine["k8s"]}
        f_run = {r["run_id"] for r in mine["flyte"]}
        k_run = {r["run_id"].removesuffix(SUFFIX) for r in mine["k8s"]}
        # the order ``balanced`` draws them in, per platform: the same permutation iff equal
        order = {p: [r["run_id"].removesuffix(SUFFIX) for r in
                     sorted(pool[p], key=lambda r: r["run_id"])] for p in pool}
        out["sources"][s] = {
            "train_rows": {p: len(v) for p, v in pool.items()}, "drawn": {p: len(v) for p, v in mine.items()},
            "k8s_task_in_flyte": len(k_task & f_task) / max(1, len(k_task)),
            "k8s_run_in_flyte": len(k_run & f_run) / max(1, len(k_run)),
            "flyte_run_in_k8s": len(f_run & k_run) / max(1, len(f_run)),
            "distinct_tasks": {"flyte": len(f_task), "k8s": len(k_task), "union": len(f_task | k_task)},
            "distinct_runs": {"flyte": len(f_run), "k8s": len(k_run), "union": len(f_run | k_run)},
            "same_sort_order": order["flyte"] == order["k8s"],
        }
    tot = {k: sum(v["distinct_runs"][k] for v in out["sources"].values()) for k in ("flyte", "k8s", "union")}
    out["distinct_runs"] = tot
    out["extra_workloads_vs_jobs"] = tot["union"] / max(1, tot["k8s"]) - 1.0
    return out


@allbench_env.task(report=False)
async def paper_export(corpus: flyte.io.File, arm_dirs: list[flyte.io.Dir], part: str = "picks") -> str:
    """``part``: ``rows`` (the evaluated rows' scoring columns), ``picks`` (every
    variant's request per evaluated run, metas, and the hosted arm's raw
    answers), ``prompts`` (lengths, marker offsets, a sample whole), ``probs``
    (round 25, O-0: ``probs_table`` written to a parquet in the object store,
    whose URI comes back inline with ``probs_summary``), or ``overlap-<n>``
    (round 25, O-17: ``train_overlap`` at ``n`` rows per source)."""
    all_rows = await read_rows(corpus)
    rows = [r for r in all_rows if dataset.usable(r) and r["split"] in ("val", "test", "ood")]
    if part.startswith("overlap"):
        out: object = train_overlap(all_rows, int(part.split("-")[1]) if "-" in part else 5000)
    elif part == "probs":
        import asyncio
        import os
        import tempfile

        import pandas as pd

        arms = [await _arm_records(d) for d in arm_dirs]
        table = await asyncio.to_thread(probs_table, rows, arms)
        summary = await asyncio.to_thread(probs_summary, table, rows)
        path = os.path.join(tempfile.mkdtemp(prefix="paper-probs-"), "probs.parquet")
        pd.DataFrame(table, columns=list(PROBS_COLS)).to_parquet(path, index=False, compression="zstd")
        f = await flyte.io.File.from_local(path)
        out = {"uri": f.path, "bytes": os.path.getsize(path), "n_rows": len(table), "summary": summary,
               "metas": {m.get("arm", str(i)): m for i, (_, m) in enumerate(arms)}}
    elif part == "rows":
        out = export_rows(rows)
    elif part == "prompts":
        stats, sample = prompt_stats(rows)
        out = {"stats": stats, "sample": sample}
    else:
        ids = {r["run_id"] for r in rows}
        picks, metas = {}, {}
        for d in arm_dirs:
            p, meta = await _arm_tables(d)
            for v, by_id in p.items():
                keep_raw = v.startswith("zeroshot")
                picks[v] = {rid: (x if keep_raw else x[:3]) for rid, x in by_id.items() if rid in ids}
                metas[v] = meta
        out = {"picks": picks, "metas": metas}
    return base64.b64encode(gzip.compress(json.dumps(out, default=float).encode())).decode()


@allbench_env.task(report=False)
async def paper_file(f: flyte.io.File) -> str:
    """A station's JSON output (the counterfactual's), inline: gzipped, base64."""
    path = await f.download()
    with open(path, "rb") as fh:
        return base64.b64encode(gzip.compress(fh.read())).decode()


_IMPORT = re.compile(r"^\s*(?:import|from)\s+([\w.]+)", re.M)


def code_audit(rows: list[dict]) -> dict:
    """Round 24: how much of test is code seen in training, and what each family imports.

    ``seen``: every usable test/ood Flyte run whose ``task_code`` is identical to
    some training task's (same corpus). ``families``: tasks and distinct programs
    per family and split. ``imports``: the modules each family's code imports, and
    for held-out families the ones no training family imports."""
    flyte_rows = [r for r in rows if dataset.usable(r) and dataset.platform_of(r) == "flyte"]
    train_code: dict[str, set[str]] = {}
    for r in flyte_rows:
        if r["split"] == "train":
            train_code.setdefault(r["source"], set()).add(r["task_code"])
    seen = {r["run_id"]: r["task_code"] in train_code.get(r["source"], set())
            for r in flyte_rows if r["split"] in ("val", "test", "ood")}
    fam: dict[str, dict] = {}
    imports: dict[str, set[str]] = {}
    for r in flyte_rows:
        k = f"{r['source']}:{r['family']}"
        f = fam.setdefault(k, {"split": set(), "tasks": set(), "programs": set()})
        f["split"].add(r["split"]), f["tasks"].add(r["task_id"]), f["programs"].add(r["task_code"])
        imports.setdefault(k, set()).update(_IMPORT.findall(r["task_code"]))
    train_fams = [k for k, f in fam.items() if "ood" not in f["split"]]
    train_mods = set().union(*(imports[k] for k in train_fams))
    train_top = {m.split(".")[0] for m in train_mods}
    return {
        "seen": seen,
        "families": {k: {"split": sorted(f["split"]), "tasks": len(f["tasks"]), "programs": len(f["programs"])}
                     for k, f in sorted(fam.items())},
        "imports": {k: sorted(v) for k, v in sorted(imports.items())},
        "new_modules": {k: sorted(imports[k] - train_mods) for k in fam if k not in train_fams},
        "new_packages": {k: sorted({m.split(".")[0] for m in imports[k]} - train_top) for k in fam if k not in train_fams},
    }


@allbench_env.task(report=False)
async def paper_audit(corpus: flyte.io.File) -> str:
    """``code_audit`` on a release's corpus, inline: gzipped JSON, base64."""
    rows = await read_rows(corpus)
    return base64.b64encode(gzip.compress(json.dumps(code_audit(rows)).encode())).decode()


@allbench_env.task(report=False, produces_artifacts=True)  # without it the run succeeds and publishes nothing
async def paper_publish(f: flyte.io.File, name: str, description: str = "") -> flyte.io.File:
    """Round 25: publish an export's file (``probs``) as an artifact, so later
    analyses find it by name (``flyte.remote.Artifact``) instead of by run."""
    import flyte.artifacts as artifacts

    return artifacts.new(f, artifacts.Metadata(name=name, kind="data", description=description or None))
