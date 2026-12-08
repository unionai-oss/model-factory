"""The addendum's rows: tasks -> runs -> measured -> rows in the k8s-2 format, plus the
validation read-outs (pilot gates, test-retest, campaign offset).

The conventions are k8s-2's and H-2's (``bench_private.dataset``), step for step, with the r4
changes:

1. ``generate_runs``: every active family (CPU and GPU), ``TASKS_PER_FAMILY`` tasks x
   ``RUNS_PER_TASK`` runs from two disjoint size bands, a fixed seed. Each task's split is drawn
   **within its family by program hash** (``workloads.program_hash``: the normalized AST of the
   code that runs), 70/10/20 train/val/test of the family's distinct programs, so a test task
   never repeats a training program (A-M5). The fold is *not* in the run rows: it is a property
   of the family, drawn by ``assign_folds`` and attached to the corpus rows.
2. ``measured_rows``: CPU runs through ``bench_cpu.dataset.attach_measurement`` /
   ``attach_history`` (k8s-2's CPU history protocol: cores and wall, no memory: a known
   limitation, logged), with the label ``peak_rss_mib = max(ru_maxrss, tree)``
   (``label_kind`` says which won; ``peak_rss_mib_raw`` keeps ``ru_maxrss`` for the
   pre-registered ru_maxrss-only sensitivity); GPU runs through ``bench_gpu.dataset``'s, with
   the host's tree recorded for analysis. Both replace ``inputs_desc`` with this package's
   description (the k8s-2 one does not know the new formats) *before* the history is built, so
   a run's history carries the same description its own row shows.
3. ``k8s_rows``: ``bench_all.dataset.unify_row`` (source ``cpu`` or ``gpu``), the ``EXTRA``
   columns re-attached (``unify_row`` keeps only its own), then ``with_k8s`` (the Job twins copy
   every column of their Flyte row).

Pure logic: no flyte.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import zlib
from random import Random

from ..bench_all import dataset as all_dataset
from ..bench_all import grid as all_grid
from ..bench_all import k8s
from ..bench_cpu import dataset as cpu_dataset
from ..bench_gpu import dataset as gpu_dataset
from .inputs import describe_inputs, uncompressed_bytes
from .workloads import (
    FAMILIES,
    PROFILE,
    RUNS_PER_TASK,
    TASKS_PER_FAMILY,
    active_families,
    make_task,
    program_hash,
    render_harness,
    render_task,
)

#: The generation seed (fixed with the generators, before any measurement).
SEED = 2612
#: Within-family split of distinct programs (k8s-2's fractions; no ``ood`` split here: the held-out
#: families are the folds).
SPLIT_FRACTIONS = (("train", 0.7), ("val", 0.1), ("test", 0.2))
N_FOLDS = 3
#: The fold draw's seed. **None until it is committed** (r4: drawn with a fixed seed and committed
#: before measuring). ``folds()`` refuses to run without it, and the full corpus needs it.
FOLD_SEED: int | None = 2612  # committed with the pre-registration (2026-12-05), before the full measurement

#: Columns the corpus rows carry beyond ``unify_row``'s (analysis and fold bookkeeping only: no
#: feature function and no prompt reads them; ``tests/test_bench_k8s3.py`` poisons them).
EXTRA = ("fold", "category", "process_tree", "novelty", "label_kind", "peak_rss_mib_raw", "tree_peak_mib",
         "program_hash", "uncompressed_bytes_json")
#: Measurement diagnostics kept on measured CPU rows (never in the corpus rows).
_DIAG = ("leftover_procs", "stale_procs", "n_procs_peak", "tree_t_peak_frac", "rss_sum_peak_mib", "sampler_walks",
         "sampler_cpu_s", "kernel")

_BUDGET = re.compile(r'"TIME_BUDGET_S",\s*"(\d+(?:\.\d+)?)"')


# ── generation ──────────────────────────────────────────────────────────


def _split_rank(h: str) -> str:
    return hashlib.sha1(f"split:{h}".encode()).hexdigest()


def assign_splits(hashes: list[str]) -> dict[str, str]:
    """One family's distinct program hashes -> split: ranked by a hash of the hash (a fixed,
    seedless shuffle), the first 70% train, the next 10% val, the rest test (rounded so a family
    of >= 10 programs has every split)."""
    uniq = sorted(set(hashes), key=_split_rank)
    n = len(uniq)
    n_train = round(n * SPLIT_FRACTIONS[0][1])
    n_val = max(round(n * SPLIT_FRACTIONS[1][1]), 1 if n >= 10 else 0)
    return {h: "train" if i < n_train else "val" if i < n_train + n_val else "test" for i, h in enumerate(uniq)}


def generate_runs(tasks_per_family: int = TASKS_PER_FAMILY, seed: int = SEED, runs_per_task: int = RUNS_PER_TASK,
                  families: list[str] | None = None) -> list[dict]:
    """The run rows (unmeasured): code, inputs, seed, split. ``bench_cpu`` / ``bench_gpu``'s
    ``generate_runs`` shape plus ``category`` / ``process_tree`` / ``novelty`` / ``gpu`` /
    ``program_hash``."""
    rng = Random(seed)
    rows: list[dict] = []
    for family in families or active_families():
        fam = FAMILIES[family]
        tasks, seen = [], set()
        while len(tasks) < tasks_per_family:
            task = make_task(family, rng.randint(0, 2**31), n_runs=runs_per_task)
            if task.task_id not in seen:
                seen.add(task.task_id)
                tasks.append(task)
        rendered = [(t, render_task(t), render_harness(t)) for t in tasks]
        hashes = {t.task_id: program_hash(h) for t, _c, h in rendered}
        splits = assign_splits(list(hashes.values()))
        for task, code, harness in rendered:
            for k in range(runs_per_task):
                rows.append({
                    "bench": "k8s3", "profile": PROFILE, "run_id": f"{task.task_id}-r{k}", "task_id": task.task_id,
                    "family": family, "driver": task.memory_driver, "category": fam.category, "gpu": fam.gpu,
                    "process_tree": fam.process_tree, "novelty": fam.novelty, "sharded": False, "run_idx": k,
                    "program_hash": hashes[task.task_id], "split": splits[hashes[task.task_id]],
                    "knobs_json": json.dumps(task.knobs, sort_keys=True),
                    "inputs_json": json.dumps(task.run_inputs(k)), "size_factor": task.size_factors[k],
                    "task_code": code, "harness_code": harness,
                    "seed": zlib.crc32(f"{task.task_id}-{k}".encode()) % 2**31,
                })
    return rows


def time_budget_s(code: str) -> float | None:
    """The default ``TIME_BUDGET_S`` a harness declares (``kit.budget``)."""
    m = _BUDGET.search(code)
    return float(m.group(1)) if m else None


# ── folds ───────────────────────────────────────────────────────────────


def strata_key(family: str) -> tuple[str, bool, str]:
    f = FAMILIES[family]
    return (f.category, f.process_tree, f.novelty)


def assign_folds(families: list[str], seed: int, n_folds: int = N_FOLDS) -> dict[str, int]:
    """Families -> fold, stratified (r4 §1): strata = category x process tree x novelty, taken in
    a fixed order; each stratum's families shuffled by `seed` and dealt round robin, the dealer
    carrying on across strata from a seeded start, so every stratum spreads over the folds and the
    folds' sizes differ by at most one."""
    rng = Random(seed)
    strata: dict[tuple, list[str]] = {}
    for n in sorted(families):
        strata.setdefault(strata_key(n), []).append(n)
    out: dict[str, int] = {}
    k = rng.randrange(n_folds)
    for key in sorted(strata, key=str):
        names = strata[key]
        rng.shuffle(names)
        for n in names:
            out[n] = k % n_folds
            k += 1
    return out


def folds() -> dict[str, int]:
    """The committed draw over the active families (raises until ``FOLD_SEED`` is set)."""
    if FOLD_SEED is None:
        raise RuntimeError("FOLD_SEED is not committed: draw the folds (assign_folds) and commit the seed "
                           "before measuring the corpus (r4 §1)")
    return assign_folds(active_families(), FOLD_SEED)


# ── measured rows ───────────────────────────────────────────────────────


def _lost(error: str = "shard lost") -> dict:
    return {"ok": False, "error": error}


def attach_cpu(r: dict, m: dict) -> dict:
    """One CPU run's measured row (before history)."""
    out = cpu_dataset.attach_measurement(r, m)
    inputs = json.loads(r["inputs_json"])
    sizes, metas = m.get("input_bytes") or {}, m.get("input_meta") or {}
    raw = float(m.get("ru_maxrss_mib") or m.get("peak_rss_mib") or 0.0)
    tree = float(m.get("tree_peak_mib") or 0.0)
    out.update(inputs_desc=describe_inputs(inputs, sizes, metas),
               uncompressed_bytes_json=json.dumps(uncompressed_bytes(inputs, sizes, metas)),
               peak_rss_mib_raw=raw, tree_peak_mib=tree, peak_rss_mib=max(raw, tree),
               label_kind=("tree" if tree > raw else "ru_maxrss") if out["ok"] else "",
               **{k: m.get(k) for k in _DIAG})
    return out


def attach_gpu(r: dict, m: dict) -> dict:
    """One GPU run's measured row (before history): the device label is RightSizeGPU's; the host
    tree is recorded, not labelled."""
    out = gpu_dataset.attach_measurement(r, m)
    inputs = json.loads(r["inputs_json"])
    sizes, metas = m.get("input_bytes") or {}, m.get("input_meta") or {}
    out.update(inputs_desc=describe_inputs(inputs, sizes, metas),
               uncompressed_bytes_json=json.dumps(uncompressed_bytes(inputs, sizes, metas)),
               peak_rss_mib_raw=float(m.get("host_ru_maxrss_mib") or 0.0),
               tree_peak_mib=float(m.get("host_tree_peak_mib") or 0.0), label_kind="gpu" if out["ok"] else "",
               leftover_procs=m.get("leftover_procs"), stale_procs=m.get("stale_procs"),
               climbed=bool(m.get("climbed")))
    return out


def measured_rows(runs: list[dict], measured: dict[str, dict]) -> list[dict]:
    """Measurements attached (a run without one is "shard lost"), histories built per source."""
    cpu = [attach_cpu(r, measured.get(r["run_id"]) or _lost()) for r in runs if not r.get("gpu")]
    gpu = [attach_gpu(r, measured.get(r["run_id"]) or _lost()) for r in runs if r.get("gpu")]
    return cpu_dataset.attach_history(cpu) + gpu_dataset.attach_history(gpu)


def k8s_rows(rows: list[dict], fold_of: dict[str, int] | None = None) -> list[dict]:
    """The corpus in the k8s-2 format: each measured run as a Flyte row (``unify_row``) and its
    Kubernetes Job twin, with the ``EXTRA`` columns. ``fold_of`` maps family -> fold (-1 if
    absent: a pilot or a validation run)."""
    fold_of = fold_of or {}
    out = []
    for r in rows:
        u = all_dataset.unify_row(r, "gpu" if r.get("gpu") else "cpu")
        u.update({k: r.get(k) for k in EXTRA if k != "fold"})
        u["fold"] = int(fold_of.get(r["family"], -1))
        out.append(u)
    return all_dataset.with_k8s(out)


# ── validation read-outs ────────────────────────────────────────────────

#: Pilot gates (r4 §3): host peak (CPU), device peak (GPU), spread across tasks, budget overrun.
GATE_HOST_MIB = 10 * 1024.0
GATE_DEVICE_MIB = 40 * 1024.0
GATE_SPREAD = 1.5
GATE_OVERRUN = 1.5


def _ratio(xs: list[float]) -> float:
    xs = [x for x in xs if x and x > 0]
    return max(xs) / min(xs) if len(xs) >= 2 else 1.0


def pilot_gates(rows: list[dict]) -> dict[str, dict]:
    """Per family, the pilot gates over measured rows (``measured_rows``' output):

    - every run ok (a GPU run that climbed counts by its final measurement);
    - peak <= 10 GiB host (CPU label) or <= 40 GiB device (GPU);
    - the peak, or the busiest-window cores (CPU), varies across the pilot runs by >= 1.5x;
    - no run's wall time exceeds 1.5x its ``TIME_BUDGET_S`` (prep excluded);
    - process-tree families: tree memory > ru_maxrss on most ok runs.
    """
    by: dict[str, list[dict]] = {}
    for r in rows:
        by.setdefault(r["family"], []).append(r)
    out = {}
    for fam, rs in sorted(by.items()):
        gpu = bool(rs[0].get("gpu"))
        ok = [r for r in rs if r.get("ok")]
        peak = [float(r["peak_gpu_mib"] if gpu else r["peak_rss_mib"]) for r in ok]
        cores = [float(r.get("peak_cores") or 0.0) for r in ok] if not gpu else []
        over = [r["run_id"] for r in ok
                if (b := time_budget_s(r["harness_code"])) and float(r["wall_s"]) > GATE_OVERRUN * b]
        reasons = []
        if len(ok) < len(rs):
            reasons.append(f"{len(rs) - len(ok)}/{len(rs)} runs not ok: "
                           + "; ".join(sorted({str(r.get("error"))[:80] for r in rs if not r.get("ok")}))[:300])
        cap = GATE_DEVICE_MIB if gpu else GATE_HOST_MIB
        if peak and max(peak) > cap:
            reasons.append(f"peak {max(peak):.0f} MiB > {cap:.0f}")
        spread = max(_ratio(peak), _ratio(cores))
        if spread < GATE_SPREAD:
            reasons.append(f"spread {spread:.2f}x < {GATE_SPREAD}x")
        if over:
            reasons.append(f"{len(over)} runs over {GATE_OVERRUN}x budget")
        tree_wins = sum(float(r.get("tree_peak_mib") or 0) > float(r.get("peak_rss_mib_raw") or 0) for r in ok)
        if rs[0].get("process_tree") and not gpu and tree_wins * 2 <= len(ok):
            reasons.append(f"tree > ru_maxrss on only {tree_wins}/{len(ok)} runs")
        out[fam] = {"pass": not reasons, "reasons": reasons, "runs": len(rs), "ok": len(ok),
                    "peak_min_mib": min(peak) if peak else 0.0, "peak_max_mib": max(peak) if peak else 0.0,
                    "spread": round(spread, 2), "tree_wins": int(tree_wins),
                    "max_wall_over_budget": max((float(r["wall_s"]) / b for r in ok
                                                 if (b := time_budget_s(r["harness_code"]))), default=0.0),
                    "leftover_procs": int(sum(int(r.get("leftover_procs") or 0) for r in rs)),
                    "stale_procs": int(sum(int(r.get("stale_procs") or 0) for r in rs))}
    return out


def _mem_cell(row: dict) -> int:
    if row.get("gpu"):
        return int(row.get("label_gmem_idx", -1))
    return all_grid.mem_cell(k8s.flyte_need_mib(float(row["peak_rss_mib"])))


def sample_runs(runs: list[dict], n: int, seed: int = SEED, key: str = "family",
                order: str | None = None) -> list[dict]:
    """About `n` runs stratified by `key` (equal shares), deterministic. With `order` (a numeric
    column) each stratum's share is spread evenly over that column's range (quantile picks), so a
    sample covers small and large runs alike; otherwise a seeded shuffle."""
    by: dict[str, list[dict]] = {}
    for r in runs:
        by.setdefault(str(r[key]), []).append(r)
    per = max(1, math.ceil(n / max(1, len(by))))
    rng = Random(seed)
    out = []
    for k in sorted(by):
        rs = list(by[k])
        if order:
            rs.sort(key=lambda r: (float(r.get(order) or 0.0), r["run_id"]))
            idx = sorted({round(i * (len(rs) - 1) / max(1, per - 1)) for i in range(min(per, len(rs)))})
            out += [rs[i] for i in idx]
        else:
            rng.shuffle(rs)
            out += rs[:per]
    return out


def retest_summary(a: list[dict], b: list[dict]) -> dict:
    """Test-retest over the same runs measured twice (measured rows): the share of pairs in the
    same memory cell (gate: >= 90% per family), and the peak's coefficient of variation."""
    bb = {r["run_id"]: r for r in b}
    fam: dict[str, dict] = {}
    for r in a:
        s = bb.get(r["run_id"])
        if s is None or not (r.get("ok") and s.get("ok")):
            continue
        key = "peak_gpu_mib" if r.get("gpu") else "peak_rss_mib"
        x, y = float(r[key]), float(s[key])
        cv = statistics.pstdev([x, y]) / max(statistics.fmean([x, y]), 1e-9)
        d = fam.setdefault(r["family"], {"pairs": 0, "same_cell": 0, "cv": [], "kind_flips": 0})
        d["pairs"] += 1
        d["same_cell"] += int(_mem_cell(r) == _mem_cell(s))
        d["cv"].append(cv)
        d["kind_flips"] += int(r.get("label_kind") != s.get("label_kind"))
    out = {}
    for f, d in sorted(fam.items()):
        share = d["same_cell"] / d["pairs"]
        out[f] = {"pairs": d["pairs"], "same_cell": round(share, 3), "median_cv": round(statistics.median(d["cv"]), 4),
                  "max_cv": round(max(d["cv"]), 4), "kind_flips": d["kind_flips"], "pass": share >= 0.9}
    pairs = sum(d["pairs"] for d in fam.values())
    return {"pairs": pairs, "same_cell": round(sum(d["same_cell"] for d in fam.values()) / max(pairs, 1), 3),
            "families": out}


#: The k8s-2 CPU corpus columns the campaign offset re-measures from (``rt-cpubench-corpus``).
OFFSET_KEEP = ("run_id", "task_id", "family", "split", "harness_code", "inputs_json", "seed", "peak_rss_mib",
               "peak_cores", "mean_cores", "wall_s")


def offset_sample(k8s2_cpu_rows: list[dict], n: int = 550, seed: int = SEED) -> list[dict]:
    """~`n` usable k8s-2 CPU runs, stratified by family and spread over the stored peak."""
    ok = [{k: r.get(k) for k in OFFSET_KEEP} for r in k8s2_cpu_rows if r.get("ok") and not r.get("censored")]
    return sample_runs(ok, n, seed, order="peak_rss_mib")


def offset_pairs(stored: list[dict], measured: dict[str, dict]) -> list[dict]:
    """Stored k8s-2 label vs this harness's, per run (analysis-only bridge rows, never training)."""
    out = []
    for r in stored:
        m = measured.get(r["run_id"]) or {}
        raw, tree = float(m.get("ru_maxrss_mib") or 0.0), float(m.get("tree_peak_mib") or 0.0)
        new = max(raw, tree)
        old = float(r["peak_rss_mib"])
        out.append({"run_id": r["run_id"], "family": r["family"], "ok": bool(m.get("ok")),
                    "error": str(m.get("error") or "")[:300], "stored_peak_mib": old, "new_ru_maxrss_mib": raw,
                    "new_tree_mib": tree, "new_label_mib": new, "stored_peak_cores": float(r["peak_cores"]),
                    "new_peak_cores": float(m.get("peak_cores") or 0.0),
                    "stored_cell": all_grid.mem_cell(k8s.flyte_need_mib(old)),
                    "new_cell_raw": all_grid.mem_cell(k8s.flyte_need_mib(raw)) if raw else -1,
                    "new_cell": all_grid.mem_cell(k8s.flyte_need_mib(new)) if new else -1,
                    "leftover_procs": int(m.get("leftover_procs") or 0)})
    return out


def offset_summary(pairs: list[dict]) -> dict:
    """The campaign offset: log2(new / stored) of ru_maxrss (like for like: the harness and image)
    and of the new label (+ the tree), cell agreement, per family and overall."""
    def agg(ps: list[dict]) -> dict:
        ok = [p for p in ps if p["ok"] and p["stored_peak_mib"] > 0 and p["new_ru_maxrss_mib"] > 0]
        if not ok:
            return {"n": 0, "ok": 0}
        raw = [math.log2(p["new_ru_maxrss_mib"] / p["stored_peak_mib"]) for p in ok]
        lab = [math.log2(p["new_label_mib"] / p["stored_peak_mib"]) for p in ok]
        cores = [p["new_peak_cores"] / p["stored_peak_cores"] for p in ok if p["stored_peak_cores"] > 0]
        return {"n": len(ps), "ok": len(ok), "median_log2_raw": round(statistics.median(raw), 4),
                "mean_log2_raw": round(statistics.fmean(raw), 4), "median_log2_label": round(statistics.median(lab), 4),
                "same_cell_raw": round(sum(p["new_cell_raw"] == p["stored_cell"] for p in ok) / len(ok), 3),
                "same_cell_label": round(sum(p["new_cell"] == p["stored_cell"] for p in ok) / len(ok), 3),
                "median_cores_ratio": round(statistics.median(cores), 4) if cores else None}

    fams = sorted({p["family"] for p in pairs})
    return {"overall": agg(pairs), "families": {f: agg([p for p in pairs if p["family"] == f]) for f in fams}}


def counts(rows: list[dict]) -> dict:
    """Counts only (what a driver may print): runs, ok, by family and split, errors."""
    by: dict[str, dict[str, int]] = {}
    errs: dict[str, int] = {}
    for r in rows:
        d = by.setdefault(r["family"], {"runs": 0, "ok": 0, "censored": 0})
        d["runs"] += 1
        d["ok"] += int(bool(r.get("ok")))
        d["censored"] += int(bool(r.get("censored")))
        if not r.get("ok"):
            e = str(r.get("error") or "")[:100]
            errs[e] = errs.get(e, 0) + 1
    return {"runs": len(rows), "ok": sum(d["ok"] for d in by.values()), "families": by,
            "errors": dict(sorted(errs.items(), key=lambda kv: -kv[1])[:12]),
            "label_kind": {k: sum(r.get("label_kind") == k for r in rows) for k in ("tree", "ru_maxrss", "gpu")}}


def summary_markdown(out: dict) -> str:
    """A driver's JSON output (``stations``) as the research log's tables."""
    lines = [f"# k8s-3 {out.get('mode', '')} {out.get('tag', '')}".rstrip(), ""]
    if "gates" in out:
        lines += ["## Pilot gates", "", "| family | pass | ok | peak MiB (min-max) | spread | tree wins | "
                  "wall/budget | reasons |", "|---|---|---|---|---|---|---|---|"]
        for f, g in out["gates"].items():
            lines.append(f"| {f} | {'yes' if g['pass'] else 'NO'} | {g['ok']}/{g['runs']} | "
                         f"{g['peak_min_mib']:.0f}-{g['peak_max_mib']:.0f} | {g['spread']} | {g['tree_wins']} | "
                         f"{g['max_wall_over_budget']:.2f} | {'; '.join(g['reasons'])} |")
        lines.append("")
    if "retest" in out:
        rt = out["retest"]
        lines += ["## Test-retest", "", f"{rt['pairs']} pairs, {rt['same_cell']:.1%} in the same memory cell", "",
                  "| family | pairs | same cell | median CV | max CV | label-kind flips |", "|---|---|---|---|---|---|"]
        for f, d in rt["families"].items():
            lines.append(f"| {f} | {d['pairs']} | {d['same_cell']:.1%} | {d['median_cv']} | {d['max_cv']} | "
                         f"{d['kind_flips']} |")
        lines.append("")
    if "offset" in out:
        o = out["offset"]
        lines += ["## Campaign offset (new harness vs stored k8s-2 label)", "",
                  "| family | ok/n | median log2 ru_maxrss | median log2 label | same cell (raw) | same cell (label) "
                  "| cores ratio |", "|---|---|---|---|---|---|---|"]
        for f, d in [("ALL", o["overall"]), *o["families"].items()]:
            if d.get("ok"):
                lines.append(f"| {f} | {d['ok']}/{d['n']} | {d['median_log2_raw']} | {d['median_log2_label']} | "
                             f"{d['same_cell_raw']:.1%} | {d['same_cell_label']:.1%} | {d['median_cores_ratio']} |")
        lines.append("")
    if "counts" in out:
        c = out["counts"]
        lines += ["## Counts", "", f"{c['ok']}/{c['runs']} ok; label kind {c['label_kind']}", "",
                  "| family | runs | ok | censored |", "|---|---|---|---|"]
        lines += [f"| {f} | {d['runs']} | {d['ok']} | {d['censored']} |" for f, d in c["families"].items()]
        if c["errors"]:
            lines += ["", "| error | n |", "|---|---|", *[f"| {e} | {n} |" for e, n in c["errors"].items()]]
        lines.append("")
    if "measure" in out:
        lines += ["## Measurement", "", "```", json.dumps(out["measure"], indent=1)[:4000], "```", ""]
    return "\n".join(lines)


__all__ = ["EXTRA", "FOLD_SEED", "N_FOLDS", "SEED", "assign_folds", "assign_splits", "attach_cpu", "attach_gpu",
           "counts", "folds", "generate_runs", "k8s_rows", "measured_rows", "offset_pairs", "offset_sample",
           "offset_summary", "pilot_gates", "retest_summary", "sample_runs", "strata_key", "summary_markdown",
           "time_budget_s"]
