"""Round 26, k8s-3: the training corpus of a fold, the view the k8s-2 stations read, and the row
budgets (r4-design §1 and §5; r3-design B1/B2/M9; r3-feasibility M2). Pure logic: no flyte.

**The corpus of fold k** (``join``) is the stored k8s-2 corpus, every row and split unchanged,
plus the addendum (``rt3-corpus``):

- the addendum families of fold k are held out: every one of their rows gets split ``ood3`` (a
  new split; k8s-2's ``ood`` -- its 7 unseen families -- stays ``ood`` and distinct);
- the other two folds' addendum rows keep their own train / val / test split (by program hash);
- k8s-2 ``process_pool`` *training* rows (ru_maxrss under-labels a process tree: C-1b, r3 B2) are
  flagged ``train_excluded``; the k8s-3 recipe never trains on them. Their val / test / ood rows
  stay, and are evaluated;
- ``origin`` says where a row comes from (``k8s2`` / ``add``), ``split_orig`` keeps the split the
  row had in its own corpus, ``heldout`` marks fold k's rows.

``fold = REFERENCE`` (-1) is the *reference corpus*: every addendum row is held out (``ood3``),
which is what every addendum row is to a k8s-2 model.

**The station view** (``view``): the k8s-2 stations and their pure functions know four splits
(``bench_all.dataset.by_split`` raises on any other, ``score_slices`` / ``gate_all`` /
``stations._EVAL`` read val / test / ood). The view maps the k8s-3 corpus onto them explicitly:
``ood3 -> ood`` (``split3`` keeps the true split, which every k8s-3 read-out uses), and for the
k8s-3 recipe drops the ``train_excluded`` rows. Nothing that fits a model reads ``ood``, so the
mapping changes no fitted state; only k8s-2's own report tables would pool the two held-out kinds,
and k8s-3 never reads them.

**Recipes.** ``k8s3``: train = the view's train rows (k8s-2 train minus process_pool + the other
folds' addendum train rows), val = k8s-2 val + the other folds' addendum val rows. ``k8s2``: the
k8s-2 rows only (process_pool included, as k8s-2 trained); every addendum row is evaluation.

**The LM row budget** (``k8s2_targets``, ``budget_draw``): held at k8s-2's, per source x
platform: ``min(5000, k8s-2's usable training rows)`` -- mem 5,000, cpu 5,000, gpu 3,968 per
platform (27,936 rows) -- so a k8s-3 model differs from k8s-2's by which families its rows come
from, not by rows or steps (r3 B1). A source x platform whose pool holds no addendum row (mem) is
drawn exactly as ``bench_all.dataset.balanced`` draws it (k8s-2's rows, byte for byte); one that
holds addendum rows (cpu, gpu) is drawn uniformly over families (water-filling, r3 B1: "so new
families are not swamped"), ``within="pooled"`` draws it as ``balanced`` would from the pooled
rows instead. Unlike ``balanced``, an unknown source raises instead of being dropped (r3-feasibility
M2). Trees fit on every training row, and rows-matched (``rows_matched_targets``: k8s-2's own
usable training rows per source x platform, 36,106 in all).
"""

from __future__ import annotations

import json
import math
from random import Random

from ..bench_all import dataset as all_dataset
from ..bench_all import grid, k8s

N_FOLDS = 3
#: The fold value of the reference corpus (every addendum row held out: the k8s-2 models' view).
REFERENCE = -1
HELDOUT = "ood3"
SPLITS3 = ("train", "val", "test", "ood", HELDOUT)
#: The rows the k8s-3 read-outs score (val is for calibration and tuning only).
SCORED = ("test", "ood", HELDOUT)
ORIGIN_K8S2, ORIGIN_ADD = "k8s2", "add"
#: (source, family) whose k8s-2 *training* rows the k8s-3 recipe never trains on (r3 B2).
EXCLUDED_TRAIN = (("cpu", "process_pool"),)
#: k8s-2's recipe (``bench_all.factory.K8S_ARM_KNOBS``; a test pins the two together).
PER_SOURCE = 5000
EPOCHS = 1
MAX_LEN = 3072
SEED = 1
RECIPES = ("k8s3", "k8s2")
WITHIN = ("family", "pooled")
#: Learning curve: addendum training families per subset (r4 §5) and random draws per size.
CURVE_SIZES = (0, 6, 12, 22)
CURVE_DRAWS = 5

#: The addendum's extra columns (``bench_k8s3.dataset.EXTRA``) and what a k8s-2 row gets for each.
K8S2_EXTRA = {"category": "", "process_tree": None, "novelty": "", "peak_rss_mib_raw": math.nan,
              "tree_peak_mib": math.nan, "program_hash": "", "uncompressed_bytes_json": ""}


def family_key(row: dict) -> str:
    """``source:family`` (``bench_private.score.family_key``): the unit of every test."""
    return f"{row['source']}:{row['family']}"


def platform_of(row: dict) -> str:
    return all_dataset.platform_of(row)


def usable(row: dict) -> bool:
    return all_dataset.usable(row)


def split3(row: dict) -> str:
    """The k8s-3 split of a row, whether or not it went through ``view``."""
    return row.get("split3") or row["split"]


def excluded(row: dict) -> bool:
    return row.get("split", "") == "train" and (row["source"], row.get("family")) in EXCLUDED_TRAIN


# ── the corpus of a fold ────────────────────────────────────────────────


def join(k8s2_rows: list[dict], add_rows: list[dict], fold: int) -> list[dict]:
    """The k8s-3 corpus of `fold` (``REFERENCE``: every addendum row held out). The k8s-2 rows are
    unchanged but for the bookkeeping columns; addendum rows of `fold` become ``ood3``."""
    if fold != REFERENCE and not 0 <= fold < N_FOLDS:
        raise ValueError(f"fold {fold} not in 0..{N_FOLDS - 1} (or {REFERENCE}, the reference corpus)")
    out = []
    k2_fams = set()
    for r in k8s2_rows:
        x = dict(r)
        for k, v in K8S2_EXTRA.items():
            if x.get(k) is None:
                x[k] = v
        x["label_kind"] = x.get("label_kind") or ("gpu" if r["source"] == "gpu" else "ru_maxrss")
        x.update(fold=REFERENCE, origin=ORIGIN_K8S2, split_orig=r["split"], heldout=False, train_excluded=excluded(r))
        k2_fams.add(family_key(r))
        out.append(x)
    fold_of: dict[str, int] = {}
    for r in add_rows:
        if r["source"] not in ("cpu", "gpu"):
            raise ValueError(f"addendum row {r['run_id']} has source {r['source']!r}: only cpu / gpu exist "
                             f"(bench_all.dataset.balanced would drop any other)")
        if r["split"] not in ("train", "val", "test"):
            raise ValueError(f"addendum row {r['run_id']} has split {r['split']!r}")
        f = int(r["fold"])
        if not 0 <= f < N_FOLDS:
            raise ValueError(f"addendum row {r['run_id']} has fold {f}: draw and commit the folds first")
        fam = family_key(r)
        if fold_of.setdefault(fam, f) != f:
            raise ValueError(f"family {fam} is in folds {fold_of[fam]} and {f}")
        if fam in k2_fams:
            raise ValueError(f"addendum family {fam} collides with a k8s-2 family")
        held = fold == REFERENCE or f == fold
        x = dict(r)
        x.update(origin=ORIGIN_ADD, split_orig=r["split"], split=HELDOUT if held else r["split"], heldout=held,
                 train_excluded=False)
        out.append(x)
    ids = [r["run_id"] for r in out]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})[:5]
        raise ValueError(f"run ids collide between the corpora: {dup}")
    return out


def view(rows: list[dict], recipe: str = "k8s3") -> list[dict]:
    """The rows as the k8s-2 stations read them (module docstring): splits in
    ``bench_all.dataset.SPLITS``, the true one in ``split3``; ``k8s3`` drops the excluded
    training rows; ``k8s2`` treats every addendum row as unseen."""
    if recipe not in RECIPES:
        raise ValueError(f"recipe {recipe!r} not in {RECIPES}")
    out = []
    for r in rows:
        if recipe == "k8s3" and r.get("train_excluded"):
            continue
        s = split3(r)
        if recipe == "k8s2" and r.get("origin") == ORIGIN_ADD:
            v = "ood"
        else:
            v = "ood" if s == HELDOUT else s
        out.append({**r, "split": v, "split3": s})
    return out


def by_split3(rows: list[dict]) -> dict[str, list[dict]]:
    """Usable rows by their k8s-3 split (``bench_all.dataset.by_split`` with ``ood3``)."""
    out: dict[str, list[dict]] = {s: [] for s in SPLITS3}
    for r in rows:
        if usable(r):
            out[split3(r)].append(r)
    return out


def fit_sets(rows: list[dict], recipe: str = "k8s3") -> tuple[list[dict], dict[str, list[dict]]]:
    """(the view, ``bench_all.dataset.by_split`` of it): what a k8s-3 station fits on (train,
    val) and reads out (val, test, ood -- the last includes ``ood3``)."""
    v = view(rows, recipe)
    return v, all_dataset.by_split(v)


def eval_rows(rows: list[dict], splits=SCORED) -> list[dict]:
    """Usable rows whose k8s-3 split is in `splits`, in corpus order."""
    return [r for r in rows if usable(r) and split3(r) in splits]


def lm_eval_rows(rows: list[dict], recipe: str = "k8s3") -> list[dict]:
    """What a decision model reads (``stations.train_all_policy``'s ``eval_rows``): the view's
    val, test and ood rows (ood includes ``ood3``), in that order."""
    _v, sp = fit_sets(rows, recipe)
    return [r for s in ("val", "test", "ood") for r in sp[s]]


def join_summary(rows: list[dict]) -> dict:
    """Counts of a joined corpus (usable rows): origin x split x source x platform, the excluded
    training rows, the held-out families."""
    by: dict[str, int] = {}
    for r in rows:
        if usable(r):
            k = f"{r.get('origin')}/{split3(r)}/{r['source']}/{platform_of(r)}"
            by[k] = by.get(k, 0) + 1
    return {"rows": len(rows), "usable": sum(by.values()), "by": dict(sorted(by.items())),
            "train_excluded": sum(bool(r.get("train_excluded")) and usable(r) for r in rows),
            "heldout_families": sorted({family_key(r) for r in rows if r.get("heldout")}),
            "lm_targets": k8s2_targets(rows), "tree_rows_k8s2": sum(rows_matched_targets(rows).values())}


# ── row budgets ─────────────────────────────────────────────────────────


def _key(source: str, platform: str) -> str:
    return f"{source}/{platform}"


def k8s2_targets(rows: list[dict], per_source: int = PER_SOURCE) -> dict[str, int]:
    """Per source x platform, the rows k8s-2's ``balanced(train, per_source)`` drew: ``min(cap,
    k8s-2's usable training rows)`` (``per_source=0``: every one, the trees' count). Counted on the
    k8s-2 rows as k8s-2 had them (process_pool included)."""
    n: dict[str, int] = {}
    for r in rows:
        if r.get("origin", ORIGIN_K8S2) == ORIGIN_K8S2 and usable(r) and r.get("split_orig", r["split"]) == "train":
            k = _key(r["source"], platform_of(r))
            n[k] = n.get(k, 0) + 1
    return {k: min(v, per_source) if per_source else v for k, v in sorted(n.items())}


def rows_matched_targets(rows: list[dict]) -> dict[str, int]:
    """k8s-2's tree training rows per source x platform (no cap)."""
    return k8s2_targets(rows, 0)


def water_fill(counts: dict[str, int], n: int, seed: int | str = 0) -> dict[str, int]:
    """`n` rows over groups as evenly as their counts allow: every group gets the same share until
    it runs out, the rest is shared by the others; the last few rows go one each to groups in a
    seeded order. Deterministic; sums to ``min(n, sum(counts))``."""
    alloc = {k: 0 for k in counts}
    active = sorted(k for k, c in counts.items() if c > 0)
    left = min(n, sum(counts.values()))
    while left > 0 and active:
        share = left // len(active)
        if share == 0:
            order = list(active)
            Random(f"water:{seed}").shuffle(order)
            for k in order[:left]:
                alloc[k] += 1
            break
        for k in list(active):
            take = min(share, counts[k] - alloc[k])
            alloc[k] += take
            left -= take
            if alloc[k] == counts[k]:
                active.remove(k)
    return alloc


def budget_draw(pool: list[dict], targets: dict[str, int], seed: int = 0, within: str = "family") -> list[dict]:
    """`targets[source/platform]` rows of each source x platform from `pool` (the module
    docstring). Without addendum rows a source x platform is ``balanced``'s draw exactly; with
    them, ``within="family"`` water-fills the families (each family's rows sorted by run id and
    shuffled by a seed of its own), ``"pooled"`` is ``balanced`` on the pooled rows. The output is
    shuffled as ``balanced`` shuffles it. A shortfall (fewer rows than the target) takes every row."""
    if within not in WITHIN:
        raise ValueError(f"within {within!r} not in {WITHIN}")
    bad = sorted({r["source"] for r in pool} - set(all_dataset.SOURCES))
    if bad:
        raise ValueError(f"budget_draw: unknown sources {bad} (balanced would drop them silently)")
    out: list[dict] = []
    for s in all_dataset.SOURCES:
        for p in sorted({platform_of(r) for r in pool}):
            mine = sorted((r for r in pool if r["source"] == s and platform_of(r) == p), key=lambda r: r["run_id"])
            n = int(targets.get(_key(s, p), 0))
            if not mine or n <= 0:
                continue
            if within == "pooled" or not any(r.get("origin") == ORIGIN_ADD for r in mine):
                Random(seed).shuffle(mine)
                out += mine[:n]
                continue
            fams: dict[str, list[dict]] = {}
            for r in mine:
                fams.setdefault(family_key(r), []).append(r)
            alloc = water_fill({f: len(v) for f, v in fams.items()}, n, f"{seed}:{s}:{p}")
            for f in sorted(fams):
                rs = list(fams[f])
                Random(f"{seed}:{s}:{p}:{f}").shuffle(rs)
                out += rs[:alloc[f]]
    Random(seed + 1).shuffle(out)
    return out


def draw_summary(draw: list[dict], targets: dict[str, int]) -> dict:
    """Counts of a draw (what a trainer's meta records): per source x platform and origin, the
    k8s-2 share, families, and any shortfall against the targets."""
    by: dict[str, dict[str, int]] = {}
    for r in draw:
        d = by.setdefault(_key(r["source"], platform_of(r)), {ORIGIN_K8S2: 0, ORIGIN_ADD: 0})
        d[r.get("origin", ORIGIN_K8S2)] += 1
    return {"n": len(draw), "targets": targets, "by": by,
            "k8s2_share": {k: round(v[ORIGIN_K8S2] / max(1, sum(v.values())), 4) for k, v in by.items()},
            "families": len({family_key(r) for r in draw}),
            "add_families": len({family_key(r) for r in draw if r.get("origin") == ORIGIN_ADD}),
            "shortfall": {k: t - sum(by.get(k, {}).values()) for k, t in targets.items()
                          if sum(by.get(k, {}).values()) < t}}


def lm_train_rows(rows: list[dict], per_source: int = PER_SOURCE, seed: int = 0,
                  within: str = "family") -> tuple[list[dict], dict]:
    """The k8s-3 decision model's training rows for a fold corpus and the draw's summary."""
    targets = k8s2_targets(rows, per_source)
    _v, sp = fit_sets(rows, "k8s3")
    draw = budget_draw(sp["train"], targets, seed, within)
    return draw, draw_summary(draw, targets)


def tree_train_rows(rows: list[dict], recipe: str, rows_matched: bool = False, seed: int = 0) -> list[dict]:
    """The trees' training rows: every training row of the recipe's view, or (``rows_matched``)
    k8s-2's count per source x platform drawn by ``budget_draw``."""
    _v, sp = fit_sets(rows, recipe)
    if not rows_matched:
        return sp["train"]
    return budget_draw(sp["train"], rows_matched_targets(rows), seed)


# ── the learning curve (trees, by number of addendum training families) ──


def training_add_families(rows: list[dict]) -> list[str]:
    """The addendum families a fold trains on (not held out)."""
    return sorted({family_key(r) for r in rows if r.get("origin") == ORIGIN_ADD and not r.get("heldout")})


def family_subsets(families: list[str], sizes=CURVE_SIZES, draws: int = CURVE_DRAWS,
                   seed: int = 0) -> list[tuple[int, int, list[str]]]:
    """(size, draw, families) for random subsets of `families`: `draws` per size, one where only
    one subset exists (none, or all). Sizes above the family count are capped (and deduplicated)."""
    fams = sorted(families)
    out, seen = [], set()
    for k in sizes:
        k = min(int(k), len(fams))
        if k in seen:
            continue
        seen.add(k)
        for d in range(1 if k in (0, len(fams)) else draws):
            out.append((k, d, sorted(Random(f"curve:{seed}:{k}:{d}").sample(fams, k))))
    return out


def curve_rows(rows: list[dict], keep: list[str]) -> list[dict]:
    """A fold corpus with the addendum training families outside `keep` removed (their train and
    val rows): what trees trained on k8s-2 + `keep` see. Held-out rows are untouched."""
    k = set(keep)
    return [r for r in rows if not (r.get("origin") == ORIGIN_ADD and not r.get("heldout") and family_key(r) not in k)]


# ── the ru_maxrss-only label sensitivity ────────────────────────────────


def ru_maxrss_rows(rows: list[dict]) -> list[dict]:
    """The rows with an addendum CPU row's memory need recomputed from ``peak_rss_mib_raw``
    (ru_maxrss alone) instead of max(ru_maxrss, tree): the Flyte need as ``unify_row`` derives it,
    a Job twin's as ``k8s.twin`` does. Every other row, and everything a model reads, unchanged."""
    out = []
    for r in rows:
        raw = r.get("peak_rss_mib_raw")
        if (r.get("origin") != ORIGIN_ADD or r["source"] == "gpu" or raw is None
                or not math.isfinite(float(raw)) or float(raw) <= 0):
            out.append(r)
            continue
        need = k8s.flyte_need_mib(float(raw))
        if platform_of(r) == "k8s":
            need = k8s.twin_need_mib(need, json.loads(r.get("input_bytes_json") or "{}"), r["staging"])
        x = {k: v for k, v in r.items() if not k.startswith("_")}
        x.update(need_mib=need, label_mem=grid.mem_cell(need))
        out.append(x)
    return out


__all__ = ["CURVE_SIZES", "EXCLUDED_TRAIN", "HELDOUT", "N_FOLDS", "PER_SOURCE", "REFERENCE", "SCORED", "SPLITS3",
           "budget_draw", "by_split3", "curve_rows", "draw_summary", "eval_rows", "family_key", "family_subsets",
           "fit_sets", "join", "join_summary", "k8s2_targets", "lm_eval_rows", "lm_train_rows", "rows_matched_targets",
           "ru_maxrss_rows", "split3", "training_add_families", "tree_train_rows", "view", "water_fill"]
