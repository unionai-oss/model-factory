"""Round 26, k8s-3: the read-outs and the pre-registered analysis (r4-design §5). Pure logic: no flyte.

- **Read-outs** (``fold_picks``, ``reference_picks``): every approach's request [n, 3] per
  calibration. ``k8s3:*`` are a fold's models (refit or trained on the fold's training rows: the
  rules, gbt-dist and G-9 trees on tree features v3, the decision model, RL, pool, gate; joint-emp
  tables, the novelty scale and every tuned knob re-derived on the fold's val rows, r3 M9).
  ``k8s2:*`` are the stored k8s-2 seed-1 models as H-2's scorer reads them
  (``bench_private.score.frozen_picks``) plus the k8s-2 comparison trees refit on k8s-2's rows
  with features v3 (``gbt-dist-v3``, ``g9-trees-v3``). G-9 is frozen at q 0.9 / kappa 0.3
  (``score.G9_Q`` / ``G9_KAPPA``: no re-selection).
- **Fold aggregates** (``family_stats``): per slice, family and approach, the sums a pooled
  analysis needs -- sum of per-pod ratios, cost, first-attempt successes -- and per family the pods
  and the cheapest cost. No per-pod value leaves a fold task.
- **The pooled analysis** (``report``): each new family's numbers come from the fold that held it
  out. Ordered tests (fixed sequence) on the 27 CPU-node families, Job pods, k8s-2 calibration,
  the tree label: Q-A g9-trees - rules-sized (k8s-3), Q-B gbt-dist|joint-emp k8s-3 - k8s-2 (v3
  refit), Q-C jev-pointer|joint-emp k8s-3 - k8s-2. The estimand is the equal-weight mean over
  families of the per-family mean paired difference (r3 m3); its 95% interval resamples families
  (10,000); the test is the exact two-sided sign-flip over the family means (2^27 assignments,
  meet in the middle). A test is *confirmed* iff its interval lies below 0 and p < 0.05 and every
  earlier test was confirmed. The GPU families are a separate stratum; the rt-k8sval-3
  calibration, the ru_maxrss-only label, Flyte / all pods, the pod-weighted mean and a ±3-point
  equivalence check are reported beside it, never gating.
"""

from __future__ import annotations

import json
import math

import numpy as np

from ..bench_all import offline_decode as od
from ..bench_private import score

CALIBRATIONS = score.CALIBRATIONS
PRIMARY_CAL = score.PRIMARY_CAL
LABELS = ("tree", "ru_maxrss")
PRIMARY_LABEL = "tree"
GROUPS = ("k8s2-test", "k8s2-ood", "new-test", "new-heldout")
#: Groups whose labels the ru_maxrss sensitivity changes (addendum rows only).
RAW_GROUPS = ("new-test", "new-heldout")
PLATFORM_SLICES = score.SLICES  # job, flyte, all, job-first
PRIMARY_SLICE = "new-heldout/job"
STRATA = ("cpu", "gpu")
PRIMARY_STRATUM = "cpu"
ALPHA = 0.05
B = 10_000
SEED = 0
EQUIV_MARGIN = 0.03

#: The pre-registered ordered tests (name, a, b): the contrast a - b, negative = a cheaper.
ORDERED = (("Q-A", "k8s3:g9-trees", "k8s3:rules-sized"),
           ("Q-B", "k8s3:gbt-dist|joint-emp", "k8s2:gbt-dist-v3|joint-emp"),
           ("Q-C", "k8s3:jev-pointer|joint-emp", "k8s2:jev-pointer|joint-emp"))
#: Reported beside the ordered tests (never gating; skipped where an approach is absent).
SECONDARY_PAIRS = (
    ("k8s3:g9-trees", "k8s2:g9-trees-v3"), ("k8s3:g9-trees", "k8s2:g9-trees"),
    ("k8s3:gbt-dist-rm|joint-emp", "k8s2:gbt-dist-v3|joint-emp"),
    ("k8s3:gbt-dist-rm|joint-emp", "k8s3:gbt-dist|joint-emp"), ("k8s3:g9-trees-rm", "k8s3:rules-sized"),
    ("k8s3:g9-trees-rm", "k8s3:g9-trees"),
    ("k8s3:jev-pointer|joint-emp@k2tab", "k8s2:jev-pointer|joint-emp"),
    ("k8s3:gbt-dist|joint-emp@k2tab", "k8s2:gbt-dist-v3|joint-emp"),
    ("k8s3:rules-sized", "k8s2:rules-sized"), ("k8s3:gbt-dist", "k8s2:gbt-dist-v3"),
    ("k8s3:jev-pointer", "k8s2:jev-pointer"), ("k8s3:pool-jev-pointer|joint-emp", "k8s2:pool-jev-pointer|joint-emp"),
    ("k8s3:gate-rl-pointer", "k8s2:gate-rl-pointer"), ("k8s3:rl-pointer-argmax", "k8s2:rl-pointer-argmax"),
    ("k8s3:jev-pointer|joint-emp", "k8s3:rules-sized"), ("k8s3:gbt-dist|joint-emp", "k8s3:rules-sized"),
    ("k8s3:pool-jev-pointer|joint-emp", "k8s3:rules-sized"), ("k8s2:g9-trees", "k8s2:rules-sized"),
    ("k8s2:g9-trees-v3", "k8s2:rules-sized"),
)
#: A fold's arm variants read as they were decoded by their stations.
FOLD_FIXED = ("static", "rules", "rules-sized", "gbt-dist", "gbt-dist-rm", "jev-pointer", "jev-pointer-argmax",
              "rl-pointer", "rl-pointer-argmax", "pool-jev-pointer", "pool-jev-pointer-argmax", "pool-rl-pointer",
              "pool-rl-pointer-argmax", "gate-rl-pointer")
#: A fold's distributions decoded by joint-emp (``<variant>|joint-emp``).
FOLD_JOINT = ("gbt-dist", "gbt-dist-rm", "jev-pointer", "rl-pointer", "pool-jev-pointer")
#: ... and by the k8s-2 validation pods' tables (``@k2tab``: model vs tables, r3 M9).
FOLD_K2TAB = ("jev-pointer", "gbt-dist")
#: Learning-curve read-outs.
CURVE_APPROACHES = ("gbt-dist", "gbt-dist|joint-emp")


# ── statistics ──────────────────────────────────────────────────────────


def _signed_sums(x: np.ndarray) -> np.ndarray:
    s = np.zeros(1)
    for v in x:
        s = np.concatenate([s + v, s - v])
    return s


def sign_flip_p(family_means) -> float:
    """Exact two-sided sign-flip p: the share of the 2^F sign assignments whose |mean| is at least
    the observed |mean| (``bench_private.score.sign_flip_p``, its 1e-12 tolerance), counted by
    meeting in the middle (2^(F/2) sums per half), so F = 27 is exact and takes milliseconds."""
    d = np.asarray(family_means, dtype=float)
    n = len(d)
    if n == 0:
        return float("nan")
    t = abs(d.sum())
    tol = n * 1e-12
    if t <= tol:
        return 1.0
    a, b = _signed_sums(d[: n // 2]), np.sort(_signed_sums(d[n // 2:]))
    hi = len(b) - np.searchsorted(b, t - tol - a, side="left")  # a + b >= t - tol
    lo = np.searchsorted(b, -t + tol - a, side="right")  # a + b <= -(t - tol)
    return float((hi.sum() + lo.sum()) / 2.0 ** n)


def family_boot(family_means, b: int = B, seed: int = SEED) -> tuple[float, float]:
    """95% percentile interval of the equal-weight mean over families, families resampled."""
    fm = np.asarray(family_means, dtype=float)
    if not len(fm):
        return float("nan"), float("nan")
    idx = np.random.default_rng(seed).integers(0, len(fm), size=(b, len(fm)))
    est = fm[idx].mean(1)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def pod_boot(sums, counts, b: int = B, seed: int = SEED) -> tuple[float, float]:
    """``bench_private.score.cluster_boot`` from per-family sums and pod counts (same draws)."""
    S, N = np.asarray(sums, dtype=float), np.asarray(counts, dtype=float)
    W = np.random.default_rng(seed).multinomial(len(S), np.full(len(S), 1 / len(S)), size=b)
    est = (W @ S) / np.maximum(W @ N, 1e-12)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def contrast(fams: dict[str, dict], a: str, b: str, nboot: int = B, seed: int = SEED) -> dict | None:
    """a - b over the families in `fams` (``family_stats``' per-family entries): the equal-weight
    mean of per-family mean paired differences, its family bootstrap, the exact sign-flip p; the
    pod-weighted mean and its interval beside it. None if either approach is missing."""
    keys = sorted(f for f, e in fams.items() if e["n"] > 0)
    if not keys or any(a not in fams[f]["a"] or b not in fams[f]["a"] for f in keys):
        return None
    S = np.array([fams[f]["a"][a][0] - fams[f]["a"][b][0] for f in keys])
    N = np.array([fams[f]["n"] for f in keys], dtype=float)
    fm = S / N
    lo, hi = family_boot(fm, nboot, seed)
    plo, phi = pod_boot(S, N, nboot, seed)
    est = float(fm.mean())
    return {"a": a, "b": b, "diff": est, "ci": [lo, hi], "p_signflip": sign_flip_p(fm),
            "pod_weighted": float(S.sum() / N.sum()), "pod_ci": [plo, phi], "n": int(N.sum()),
            "n_families": len(keys), "families_below_zero": int((fm < 0).sum()),
            "equivalent_3pt": bool(lo > -EQUIV_MARGIN and hi < EQUIV_MARGIN),
            "family_diffs": {f: float(x) for f, x in zip(keys, fm)}}


def significant(c: dict | None, alpha: float = ALPHA) -> bool:
    """The test's own criterion: interval below zero and sign-flip p < alpha (a is cheaper)."""
    return bool(c) and c["ci"][1] < 0 and c["p_signflip"] < alpha


def ordered_tests(results: list[tuple[str, dict | None]], alpha: float = ALPHA) -> list[dict]:
    """Fixed-sequence gating: test i is *confirmed* iff it is significant and every earlier test
    was confirmed; after the first unconfirmed test the rest are reported, never confirmed."""
    out, open_ = [], True
    for name, c in results:
        sig = significant(c, alpha)
        out.append({"test": name, "significant": sig, "confirmed": bool(open_ and sig),
                    "gated": not open_, **({k: c[k] for k in ("a", "b", "diff", "ci", "p_signflip", "n_families",
                                                              "families_below_zero", "pod_weighted", "pod_ci",
                                                              "equivalent_3pt")} if c else {"missing": True})})
        open_ = open_ and sig
    return out


# ── read-outs ───────────────────────────────────────────────────────────


def g9_probs(t: dict) -> tuple[np.ndarray, ...]:
    """G-9 trees' distribution at the frozen selection (``score.g9_probs``)."""
    return score.g9_probs(t)


def fold_picks(fixed: dict[str, np.ndarray], probs: dict[str, tuple], g9s: dict[str, dict], tables: dict,
               k2_tables: dict | None = None) -> dict[str, dict[str, np.ndarray]]:
    """calibration -> ``k8s3:<approach>`` -> requests [n, 3] for a fold's models. ``fixed``: the
    arms' stored decodes (``FOLD_FIXED``); ``probs``: their distributions (``FOLD_JOINT``);
    ``g9s``: name (``g9-trees``, ``g9-trees-rm``) -> G-9 arrays incl. ``ref`` and ``levels``;
    ``tables``: calibration -> the fold's joint-emp (Tc, Tg); ``k2_tables``: k8s-2's."""
    out = {}
    for cal, tab in tables.items():
        p = {f"k8s3:{k}": np.asarray(v, dtype=int) for k, v in fixed.items()}
        for v, P in probs.items():
            p[f"k8s3:{v}|joint-emp"] = score.joint(P, tab)
            if k2_tables and v in FOLD_K2TAB:
                p[f"k8s3:{v}|joint-emp@k2tab"] = score.joint(P, k2_tables[cal])
        for name, t in g9s.items():
            p[f"k8s3:{name}"] = score.joint(g9_probs(t), tab)
        out[cal] = p
    return out


def reference_picks(probs: dict[str, tuple], stored: dict[str, np.ndarray], trees: dict, trees_v3: dict, kn: dict,
                    thr_jev: float, tables: dict) -> dict[str, dict[str, np.ndarray]]:
    """calibration -> ``k8s2:<approach>`` -> requests [n, 3]: H-2's frozen approaches
    (``score.frozen_picks``: ``probs`` gbt-dist / jev-pointer / rl-pointer, ``stored`` static /
    rules / rules-sized / gbt-dist, ``trees`` G-9 v1, ``kn`` the pool / gate / RL knobs), the
    decision model as its station decoded it (stored no-GPU threshold), and the k8s-2 comparison
    trees on features v3 (``probs['gbt-dist-v3']``, ``stored['gbt-dist-v3']``, ``trees_v3``)."""
    base = score.frozen_picks(probs, stored, trees, kn, tables)
    out = {}
    for cal, tab in tables.items():
        p = {f"k8s2:{k}": v for k, v in base[cal].items()}
        p["k8s2:jev-pointer"] = od.decode_stations(*probs["jev-pointer"], thr_jev)
        p["k8s2:gbt-dist-v3"] = np.asarray(stored["gbt-dist-v3"], dtype=int)
        p["k8s2:gbt-dist-v3|joint-emp"] = score.joint(probs["gbt-dist-v3"], tab)
        p["k8s2:g9-trees-v3"] = score.joint(g9_probs(trees_v3), tab)
        out[cal] = p
    return out


# ── fold aggregates ─────────────────────────────────────────────────────


def group_masks(origin, split, platform, run_idx) -> dict[str, np.ndarray]:
    """``<group>/<platform slice>`` -> mask: the four evaluated groups (k8s-2 test, k8s-2 unseen,
    new test, new held-out) x Job / Flyte / all / Job first runs."""
    origin, split = np.asarray(origin), np.asarray(split)
    groups = {"k8s2-test": (origin == "k8s2") & (split == "test"), "k8s2-ood": (origin == "k8s2") & (split == "ood"),
              "new-test": (origin == "add") & (split == "test"), "new-heldout": (origin == "add") & (split == "ood3")}
    plats = score.slice_masks(platform, run_idx)
    return {f"{g}/{p}": gm & pm for g, gm in groups.items() for p, pm in plats.items()}


def family_stats(masks: dict[str, np.ndarray], fam, ratio: dict[str, np.ndarray], first_ok: dict[str, np.ndarray],
                 min_cost: np.ndarray) -> dict:
    """slice -> family -> {"n", "min" (cheapest cost), "a": approach -> [sum ratio, sum cost,
    first-attempt successes]}. Cost = ratio x cheapest cost (``reward_tensor``'s definition)."""
    fam = np.asarray(fam)
    mc = np.asarray(min_cost, dtype=float)
    out: dict = {}
    for sl, m in masks.items():
        if not m.any():
            continue
        d = out[sl] = {}
        for f in sorted(set(fam[m].tolist())):
            mm = m & (fam == f)
            d[f] = {"n": int(mm.sum()), "min": float(mc[mm].sum()),
                    "a": {a: [float(r[mm].sum()), float((r[mm] * mc[mm]).sum()), int(np.asarray(first_ok[a])[mm].sum())]
                          for a, r in ratio.items()}}
    return out


def summarize(fams: dict[str, dict], approach: str) -> dict:
    """Regret (pod mean), dollar regret, first-attempt failure over `fams`, and the family-mean regret."""
    keys = [f for f, e in fams.items() if approach in e["a"] and e["n"]]
    if not keys:
        return {"n": 0}
    n = sum(fams[f]["n"] for f in keys)
    s = sum(fams[f]["a"][approach][0] for f in keys)
    c = sum(fams[f]["a"][approach][1] for f in keys)
    mn = sum(fams[f]["min"] for f in keys)
    ok = sum(fams[f]["a"][approach][2] for f in keys)
    return {"n": n, "families": len(keys), "regret": s / n - 1, "dollar_regret": c / max(mn, 1e-12) - 1,
            "first_attempt_fail": 1 - ok / n,
            "family_mean_regret": float(np.mean([fams[f]["a"][approach][0] / fams[f]["n"] - 1 for f in keys]))}


def merge_fams(parts: list[dict[str, dict]], disjoint: bool = False) -> dict[str, dict]:
    """Sum family entries across folds (``disjoint``: each family must come from one fold only)."""
    out: dict[str, dict] = {}
    for p in parts:
        for f, e in p.items():
            if f in out:
                if disjoint:
                    raise ValueError(f"family {f} held out by two folds")
                o = out[f]
                o["n"] += e["n"]
                o["min"] += e["min"]
                for a, v in e["a"].items():
                    if a in o["a"]:
                        o["a"][a] = [x + y for x, y in zip(o["a"][a], v)]
                o["a"] = {a: v for a, v in o["a"].items() if a in e["a"]}
            else:
                out[f] = {"n": e["n"], "min": e["min"], "a": {a: list(v) for a, v in e["a"].items()}}
    return out


def stratum(fams: dict[str, dict], name: str) -> dict[str, dict]:
    """The families of one source stratum (``cpu`` = CPU-node, ``gpu``)."""
    return {f: e for f, e in fams.items() if f.split(":", 1)[0] == name}


# ── the pooled report ───────────────────────────────────────────────────


def _heldout(folds: list[dict], cal: str, label: str, sl: str) -> dict[str, dict]:
    return merge_fams([f["stats"].get(cal, {}).get(label, {}).get(sl, {}) for f in folds], disjoint=True)


def tests_for(fams: dict[str, dict], nboot: int = B) -> dict:
    """The ordered tests and the secondary contrasts over one set of families."""
    ordered = ordered_tests([(name, contrast(fams, a, b, nboot)) for name, a, b in ORDERED])
    sec = {}
    for a, b in SECONDARY_PAIRS:
        c = contrast(fams, a, b, nboot)
        if c is not None:
            sec[f"{a} - {b}"] = {k: v for k, v in c.items() if k != "family_diffs"}
    return {"ordered": ordered, "secondary": sec}


def curve_report(curves: list[dict], nboot: int = B) -> dict:
    """The trees' learning curve pooled over folds: per number of addendum training families k,
    each held-out family's regret (mean over that k's draws), its equal-weight mean per stratum;
    the per-family least-squares slope of regret on k, its family mean, interval and sign-flip p."""
    out: dict = {"approaches": {}}
    for a in CURVE_APPROACHES:
        per: dict[str, dict[int, list[float]]] = {}  # family -> k -> regrets over draws
        for c in curves:
            for pt in c["points"]:
                for f, e in pt["stats"].get("new-heldout/job", {}).items():
                    if a in e["a"] and e["n"]:
                        per.setdefault(f, {}).setdefault(int(pt["k"]), []).append(e["a"][a][0] / e["n"] - 1)
        res: dict = {}
        for st in STRATA:
            fams = {f: v for f, v in per.items() if f.split(":", 1)[0] == st}
            if not fams:
                continue
            ks = sorted({k for v in fams.values() for k in v})
            curve = {str(k): float(np.mean([np.mean(v[k]) for v in fams.values() if k in v])) for k in ks}
            slopes = []
            for v in fams.values():
                kk = np.array(sorted(v), dtype=float)
                if len(kk) >= 2:
                    yy = np.array([np.mean(v[int(k)]) for k in kk])
                    slopes.append(float(np.polyfit(kk, yy, 1)[0]))
            lo, hi = family_boot(slopes, nboot)
            res[st] = {"families": len(fams), "regret_by_k": curve,
                       "slope_per_family": float(np.mean(slopes)) if slopes else float("nan"),
                       "slope_ci": [lo, hi], "slope_p_signflip": sign_flip_p(slopes) if slopes else float("nan")}
        out["approaches"][a] = res
    return out


def report(folds: list[dict], curves: list[dict] | None = None, nboot: int = B) -> dict:
    """The pooled analysis over the fold aggregates (``fold_aggregate``'s JSON) -- aggregates only."""
    ks = sorted(int(f["fold"]) for f in folds)
    out: dict = {"folds": ks, "heldout_families": {str(f["fold"]): f["heldout_families"] for f in folds}}
    # the primary: Job pods, k8s-2 calibration, tree label, CPU-node families held out once
    prim = stratum(_heldout(folds, PRIMARY_CAL, PRIMARY_LABEL, PRIMARY_SLICE), PRIMARY_STRATUM)
    out["primary"] = {"population": f"{len(prim)} CPU-node new families, each from the fold that held it out; "
                                    f"{PRIMARY_SLICE}, {PRIMARY_CAL}, label {PRIMARY_LABEL}",
                      "families": sorted(prim), **tests_for(prim, nboot)}
    # the same tests elsewhere: GPU stratum, the recalibrated scorer, the ru_maxrss label, other pods
    out["sensitivity"] = {}
    for cal in CALIBRATIONS:
        for label in LABELS:
            for plat in PLATFORM_SLICES:
                sl = f"new-heldout/{plat}"
                fams = _heldout(folds, cal, label, sl)
                for st in STRATA:
                    if (cal, label, sl, st) == (PRIMARY_CAL, PRIMARY_LABEL, PRIMARY_SLICE, PRIMARY_STRATUM):
                        continue
                    sub = stratum(fams, st)
                    if sub:
                        out["sensitivity"][f"{st} | {cal} | {label} | {plat}"] = tests_for(sub, nboot)
    # leaderboards: per group, Job / Flyte / all, k8s-2 calibration and rt-k8sval-3, per fold and pooled
    boards: dict = {}
    for cal in CALIBRATIONS:
        for label in LABELS:
            for g in GROUPS:
                if label != PRIMARY_LABEL and g not in RAW_GROUPS:
                    continue
                for plat in PLATFORM_SLICES:
                    sl = f"{g}/{plat}"
                    parts = [f["stats"].get(cal, {}).get(label, {}).get(sl, {}) for f in folds]
                    if not any(parts):
                        continue
                    approaches = sorted({a for p in parts for e in p.values() for a in e["a"]})
                    pooled = merge_fams(parts, disjoint=(g == "new-heldout"))
                    boards[f"{cal} | {label} | {sl}"] = {
                        "pooled": {a: summarize(pooled, a) for a in approaches},
                        "per_fold": {str(f["fold"]): {a: summarize(p, a) for a in approaches}
                                     for f, p in zip(folds, parts) if p},
                        "strata": {st: {a: summarize(stratum(pooled, st), a) for a in approaches} for st in STRATA
                                   if stratum(pooled, st)}}
    out["leaderboards"] = boards
    out["counts"] = {str(f["fold"]): f.get("counts", {}) for f in folds}
    out["knobs"] = {str(f["fold"]): f.get("knobs", {}) for f in folds}
    if curves:
        out["learning_curve"] = curve_report(curves, nboot)
    return out


# ── markdown ────────────────────────────────────────────────────────────


def _pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}"


def _ci(t: dict) -> str:
    if t.get("missing"):
        return "missing"
    return (f"{100 * t['diff']:+.1f} [{100 * t['ci'][0]:+.1f}, {100 * t['ci'][1]:+.1f}], p = {t['p_signflip']:.4f}, "
            f"{t['families_below_zero']}/{t['n_families']} below 0; pod-weighted {100 * t['pod_weighted']:+.1f}")


def markdown(rep: dict) -> str:
    out = ["# k8s-3: the pre-registered analysis", ""]
    pr = rep["primary"]
    out += ["## Ordered tests (primary)", "", f"Population: {pr['population']}.", "",
            "| test | contrast | difference [95% family CI], sign-flip p | significant | confirmed |",
            "|---|---|---|---|---|"]
    for t in pr["ordered"]:
        out.append(f"| {t['test']} | {t.get('a', '')} - {t.get('b', '')} | {_ci(t)} | {t['significant']} | "
                   f"{'**yes**' if t['confirmed'] else ('not tested (gated)' if t['gated'] else 'no')} |")
    out += ["", "Secondary contrasts (same population; never gating):", "", "| contrast | difference |", "|---|---|"]
    out += [f"| {k} | {_ci(v)} |" for k, v in pr["secondary"].items()]
    out.append("")
    out += ["## Sensitivity and the GPU stratum (ordered tests, reported only)", "",
            "| stratum, calibration, label, pods | Q-A | Q-B | Q-C |", "|---|---|---|---|"]
    for k, v in rep["sensitivity"].items():
        out.append(f"| {k} | " + " | ".join(_ci(t) for t in v["ordered"]) + " |")
    out.append("")
    for key, b in rep["leaderboards"].items():
        if not key.startswith(PRIMARY_CAL) or "/job-first" in key:
            continue
        out += [f"## Leaderboard: {key} (pooled over folds)", "",
                "| approach | regret | dollar regret | 1st-attempt fail | family-mean regret | n | families |",
                "|---|---|---|---|---|---|---|"]
        rows = sorted(((a, s) for a, s in b["pooled"].items() if s.get("n")), key=lambda x: x[1]["regret"])
        out += [f"| {a} | {_pct(s['regret'])} | {_pct(s['dollar_regret'])} | {_pct(s['first_attempt_fail'])} | "
                f"{_pct(s['family_mean_regret'])} | {s['n']} | {s['families']} |" for a, s in rows]
        out.append("")
    if "learning_curve" in rep:
        out += ["## Trees: regret on held-out families by number of addendum training families", "",
                "| approach | stratum | regret by k | slope per family [95% CI], p |", "|---|---|---|---|"]
        for a, res in rep["learning_curve"]["approaches"].items():
            for st, r in res.items():
                curve = ", ".join(f"{k}: {_pct(v)}" for k, v in r["regret_by_k"].items())
                out.append(f"| {a} | {st} ({r['families']}) | {curve} | {100 * r['slope_per_family']:+.2f} "
                           f"[{100 * r['slope_ci'][0]:+.2f}, {100 * r['slope_ci'][1]:+.2f}], "
                           f"p = {r['slope_p_signflip']:.4f} |")
        out.append("")
    out += ["## Counts", "", "```"]
    out += [json.dumps(rep.get("counts", {}), indent=1, default=float)[:6000], "```", ""]
    return "\n".join(out)


__all__ = ["ORDERED", "SECONDARY_PAIRS", "contrast", "family_boot", "family_stats", "fold_picks", "group_masks",
           "markdown", "merge_fams", "ordered_tests", "pod_boot", "reference_picks", "report", "sign_flip_p",
           "summarize"]
