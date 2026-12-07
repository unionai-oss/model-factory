"""H-2's sealed scorer, the logic: frozen approaches read out on new rows, and aggregates only.

Everything here is fixed by the pre-registration
(``research_log/2026-12-03-round-25-h2-preregistration.md``) and was written before the look:

- ``frozen_picks``: every pre-registered approach's request [n, 3] from the frozen models'
  outputs on the evaluated rows (nothing is fit on them). ``joint-emp`` read-outs use the k8s-2
  validation pods' per-cell cost tables of the calibration they are scored under
  (``g8_g9.g89_eval``'s convention), so they come out per calibration.
- ``aggregate``: per approach, per slice (Job pods, Flyte pods, all, Job first runs) and per
  calibration, the mean per-pod regret against the cheapest request, the dollar regret, the
  first-attempt failure rate and per-family means; the paired differences against
  ``rules-sized`` and ``g9-trees`` with a family-clustered bootstrap interval (10,000 resamples
  of families, pod-weighted) and the exact two-sided sign-flip test over family means.
- ``decision``: the pre-registered decision rules, applied to the primary comparison.

No function here returns a per-pod value to its caller's caller: ``aggregate`` is the only
output of ``score_private`` (``score_stations``).
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from ..bench.hybrid import log_pool
from ..bench_all import g8_g9
from ..bench_all import offline_decode as od

#: The pre-registered approaches, primary first, then the secondary ones in their order.
PRIMARY = ("g9-trees", "rules-sized")
SECONDARY = ("jev-pointer|joint-emp", "pool-jev-pointer|joint-emp", "gate-rl-pointer", "rl-pointer-argmax",
             "gbt-dist", "gbt-dist|joint-emp", "rules", "static")
APPROACHES = PRIMARY + SECONDARY
#: G-9 trees as frozen in round 25 (``rt-g9-trees-2``'s selection): novelty quantile, kappa.
G9_Q, G9_KAPPA = 0.9, 0.3
CALIBRATIONS = ("k8s-2", "rt-k8sval-3")
PRIMARY_CAL = "k8s-2"
SLICES = ("job", "flyte", "all", "job-first")
PRIMARY_SLICE = "job"
REFERENCES = ("rules-sized", "g9-trees")
B = 10_000
SEED = 0


def family_key(row: dict) -> str:
    return f"{row['source']}:{row['family']}"


# ── statistics ──────────────────────────────────────────────────────────


def cluster_boot(values: np.ndarray, fam: np.ndarray, b: int = B, seed: int = SEED) -> tuple[float, float]:
    """95% percentile interval of the pod-weighted mean, families resampled with replacement."""
    values, fam = np.asarray(values, dtype=float), np.asarray(fam)
    fams = sorted(set(fam.tolist()))
    S = np.array([values[fam == f].sum() for f in fams])
    N = np.array([(fam == f).sum() for f in fams], dtype=float)
    W = np.random.default_rng(seed).multinomial(len(fams), np.full(len(fams), 1 / len(fams)), size=b)
    est = (W @ S) / np.maximum(W @ N, 1e-12)
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def sign_flip_p(family_means) -> float:
    """Exact two-sided sign-flip p over every one of the 2^F sign assignments of the family means."""
    d = np.asarray(family_means, dtype=float)
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=len(d))))
    stats = np.abs((signs * d).mean(1))
    return float(np.mean(stats >= abs(d.mean()) - 1e-12))


def paired(a: np.ndarray, b: np.ndarray, fam: np.ndarray, nboot: int = B, seed: int = SEED) -> dict:
    """a - b per pod: the pod-weighted mean, its family-clustered interval, the sign-flip p."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    fam = np.asarray(fam)
    fams = sorted(set(fam.tolist()))
    fm = {f: float(d[fam == f].mean()) for f in fams}
    lo, hi = cluster_boot(d, fam, nboot, seed)
    return {"diff": float(d.mean()), "ci": [lo, hi], "p_signflip": sign_flip_p(list(fm.values())),
            "n": int(len(d)), "n_families": len(fams), "families_below_zero": int(sum(v < 0 for v in fm.values())),
            "family_diffs": fm}


def decision(ci: list[float], p: float) -> str:
    """The pre-registered rules 1-3 on the primary comparison."""
    if ci[1] < 0 and p < 0.05:
        return "rule 1: the residual beats the rule on new code"
    if ci[0] > 0:
        return "rule 3: the residual is worse than the rule"
    if ci[0] <= 0 <= ci[1]:
        return "rule 2: the residual is level with the rule"
    return "none of rules 1-3 (interval below zero but sign-flip p >= 0.05): level with the rule, not shown to beat it"


# ── the frozen approaches ───────────────────────────────────────────────


def pool(PA: tuple, PB: tuple, w: float) -> tuple[np.ndarray, ...]:
    """``hybrid.log_pool`` per pod and axis (``stations.pool_all``)."""
    return tuple(np.stack([log_pool(a[i], b[i], w) for i in range(len(a))]) for a, b in zip(PA, PB))


def g9_probs(t: dict) -> tuple[np.ndarray, ...]:
    """G-9 trees' distribution at the frozen selection: shrinkage of the novelty against the
    validation rows' q-quantile kNN distance (``t['ref']``)."""
    s = g8_g9.shrinkage(g8_g9.novelty(t["knn"], t["ref"]), G9_KAPPA)
    return g8_g9.trees_probs(t["rule_l2"], t["rule_gpu"], [t["Q0"], t["Q1"], t["Q2"]], t["p_gpu"], s, t["levels"])


def joint(P: tuple, tables: tuple) -> np.ndarray:
    tc, tg = tables
    return od.decode_joint(od.expected_ratio(*P, tc, tg), P[2])


def frozen_picks(probs: dict, stored: dict, trees: dict, kn: dict, tables: dict) -> dict[str, dict[str, np.ndarray]]:
    """calibration -> approach -> requests [n, 3].

    ``probs``: (PM, PC, PG) of ``gbt-dist``, ``jev-pointer`` and ``rl-pointer`` (their own
    temperatures). ``stored``: the refit CPU arms' requests (``static``, ``rules``,
    ``rules-sized``, ``gbt-dist``). ``trees``: G-9's per-pod arrays (rule, quantiles, P(GPU), kNN
    distance) and the frozen ``ref``/``levels``. ``kn``: the stored knobs -- ``w_jev``/``w_rl``
    (the pools' tree weights), ``thr_rl`` (RL's no-GPU threshold), ``gate_tau`` and the gate's
    kNN signal ``gate_signal`` [n]. ``tables``: calibration -> joint-emp (Tc, Tg)."""
    fixed = {k: np.asarray(stored[k], dtype=int) for k in ("rules-sized", "gbt-dist", "rules", "static")}
    rl = probs["rl-pointer"]
    inner = od.decode_argmax(*pool(probs["gbt-dist"], rl, kn["w_rl"]))  # pool-rl-pointer-argmax
    outer = od.decode_stations(*rl, kn["thr_rl"])  # rl-pointer
    novel = np.asarray(kn["gate_signal"], dtype=float) > kn["gate_tau"]
    fixed["gate-rl-pointer"] = np.where(novel[:, None], outer, inner)
    fixed["rl-pointer-argmax"] = od.decode_argmax(*rl)
    g9 = g9_probs(trees)
    pj = pool(probs["gbt-dist"], probs["jev-pointer"], kn["w_jev"])
    out = {}
    for cal, tab in tables.items():
        p = dict(fixed)
        p["g9-trees"] = joint(g9, tab)
        p["jev-pointer|joint-emp"] = joint(probs["jev-pointer"], tab)
        p["pool-jev-pointer|joint-emp"] = joint(pj, tab)
        p["gbt-dist|joint-emp"] = joint(probs["gbt-dist"], tab)
        out[cal] = {k: p[k] for k in APPROACHES}
    return out


# ── aggregates ──────────────────────────────────────────────────────────


def slice_masks(platform: np.ndarray, run_idx: np.ndarray) -> dict[str, np.ndarray]:
    platform, run_idx = np.asarray(platform), np.asarray(run_idx)
    job = platform == "k8s"
    return {"job": job, "flyte": platform == "flyte", "all": np.ones(len(platform), bool),
            "job-first": job & (run_idx == 0)}


def summary(ratio: np.ndarray, cost: np.ndarray, min_cost: np.ndarray, first_ok: np.ndarray, fam: np.ndarray) -> dict:
    fams = sorted(set(fam.tolist()))
    return {"n": int(len(ratio)), "regret": float(ratio.mean() - 1),
            "dollar_regret": float(cost.sum() / max(min_cost.sum(), 1e-12) - 1),
            "first_attempt_fail": float(1 - first_ok.mean()),
            "family_regret": {f: float(ratio[fam == f].mean() - 1) for f in fams},
            "family_n": {f: int((fam == f).sum()) for f in fams}}


def aggregate(per: dict, min_cost: dict, fam, platform, run_idx, nboot: int = B) -> dict:
    """``per[cal][approach]`` = (ratio [n], first_ok [n]); ``min_cost[cal]`` [n]. Aggregates only."""
    fam = np.asarray(fam)
    masks = slice_masks(platform, run_idx)
    out: dict = {}
    for cal, by in per.items():
        mc = np.asarray(min_cost[cal], dtype=float)
        oc = out[cal] = {}
        for sl, m in masks.items():
            if not m.any():
                continue
            o = oc[sl] = {"approaches": {}, "paired": {}}
            for a, (r, ok) in by.items():
                r = np.asarray(r, dtype=float)
                o["approaches"][a] = summary(r[m], r[m] * mc[m], mc[m], np.asarray(ok, dtype=float)[m], fam[m])
            for ref in REFERENCES:
                for a in by:
                    if a != ref:
                        o["paired"][f"{a} - {ref}"] = paired(by[a][0][m], by[ref][0][m], fam[m], nboot)
    prim = out[PRIMARY_CAL][PRIMARY_SLICE]["paired"]["g9-trees - rules-sized"]
    rec = out.get("rt-k8sval-3", {}).get(PRIMARY_SLICE, {}).get("paired", {}).get("g9-trees - rules-sized")
    flip = rec is not None and math.copysign(1, rec["diff"]) != math.copysign(1, prim["diff"])
    out["primary"] = {"comparison": "g9-trees - rules-sized, Job pods, k8s-2", **prim,
                      "decision": decision(prim["ci"], prim["p_signflip"]),
                      "rt-k8sval-3": None if rec is None else {k: rec[k] for k in ("diff", "ci", "p_signflip")},
                      "rule 4: rt-k8sval-3 flips the sign": bool(flip)}
    return out


def ratio_of(R: np.ndarray, picks: np.ndarray) -> np.ndarray:
    """R [n, 17, 16, 18] at each pod's request."""
    return od.ratios_of(R, picks)


__all__ = ["APPROACHES", "aggregate", "paired", "sign_flip_p", "cluster_boot", "decision",
           "frozen_picks"]
