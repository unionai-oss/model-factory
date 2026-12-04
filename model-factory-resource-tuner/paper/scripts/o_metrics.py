"""Round 25, O-4 / O-5 / O-6 / O-7 / O-21 / O-22: metrics, statistics and memorization, from
the per-pod bundles ``o_metrics_collect.py`` fetched (``bench_all.offline_metrics``).

    uv run python paper/scripts/o_metrics.py <bundle dir> <out json>

Writes ``<out json>`` and ``paper/generated/tab_o*.tex``. Headline = the 3-seed mean: each
pod's ratio averaged over the seeds that have the approach (zero-shot ran once), with the
cluster bootstrap over that averaged ratio; every number is also given per seed.

Bootstraps are ``analyze.boot`` / ``analyze.boot_ratio``'s Poisson cluster bootstrap
(B = 2,000), with one weight matrix per (slice, clustering) shared by every approach, so
paired differences, rank intervals and P(top-k) use the same replicates.
"""
from __future__ import annotations

import gzip
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from resource_tuner.bench_all.offline_metrics import unpack  # noqa: E402

B = 2000
SEEDS = ("k2s1", "k2s2", "k2s3")
OUT_TEX = os.path.join(os.path.dirname(__file__), "..", "generated")
BASES = ("jev-pointer", "rl-pointer", "pool-jev-pointer", "pool-rl-pointer")
NAME = {"static": "static", "rules": "rules", "rules-sized": "rules-sized", "gbt-dist": "trees",
        "zeroshot-27b": "zero-shot 27B", "zeroshot-27b-json": "zero-shot 27B, JSON",
        "jev-pointer": "decision", "jev-pointer-argmax": "decision, argmax", "rl-pointer": "RL",
        "rl-pointer-argmax": "RL, argmax", "pool-jev-pointer": "pool$\\times$decision",
        "pool-jev-pointer-argmax": "pool$\\times$decision, argmax", "pool-rl-pointer": "pool$\\times$RL",
        "pool-rl-pointer-argmax": "pool$\\times$RL, argmax", "gate-rl-pointer": "gate",
        "code-lookup": "code-lookup", "code-lookup-cheap": "code-lookup (cheapest CPU)",
        "code-lookup-hist": "code-lookup + history", "gbt-dist-k8s": "trees, Job-only",
        "gbt-dist-flyte": "trees, Flyte-only", "jev-pointer-k8s": "decision, Job-only",
        "jev-pointer-flyte": "decision, Flyte-only"}


# ── loading ──────────────────────────────────────────────────────────────

class Seed:
    def __init__(self, path):
        with open(path) as f:
            b = unpack(f.read())
        self.meta, a = b["meta"], b["arrays"]
        self.variants = self.meta["variants"]
        self.full = self.meta["full"]
        P = self.meta["pods"]
        self.P = {k: np.asarray(v) for k, v in P.items()}
        self.n = len(P["run_id"])
        self.min_cost = a["min_cost"].astype(float)
        self.ratio = a["ratio"].astype(float)
        self.flags = a["flags"]
        self.cause = a["cause"]
        self.axis = a["axis"].astype(float)
        self.sens = a["sens"].astype(float)
        self.ratio_head = self.ratio.copy()
        self.failed_head = ((self.flags >> 2) & 1).astype(bool)
        for vi, i, rh, _fh in a["head"]:
            self.ratio_head[int(vi), int(i)] = rh

    def r(self, v, model="fix"):
        if v not in self.variants:
            return None
        x = (self.ratio if model == "fix" else self.ratio_head)[self.variants.index(v)]
        return x

    def flag(self, v, bit):
        return ((self.flags[self.variants.index(v)] >> bit) & 1).astype(float)

    def selected(self):
        """Each trained approach's read-out with the lower validation regret (all pods), as analyze.selected."""
        val = self.P["split"] == "val"
        out = {}
        for b in BASES:
            a, am = self.r(b), self.r(f"{b}-argmax")
            if a is None or am is None:
                continue
            out[b] = b if np.nanmean(a[val]) <= np.nanmean(am[val]) else f"{b}-argmax"
        return out


def mean_over_seeds(S, v, fn):
    xs = [fn(s, v) for s in S if v in s.variants]
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    st = np.vstack(xs)
    with np.errstate(invalid="ignore"):
        return np.nanmean(st, axis=0) if len(xs) > 1 else st[0]


# ── bootstrap machinery ─────────────────────────────────────────────────

class Boot:
    """Cluster Poisson bootstrap over the pods in ``mask``, clustered by ``keys``."""

    def __init__(self, mask, keys, seed=0, b=B):
        self.mask = np.asarray(mask, bool)
        k = np.asarray(keys)[self.mask]
        self.keys, self.inv = np.unique(k, return_inverse=True)
        self.K = len(self.keys)
        self.W = np.random.default_rng(seed).poisson(1.0, size=(b, self.K)).astype(float)

    def _sums(self, x):
        x = np.asarray(x, float)[self.mask]
        ok = ~np.isnan(x)
        s = np.bincount(self.inv[ok], weights=x[ok], minlength=self.K)
        n = np.bincount(self.inv[ok], minlength=self.K).astype(float)
        return s, n, x[ok]

    def mean(self, x):
        """[point, lo, hi] and the replicates of the mean of x (NaN dropped)."""
        s, n, xs = self._sums(x)
        if not len(xs):
            return None, None
        wn = self.W @ n
        # a replicate that draws no pod (all its clusters weighted 0) has no estimate; analyze.boot
        # scores it 0, which with 2-3 families pins a quantile at 0 (B-04's fragility)
        est = np.where(wn > 0, (self.W @ s) / np.maximum(wn, 1e-9), np.nan)
        return [float(xs.mean()), float(np.nanquantile(est, 0.025)), float(np.nanquantile(est, 0.975))], est

    def ratio(self, num, den):
        """sum(num)/sum(den) - 1, jointly resampled per cluster (analyze.boot_ratio)."""
        num, den = np.asarray(num, float), np.asarray(den, float)
        ok = self.mask & ~np.isnan(num) & ~np.isnan(den)
        sub = ok[self.mask]
        a = np.bincount(self.inv[sub], weights=num[ok], minlength=self.K)
        b = np.bincount(self.inv[sub], weights=den[ok], minlength=self.K)
        wb = self.W @ b
        est = np.where(wb > 0, (self.W @ a) / np.maximum(wb, 1e-9) - 1, np.nan)
        return [float(num[ok].sum() / den[ok].sum() - 1), float(np.nanquantile(est, 0.025)),
                float(np.nanquantile(est, 0.975))]


def ci(x):
    return None if x is None else [float(v) for v in x]


def pct(x, d=1):
    if x is None:
        return "---"
    if isinstance(x, (list, tuple)):
        x = x[0]
    return "---" if x is None or x != x else f"{100 * x:.{d}f}"


def pci(x, d=1, signed=False):
    if x is None:
        return "---"
    f = (lambda v: f"{100 * v:+.{d}f}") if signed else (lambda v: f"{100 * v:.{d}f}")
    return f"{f(x[0])}\\,{{\\scriptsize[{f(x[1])}, {f(x[2])}]}}"


def signflip(d, fam, mask):
    """Exact two-sided sign-flip test over family-mean differences; statistic: the pod-weighted mean."""
    d, fam = np.asarray(d, float)[mask], np.asarray(fam)[mask]
    ok = ~np.isnan(d)
    d, fam = d[ok], fam[ok]
    keys = sorted(set(fam))
    m = np.array([d[fam == k].mean() for k in keys])
    w = np.array([(fam == k).sum() for k in keys], float)
    obs = float((m * w).sum() / w.sum())
    G = len(keys)
    if G <= 12:  # exact: all 2^G flips
        signs = np.array(list(itertools.product((1, -1), repeat=G)), float)
    else:  # Monte Carlo (the test split's 26 families), the observed assignment included
        signs = np.random.default_rng(2).choice((1.0, -1.0), size=(20000, G))
        signs[0] = 1.0
    T = (signs * m * w).sum(1) / w.sum()
    return {"G": G, "stat": obs, "p": float(np.mean(np.abs(T) >= abs(obs) - 1e-12)),
            "n_fam_neg": int((m < 0).sum()), "fam_means": dict(zip(keys, m.round(5).tolist()))}


# ── analyses ────────────────────────────────────────────────────────────

def masks(s):
    P = s.P
    job = P["platform"] == "k8s"
    return {"test": job & (P["split"] == "test"), "ood": job & (P["split"] == "ood"),
            "val": job & (P["split"] == "val")}


def fam_key(P):
    return np.char.add(np.char.add(P["source"].astype(str), ":"), P["family"].astype(str))


def merged_duckdb(fk):
    return np.where(np.char.endswith(fk.astype(str), ":duckdb_sql"), "duckdb_sql", fk)


def metric_row(s, v, mask, boots, model="fix"):
    """O-4's companion metrics for one approach on one slice."""
    r = s.r(v, model)
    x = r[mask]
    ok = ~np.isnan(x)
    if not ok.any():
        return None
    x = x[ok]
    mc = s.min_cost[mask][ok]
    cpu_node = (s.P["source"][mask][ok] != "gpu")
    flags = s.flags[s.variants.index(v)][mask][ok]
    cause = s.cause[s.variants.index(v)][mask][ok]
    reg = x - 1
    tail = x > 10
    q = np.sort(x)
    cvar = q[int(np.floor(0.9 * len(q))):].mean() - 1
    out = {"n": int(len(x)), "regret": boots["task"].mean(r - 1)[0],
           "dollar": boots["task"].ratio(r * s.min_cost, np.where(np.isnan(r), np.nan, s.min_cost)),
           "capped": float(np.minimum(x, 20).mean() - 1), "geo": float(np.exp(np.log(np.maximum(x, 1e-9)).mean()) - 1),
           "median": float(np.median(x) - 1), "p95": float(np.quantile(x, 0.95)), "p99": float(np.quantile(x, 0.99)),
           "cvar90": float(cvar), "first_fail": float(1 - (flags & 1).mean()),
           "oom_first_cpu": float(((flags >> 5) & 1)[cpu_node].mean()) if cpu_node.any() else None,
           "exhaust": float(((flags >> 1) & 1).mean()), "exhaust_head": float(((flags >> 2) & 1).mean()),
           "over": float(((flags >> 3) & 1).mean()),
           "gpu_on_cpu": float(((flags >> 4) & 1)[cpu_node].mean()) if cpu_node.any() else None,
           "tail_share": float(reg[tail].sum() / max(reg.sum(), 1e-12)), "tail_n": int(tail.sum()),
           "tail_by_cause": {c: float(reg[tail & (cause == k)].sum() / max(reg.sum(), 1e-12))
                             for k, c in enumerate(s.meta["causes"]) if k and (tail & (cause == k)).any()},
           "usd_per_1k": float(1000 * (x * mc).mean()), "usd_cheap_per_1k": float(1000 * mc.mean())}
    if "fam" in boots:
        out["regret_fam"] = boots["fam"].mean(r - 1)[0]
        out["dollar_fam"] = boots["fam"].ratio(r * s.min_cost, np.where(np.isnan(r), np.nan, s.min_cost))
    return out


class Avg:
    """A pseudo-seed whose ratio is the per-pod mean over seeds (the 3-seed headline)."""

    def __init__(self, S):
        s0 = S[0]
        self.P, self.n, self.min_cost, self.meta = s0.P, s0.n, s0.min_cost, s0.meta
        names = sorted(set().union(*(s.variants for s in S)))
        self.variants = names
        self.full = sorted(set().union(*(s.full for s in S)))
        self.S = S
        self.ratio = np.vstack([mean_over_seeds(S, v, lambda s, v: s.r(v)) for v in names])
        self.ratio_head = np.vstack([mean_over_seeds(S, v, lambda s, v: s.r(v, "head")) for v in names])
        # flags/causes: from the seeds (rates average linearly); keep seed 1's for per-pod causes
        self.flags = np.vstack([next(s.flags[s.variants.index(v)] for s in S if v in s.variants) for v in names])
        self.cause = np.vstack([next(s.cause[s.variants.index(v)] for s in S if v in s.variants) for v in names])

    def r(self, v, model="fix"):
        return (self.ratio if model == "fix" else self.ratio_head)[self.variants.index(v)] if v in self.variants else None

    def axis_of(self, v):
        xs = [s.axis[s.full.index(v)] for s in self.S if v in s.full]
        return np.nanmean(np.stack(xs), axis=0) if xs else None

    def sens_of(self, v):
        xs = [s.sens[s.full.index(v)] for s in self.S if v in s.full]
        return np.nanmean(np.stack(xs), axis=0) if xs else None


def axis_of(s, v):
    if isinstance(s, Avg):
        return s.axis_of(v)
    return s.axis[s.full.index(v)] if v in s.full else None


def sens_of(s, v):
    if isinstance(s, Avg):
        return s.sens_of(v)
    return s.sens[s.full.index(v)] if v in s.full else None


def leaderboard(sel):
    return ["static", "rules", "rules-sized", "gbt-dist"] + [sel.get(b, b) for b in BASES] + ["gate-rl-pointer"]


def analyze_one(s, sel, zs_ids, is_avg=False):
    """Every O-item on one seed (or the seed average)."""
    M = masks(s)
    P = s.P
    fk = fam_key(P)
    out = {}
    LEAD = [v for v in leaderboard(sel) if v in s.variants]
    LEAD_X = LEAD + [v for v in ("code-lookup", "code-lookup-cheap", "code-lookup-hist", "zeroshot-27b") if v in s.variants]
    ALLRO = [v for v in ("static", "rules", "rules-sized", "gbt-dist", "jev-pointer", "jev-pointer-argmax",
                         "rl-pointer", "rl-pointer-argmax", "pool-jev-pointer", "pool-jev-pointer-argmax",
                         "pool-rl-pointer", "pool-rl-pointer-argmax", "gate-rl-pointer", "code-lookup",
                         "code-lookup-cheap", "code-lookup-hist", "zeroshot-27b") if v in s.variants]
    boots = {}
    for sp in ("test", "ood"):
        boots[sp] = {"task": Boot(M[sp], P["task"]), "prog": Boot(M[sp], P["program"]),
                     "fam": Boot(M[sp], fk), "fam6": Boot(M[sp], merged_duckdb(fk))}

    # O-4: the metric companion table (both cost models)
    o4 = {}
    for v in ALLRO:
        o4[v] = {}
        for sp in ("test", "ood"):
            bb = {"task": boots[sp]["task"]}
            if sp == "ood":
                bb["fam"] = boots[sp]["fam"]
            row = metric_row(s, v, M[sp], bb)
            if row is None:
                continue
            row["regret_head"] = float(np.nanmean(s.r(v, "head")[M[sp]]) - 1)
            row["dollar_head"] = boots[sp]["task"].ratio(s.r(v, "head") * s.min_cost,
                                                         np.where(np.isnan(s.r(v, "head")), np.nan, s.min_cost))[0]
            o4[v][sp] = row
    out["o4"] = o4
    # every approach on the zero-shot sample (seed 1's sample of Job pods)
    zs = np.isin(P["run_id"], list(zs_ids))
    o4zs = {}
    for v in ALLRO:
        o4zs[v] = {}
        for sp in ("test", "ood"):
            m = M[sp] & zs
            if not m.any():
                continue
            bt = Boot(m, P["task"])
            r = s.r(v)
            o4zs[v][sp] = {"n": int((m & ~np.isnan(r)).sum()), "regret": bt.mean(r - 1)[0],
                           "dollar": bt.ratio(r * s.min_cost, np.where(np.isnan(r), np.nan, s.min_cost))}
            if sp == "ood":
                bf = Boot(m, fk)
                o4zs[v][sp]["regret_fam"] = bf.mean(r - 1)[0]
                o4zs[v][sp]["dollar_fam"] = bf.ratio(r * s.min_cost, np.where(np.isnan(r), np.nan, s.min_cost))
    out["o4_zs"] = o4zs

    # O-5: by family; family-clustered best; sign flips; reweightings; rank intervals
    o5 = {"family": {}, "worst": {}, "vs_best": {}, "rank": {}}
    for sp in ("test", "ood"):
        fams = sorted(set(fk[M[sp]]))
        tab = {}
        for f in fams:
            m = M[sp] & (fk == f)
            tab[f] = {"n": int(m.sum()), **{v: float(np.nanmean(s.r(v)[m]) - 1) for v in LEAD_X}}
        o5["family"][sp] = tab
        o5["worst"][sp] = {v: max(((tab[f][v], f) for f in fams), key=lambda t: t[0]) for v in LEAD_X}
        means = {v: float(np.nanmean(s.r(v)[M[sp]]) - 1) for v in LEAD}
        best = min(LEAD, key=lambda v: means[v])
        vb = {"best": best}
        for v in LEAD:
            if v == best:
                continue
            d = s.r(v) - s.r(best)
            vb[v] = {"diff": boots[sp]["task"].mean(d)[0], "diff_prog": boots[sp]["prog"].mean(d)[0],
                     "diff_fam": boots[sp]["fam"].mean(d)[0], "diff_fam6": boots[sp]["fam6"].mean(d)[0],
                     "signflip": signflip(d, fk, M[sp]), "signflip6": signflip(d, merged_duckdb(fk), M[sp])}
        o5["vs_best"][sp] = vb
        # rank intervals and P(top-k): cluster bootstrap (task, program, family) and Dirichlet reweightings
        rk = {}
        for cl in ("task", "prog", "fam"):
            est = np.vstack([boots[sp][cl].mean(s.r(v) - 1)[1] for v in LEAD])  # [A, B]
            est = est[:, ~np.isnan(est).any(0)]
            ranks = est.argsort(0).argsort(0) + 1
            rk[f"boot_{cl}"] = {v: {"p_top1": float((ranks[i] == 1).mean()), "p_top3": float((ranks[i] <= 3).mean()),
                                    "rank_ci": [int(np.quantile(ranks[i], 0.025)), int(np.quantile(ranks[i], 0.975))]}
                                for i, v in enumerate(LEAD)}
        rng = np.random.default_rng(1)
        fm = np.array([[tab[f][v] for f in fams] for v in LEAD])  # [A, F]
        cold = M[sp] & (P["n_history"] == 0)
        warm = M[sp] & (P["n_history"] > 0)
        cw = np.array([[np.nanmean(s.r(v)[cold]) - 1, np.nanmean(s.r(v)[warm]) - 1] for v in LEAD])
        cells = [(f, h) for f in fams for h in (0, 1)]
        jm = np.array([[np.nanmean(s.r(v)[M[sp] & (fk == f) & ((P["n_history"] > 0) == bool(h))]) - 1
                        if (M[sp] & (fk == f) & ((P["n_history"] > 0) == bool(h))).any() else np.nan
                        for f, h in cells] for v in LEAD])
        for name, mat in (("dir_family", fm), ("dir_coldwarm", cw), ("dir_joint", jm)):
            okc = ~np.isnan(mat).any(0)
            mat = mat[:, okc]
            w = rng.dirichlet(np.ones(mat.shape[1]), size=B)  # [B, F]
            sc = mat @ w.T  # [A, B]
            ranks = sc.argsort(0).argsort(0) + 1
            rk[name] = {v: {"p_top1": float((ranks[i] == 1).mean()), "p_top3": float((ranks[i] <= 3).mean()),
                            "rank_ci": [int(np.quantile(ranks[i], 0.025)), int(np.quantile(ranks[i], 0.975))]}
                        for i, v in enumerate(LEAD)}
        o5["rank"][sp] = rk
        o5.setdefault("means", {})[sp] = means
    out["o5"] = o5

    # O-6: program clustering, seen/new by corpus, first runs x seen/new, shares
    o6 = {"clusters": {}, "seen_corpus": {}, "seen_first": {}, "shares": {}}
    t = M["test"]
    for v in LEAD_X:
        r = s.r(v)
        o6["clusters"][v] = {cl: boots["test"][cl].mean(r - 1)[0] for cl in ("task", "prog", "fam")}
    o6["n_clusters"] = {cl: int(boots["test"][cl].K) for cl in ("task", "prog", "fam")}
    seen = P["seen"].astype(bool)
    for src in ("mem", "cpu", "gpu", "all"):
        for sv, want in (("seen", True), ("new", False)):
            m = t & (seen == want) & ((P["source"] == src) if src != "all" else True)
            if not m.any():
                continue
            bp = Boot(m, P["program"])
            o6["seen_corpus"][f"{src}/{sv}"] = {"n": int(m.sum()), **{v: bp.mean(s.r(v) - 1)[0] for v in LEAD_X}}
    for h in ("first", "history"):
        for sv, want in (("seen", True), ("new", False)):
            m = t & (seen == want) & ((P["n_history"] == 0) if h == "first" else (P["n_history"] > 0))
            if not m.any():
                continue
            bp = Boot(m, P["program"])
            o6["seen_first"][f"{h}/{sv}"] = {"n": int(m.sum()), **{v: bp.mean(s.r(v) - 1)[0] for v in LEAD_X}}
    for plat in ("k8s", "flyte"):
        for src in ("mem", "cpu", "gpu", "all"):
            m = (P["split"] == "test") & (P["platform"] == plat) & ((P["source"] == src) if src != "all" else True)
            tasks = sorted(set(P["task"][m]))
            ts = {tk: sv for tk, sv in zip(P["task"][m], seen[m])}
            o6["shares"][f"{plat}/{src}"] = {"pods": int(m.sum()), "seen_pods": float(seen[m].mean()),
                                            "tasks": len(tasks), "seen_tasks": float(np.mean([ts[x] for x in tasks])),
                                            "gpu_share_of_new_pods": None}
    m = (P["split"] == "test") & (P["platform"] == "k8s") & ~seen
    o6["shares"]["k8s/all"]["gpu_share_of_new_pods"] = float((P["source"][m] == "gpu").mean())
    out["o6"] = o6

    # O-7: code lookup against the leaders on seen code (decision rule 6)
    o7 = {}
    leaders = [v for v in LEAD if v not in ("static", "rules", "rules-sized")]
    subs = [("test/seen", t & seen), ("test/new", t & ~seen), ("test/all", t), ("ood/all", M["ood"])]
    subs += [(f"test/seen/{src}", t & seen & (P["source"] == src)) for src in ("mem", "cpu", "gpu")]
    subs += [("test/seen/history", t & seen & (P["n_history"] > 0)), ("test/seen/first", t & seen & (P["n_history"] == 0))]
    for sub, m in subs:
        bt, bp = Boot(m, P["task"]), Boot(m, P["program"])
        rec = {"n": int(m.sum())}
        for v in [x for x in ("code-lookup", "code-lookup-cheap", "code-lookup-hist") if x in s.variants]:
            rec[v] = {"regret": bt.mean(s.r(v) - 1)[0], "regret_prog": bp.mean(s.r(v) - 1)[0], "vs": {}}
            for L in leaders + ["rules-sized"]:
                d = s.r(v) - s.r(L)
                rec[v]["vs"][L] = {"diff": bt.mean(d)[0], "diff_prog": bp.mean(d)[0],
                                   "leader": bt.mean(s.r(L) - 1)[0], "leader_prog": bp.mean(s.r(L) - 1)[0]}
        o7[sub] = rec
    o7["matched"] = {sp: float(P["lookup_matched"][M[sp]].mean()) for sp in ("test", "ood")}
    out["o7"] = o7

    # O-21: per-axis decomposition and the top 1%
    o21 = {"axis": {}, "top1": {}}
    for v in LEAD_X:
        ax = axis_of(s, v)
        if ax is None:
            continue
        o21["axis"][v] = {}
        o21["top1"][v] = {}
        for sp in ("test", "ood"):
            m = M[sp]
            r = s.r(v)[m]
            a = ax[m]
            ok = ~np.isnan(r)
            base = r[ok].mean() - 1
            o21["axis"][v][sp] = {"regret": float(base), **{
                nm: float(base - (a[ok, k].mean() - 1)) for k, nm in enumerate(("mem", "cpu", "gpu"))}}
            # the top 1% of pods by ratio: by family, staging, dominant axis, cause
            idx = np.where(ok)[0]
            k = max(1, int(round(0.01 * len(idx))))
            top = idx[np.argsort(-r[idx])[:k]]
            dom = np.argmax(r[top, None] - a[top], axis=1)
            causes = s.cause[s.variants.index(v)][m][top]
            fam = fk[m][top]
            stg = P["staging"][m][top]

            def count(xs):
                u, c = np.unique(xs, return_counts=True)
                return dict(sorted(zip(u.tolist(), (c / len(xs)).round(4).tolist()), key=lambda t: -t[1]))
            o21["top1"][v][sp] = {"n": int(k), "share_of_regret": float((r[top] - 1).sum() / max((r[ok] - 1).sum(), 1e-12)),
                                  "min_ratio": float(r[top].min()), "family": count(fam), "staging": count(stg),
                                  "axis": count(np.array(["mem", "cpu", "gpu"])[dom]),
                                  "cause": count(np.array(s.meta["causes"])[causes])}
    out["o21"] = o21

    # O-22: intervals for the quoted cells of tab_cold, tab_corpus, tab_staging, tab_sens
    o22 = {"cold": {}, "corpus": {}, "staging": {}, "sens": {}, "cold_diff": {}, "sens_diff": {}}
    for v in LEAD_X:
        r = s.r(v)
        for sp in ("test", "ood"):
            for h in ("cold", "warm"):
                m = M[sp] & ((P["n_history"] == 0) if h == "cold" else (P["n_history"] > 0))
                rec = {"task": Boot(m, P["task"]).mean(r - 1)[0]}
                if sp == "ood":
                    rec["fam"] = Boot(m, fk).mean(r - 1)[0]
                o22["cold"].setdefault(v, {})[f"{sp}/{h}"] = rec
            for src in ("mem", "cpu", "gpu"):
                m = M[sp] & (P["source"] == src)
                rec = {"task": Boot(m, P["task"]).mean(r - 1)[0]}
                if sp == "ood":
                    rec["fam"] = Boot(m, fk).mean(r - 1)[0]
                o22["corpus"].setdefault(v, {})[f"{sp}/{src}"] = rec
        for st in ("init-disk", "init-tmpfs", "boto3-disk", "boto3-tmpfs"):
            m = M["test"] & (P["staging"] == st) & (P["source"] != "gpu")
            o22["staging"].setdefault(v, {})[st] = {"task": Boot(m, P["task"]).mean(r - 1)[0],
                                                    "prog": Boot(m, P["program"]).mean(r - 1)[0]}
        sv = sens_of(s, v)
        if sv is not None:
            for k, name in enumerate(s.meta["sens"]):
                for sp in ("test", "ood"):
                    rec = {"task": boots[sp]["task"].mean(sv[:, k] - 1)[0]}
                    if sp == "ood":
                        rec["fam"] = boots[sp]["fam"].mean(sv[:, k] - 1)[0]
                    o22["sens"].setdefault(v, {})[f"{name}/{sp}"] = rec
    # the quoted contrast: rules-sized against every trained approach on unseen pods with history
    m = M["ood"] & (P["n_history"] > 0)
    bt, bf = Boot(m, P["task"]), Boot(m, fk)
    for v in LEAD:
        if v in ("rules-sized", "static", "rules"):
            continue
        d = s.r("rules-sized") - s.r(v)
        o22["cold_diff"][f"rules-sized - {v}"] = {"diff": bt.mean(d)[0], "diff_fam": bf.mean(d)[0],
                                                  "signflip": signflip(d, fk, m)}
    sz = sens_of(s, "rules-sized")
    for v in LEAD:
        sv = sens_of(s, v)
        if v == "rules-sized" or sv is None or sz is None:
            continue
        for k, name in enumerate(s.meta["sens"]):
            if name not in ("oom5", "oom20"):
                continue
            d = sz[:, k] - sv[:, k]
            o22["sens_diff"][f"rules-sized - {v}/{name}/ood"] = {
                "diff": boots["ood"]["task"].mean(d)[0], "diff_fam": boots["ood"]["fam"].mean(d)[0],
                "signflip": signflip(d, fk, M["ood"])}
    out["o22"] = o22
    out["selected"] = sel
    out["lead"] = LEAD
    return out


def cf_intervals(seed_meta):
    """tab_cf's cells with task- and family-clustered intervals (O-22)."""
    cf = seed_meta.get("cf")
    if not cf:
        return None
    rows = {r["run_id"]: r for r in cf["rows"]}
    by = {}
    for rid, r in rows.items():
        base, st = rid.rsplit("#", 1)
        by.setdefault(base, {})[st] = r
    contrasts = {"medium": (("init-disk", "init-tmpfs"), ("boto3-disk", "boto3-tmpfs")),
                 "fetcher": (("init-disk", "boto3-disk"), ("init-tmpfs", "boto3-tmpfs"))}
    out = {}
    for v, mem in cf["mem"].items():
        for split in ("test", "ood"):
            for name, pairs in contrasts.items():
                moved, kept, exact, cl_m, cl_k, fm_m, fm_k = [], [], [], [], [], [], []
                for base, s in by.items():
                    first = next(iter(s.values()))
                    if first["split"] != split:
                        continue
                    fam = base.split(":")[0] + ":" + first["family"]
                    for a, b in pairs:
                        if a not in s or b not in s or s[a]["run_id"] not in mem or s[b]["run_id"] not in mem:
                            continue
                        dl = int(s[b]["label_mem"]) - int(s[a]["label_mem"])
                        dp = int(mem[s[b]["run_id"]]) - int(mem[s[a]["run_id"]])
                        if dl:
                            moved.append(float(np.sign(dp) == np.sign(dl))), exact.append(float(dp == dl))
                            cl_m.append(base), fm_m.append(fam)
                        else:
                            kept.append(float(dp == 0)), cl_k.append(base), fm_k.append(fam)
                rec = {}
                for key, vals, cl, fm in (("moved_direction", moved, cl_m, fm_m), ("moved_exact", exact, cl_m, fm_m),
                                          ("unmoved_kept", kept, cl_k, fm_k)):
                    if not vals:
                        continue
                    rec[key] = {"n": len(vals), "task": Boot(np.ones(len(vals), bool), cl).mean(vals)[0]}
                    if split == "ood":
                        rec[key]["fam"] = Boot(np.ones(len(vals), bool), fm).mean(vals)[0]
                out.setdefault(v, {})[f"{split}/{name}"] = rec
    return out


# ── LaTeX ───────────────────────────────────────────────────────────────

def tabular(cols, head, rows, groups=None):
    out = [f"\\begin{{tabular}}{{@{{}}{cols}@{{}}}}", "\\toprule"]
    if groups:
        out.append(groups)
    out += [" & ".join(head) + " \\\\", "\\midrule"]
    for r in rows:
        out.append("\\midrule" if r == "MID" else " & ".join(r) + " \\\\")
    out += ["\\bottomrule", "\\end{tabular}", ""]
    return "\n".join(out)


def write(name, s):
    os.makedirs(OUT_TEX, exist_ok=True)
    with open(os.path.join(OUT_TEX, name), "w") as f:
        f.write(s)
    print("wrote", name)


def tables(res):
    A = res["mean"]
    lead = A["lead"] + ["code-lookup"]
    # O-4: metric companion (3-seed mean)
    rows = []
    for v in lead:
        r = []
        for sp in ("test", "ood"):
            x = A["o4"].get(v, {}).get(sp)
            if not x:
                r += ["---"] * 8
                continue
            r += [pct(x["regret"]), pci(x["dollar"]), pct(x["median"]), f"{x['p95']:.1f}", pct(x["cvar90"], 0),
                  pct(x["first_fail"]), pct(x["over"]), pct(x["tail_share"], 0)]
        rows.append([NAME.get(v, v)] + r)
    head = ["approach"] + ["mean", "\\$ [CI]", "median", "p95", "CVaR$_{.9}$", "1st fail", "over", "$>$10"] * 2
    write("tab_o4_metrics.tex", tabular("l" + "r" * 16, head, rows,
          "& \\multicolumn{8}{c}{test (Job pods)} & \\multicolumn{8}{c}{unseen (Job pods)} \\\\\n"
          "\\cmidrule(lr){2-9}\\cmidrule(l){10-17}"))
    rows = []
    for v in lead:
        r = []
        for sp in ("test", "ood"):
            x = A["o4"].get(v, {}).get(sp)
            if not x:
                r += ["---"] * 6
                continue
            r += [pct(x["capped"]), pct(x["geo"]), pct(x.get("oom_first_cpu")), pct(x["exhaust"], 2),
                  pct(x["exhaust_head"], 2), pct(x.get("gpu_on_cpu"), 2)]
        rows.append([NAME.get(v, v)] + r)
    head = ["approach"] + ["capped", "geo", "OOM 1st", "exhaust", "exh.\\,HEAD", "GPU/CPU"] * 2
    write("tab_o4_risk.tex", tabular("l" + "r" * 12, head, rows,
          "& \\multicolumn{6}{c}{test} & \\multicolumn{6}{c}{unseen} \\\\\n\\cmidrule(lr){2-7}\\cmidrule(l){8-13}"))
    # zero-shot sample: $ regret columns
    S1 = res["seeds"]["k2s1"]
    rows = []
    for v in ["zeroshot-27b"] + lead:
        x = S1["o4_zs"].get(v, {})
        if not x.get("test"):
            continue
        rows.append([NAME.get(v, v), pct(x["test"]["regret"]), pct(x["test"]["dollar"]), pct(x["ood"]["regret"]),
                     pci(x["ood"]["dollar_fam"])])
    write("tab_o4_zs.tex", tabular("lrrrr", ["approach", "regret", "\\$", "regret", "\\$ [by family]"], rows,
          "& \\multicolumn{2}{c}{test} & \\multicolumn{2}{c}{unseen} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-5}"))
    # O-5: per family (3-seed mean)
    L = [v for v in A["lead"]] + ["code-lookup"]
    for sp, fn in (("test", "tab_o5_family_test.tex"), ("ood", "tab_o5_family_unseen.tex")):
        tab = A["o5"]["family"][sp]
        rows = []
        for f in sorted(tab):
            vals = [tab[f].get(v) for v in L]
            lo = min(x for x in vals[:-1] if x is not None)
            rows.append([f.replace("_", "\\_"), f"{tab[f]['n']:,}"] +
                        [("\\textbf{" + pct(x) + "}") if x is not None and abs(x - lo) < 1e-12 else pct(x) for x in vals])
        rows.append("MID")
        rows.append(["worst family", ""] + [pct(A["o5"]["worst"][sp][v][0]) for v in L])
        write(fn, tabular("lr" + "r" * len(L), ["family", "pods"] + [NAME.get(v, v) for v in L], rows))
    # O-5: rank / P(top-1)
    rows = []
    for v in A["lead"]:
        r = [NAME.get(v, v)]
        for sp in ("test", "ood"):
            rk = A["o5"]["rank"][sp]
            vb = A["o5"]["vs_best"][sp]
            d = vb.get(v)
            r += [pct(A["o5"]["means"][sp][v]),
                  f"{rk['boot_task'][v]['p_top1']:.2f}", f"{rk['dir_family'][v]['p_top1']:.2f}",
                  f"{rk['dir_family'][v]['p_top3']:.2f}",
                  "{}--{}".format(*rk["boot_fam"][v]["rank_ci"]),
                  "best" if d is None else (pci(d["diff_fam"], signed=True) if sp == "ood" else pci(d["diff_prog"], signed=True)),
                  "" if d is None else f"{d['signflip']['p']:.3f}"]
        rows.append(r)
    write("tab_o5_rank.tex", tabular("l" + "r" * 14, ["approach"] + ["mean", "$P_1$ task", "$P_1$ Dir", "$P_3$ Dir",
                                                                     "rank (fam)", "vs best", "$p$ flip"] * 2, rows,
          "& \\multicolumn{7}{c}{test (vs best: program-clustered)} & \\multicolumn{7}{c}{unseen (vs best: family-clustered)} \\\\\n"
          "\\cmidrule(lr){2-8}\\cmidrule(l){9-15}"))
    # O-6: clusterings and seen/new by corpus
    rows = []
    for v in A["lead"] + ["code-lookup"]:
        c = A["o6"]["clusters"].get(v)
        if c:
            rows.append([NAME.get(v, v), pci(c["task"]), pci(c["prog"]), pci(c["fam"])])
    n = A["o6"]["n_clusters"]
    write("tab_o6_clusters.tex", tabular("lrrr", ["approach", f"task ({n['task']:,})", f"program ({n['prog']:,})",
                                                  f"family ({n['fam']})"], rows))
    rows = []
    for v in A["lead"] + ["code-lookup"]:
        r = [NAME.get(v, v)]
        for src in ("mem", "cpu", "gpu"):
            for sv in ("seen", "new"):
                x = A["o6"]["seen_corpus"].get(f"{src}/{sv}", {}).get(v)
                r.append(pct(x))
        rows.append(r)
    nn = {k: A["o6"]["seen_corpus"][k]["n"] for k in A["o6"]["seen_corpus"]}
    write("tab_o6_seen_corpus.tex", tabular("lrrrrrr", ["approach"] + [f"{sv} ({nn.get(f'{src}/{sv}', 0):,})" for src in
                                                                       ("mem", "cpu", "gpu") for sv in ("seen", "new")], rows,
          "& \\multicolumn{2}{c}{RightSizeMem} & \\multicolumn{2}{c}{RightSizeCPU} & \\multicolumn{2}{c}{RightSizeGPU} \\\\\n"
          "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}"))
    # O-7
    rows = []
    for sub in ("test/seen", "test/new", "ood/all"):
        x = A["o7"][sub]
        for v in ("code-lookup", "code-lookup-hist"):
            if v not in x:
                continue
            for L_, d in x[v]["vs"].items():
                rows.append([sub, NAME.get(v, v), NAME.get(L_, L_), pct(x[v]["regret"]), pct(d["leader"]),
                             pci(d["diff"], signed=True), pci(d["diff_prog"], signed=True)])
            rows.append("MID")
    write("tab_o7_lookup.tex", tabular("lllrrrr", ["slice", "baseline", "against", "baseline", "against",
                                                   "diff [task]", "diff [program]"], rows[:-1]))
    # O-21: axis decomposition + calibration
    rows = []
    for v in A["lead"] + ["code-lookup"]:
        x = A["o21"]["axis"].get(v)
        if not x:
            continue
        rows.append([NAME.get(v, v)] + [pct(x[sp][k]) for sp in ("test", "ood") for k in ("regret", "mem", "cpu", "gpu")])
    write("tab_o21_axis.tex", tabular("lrrrrrrrr", ["approach"] + ["regret", "mem", "CPU", "GPU"] * 2, rows,
          "& \\multicolumn{4}{c}{test: regret removed by fixing} & \\multicolumn{4}{c}{unseen} \\\\\n"
          "\\cmidrule(lr){2-5}\\cmidrule(l){6-9}"))
    rows = []
    for v in ("gbt-dist", "jev-pointer", "rl-pointer", "pool-jev-pointer", "pool-rl-pointer"):
        c = res["calib_mean"].get(v)
        if not c:
            continue
        for sp in ("test/k8s", "ood/k8s"):
            x = c.get(sp)
            if not x:
                continue
            r = [NAME.get(v, v) if sp == "test/k8s" else "", "test" if sp == "test/k8s" else "unseen"]
            for ax in ("mem", "cpu", "gpu"):
                a = x.get(ax, {})
                r += [f"{a.get('nll', float('nan')):.2f}", pct(a.get("ece")), pct(a.get("c80"), 0), pct(a.get("c95"), 0)]
            g = x.get("needs_gpu", {})
            r += [f"{g.get('brier', float('nan')):.3f}"]
            rows.append(r)
    write("tab_o21_calib.tex", tabular("ll" + "r" * 13, ["approach", "split"] + ["NLL", "ECE", "c80", "c95"] * 3 +
                                       ["Brier"], rows,
          "&& \\multicolumn{4}{c}{memory} & \\multicolumn{4}{c}{CPU} & \\multicolumn{4}{c}{GPU (cell)} & GPU? \\\\\n"
          "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\\cmidrule(lr){11-14}\\cmidrule(l){15-15}"))
    # O-22: cold and sens with intervals
    rows = []
    for v in A["lead"]:
        c = A["o22"]["cold"].get(v)
        rows.append([NAME.get(v, v), pci(c["test/cold"]["task"]), pci(c["test/warm"]["task"]),
                     pci(c["ood/cold"]["fam"]), pci(c["ood/warm"]["fam"])])
    write("tab_o22_cold.tex", tabular("lrrrr", ["approach", "first run", "history", "first run", "history"], rows,
          "& \\multicolumn{2}{c}{test [task]} & \\multicolumn{2}{c}{unseen [family]} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-5}"))
    rows = []
    for v in A["lead"]:
        c = A["o22"]["sens"].get(v)
        if not c:
            continue
        rows.append([NAME.get(v, v)] + [pci(c[f"{k}/test"]["task"]) for k in ("oom5", "oom20")] +
                    [pci(c[f"{k}/ood"]["fam"]) for k in ("oom5", "oom20")])
    write("tab_o22_sens.tex", tabular("lrrrr", ["approach", "5", "20", "5", "20"], rows,
          "& \\multicolumn{2}{c}{test [task]} & \\multicolumn{2}{c}{unseen [family]} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(l){4-5}"))


def calib_mean(S):
    out = {}
    for s in S:
        for v, c in s.meta["calib"].items():
            for sl, axes in c.items():
                for ax, d in axes.items():
                    for k, x in d.items():
                        if isinstance(x, (int, float)):
                            out.setdefault(v, {}).setdefault(sl, {}).setdefault(ax, {}).setdefault(k, []).append(x)
    return {v: {sl: {ax: {k: float(np.mean(x)) for k, x in d.items()} for ax, d in a.items()} for sl, a in c.items()}
            for v, c in out.items()}


def main():
    d, out_json = sys.argv[1], sys.argv[2]
    S = [Seed(os.path.join(d, f"{t}-omet.b64")) for t in SEEDS if os.path.exists(os.path.join(d, f"{t}-omet.b64"))]
    s1 = S[0]
    zs_r = s1.r("zeroshot-27b")
    zs_ids = set(s1.P["run_id"][~np.isnan(zs_r)]) if zs_r is not None else set()
    res = {"seeds": {}, "lookup": {}, "checks": {}}
    sels = []
    for tag, s in zip(SEEDS, S):
        sel = s.selected()
        sels.append(sel)
        print("analyzing", tag, sel, flush=True)
        res["seeds"][tag] = analyze_one(s, sel, zs_ids)
        res["seeds"][tag]["cf"] = cf_intervals(s.meta)
        res["lookup"][tag] = s.meta["lookup"]
        res["checks"][tag] = {"check_max_rel_err": s.meta["check_max_rel_err"], "n_check": s.meta["n_check"],
                              "n_head_diff": s.meta["n_head_diff"], "n_pods": s.n}
    avg = Avg(S)
    # the headline: each seed's chosen read-out; when the seeds disagree, the mean over seeds of their own choice
    sel_mean = {}
    for b in BASES:
        ch = [x.get(b) for x in sels if b in x]
        sel_mean[b] = max(set(ch), key=ch.count) if ch else b
    print("analyzing mean", sel_mean, flush=True)
    res["mean"] = analyze_one(avg, sel_mean, zs_ids, is_avg=True)
    # rates (first-attempt failure, exhaust, over-provisioning, ...) are per-seed facts: the mean of the seeds'
    for v, by_sp in res["mean"]["o4"].items():
        for sp, row in by_sp.items():
            per = [res["seeds"][t]["o4"].get(v, {}).get(sp) for t in res["seeds"]]
            per = [p for p in per if p]
            for k in ("first_fail", "oom_first_cpu", "exhaust", "exhaust_head", "over", "gpu_on_cpu", "tail_share",
                      "capped", "geo", "median", "p95", "p99", "cvar90", "regret_head", "dollar_head"):
                xs = [p[k] for p in per if p.get(k) is not None]
                row[k] = float(np.mean(xs)) if xs else None
            row["tail_by_cause"] = {c: float(np.mean([p["tail_by_cause"].get(c, 0.0) for p in per]))
                                    for c in set().union(*(p["tail_by_cause"] for p in per))}
            row["per_seed"] = {k: [p[k] if not isinstance(p[k], list) else p[k][0] for p in per]
                               for k in ("regret", "dollar", "first_fail", "exhaust", "exhaust_head")}
    res["families"] = s1.meta["families"]
    res["calib"] = {tag: s.meta["calib"] for tag, s in zip(SEEDS, S)}
    res["calib_mean"] = calib_mean(S)
    with (gzip.open(out_json, "wt") if out_json.endswith(".gz") else open(out_json, "w")) as f:
        json.dump(res, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    tables(res)


if __name__ == "__main__":
    main()
