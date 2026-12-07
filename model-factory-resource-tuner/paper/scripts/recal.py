"""Round 25: the leaderboard re-scored under the rt-k8sval-3 calibration (``scoring.CALIBRATIONS``).

    uv run python paper/scripts/recal.py columns [suffix]
        in-cluster reader (run rt-recal-columns[-suffix]): every column of rsk-k8s-2's joined
        corpus and of the two measured CPU-node corpora it joined; is there a cgroup peak?
    uv run python paper/scripts/recal.py analyze <data dir> <exports dir> <out dir>
        the leaderboard under both calibrations from O-cost's bundles (``o_cost.py launch``:
        base, probs-k2s{1,2,3}) and the rt-paper-k2s* exports: stored picks, re-tuned (stations'
        and extended grids, against the cheapest request), O-12's joint-emp read-outs; 3-seed
        means with task- and family-clustered intervals, dollar regret, P(top-1) under family
        reweighting, Kendall tau between the calibrations -> <out dir>/leaderboard.json, *.csv
    uv run python paper/scripts/recal.py probe <c1 dir> <out dir>
        the C-1a replay (rt-k8sval-3-main-2) re-priced under both calibrations against its
        realized costs (c1a-pods.csv): Spearman, per-approach regret gaps -> <out dir>/probe.json

Run from the subproject root.
"""
from __future__ import annotations

import asyncio
import csv
import gzip
import json
import os
import sys
import time

sys.path.insert(0, ".")
sys.path.insert(0, "paper/scripts")

CALS = ("k8s-2", "rt-k8sval-3")
SLICES = (("test", "k8s"), ("ood", "k8s"), ("test", "flyte"), ("ood", "flyte"))
#: The paper's tab:leaderboard approaches (``o_sim.NAMES``).
PAPER = ("static", "rules", "rules-sized", "gbt-dist", "jev-pointer", "rl-pointer-argmax", "pool-jev-pointer",
         "pool-rl-pointer-argmax", "gate-rl-pointer")
JOINT = ("gbt-dist", "jev-pointer", "rl-pointer", "pool-jev-pointer", "pool-rl-pointer")
B = 2000


def sync(x):
    return asyncio.run(x) if asyncio.iscoroutine(x) else x


# ── in-cluster: the corpus columns ───────────────────────────────────────


def columns(suffix: str = "") -> None:
    import flyte
    from flyte.remote import Action, Run

    from resource_tuner.bench_all.recal import recal_corpus_columns

    flyte.init_from_config(".flyte/config.yaml")
    corpus = None
    for a in Action.listall(for_run_name="rsk-k8s-2"):
        if str(a.task_name).endswith("join_corpora") and "SUCCEEDED" in str(a.phase):
            o = sync(sync(a.details()).outputs())
            corpus = o[0] if isinstance(o, (list, tuple)) else o
    i = sync(sync(sync(Run.get("rt-k8spod-1")).details()).inputs())
    files = [corpus, i["mem"], i["cpu"]]
    task = recal_corpus_columns.override(interruptible=True, retries=2, resources=flyte.Resources(cpu=2, memory="16Gi"),
                                         timeout=flyte.Timeout(max_runtime=3600))
    name = "rt-recal-columns" + (f"-{suffix}" if suffix else "")
    r = flyte.with_runcontext(name=name).run(task, corpora=files)
    print(name, r.url, flush=True)
    r.wait(quiet=True)
    o = sync(r.outputs())
    v = o[0] if isinstance(o, (list, tuple)) else o
    print(v)


# ── analysis ─────────────────────────────────────────────────────────────


def _rank(means: dict, approaches) -> list[str]:
    return sorted(approaches, key=lambda v: means[v])


def _boot_ratio(num, den, clusters, rng):
    """sum(num) / sum(den) - 1 with a Poisson cluster bootstrap."""
    import numpy as np

    keys, inv = np.unique(np.asarray(clusters), return_inverse=True)
    a = np.bincount(inv, weights=num, minlength=len(keys))
    b = np.bincount(inv, weights=den, minlength=len(keys))
    W = rng.poisson(1.0, size=(B, len(keys)))
    est = (W @ a) / np.maximum(W @ b, 1e-12) - 1
    return [float(num.sum() / den.sum() - 1), float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))]


def _boot(values, clusters, seed=0):
    from resource_tuner.bench_all import offline_decode as od

    return od.boot(values, clusters, B=B, seed=seed)


class Ctx:
    def __init__(self, data: str, exports: str):
        import numpy as np

        import o_cost
        from resource_tuner.bench_all import offline_cost as oc, offline_decode as od

        self.rows, self.base, self.seeds, self.raw = o_cost._load(data, exports)
        self.eng = oc.Engine(self.rows)
        self.task = np.array([od.task_cluster(r["task_id"]) for r in self.rows])
        self.fam = np.array([f"{r['source']}:{r['family']}" for r in self.rows])
        self.val = np.flatnonzero(self.base.split == "val")
        self.slice = {f"{sp}/{pl}": oc.slice_rows(self.base, sp, pl) for sp, pl in SLICES}


def joint_emp_board(ctx: Ctx, P, cal: str) -> tuple[dict, dict]:
    """O-12's joint-emp read-out of each probs variant (and the two pools, w re-tuned with it), per
    seed; theta (or none) chosen on validation regret against the cheapest request."""
    import numpy as np

    from resource_tuner.bench_all import offline_cost as oc, offline_decode as od
    from resource_tuner.bench_all.recal import JointEmp, joint_picks

    je = JointEmp([ctx.rows[i] for i in ctx.val], cal)
    picks, knobs = {}, {"emp_cells": je.info}

    def val_reg(p):
        c, _f, _a = ctx.eng.cost(P, p[ctx.val], ctx.val)
        return float((c / P.min_cost[ctx.val]).mean() - 1)

    def choose(d: "oc.Dist", rows_only=None):
        best = je.best(d.pm, d.pc, d.pg)
        cands = [(None, joint_picks(best, d.pg[:, 0], None))] + \
                [(t, joint_picks(best, d.pg[:, 0], t)) for t in od.THETAS]
        scored = [(val_reg(p), -(t if t is not None else 1.0), t, p) for t, p in cands]
        r, _, t, p = min(scored, key=lambda x: (x[0], x[1]))
        return p, {"theta": t, "val": r}

    for t, sd in ctx.seeds.items():
        picks[t], knobs[t] = {}, {}
        for v in ("gbt-dist", "jev-pointer", "rl-pointer"):
            picks[t][v], knobs[t][v] = choose(sd.dists[v])
        for member in ("jev-pointer", "rl-pointer"):
            best = None
            for w in oc.DEFAULT_GRIDS["w"]:
                d = oc.log_pool(sd.dists["gbt-dist"], sd.dists[member], w)
                sub = oc.Dist(d.pm[ctx.val], d.pc[ctx.val], d.pg[ctx.val])
                b = je.best(sub.pm, sub.pc, sub.pg)
                full = np.zeros((ctx.eng.n, 3), dtype=int)
                for th in (None,) + od.THETAS:
                    full[ctx.val] = joint_picks(b, sub.pg[:, 0], th)
                    r = val_reg(full)
                    key = (r, -w, -(th if th is not None else 1.0))
                    if best is None or key < best[0]:
                        best = (key, w, th)
            _, w, th = best
            d = oc.log_pool(sd.dists["gbt-dist"], sd.dists[member], w)
            p = joint_picks(je.best(d.pm, d.pc, d.pg), d.pg[:, 0], th)
            picks[t][f"pool-{member}"] = p
            knobs[t][f"pool-{member}"] = {"w": w, "theta": th, "val": val_reg(p)}
        print(cal, "joint-emp", t, {v: round(k["val"], 4) for v, k in knobs[t].items()}, flush=True)
    return {t: {f"{v}|joint-emp": p for v, p in d.items()} for t, d in picks.items()}, knobs


def ratios(ctx: Ctx, P, picks_by_seed: dict) -> dict:
    """{approach: [seeds, n] cost ratios} and {approach: [seeds, n] costs}."""
    import numpy as np

    out_r, out_c = {}, {}
    vs = list(next(iter(picks_by_seed.values())))
    for v in vs:
        rr, cc = [], []
        for t in picks_by_seed:
            c, _f, _a = ctx.eng.cost(P, picks_by_seed[t][v])
            rr.append(c / P.min_cost)
            cc.append(c)
        out_r[v], out_c[v] = np.array(rr), np.array(cc)
    return out_r, out_c


def board_stats(ctx: Ctx, P, R: dict, C: dict, approaches) -> dict:
    """3-seed mean per pod; per slice: regret [task CI], family CI, dollar [task CI], per-seed regret,
    rules-sized minus the best trained approach, P(top-1) by task bootstrap and Dirichlet family weights."""
    import numpy as np

    from resource_tuner.bench_all import offline_cost as oc

    rng = np.random.default_rng(0)
    out = {}
    for sl, rows in ctx.slice.items():
        tab = {}
        mean_r = {v: R[v][:, rows].mean(0) for v in approaches}
        for v in approaches:
            x = mean_r[v] - 1
            cost = C[v][:, rows].mean(0)
            tab[v] = {"regret": _boot(x, ctx.task[rows]), "regret_fam": _boot(x, ctx.fam[rows]),
                      "dollar": _boot_ratio(cost, P.min_cost[rows], ctx.task[rows], rng),
                      "per_seed": [float(R[v][s, rows].mean() - 1) for s in range(R[v].shape[0])]}
        means = {v: tab[v]["regret"][0] for v in approaches}
        trained = [v for v in approaches if v not in oc.RULES]
        best = min(trained, key=lambda v: means[v])
        d = mean_r["rules-sized"] - mean_r[best]
        lead = min(approaches, key=lambda v: means[v])
        tab["_order"] = _rank(means, approaches)
        tab["_best_trained"] = best
        tab["_rules_sized_minus_best_trained"] = {"task": _boot(d, ctx.task[rows]), "family": _boot(d, ctx.fam[rows])}
        if lead != best and lead in mean_r:
            d2 = mean_r[lead] - mean_r[best] if lead != best else None
            tab["_leader_minus_best_trained"] = {"leader": lead, "task": _boot(d2, ctx.task[rows])}
        # P(top-1): task-cluster bootstrap and Dirichlet(1) weights over families (O-5)
        keys, inv = np.unique(ctx.task[rows], return_inverse=True)
        W = np.random.default_rng(1).poisson(1.0, size=(B, len(keys)))
        n = W @ np.bincount(inv, minlength=len(keys))
        est = np.stack([(W @ np.bincount(inv, weights=mean_r[v], minlength=len(keys))) / np.maximum(n, 1)
                        for v in approaches])
        top = est.argmin(0)
        tab["_p_top1_task"] = {v: float((top == i).mean()) for i, v in enumerate(approaches)}
        fams = sorted(set(ctx.fam[rows]))
        fm = np.array([[mean_r[v][ctx.fam[rows] == f].mean() for f in fams] for v in approaches])
        w = np.random.default_rng(1).dirichlet(np.ones(len(fams)), size=B)
        sc = fm @ w.T
        ranks = sc.argsort(0).argsort(0) + 1
        tab["_p_top1_family"] = {v: float((ranks[i] == 1).mean()) for i, v in enumerate(approaches)}
        tab["_p_top3_family"] = {v: float((ranks[i] <= 3).mean()) for i, v in enumerate(approaches)}
        tab["_rank_ci_family"] = {v: [int(np.quantile(ranks[i], 0.025)), int(np.quantile(ranks[i], 0.975))]
                                  for i, v in enumerate(approaches)}
        tab["_n"] = int(len(rows))
        out[sl] = tab
    return out


def analyze(data: str, exports: str, out_dir: str) -> None:
    import numpy as np

    from resource_tuner.bench_all import offline_cost as oc

    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    ctx = Ctx(data, exports)
    print("loaded", ctx.eng.n, f"{time.time() - t0:.0f}s", flush=True)
    res: dict = {"boards": {}, "knobs": {}, "tau": {}, "changed": {}, "meta": {}}
    store: dict = {}
    for cal in CALS:
        P = ctx.eng.price(oc.Setting(calibration=cal))
        res["meta"][cal] = {"label_vs_cheapest": {sl: float((P.base[r] / P.min_cost[r]).mean() - 1)
                                                  for sl, r in ctx.slice.items()},
                            "fit_below_label_share": float((P.fit[ctx.eng.ci] < P.label[ctx.eng.ci]).mean())}
        boards = {"stored": {t: {v: sd.stored[v] for v in oc.LEAD} for t, sd in ctx.seeds.items()}}
        knobs = {}
        for name, grids in (("retuned", oc.DEFAULT_GRIDS), ("retuned-ext", oc.EXT_GRIDS)):
            boards[name], knobs[name] = {}, {}
            for t, sd in ctx.seeds.items():
                boards[name][t], knobs[name][t] = oc.Tuner(ctx.eng, ctx.base, P, "cheapest", grids).all(sd)
            print(cal, name, f"{time.time() - t0:.0f}s", flush=True)
        je, knobs["joint-emp"] = joint_emp_board(ctx, P, cal)
        print(cal, "joint-emp", f"{time.time() - t0:.0f}s", flush=True)
        for t in boards["retuned"]:
            boards["retuned"][t].update(je[t])
            boards["retuned-ext"][t].update(je[t])
        boards["stored"] = {t: {**boards["stored"][t], **je[t]} for t in boards["stored"]}
        res["boards"][cal], res["knobs"][cal] = {}, knobs
        for name, b in boards.items():
            R, C = ratios(ctx, P, b)
            apps = list(R)
            res["boards"][cal][name] = {
                "all": board_stats(ctx, P, R, C, apps),
                "paper": board_stats(ctx, P, R, C, [v for v in PAPER if v in R]),
                "paper+joint": board_stats(ctx, P, R, C, [v for v in PAPER if v in R] + [f"{v}|joint-emp" for v in JOINT])}
            store[(cal, name)] = b
        # how many picks the re-tuning moved
        res["changed"][cal] = {v: float(np.mean([(boards["retuned"][t][v] != ctx.seeds[t].stored[v]).any(1).mean()
                                                 for t in ctx.seeds])) for v in oc.LEAD}
    # Kendall tau between the calibrations, same board and approach set
    for name in res["boards"][CALS[0]]:
        for setname in ("all", "paper", "paper+joint"):
            for sl in ctx.slice:
                a = res["boards"][CALS[0]][name][setname][sl]["_order"]
                b = res["boards"][CALS[1]][name][setname][sl]["_order"]
                res["tau"][f"{name}/{setname}/{sl}"] = oc.kendall_tau(a, b)
    # the recalibrated cheapest request against the old one
    P0, P1 = ctx.eng.price(oc.Setting()), ctx.eng.price(oc.Setting(calibration=CALS[1]))
    ci = ctx.eng.ci
    a0 = P0.cpu_tot.reshape(len(ci), -1).argmin(1)
    a1 = P1.cpu_tot.reshape(len(ci), -1).argmin(1)
    m0, c0 = np.unravel_index(a0, (oc.N_MEM, oc.N_CPU))
    m1, c1 = np.unravel_index(a1, (oc.N_MEM, oc.N_CPU))
    res["cheapest_shift"] = {"cpu_cell_moves": float((c0 != c1).mean()), "mem_cell_moves": float((m0 != m1).mean()),
                             "cpu_cell_up": float((c1 > c0).mean()), "mem_cell_down": float((m1 < m0).mean())}
    with open(os.path.join(out_dir, "leaderboard.json"), "w") as f:
        json.dump(res, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
    write_csv(res, out_dir)
    print("done", f"{time.time() - t0:.0f}s", flush=True)


def write_csv(res: dict, out_dir: str) -> None:
    cols = ["calibration", "board", "approach", "slice", "regret", "lo", "hi", "fam_lo", "fam_hi", "dollar",
            "dollar_lo", "dollar_hi", "s1", "s2", "s3", "p_top1_family", "p_top1_task", "rank_ci_family"]
    with open(os.path.join(out_dir, "leaderboard.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for cal, boards in res["boards"].items():
            for name, sets in boards.items():
                tab = sets["all"]
                for sl, t in tab.items():
                    for v, x in t.items():
                        if v.startswith("_"):
                            continue
                        pj = sets["paper+joint"][sl]
                        w.writerow([cal, name, v, sl, *[round(100 * y, 2) for y in x["regret"]],
                                    *[round(100 * y, 2) for y in x["regret_fam"][1:]],
                                    *[round(100 * y, 2) for y in x["dollar"]],
                                    *[round(100 * y, 2) for y in x["per_seed"]],
                                    pj["_p_top1_family"].get(v, ""), pj["_p_top1_task"].get(v, ""),
                                    "-".join(map(str, pj["_rank_ci_family"].get(v, [])))])


# ── the probe ───────────────────────────────────────────────────────────


def probe(c1: str, out_dir: str) -> None:
    import numpy as np

    from resource_tuner.bench_all import scoring
    from resource_tuner.bench_all import sim2real as s2r
    from resource_tuner.bench_all.offline_sim import kendall_tau
    from resource_tuner.bench_all.recal import PROBE_APPROACHES as A, probe_reprice

    import sim2real as s2r_script

    os.makedirs(out_dir, exist_ok=True)
    d = json.load(gzip.open(os.path.join(c1, "rt-k8sval-3-main-2.json.gz")))
    with open(os.path.join(c1, "c1a-pods.csv")) as f:
        pods = list(csv.DictReader(f))
    rids = [p["run_id"] for p in pods]
    # each row's own container cgroup line: the generous references' anon+shmem peak x 1.05
    cg = {}
    for rid in rids:
        xs = [d["results"].get(f"{rid}|ref|{k}") for k in (0, 1)]
        pk = [s2r_script.cg_peak_mib(x) for x in xs if x and x.get("outcome") == "ok"]
        if pk:
            cg[rid] = max(pk) * scoring.CG_HEADROOM
    variants = {"k8s-2": ("k8s-2", None), "rt-k8sval-3": ("rt-k8sval-3", None),
                "rt-k8sval-3+cg": ("rt-k8sval-3", cg)}
    sims = {k: probe_reprice(d["rows"], d["requests"], rids, cal, c) for k, (cal, c) in variants.items()}
    # reproduction: k8s-2 equals the probe's own simulated column
    rep = max(abs(sims["k8s-2"][p["run_id"]][a][0] - float(p[f"sim_ratio:{a}"])) for p in pods for a in A)
    out: dict = {"n_rows": len(pods), "reproduction_max_abs_diff": rep, "cg_rows": len(cg), "variants": {}}
    for name, sim in sims.items():
        v: dict = {}
        sim_r = np.array([sim[p["run_id"]][a][0] for p in pods for a in A])
        real_r = np.array([float(p[f"real_ratio:{a}"]) for p in pods for a in A])
        real_ch = np.array([float(p[f"real_ratio_ch:{a}"]) for p in pods for a in A])
        # the simulated ratio against the cheapest of the six simulated (the realized min's denominator)
        sim_m6 = np.array([sim[p["run_id"]][a][0] / min(sim[p["run_id"]][b][0] for b in A) for p in pods for a in A])
        split = np.array([p["split"] for p in pods for a in A])
        v["spearman"] = {"all": s2r.spearman(sim_r, real_r), "test": s2r.spearman(sim_r[split == "test"], real_r[split == "test"]),
                         "ood": s2r.spearman(sim_r[split == "ood"], real_r[split == "ood"]),
                         "vs_real_ch": s2r.spearman(sim_r, real_ch), "min6_vs_real_min": s2r.spearman(sim_m6, real_r)}
        v["first_attempt_oom"] = {a: {"sim": float(np.mean([sim[p["run_id"]][a][2] > 1 for p in pods])),
                                      "real": float(np.mean([int(p[f"real_att:{a}"]) > 1 for p in pods]))} for a in A}
        v["cheapest_moved"] = float(np.mean([tuple(sim[p["run_id"]]["_cheapest"]) != tuple(d["requests"][p["run_id"]]["cheapest"])
                                             for p in pods]))
        reg, flags = {}, []
        for sp in ("test", "ood", "all"):
            rr = [p for p in pods if sp == "all" or p["split"] == sp]
            cl = [p["task_id"] for p in rr]
            for wname in ("unweighted", "weighted"):
                w = [float(p["weight"]) if wname == "weighted" else 1.0 for p in rr]
                tab = {}
                for a in A:
                    sv = [100 * (sim[p["run_id"]][a][0] - 1) for p in rr]
                    rv = [100 * (float(p[f"real_ratio:{a}"]) - 1) for p in rr]
                    rc = [100 * (float(p[f"real_ratio_ch:{a}"]) - 1) for p in rr]
                    tab[a] = {"sim": s2r_script.boot_mean(sv, w, cl), "real": s2r_script.boot_mean(rv, w, cl),
                              "real_ch": s2r_script.boot_mean(rc, w, cl),
                              "gap": s2r_script.boot_mean([x - y for x, y in zip(rv, sv)], w, cl),
                              "gap_ch": s2r_script.boot_mean([x - y for x, y in zip(rc, sv)], w, cl)}
                    for den in ("real", "real_ch"):
                        if abs(tab[a][den][0] - tab[a]["sim"][0]) > 3.0:
                            flags.append({"slice": f"{sp}/{wname}", "approach": a, "denominator": den,
                                          "sim": tab[a]["sim"][0], "real": tab[a][den][0]})
                tab["_tau_min"] = kendall_tau([tab[a]["sim"][0] for a in A], [tab[a]["real"][0] for a in A])
                tab["_tau_ch"] = kendall_tau([tab[a]["sim"][0] for a in A], [tab[a]["real_ch"][0] for a in A])
                tab["_rank_sim"] = sorted(A, key=lambda a: tab[a]["sim"][0])
                tab["_rank_real"] = sorted(A, key=lambda a: tab[a]["real"][0])
                tab["_rank_real_ch"] = sorted(A, key=lambda a: tab[a]["real_ch"][0])
                for kind in ("sim", "real", "real_ch"):
                    best = min(s2r.TRAINED, key=lambda a: tab[a][kind][0])
                    col = {"sim": None, "real": "real_ratio", "real_ch": "real_ratio_ch"}[kind]
                    diff = [100 * ((sim[p["run_id"]]["rules-sized"][0] - sim[p["run_id"]][best][0]) if col is None
                                   else (float(p[f"{col}:rules-sized"]) - float(p[f"{col}:{best}"]))) for p in rr]
                    tab[f"_rules_minus_best_trained_{kind}"] = {"best": best, "diff": s2r_script.boot_mean(diff, w, cl)}
                reg[f"{sp}/{wname}"] = tab
        v["regret"] = reg
        # the cheapest-request denominator is only the new simulator's cheapest where that request
        # was replayed: rows whose cheapest request did not move under this variant
        same = [p for p in pods if tuple(sim[p["run_id"]]["_cheapest"]) == tuple(d["requests"][p["run_id"]]["cheapest"])]
        un = {}
        for sp in ("test", "ood", "all"):
            rr = [p for p in same if sp == "all" or p["split"] == sp]
            cl = [p["task_id"] for p in rr]
            for wname in ("unweighted", "weighted"):
                w = [float(p["weight"]) if wname == "weighted" else 1.0 for p in rr]
                tab = {"_n": len(rr)}
                for a in A:
                    sv = [100 * (sim[p["run_id"]][a][0] - 1) for p in rr]
                    rc = [100 * (float(p[f"real_ratio_ch:{a}"]) - 1) for p in rr]
                    tab[a] = {"sim": s2r_script.boot_mean(sv, w, cl), "real_ch": s2r_script.boot_mean(rc, w, cl),
                              "gap_ch": s2r_script.boot_mean([x - y for x, y in zip(rc, sv)], w, cl)}
                    if abs(tab[a]["gap_ch"][0]) > 3.0:
                        flags.append({"slice": f"{sp}/{wname}/cheapest-unmoved", "approach": a,
                                      "denominator": "real_ch_unmoved", "sim": tab[a]["sim"][0],
                                      "real": tab[a]["real_ch"][0]})
                tab["_tau_ch"] = kendall_tau([tab[a]["sim"][0] for a in A], [tab[a]["real_ch"][0] for a in A])
                un[f"{sp}/{wname}"] = tab
        v["regret_cheapest_unmoved"] = un
        sim_u = np.array([sim[p["run_id"]][a][0] for p in same for a in A])
        real_u = np.array([float(p[f"real_ratio_ch:{a}"]) for p in same for a in A])
        v["spearman"]["unmoved_vs_real_ch"] = s2r.spearman(sim_u, real_u)
        v["over_3_points"] = flags
        v["n_over_3_unmoved_ch"] = sum(1 for x in flags if x["denominator"] == "real_ch_unmoved")
        v["n_over_3_min"] = sum(1 for x in flags if x["denominator"] == "real")
        v["n_over_3_ch"] = sum(1 for x in flags if x["denominator"] == "real_ch")
        out["variants"][name] = v
        print(name, "spearman", round(v["spearman"]["all"], 3), "flags min/ch", v["n_over_3_min"], v["n_over_3_ch"], flush=True)
    with open(os.path.join(out_dir, "probe.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    with open(os.path.join(out_dir, "probe-pods.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "split", "approach", *[f"sim:{k}" for k in sims], "real_min", "real_ch"])
        for p in pods:
            for a in A:
                w.writerow([p["run_id"], p["split"], a, *[round(sims[k][p["run_id"]][a][0], 5) for k in sims],
                            p[f"real_ratio:{a}"], p[f"real_ratio_ch:{a}"]])


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"columns": columns, "analyze": analyze, "probe": probe}[cmd](*sys.argv[2:])
