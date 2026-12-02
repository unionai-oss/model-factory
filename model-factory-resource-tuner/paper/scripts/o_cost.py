"""Round 25, O-13..O-16 and O-19: the cost-model analyses (``bench_all.offline_cost``).

    uv run python paper/scripts/o_cost.py launch <data dir> [suffix] [parts] [memory]
        in-cluster readers (run names rt-ocost-<part>[-suffix]): ``ocost_base`` and
        ``ocost_selfhist`` on rsk-k8s-2's corpus, ``ocost_probs`` on each seed's O-0 export
        (``rt-paper-probs-k2s{1,2,3}``); each returns packed arrays inline, saved to
        <data dir>/<part>.npz.b64
    uv run python paper/scripts/o_cost.py trees <data dir> <exports dir> <treedata.npz.b64>
        O-14's trees on the laptop (``ocost_treedata``'s matrices), merged into <data dir>/selfhist.npz.b64
    uv run python paper/scripts/o_cost.py analyze <data dir> <exports dir> <out dir> [n_settings]
        everything else, on the laptop: <exports dir> holds rt-paper-k2s*'s rows and picks
        (``paper/scripts/export.py``); results go to <out dir>/*.json and *.md

Run from the subproject root.
"""
from __future__ import annotations

import asyncio
import gzip
import json
import os
import sys
import time

sys.path.insert(0, ".")

SEEDS = {"k2s1": "rsk-k8s-2", "k2s2": "rsk-k8s-2-s2", "k2s3": "rsk-k8s-2-s3"}
CONSOLE = "https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/"


def sync(x):
    return asyncio.run(x) if asyncio.iscoroutine(x) else x


def launch(dst: str, suffix: str = "", parts: str = "", memory: str = "24Gi") -> None:
    import flyte
    import flyte.io
    from flyte.remote import Action, Artifact

    from resource_tuner.bench_all import offline_cost as oc

    flyte.init_from_config(".flyte/config.yaml")
    os.makedirs(dst, exist_ok=True)
    corpus = None
    for a in Action.listall(for_run_name=SEEDS["k2s1"]):
        if str(a.task_name).endswith("join_corpora") and "SUCCEEDED" in str(a.phase):
            o = sync(sync(a.details()).outputs())
            corpus = o[0] if isinstance(o, (list, tuple)) else o
    assert corpus is not None, "no corpus"
    sfx = f"-{suffix}" if suffix else ""
    big = dict(interruptible=True, retries=2, resources=flyte.Resources(cpu=4, memory=memory))
    jobs = {
        "base": (oc.ocost_base.override(**big, timeout=flyte.Timeout(max_runtime=3 * 3600)), {"corpus": corpus}),
        "selfhist": (oc.ocost_selfhist.override(**big, timeout=flyte.Timeout(max_runtime=4 * 3600)), {"corpus": corpus}),
    }
    for tag in SEEDS:
        art = sync(Artifact.get(f"rt-paper-probs-{tag}"))
        uri = art.pb2.spec.value.scalar.blob.uri
        jobs[f"probs-{tag}"] = (oc.ocost_probs.override(interruptible=True, retries=2,
                                                         resources=flyte.Resources(cpu=2, memory="16Gi"),
                                                         timeout=flyte.Timeout(max_runtime=2 * 3600)),
                                {"probs": flyte.io.File.from_existing_remote(uri), "corpus": corpus})
    runs = {}
    for part, (task, kw) in jobs.items():
        if os.path.exists(os.path.join(dst, f"{part}.npz.b64")) or (parts and part not in parts.split(",")):
            print("have", part)
            continue
        runs[part] = flyte.with_runcontext(name=f"rt-ocost-{part}{sfx}").run(task, **kw)
        print(part, runs[part].url, flush=True)
    for part, r in runs.items():
        t0 = time.time()
        try:
            r.wait(quiet=True)
            o = sync(r.outputs())
            v = o[0] if isinstance(o, (list, tuple)) else o
            if not isinstance(v, str):  # an aborted run has no output
                raise RuntimeError(f"no output ({r.phase})")
            with open(os.path.join(dst, f"{part}.npz.b64"), "w") as f:
                f.write(v)
            print(part, "done", len(v), f"{time.time() - t0:.0f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(part, "FAILED", type(e).__name__, str(e)[:500], flush=True)


# ── analysis (laptop) ────────────────────────────────────────────────────

SPLITS = ("test", "ood")
B = 2000


def _load(data: str, exports: str):
    import numpy as np

    from resource_tuner.bench_all import offline_cost as oc

    rows = sorted(json.load(gzip.open(f"{exports}/rsk-k8s-2-rows.json.gz")), key=lambda r: r["run_id"])
    ids = [r["run_id"] for r in rows]
    raw = {}
    for part in ("base", "selfhist", *[f"probs-{t}" for t in SEEDS]):
        if part == "selfhist" and not os.path.exists(os.path.join(data, f"{part}.npz.b64")):
            continue
        with open(os.path.join(data, f"{part}.npz.b64")) as f:
            raw[part] = oc.unpack(f.read())
    b = raw["base"]
    assert list(b["run_ids"]) == ids, "base bundle rows != exported rows"
    for t in SEEDS:
        assert raw[f"probs-{t}"]["run_ids_crc"] == b["run_ids_crc"], t

    def tab(prefix):
        return {float(k.split(":", 1)[1]): v.astype(int) for k, v in b.items() if k.startswith(prefix + ":")}

    sz = {}
    for k, v in b.items():
        if k.startswith("SZc:"):
            _, x, y = k.split(":")
            sz[(float(x), float(y))] = v.astype(int)
    base = oc.Base(split=np.array([r["split"] for r in rows]), platform=np.array([r.get("platform") or "flyte" for r in rows]),
                   source=np.array([r["source"] for r in rows]), n_history=np.array([int(r["n_history"]) for r in rows]),
                   gated_out=b["gated_out"].astype(bool), cuda=b["cuda"].astype(bool), has_mem=b["has_mem"].astype(bool),
                   static_cells={ax: {float(q): c for q, c in d.items()} for ax, d in b["static_cells"].items()},
                   M=tab("M"), C=tab("C"), G=tab("G"), SZw=tab("SZw"), SZc=sz)
    seeds = {}
    for t, run in SEEDS.items():
        pk = json.load(gzip.open(f"{exports}/{run}-picks.json.gz"))
        stored = {v: np.array([p[i][:3] for i in ids], dtype=int) for v, p in pk["picks"].items()
                  if all(i in p for i in ids)}
        stored["gate-rl-pointer"] = np.where(base.gated_out[:, None], stored["rl-pointer"], stored["pool-rl-pointer-argmax"])
        pr = raw[f"probs-{t}"]
        dists = {v: oc.dist_of(pr[f"probs:{v}"]) for v in oc.PROB_VARIANTS}
        seeds[t] = oc.Seed(dists=dists, argmax={v: stored[v] for v in stored if v.endswith("-argmax")}, stored=stored)
        seeds[t].metas = pk["metas"]
        seeds[t].probs_pick = {v: pr[f"pick:{v}"] for v in oc.PROB_VARIANTS}
    return rows, base, seeds, raw


def _boot(values, clusters, rng):
    import numpy as np

    values = np.asarray(values, dtype=float)
    keys, inv = np.unique(np.asarray(clusters), return_inverse=True)
    s = np.bincount(inv, weights=values, minlength=len(keys))
    n = np.bincount(inv, minlength=len(keys)).astype(float)
    W = rng.poisson(1.0, size=(B, len(keys)))
    est = (W @ s) / np.maximum(W @ n, 1e-9)
    return [float(values.mean()), float(np.quantile(est, 0.025)), float(np.quantile(est, 0.975))]


def leaderboard(eng, P, base, picks: dict, slices=(("test", "k8s"), ("ood", "k8s")), den=None) -> dict:
    from resource_tuner.bench_all import offline_cost as oc

    out = {}
    for v, p in picks.items():
        out[v] = {}
        for split, plat in slices:
            rows = oc.slice_rows(base, split, plat)
            out[v][f"{split}/{plat}"] = oc.regret_of(eng, P, p, rows, den)
    return out


def mean_over_seeds(per_seed: dict, key: str = "regret") -> dict:
    """{seed: {approach: {slice: {key: x}}}} -> {approach: {slice: mean x}}."""
    import numpy as np

    first = next(iter(per_seed.values()))
    return {v: {sl: float(np.mean([per_seed[t][v][sl][key] for t in per_seed])) for sl in first[v]} for v in first}


def ranking(tab: dict, sl: str, approaches) -> list[str]:
    return sorted(approaches, key=lambda v: tab[v][sl])


def o13_v1(eng, base, seeds) -> dict:
    """V1 + B-11 at the default cost model: stored picks; re-tuned with the stations' grids
    against the label (reproduction) and the cheapest request (V1); with extended grids (B-11)."""
    from resource_tuner.bench_all import offline_cost as oc

    P = eng.price(oc.NEUTRAL)
    out = {"configs": {}}
    stored = {t: leaderboard(eng, P, base, {v: s.stored[v] for v in oc.LEAD}) for t, s in seeds.items()}
    out["configs"]["stored"] = {"per_seed": stored, "mean": mean_over_seeds(stored)}
    for name, oracle, grids in (("label-default", "label", oc.DEFAULT_GRIDS), ("cheapest-default", "cheapest", oc.DEFAULT_GRIDS),
                                ("label-ext", "label", oc.EXT_GRIDS), ("cheapest-ext", "cheapest", oc.EXT_GRIDS)):
        per_seed, knobs, agree = {}, {}, {}
        for t, s in seeds.items():
            tu = oc.Tuner(eng, base, P, oracle=oracle, grids=grids)
            pk, kn = tu.all(s)
            per_seed[t] = leaderboard(eng, P, base, pk)
            knobs[t] = kn
            agree[t] = {v: float((pk[v] == s.stored[v]).all(1).mean()) for v in oc.LEAD if v in s.stored}
        out["configs"][name] = {"per_seed": per_seed, "mean": mean_over_seeds(per_seed), "knobs": knobs,
                                "agree_with_stored": agree}
        print("o13", name, {v: round(out["configs"][name]["mean"][v]["ood/k8s"], 4) for v in oc.LEAD}, flush=True)
    return out


def _gsa_one(args):
    """One LHS setting: re-price, re-decode, re-tune, score every LEAD approach on every seed."""
    import numpy as np

    from resource_tuner.bench_all import offline_cost as oc

    i, s, decoder = args
    eng, base, seeds = _G["eng"], _G["base"], _G["seeds"]
    P = eng.price(s)
    res = {"i": i, "setting": s.__dict__, "per_seed": {}, "knobs": {}}
    classical = None
    for t, sd in seeds.items():
        tu = oc.Tuner(eng, base, P, oracle="cheapest", grids=oc.EXT_GRIDS, decoder=decoder)
        if classical is None:
            classical = {}
            classical["static"], ks = tu.static()
            classical["rules"], kr = tu.rules(ks)
            classical["rules-sized"], kz = tu.rules_sized(kr)
            res["knobs"]["classical"] = {"static": ks, "rules": kr, "rules-sized": kz}
        pk, kn = {}, {}
        pk["gbt-dist"], kn["gbt-dist"] = tu.decoded(sd.decoded("gbt-dist"))
        pk["jev-pointer"], kn["jev-pointer"] = tu.decoded(sd.decoded("jev-pointer"))
        pk["rl-pointer"], kn["rl-pointer"] = tu.decoded(sd.decoded("rl-pointer"), oc.EXT_GRIDS["t_scale"], sd, "rl-pointer")
        for v in ("jev-pointer", "rl-pointer"):
            pk[f"{v}-argmax"] = sd.argmax[f"{v}-argmax"]
            pp, pa, kk = tu.pool(sd, v)
            pk[f"pool-{v}"], pk[f"pool-{v}-argmax"], kn[f"pool-{v}"] = pp, pa, kk
        pk["gate-rl-pointer"] = np.where(base.gated_out[:, None], pk["rl-pointer"], pk["pool-rl-pointer-argmax"])
        pk.update(classical)
        res["per_seed"][t] = {v: {sl: d["regret"] for sl, d in x.items()}
                              for v, x in leaderboard(eng, P, base, pk).items()}
        res["knobs"][t] = kn
    return res


_G: dict = {}


def gsa(eng, base, seeds, n: int, decoder: str = "station", procs: int = 6) -> list[dict]:
    from multiprocessing import get_context

    from resource_tuner.bench_all import offline_cost as oc

    settings = oc.lhs_settings(n, seed=0)
    _G.update(eng=eng, base=base, seeds=seeds)
    args = [(i, s, decoder) for i, s in enumerate(settings)]
    out = []
    t0 = time.time()
    with get_context("fork").Pool(procs) as pool:
        for k, r in enumerate(pool.imap_unordered(_gsa_one, args)):
            out.append(r)
            if k % 16 == 0:
                print(f"gsa[{decoder}] {k + 1}/{n} {time.time() - t0:.0f}s", flush=True)
    return sorted(out, key=lambda r: r["i"])


def gsa_summary(res: list[dict]) -> dict:
    import numpy as np

    from resource_tuner.bench_all import offline_cost as oc

    seeds = list(res[0]["per_seed"])
    out = {"n": len(res), "top": {}, "delta": {}, "sobol": {}}
    for sl in ("test/k8s", "ood/k8s"):
        top1 = {v: 0 for v in oc.LEAD}
        top3 = {v: 0 for v in oc.LEAD}
        for r in res:
            mean = {v: np.mean([r["per_seed"][t][v][sl] for t in seeds]) for v in oc.LEAD}
            rk = sorted(oc.LEAD, key=lambda v: mean[v])
            top1[rk[0]] += 1
            for v in rk[:3]:
                top3[v] += 1
        out["top"][sl] = {"p_top1": {v: top1[v] / len(res) for v in oc.LEAD}, "p_top3": {v: top3[v] / len(res) for v in oc.LEAD}}
        d_mean, d_seed, best = [], [], []
        for r in res:
            per = []
            for t in seeds:
                ps = r["per_seed"][t]
                bt = min(oc.TRAINED, key=lambda v: ps[v][sl])
                per.append(ps["rules-sized"][sl] - ps[bt][sl])
            mean = {v: np.mean([r["per_seed"][t][v][sl] for t in seeds]) for v in oc.LEAD}
            bt = min(oc.TRAINED, key=lambda v: mean[v])
            best.append(bt)
            d_mean.append(mean["rules-sized"] - mean[bt])
            d_seed.append(per)
        d_mean, d_seed = np.array(d_mean), np.array(d_seed)
        out["delta"][sl] = {"mean": float(d_mean.mean()), "q05": float(np.quantile(d_mean, 0.05)),
                            "q50": float(np.median(d_mean)), "q95": float(np.quantile(d_mean, 0.95)),
                            "share_rules_sized_leads": float((d_mean < 0).mean()),
                            "share_rules_sized_leads_every_seed": float((d_seed < 0).all(1).mean()),
                            "share_trained_leads_every_seed": float((d_seed > 0).all(1).mean()),
                            "best_trained": {v: best.count(v) / len(best) for v in sorted(set(best))}}
        X = {k: np.array([r["setting"][k] for r in res]) for k in ("oom", "delay", "overhead", "shape", "escalation",
                                                                    "headroom", "throttle")}
        out["sobol"][sl] = {k: oc.first_order(x, d_mean, categorical=k in ("shape", "escalation")) for k, x in X.items()}
        out["delta"][sl]["by_escalation"] = {e: float(np.mean(d_mean[X["escalation"] == e])) for e in oc.GSA_ESCALATIONS}
        out["delta"][sl]["share_leads_by_escalation"] = {e: float((d_mean[X["escalation"] == e] < 0).mean())
                                                         for e in oc.GSA_ESCALATIONS}
        out["delta"][sl]["by_shape"] = {e: float(np.mean(d_mean[X["shape"] == e])) for e in oc.GSA_SHAPES}
    return out


def o15(eng, base, seeds) -> dict:
    """Escalation sweep: stored picks and re-tuned approaches under each policy, the oracle recomputed;
    regret against cells from the label; pods whose cost is non-monotone in the under-ask."""
    import numpy as np

    from resource_tuner.bench_all import offline_cost as oc
    from resource_tuner.bench_all import grid, scoring

    out = {"stored": {}, "retuned": {}, "tau": {}, "curve": {}, "nonmono": {}}
    settings = {e: oc.Setting(escalation=e) for e in scoring.ESCALATIONS}
    settings.update({f"{e}+fail": oc.Setting(escalation=e, fail_penalty=True) for e in ("same", "human")})
    for name, s in settings.items():
        P = eng.price(s)
        st = {t: leaderboard(eng, P, base, {v: sd.stored[v] for v in oc.LEAD}) for t, sd in seeds.items()}
        out["stored"][name] = {"mean": mean_over_seeds(st), "fail": mean_over_seeds(st, "fail_rate"),
                               "dollar": mean_over_seeds(st, "dollar"), "per_seed": st}
        rt = {}
        for t, sd in seeds.items():
            pk, _kn = oc.Tuner(eng, base, P, "cheapest", oc.EXT_GRIDS).all(sd)
            rt[t] = leaderboard(eng, P, base, pk)
        out["retuned"][name] = {"mean": mean_over_seeds(rt), "fail": mean_over_seeds(rt, "fail_rate")}
        # regret by cells from the label: CPU-node pods at the label CPU; GPU pods by GPU cell
        ci = eng.ci
        lab = P.label[ci]
        curve = {}
        for d in range(-6, 5):
            m = lab + d
            ok = (m >= 0) & (m < grid.N_MEM)
            r = P.cpu_tot[np.flatnonzero(ok), m[ok], eng.label_cpu[ok]] / P.min_cost[ci[ok]]
            curve[d] = float(r.mean()) - 1
        gl = np.array([int(eng.rows[i]["label_gpu"]) for i in eng.gi])
        gcurve = {}
        for d in range(-4, 4):
            g = gl + d
            ok = (g >= 1) & (g < grid.N_GPU)
            r = P.gpu_tot[np.flatnonzero(ok), g[ok]] / P.min_cost[eng.gi[ok]]
            gcurve[d] = float(r.mean()) - 1
        out["curve"][name] = {"cpu_node": curve, "gpu": gcurve}
        # non-monotone in the under-ask: some deeper under-ask is cheaper than a shallower one
        nm = np.zeros(len(ci), dtype=bool)
        lc = eng.label_cpu
        costs = P.cpu_tot[np.arange(len(ci)), :, lc]  # [nc, N_MEM] at the label CPU
        for k in range(len(ci)):
            j = lab[k]
            if j < 2:
                continue
            c = costs[k, :j + 1]
            # cost(m1) < cost(m2) for some m1 < m2 <= j
            nm[k] = bool((np.minimum.accumulate(c)[:-1] < c[1:] - 1e-12).any())
        gnm = np.zeros(len(eng.gi), dtype=bool)
        for k in range(len(eng.gi)):
            c = P.gpu_tot[k, 1:gl[k] + 1]
            gnm[k] = len(c) > 1 and bool((np.minimum.accumulate(c)[:-1] < c[1:] - 1e-12).any())
        job = base.platform == "k8s"
        out["nonmono"][name] = {
            "cpu_node_pods": float(nm.mean()), "gpu_pods": float(gnm.mean()),
            "all_pods": float((nm.sum() + gnm.sum()) / eng.n),
            "job_pods_eval": float((nm[job[ci]].sum() + gnm[job[eng.gi]].sum()) / job.sum()),
            "by_source": {src: float(nm[base.source[ci] == src].mean()) for src in ("mem", "cpu")}}
    for which in ("stored", "retuned"):
        out["tau"][which] = {}
        for sl in ("test/k8s", "ood/k8s"):
            ref = ranking(out[which]["x2"]["mean"], sl, oc.LEAD)
            out["tau"][which][sl] = {n: oc.kendall_tau(ref, ranking(out[which][n]["mean"], sl, oc.LEAD))
                                     for n in settings}
            out["tau"][which][sl + ":order"] = {n: ranking(out[which][n]["mean"], sl, oc.LEAD) for n in settings}
    return out


def o16(eng, base, seeds, rows, run_idx) -> dict:
    import numpy as np

    from resource_tuner.bench_all import offline_cost as oc

    out = {}
    P0 = eng.price(oc.NEUTRAL)
    # cpu_nolimit
    Pn = eng.price(oc.Setting(cpu_nolimit=True))
    st = {t: leaderboard(eng, Pn, base, {v: sd.stored[v] for v in oc.LEAD}) for t, sd in seeds.items()}
    rt = {}
    for t, sd in seeds.items():
        pk, _ = oc.Tuner(eng, base, Pn, "cheapest", oc.EXT_GRIDS).all(sd)
        rt[t] = leaderboard(eng, Pn, base, pk)
    out["cpu_nolimit"] = {"stored": mean_over_seeds(st), "retuned": mean_over_seeds(rt)}
    # per-task: each task's first evaluated run's request, reused for its later runs
    task = np.array([r["task_id"] for r in rows])
    first = {}
    for i in np.argsort(run_idx, kind="stable"):
        first.setdefault(task[i], i)
    src = np.array([first[t] for t in task])
    pt = {}
    for t, sd in seeds.items():
        pk = {v: sd.stored[v][src] for v in oc.LEAD}
        lb = leaderboard(eng, P0, base, pk)
        for v in oc.LEAD:
            for split in oc_splits():
                for cold in (True, False):
                    rws = oc.slice_rows(base, split, "k8s", cold=cold)
                    lb[v][f"{split}/k8s/{'cold' if cold else 'warm'}"] = oc.regret_of(eng, P0, pk[v], rws)
                    rws2 = oc.slice_rows(base, split, "k8s", cold=cold)
                    lb[v][f"{split}/k8s/{'cold' if cold else 'warm'}:per-run"] = oc.regret_of(eng, P0, sd.stored[v], rws2)
        pt[t] = lb
    out["per_task"] = mean_over_seeds(pt)
    # continuous oracle
    cont = eng.continuous_oracle(P0)
    co = {t: leaderboard(eng, P0, base, {v: sd.stored[v] for v in oc.LEAD}, den=cont) for t, sd in seeds.items()}
    out["continuous"] = mean_over_seeds(co)
    out["grid"] = mean_over_seeds({t: leaderboard(eng, P0, base, {v: sd.stored[v] for v in oc.LEAD})
                                   for t, sd in seeds.items()})
    floor = {}
    for split in oc_splits():
        for plat in ("k8s", "flyte"):
            rws = oc.slice_rows(base, split, plat)
            floor[f"{split}/{plat}"] = {"cheapest_vs_continuous": float((P0.min_cost[rws] / cont[rws]).mean() - 1),
                                        "label_vs_continuous": float((P0.base[rws] / cont[rws]).mean() - 1)}
            for src in ("mem", "cpu", "gpu"):
                r2 = oc.slice_rows(base, split, plat, source=src)
                floor[f"{split}/{plat}/{src}"] = {"cheapest_vs_continuous": float((P0.min_cost[r2] / cont[r2]).mean() - 1)}
    out["floor"] = floor
    return out


def oc_splits():
    return SPLITS


def o14(eng, base, seeds, rows, sh) -> dict:
    """Self-generated history: the tab_cold layout, oracle vs self vs noisy history."""
    import numpy as np

    from resource_tuner.bench_all import offline_cost as oc

    P = eng.price(oc.NEUTRAL)
    ix = {r["run_id"]: i for i, r in enumerate(rows)}
    sub = np.array([ix[i] for i in sh["run_ids"]])
    task = np.array([r["task_id"] for r in rows])
    fam = np.array([f"{r['source']}:{r['family']}" for r in rows])
    rng = np.random.default_rng(0)
    out = {"tab_cold": {}, "repro": {}, "ratchet": sh["ratchet"], "contrast": {}, "changed": {}}
    modes = ("oracle", "self", "noise-base", "noise-high")
    full = {}
    have = [a for a in ("rules", "rules-sized", "gbt-dist") if f"pick:{a}:oracle" in sh]
    for a in have:
        for mode in modes:
            p = seeds["k2s1"].stored[a].copy()
            p[sub] = sh[f"pick:{a}:{mode}"]
            full[(a, mode)] = p
        out["repro"][a] = float((full[(a, "oracle")][sub] == seeds["k2s1"].stored[a][sub]).all(1).mean())
        for mode in modes[1:]:
            out["changed"][f"{a}:{mode}"] = float((full[(a, mode)][sub] != full[(a, "oracle")][sub]).any(1).mean())
    cells = [(split, plat, cold) for split in SPLITS for plat in ("k8s", "flyte") for cold in (True, False)]
    for v in oc.LEAD:
        for mode in modes:
            if v in have:
                picks = {"k2s1": full[(v, mode)]}
            elif mode == "oracle":
                picks = {t: sd.stored[v] for t, sd in seeds.items()}
            else:
                continue
            row = {}
            for split, plat, cold in cells:
                rws = oc.slice_rows(base, split, plat, cold=cold)
                row[f"{split}/{plat}/{'cold' if cold else 'warm'}"] = float(np.mean(
                    [oc.regret_of(eng, P, p, rws)["regret"] for p in picks.values()]))
            out["tab_cold"][f"{v}:{mode}"] = row
    # decision rule 4: rules-sized (self history) against the best model, unseen Job pods with history
    rws = oc.slice_rows(base, "ood", "k8s", cold=False)

    def ratios(p):
        c, _f, _a = eng.cost(P, p[rws], rws)
        return c / P.min_cost[rws]

    rs = {mode: ratios(full[("rules-sized", mode)]) for mode in modes}
    models = {v: np.mean([ratios(sd.stored[v]) for sd in seeds.values()], axis=0) for v in oc.TRAINED}
    if "gbt-dist" in have:
        models["gbt-dist:self"] = ratios(full[("gbt-dist", "self")])
    best = min(models, key=lambda v: models[v].mean())
    for mode in modes:
        for v in dict.fromkeys((best, "gate-rl-pointer", "rl-pointer", "gbt-dist:self", "pool-jev-pointer")):
            if v not in models:
                continue
            d = rs[mode] - models[v]
            out["contrast"][f"rules-sized:{mode} - {v}"] = {
                "task": _boot(d, task[rws], rng), "family": _boot(d, fam[rws], rng)}
    out["best_model_ood_k8s_warm"] = {"name": best, "regret": float(models[best].mean() - 1)}
    out["rules_sized_ood_k8s_warm"] = {m: float(rs[m].mean() - 1) for m in modes}
    return out


def trees(data: str, exports: str, treedata: str) -> None:
    """O-14 for the trees on the laptop: refit from ``ocost_treedata``'s matrices, replay with
    the stored, self-generated and noisy histories (the same noise draws as ``selfhist_bundle``),
    and add the picks and ratchet counts to <data>/selfhist.npz.b64."""
    import numpy as np

    from resource_tuner.bench_all import dataset, offline_cost as oc

    with open(treedata) as f:
        td = oc.unpack(f.read())
    rows = {r["run_id"]: r for r in json.load(gzip.open(f"{exports}/rsk-k8s-2-rows.json.gz"))}
    with open(os.path.join(data, "selfhist.npz.b64")) as f:
        sh = oc.unpack(f.read())
    assert sh["run_ids_crc"] == td["run_ids_crc"], "selfhist and treedata rows differ"
    ev = []
    for i, rid in enumerate(td["eval:run_id"]):
        r = dict(rows[rid])
        for c in oc.REPLAY_COLS:
            r[c] = td[f"eval:{c}"][i]
        r["run_idx"] = int(r["run_idx"])
        ev.append(r)
    t0 = time.time()
    state = oc.fit_trees(td, [r for r in rows.values() if r["split"] == "val"])
    print(f"trees fit {time.time() - t0:.0f}s threshold {state['threshold']}", flush=True)
    pred = oc.tree_predictor(state, td)
    rng = np.random.default_rng(0)  # selfhist_bundle's draws: the same rows, order and levels
    noisy = {lvl: {r["run_id"]: oc.noisy_history(json.loads(r.get("history_json") or "[]"), rng, oc.NOISE[lvl])
                   for r in ev} for lvl in oc.NOISE}
    ids = list(td["eval:run_id"])
    for mode in ("oracle", "self", "noise-base", "noise-high"):
        if mode == "self":
            pk, recs, _ = oc.replay(ev, pred)
        else:
            use = ev if mode == "oracle" else oc._rows_with(ev, noisy[mode.removeprefix("noise-")])
            pk = {}
            for i in range(0, len(use), 4000):
                pk.update(pred(use[i:i + 4000]))
            recs = {r["run_id"]: oc.scoring.observe(r, (pk[r["run_id"]]["mem_idx"], pk[r["run_id"]]["cpu_idx"],
                                                        pk[r["run_id"]]["gpu_idx"]))["record"] for r in ev}
        sh[f"pick:gbt-dist:{mode}"] = np.array([[pk[i]["mem_idx"], pk[i]["cpu_idx"], pk[i]["gpu_idx"]] for i in ids],
                                               dtype=np.int16)
        for split in SPLITS:
            for plat in ("flyte", "k8s"):
                sub = [r for r in ev if r["split"] == split and dataset.platform_of(r) == plat]
                sh["ratchet"][f"gbt-dist/{mode}/{split}/{plat}"] = oc.ratchet(sub, pk, recs)
        print("trees", mode, f"{time.time() - t0:.0f}s", flush=True)
    sh["knobs"]["gbt-dist"] = {"threshold": state["threshold"]}
    with open(os.path.join(data, "selfhist.npz.b64"), "w") as f:
        f.write(oc.pack(sh))


def o19(raw_base: dict) -> dict:
    tot = {}
    for k, (gap, n) in raw_base["o19"].items():
        split, plat, src = k.split("/")
        for key in (k, f"{split}/{plat}", f"eval/{plat}"):
            if split == "val" and key.startswith("eval"):
                continue
            c = tot.setdefault(key, [0, 0])
            c[0] += gap
            c[1] += n
    return {k: {"rows": n, "run_idx_gt_n_history": g, "share": g / max(n, 1)} for k, (g, n) in sorted(tot.items())}


def main(data: str, exports: str, out_dir: str, n_settings: str = "256", only: str = "") -> None:
    import numpy as np

    from resource_tuner.bench_all import offline_cost as oc

    os.makedirs(out_dir, exist_ok=True)
    rows, base, seeds, raw = _load(data, exports)
    eng = oc.Engine(rows)
    run_idx = raw["base"]["run_idx"]
    todo = only.split(",") if only else ["o19", "o13", "o16", "o15", "o14", "gsa", "gsa-cost"]

    def dump(name, obj):
        with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
            json.dump(obj, f, indent=1, default=lambda x: x.tolist() if hasattr(x, "tolist") else float(x))
        print("wrote", name, flush=True)

    if "o19" in todo:
        dump("o19", o19(raw["base"]))
    if "o13" in todo:
        dump("o13_v1", o13_v1(eng, base, seeds))
    if "o16" in todo:
        dump("o16", o16(eng, base, seeds, rows, run_idx))
    if "o15" in todo:
        dump("o15", o15(eng, base, seeds))
    if "o14" in todo:
        dump("o14", o14(eng, base, seeds, rows, raw["selfhist"]))
    if "gsa" in todo:
        res = gsa(eng, base, seeds, int(n_settings), "station")
        dump("o13_gsa_station", {"summary": gsa_summary(res), "settings": res})
    if "gsa-cost" in todo:
        res = gsa(eng, base, seeds, int(n_settings) // 4, "cost")
        dump("o13_gsa_cost", {"summary": gsa_summary(res), "settings": res})
    _ = np


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "launch":
        launch(*sys.argv[2:])
    elif cmd == "analyze":
        main(*sys.argv[2:])
    elif cmd == "trees":
        trees(*sys.argv[2:])
