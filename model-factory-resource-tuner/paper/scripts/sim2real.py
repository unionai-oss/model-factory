"""Round 25, C-1 (rt-k8sval-3): the simulator against real pods (``k8s_probe.k8sval3``).

    uv run python paper/scripts/sim2real.py run <name> [key=value ...]   # launch the driver (dry_run=true by default)
    uv run python paper/scripts/sim2real.py fetch <name> <dst>           # its inline output -> <dst>/<name>.json.gz
    uv run python paper/scripts/sim2real.py analyze <dst> <name>         # C-1a/b/c/g tables -> <dst>/*.json, *.csv, *.md
    uv run python paper/scripts/sim2real.py rescore <dst> <name> <variants.json>   # osim_run per seed under fitted variants

``run`` resolves rsk-k8s-2's corpus and arm directories from its actions, and the two
CPU-side measured corpora and the job image from rt-k8spod-1's inputs (the corpora
rsk-k8s-2 joined). Everything else is in ``resource_tuner/bench_all/sim2real.py``.
"""
import asyncio
import base64
import csv
import gzip
import json
import math
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, ".")

RELEASE = "rsk-k8s-2"
PROJECT_URL = "https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/"


def sync(x):
    return asyncio.run(x) if asyncio.iscoroutine(x) else x


def _init():
    import flyte
    flyte.init_from_config(".flyte/config.yaml")
    return flyte


def release_inputs(run: str = RELEASE):
    from flyte.remote import Action
    corpus, dirs = None, []
    for a in Action.listall(for_run_name=run):
        t = str(a.task_name)
        if "SUCCEEDED" not in str(a.phase):
            continue
        if t.endswith(("join_corpora", "fit_all_arm", "rl_all_policy", "pool_all_arms", "gate_all_arms")):
            o = sync(sync(a.details()).outputs())
            v = o[0] if isinstance(o, (list, tuple)) else o
            if t.endswith("join_corpora"):
                corpus = v
            else:
                dirs.append(v)
    return corpus, dirs


def pod1_inputs():
    from flyte.remote import Run
    i = sync(sync(sync(Run.get("rt-k8spod-1")).details()).inputs())
    return i["mem"], i["cpu"], i["image"]


def _val(v: str):
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def cmd_run(name: str, *kv: str) -> None:
    flyte = _init()
    from resource_tuner.bench_all.k8s_probe import k8sval3
    corpus, dirs = release_inputs()
    mem, cpu, image = pod1_inputs()
    print("corpus", corpus is not None, "dirs", len(dirs), "image", image, flush=True)
    args = {"dry_run": True, **{k: _val(v) for k, v in (x.split("=", 1) for x in kv)}}
    task = k8sval3.override(resources=flyte.Resources(cpu=2, memory="20Gi"),
                            timeout=flyte.Timeout(max_runtime=14 * 3600))
    as_file = lambda x: flyte.io.File.from_existing_remote(x) if isinstance(x, str) else x  # noqa: E731
    r = flyte.with_runcontext(name=name).run(task, corpus=corpus, arm_dirs=dirs, mem=as_file(mem), cpu=as_file(cpu),
                                             image=image, **args)
    print(name, r.url, flush=True)


def load_out(name: str):
    from flyte.remote import Run
    o = sync(sync(Run.get(name)).outputs())
    v = o[0] if isinstance(o, (list, tuple)) else o
    return v


def cmd_fetch(name: str, dst: str) -> None:
    _init()
    v = load_out(name)
    raw = base64.b64decode(v)
    with open(os.path.join(dst, f"{name}.json.gz"), "wb") as f:
        f.write(raw)
    d = json.loads(gzip.decompress(raw))
    print(json.dumps(d["meta"], indent=1))


# ── analysis ────────────────────────────────────────────────────────────


def _load(dst: str, name: str) -> dict:
    with gzip.open(os.path.join(dst, f"{name}.json.gz")) as f:
        return json.load(f)


def _row(d: dict, rid: str) -> dict:
    r = dict(d["rows"][rid])
    r["sharded"] = bool(r.get("sharded"))
    return r


def _ok(x: dict | None) -> bool:
    return bool(x) and x.get("outcome") == "ok"


def wall_ref(d: dict, rid: str) -> float | None:
    """The run's nominal time: the mean job wall of its generous references."""
    w = [d["results"][f"{rid}|ref|{k}"]["wall_s"] for k in (0, 1) if _ok(d["results"].get(f"{rid}|ref|{k}"))]
    return float(sum(w) / len(w)) if w else None


def attempt_time(x: dict) -> float:
    """Seconds an attempt ran: its job wall on success, its job time at the kill otherwise."""
    if x["outcome"] == "ok":
        return float(x["wall_s"])
    if x["outcome"] == "app-oom":
        return float(x.get("wall_s") or 0.0)
    b = x.get("last_beat") or {}
    return float(b.get("job_elapsed") or 0.0)


def _work(x: dict | None) -> float | None:
    """Work a time-budgeted RightSizeCPU run did (its ``passes``, ``fits`` or ``epochs``)."""
    r = (x or {}).get("result") or {}
    for k in ("passes", "fits", "epochs"):
        if isinstance(r.get(k), (int, float)) and r[k] > 0:
            return float(r[k])
    return None


def realized_stretch(d: dict, rid: str, key: str, x: dict, wr: float) -> float | None:
    """Hours per nominal hour of a successful attempt. RightSizeMem jobs do fixed work, so it
    is wall / the references' wall. RightSizeCPU jobs run for a fixed time budget and count
    passes (``bench_cpu.workloads._loop``), so a CPU limit shows as fewer passes, not a longer
    wall: the stretch is the references' passes / this attempt's (from the re-measure run,
    ``d["work"]``; None when either is missing)."""
    if d["rows"][rid]["source"] == "cpu":
        w = d.get("work") or {}
        ref = [w[k] for k in (f"{rid}|ref|0", f"{rid}|ref|1") if w.get(k)]
        if not ref or not w.get(key):
            return None
        return (sum(ref) / len(ref)) / w[key]
    return float(x["wall_s"]) / wr


def cg_peak_mib(x: dict) -> float:
    """The container's anon + shmem peak (wrapper included: about 8 MiB of anon)."""
    return float((x.get("peak") or {}).get("anon_shmem", 0)) / 2**20


def boot_mean(values, weights, clusters, b: int = 2000, seed: int = 0):
    import numpy as np
    v, w = np.asarray(values, float), np.asarray(weights, float)
    if not len(v):
        return [float("nan")] * 3
    keys, inv = np.unique(np.asarray(clusters), return_inverse=True)
    s = np.bincount(inv, weights=v * w, minlength=len(keys))
    n = np.bincount(inv, weights=w, minlength=len(keys))
    om = np.random.default_rng(seed).poisson(1.0, size=(b, len(keys)))
    est = (om @ s) / np.maximum(om @ n, 1e-12)
    return [float(s.sum() / n.sum()), float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))]


def _attempts(d: dict, rid: str, keys: list[str], wr: float, mode: str, sim_st: float, row: dict, m0: int):
    """One approach's attempts as priced: ``real`` (outcomes and times measured), ``oom_only``
    (measured outcomes, the simulator's stretch), ``stretch_only`` (the simulator's ladder,
    the measured stretch of the request's CPU cell)."""
    from resource_tuner.bench_all import scoring
    res = d["results"]
    xs = [res[k] for k in keys]
    if mode == "stretch_only":
        st = None
        for k, x in zip(keys, xs):
            if x["outcome"] == "ok":
                st = realized_stretch(d, rid, k, x, wr)
        if st is None:
            return None
        tpf = max(float(row["t_peak_frac"]), 0.05)
        return [{"m": mi, "ok": ok, "t_s": wr * st * (1.0 if ok else tpf)} for mi, ok in scoring.mem_attempts(row, m0)]
    out = []
    for k, x in zip(keys, xs):
        if x["outcome"] == "ok":
            st = sim_st if mode == "oom_only" else realized_stretch(d, rid, k, x, wr)
            if st is None:
                return None
            out.append({"m": int(x["m"]), "ok": True, "t_s": wr * st})
        else:
            out.append({"m": int(x["m"]), "ok": False, "t_s": attempt_time(x)})
    return out


def analyze_a(d: dict) -> dict:
    """C-1a: realized against simulated cost, per pod and per approach."""
    import numpy as np
    from resource_tuner.bench_all import scoring
    from resource_tuner.bench_all import sim2real as s2r
    from resource_tuner.bench_all.offline_sim import kendall_tau

    res, out_rows, dropped = d["results"], [], defaultdict(int)
    for rid in d["samples"]["a"]:
        wr = wall_ref(d, rid)
        if wr is None:
            dropped["no reference run"] += 1
            continue
        lad = d["ladders"].get(rid, {})
        reqs = d["requests"][rid]
        rec, bad = {}, ""
        for a, keys in lad.items():
            xs = [res.get(k) for k in keys]
            if any(x is None or x["outcome"] in ("error", "lost") for x in xs):
                bad = "error/lost attempt" if all(x is not None for x in xs) else "missing attempt"
                break
            m, c, g = reqs[a]
            rec[a] = {"keys": keys, "c": c, "g": g, "m0": m}
        if bad or set(rec) != set(s2r.APPROACHES):
            dropped[bad or "approach missing"] += 1
            continue
        sim = d["sim"][rid]
        row_full = _row(d, rid)
        priced, ok_modes = {}, True
        for mode in ("real", "oom_only", "stretch_only"):
            att = {a: _attempts(d, rid, v["keys"], wr, mode, sim[a]["stretch"], row_full, v["m0"]) for a, v in rec.items()}
            if any(x is None for x in att.values()):
                ok_modes = False
                break
            base = s2r.realized_base(att["label"], rec["label"]["c"], wr)
            if not math.isfinite(base):
                ok_modes = False
                break
            priced[mode] = ({a: s2r.price_attempts(att[a], rec[a]["c"], rec[a]["g"], wr, base) for a in rec}, base)
        if not ok_modes:
            dropped["no work count (RightSizeCPU re-measure missing) or label never succeeded"] += 1
            continue
        real, base = priced["real"]
        for a in rec:
            rec[a]["attempts"] = [{"m": int(res[k]["m"]), "outcome": res[k]["outcome"]} for k in rec[a]["keys"]]
        rmin = min(v["cost"] for v in real.values())
        extra_cols = {}
        for mode in ("oom_only", "stretch_only"):
            pm = priced[mode][0]
            mn = min(v["cost"] for v in pm.values())
            extra_cols.update({f"{mode}_ratio:{a}": pm[a]["cost"] / mn for a in s2r.APPROACHES})
        extra_cols.update({f"real_ratio_ch:{a}": real[a]["cost"] / real["cheapest"]["cost"] for a in s2r.APPROACHES})
        smin = d["min_cost"][rid]
        row = d["rows"][rid]
        out_rows.append({"run_id": rid, "task_id": row["task_id"], "family": row["family"], "split": row["split"],
                         "source": row["source"], "staging": row["staging"], "stratum": row["stratum"],
                         "weight": d["weights"].get(rid, 1.0), "wall_ref_s": wr, "base_real": base,
                         "base_sim": d["oracle_cost"][rid],
                         **{f"sim_ratio:{a}": sim[a]["cost"] / smin for a in s2r.APPROACHES},
                         **{f"real_ratio:{a}": real[a]["cost"] / rmin for a in s2r.APPROACHES},
                         **{f"real_cost:{a}": real[a]["cost"] for a in s2r.APPROACHES},
                         **{f"sim_cost:{a}": sim[a]["cost"] for a in s2r.APPROACHES},
                         **{f"sim_att:{a}": sim[a]["attempts"] for a in s2r.APPROACHES},
                         **{f"real_att:{a}": real[a]["attempts"] for a in s2r.APPROACHES},
                         **{f"sim_st:{a}": sim[a]["stretch"] for a in s2r.APPROACHES},
                         **{f"real_st:{a}": real[a]["stretch"] for a in s2r.APPROACHES},
                         **{f"seq:{a}": "/".join(f"{x['m']}:{x['outcome']}" for x in rec[a]["attempts"])
                            for a in s2r.APPROACHES}, **extra_cols})
    A = s2r.APPROACHES
    summary: dict = {"n": len(out_rows), "dropped": dict(dropped)}
    # per pod calibration: every (row, approach) pair
    sim_r = np.array([r[f"sim_ratio:{a}"] for r in out_rows for a in A])
    real_r = np.array([r[f"real_ratio:{a}"] for r in out_rows for a in A])
    sim_c = np.array([r[f"sim_cost:{a}"] / r["base_sim"] for r in out_rows for a in A])
    real_c = np.array([r[f"real_cost:{a}"] / r["base_real"] for r in out_rows for a in A])
    summary["spearman_ratio"] = s2r.spearman(sim_r, real_r)
    summary["spearman_cost_over_label"] = s2r.spearman(sim_c, real_c)
    summary["spearman_ratio_by_split"] = {
        k: s2r.spearman([r[f"sim_ratio:{a}"] for r in out_rows if r["split"] == k for a in A],
                        [r[f"real_ratio:{a}"] for r in out_rows if r["split"] == k for a in A]) for k in ("test", "ood")}
    edges = [1.0, 1.02, 1.1, 1.25, 1.5, 2.0, 3.0, math.inf]
    bins = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (sim_r >= lo) & (sim_r < hi)
        if m.any():
            bins.append({"sim_lo": lo, "sim_hi": hi, "n": int(m.sum()), "sim_mean": float(sim_r[m].mean()),
                         "real_mean": float(real_r[m].mean()), "real_median": float(np.median(real_r[m])),
                         "real_p10": float(np.percentile(real_r[m], 10)), "real_p90": float(np.percentile(real_r[m], 90))})
    summary["calibration_bins"] = bins
    # first-attempt failures and attempts, simulated vs realized
    summary["first_attempt_oom"] = {a: {"sim": float(np.mean([r[f"sim_att:{a}"] > 1 for r in out_rows])),
                                        "real": float(np.mean([r[f"real_att:{a}"] > 1 for r in out_rows]))} for a in A}
    agree = defaultdict(lambda: [0, 0, 0, 0])  # both ok, sim ok real oom, sim oom real ok, both oom
    for r in out_rows:
        for a in A:
            s, q = r[f"sim_att:{a}"] > 1, r[f"real_att:{a}"] > 1
            agree[a][2 * s + q] += 1
    summary["first_attempt_confusion"] = {a: dict(zip(("both_ok", "sim_ok_real_oom", "sim_oom_real_ok", "both_oom"), v))
                                          for a, v in agree.items()}
    # regret per approach, per split, unweighted and inverse-probability weighted
    reg: dict = {}
    for split in ("test", "ood", "all"):
        rr = [r for r in out_rows if split == "all" or r["split"] == split]
        if not rr:
            continue
        cl = [r["task_id"] for r in rr]
        for wname in ("unweighted", "weighted"):
            w = [r["weight"] if wname == "weighted" else 1.0 for r in rr]
            tab = {}
            for a in A:
                sim_v = [100 * (r[f"sim_ratio:{a}"] - 1) for r in rr]
                real_v = [100 * (r[f"real_ratio:{a}"] - 1) for r in rr]
                tab[a] = {"sim": boot_mean(sim_v, w, cl), "real": boot_mean(real_v, w, cl),
                          "real_minus_sim": boot_mean([x - y for x, y in zip(real_v, sim_v)], w, cl)}
            order_sim = [tab[a]["sim"][0] for a in A]
            order_real = [tab[a]["real"][0] for a in A]
            tab["_tau"] = kendall_tau(order_sim, order_real)
            tab["_tau_approaches"] = kendall_tau([tab[a]["sim"][0] for a in A[:4]], [tab[a]["real"][0] for a in A[:4]])
            tab["_rank_sim"] = sorted(A, key=lambda a: tab[a]["sim"][0])
            tab["_rank_real"] = sorted(A, key=lambda a: tab[a]["real"][0])
            # decision rule 3: rules-sized against the best trained approach
            for kind in ("sim", "real"):
                best = min(s2r.TRAINED, key=lambda a: tab[a][kind][0])
                diff = boot_mean([100 * (r[f"{kind}_ratio:rules-sized"] - r[f"{kind}_ratio:{best}"]) for r in rr], w, cl)
                tab[f"_rules_minus_best_trained_{kind}"] = {"best": best, "diff": diff}
            tab["_n"] = len(rr)
            reg[f"{split}/{wname}"] = tab
    summary["regret"] = reg
    # what moves realized regret away from simulated: the OOM line, the stretch, the denominator
    dec = {}
    for split in ("test", "ood", "all"):
        rr = [r for r in out_rows if split == "all" or r["split"] == split]
        if not rr:
            continue
        cl = [r["task_id"] for r in rr]
        for wname in ("unweighted", "weighted"):
            w = [r["weight"] if wname == "weighted" else 1.0 for r in rr]
            dec[f"{split}/{wname}"] = {
                a: {col: boot_mean([100 * (r[f"{col}:{a}"] - 1) for r in rr], w, cl, b=200)[0]
                    for col in ("sim_ratio", "oom_only_ratio", "stretch_only_ratio", "real_ratio", "real_ratio_ch")}
                for a in A}
    summary["decomposition"] = dec
    flags = []
    for key, tab in reg.items():
        for a in A:
            if abs(tab[a]["real"][0] - tab[a]["sim"][0]) > 3.0:
                flags.append({"slice": key, "approach": a, "sim": tab[a]["sim"][0], "real": tab[a]["real"][0]})
    summary["over_3_points"] = flags
    # throttle: realized stretch against simulated on successful attempts
    pairs = [(r[f"sim_st:{a}"], r[f"real_st:{a}"]) for r in out_rows for a in A]
    rat = np.array([y / x for x, y in pairs])
    summary["stretch_real_over_sim"] = {"median": float(np.median(rat)), "p10": float(np.percentile(rat, 10)),
                                        "p90": float(np.percentile(rat, 90))}
    # by stratum
    summary["by_stratum"] = {}
    for s in s2r.STRATA:
        rr = [r for r in out_rows if r["stratum"] == s]
        if rr:
            summary["by_stratum"][s] = {"n": len(rr), **{a: {"sim": float(np.mean([100 * (r[f"sim_ratio:{a}"] - 1) for r in rr])),
                                                           "real": float(np.mean([100 * (r[f"real_ratio:{a}"] - 1) for r in rr]))}
                                                       for a in A}}
    return {"summary": summary, "rows": out_rows}


def analyze_b(d: dict) -> dict:
    """C-1b: survival at the label and one and two cells below, against the headroom and the cgroup peak."""
    import numpy as np
    from resource_tuner.bench_all import grid, k8s
    from resource_tuner.bench_all.offline_sim import wilson

    res = d["results"]
    recs = []
    for rid in d["samples"]["b"]:
        row = d["rows"][rid]
        lab = int(row["label_mem"])
        refs = [res.get(f"{rid}|ref|{k}") for k in (0, 1)]
        refs = [x for x in refs if _ok(x)]
        cg = max(cg_peak_mib(x) for x in refs) if refs else float("nan")
        hwm = max(float(x.get("own_hwm_mib") or 0) for x in refs) if refs else float("nan")
        for dd in (0, 1, 2):
            if lab - dd < 0:
                continue
            for rep in range(3):
                x = res.get(f"{rid}|b|{lab - dd}|{rep}")
                if x is None:
                    continue
                cell = grid.MEMORY_GRID_MIB[lab - dd]
                recs.append({"run_id": rid, "family": row["family"], "source": row["source"], "staging": row["staging"],
                             "split": row["split"], "d": dd, "rep": rep, "cell_mib": cell, "label_mib": grid.MEMORY_GRID_MIB[lab],
                             "need_mib": float(row["need_mib"]), "outcome": x["outcome"], "cg_peak_mib": cg, "own_hwm_ref_mib": hwm,
                             "peak_at_limit_mib": cg_peak_mib(x) if x["outcome"] == "ok" else
                             float(((x.get("last_beat") or {}).get("peak") or {}).get("anon_shmem", 0)) / 2**20,
                             "headroom_band": float(row["need_mib"]) / 1.05 <= cell,
                             "cg_fits": cg <= cell, "cg105_fits": cg * 1.05 <= cell, "phase": x.get("phase")})
    out: dict = {"n_runs": len({r["run_id"] for r in recs})}
    ran = [r for r in recs if r["outcome"] in ("ok", "oom", "stage-oom", "app-oom")]
    out["not_run"] = [{k: r[k] for k in ("run_id", "d", "rep", "outcome")} for r in recs if r not in ran]
    for dd in (0, 1, 2):
        sub = [r for r in ran if r["d"] == dd]
        k = sum(r["outcome"] == "ok" for r in sub)
        out[f"d{dd}"] = {"pods": len(sub), "ok": k, "wilson": wilson(k, len(sub)),
                         "headroom_band_share": float(np.mean([r["headroom_band"] for r in sub])) if sub else None,
                         "cg_fits_share": float(np.mean([r["cg_fits"] for r in sub])) if sub else None,
                         "cg_predicts_outcome": float(np.mean([r["cg_fits"] == (r["outcome"] == "ok") for r in sub])) if sub else None,
                         "cg105_predicts_outcome": float(np.mean([r["cg105_fits"] == (r["outcome"] == "ok") for r in sub])) if sub else None,
                         "headroom_predicts_outcome": float(np.mean([r["headroom_band"] == (r["outcome"] == "ok") for r in sub])) if sub else None}
    out["label_failures"] = [{k: r[k] for k in ("run_id", "family", "staging", "rep", "outcome", "cell_mib", "need_mib",
                                                 "cg_peak_mib", "peak_at_limit_mib", "phase")}
                             for r in ran if r["d"] == 0 and r["outcome"] != "ok"]
    fam = defaultdict(lambda: {"pods": 0, "ok": 0, "headroom": 0, "cg": 0})
    for r in ran:
        if r["d"] == 1:
            f = fam[r["family"]]
            f["pods"] += 1
            f["ok"] += r["outcome"] == "ok"
            f["headroom"] += r["headroom_band"]
            f["cg"] += r["cg_fits"]
    out["one_below_by_family"] = {k: {**v, "survival": v["ok"] / max(v["pods"], 1),
                                      "headroom_share": v["headroom"] / max(v["pods"], 1),
                                      "cg_share": v["cg"] / max(v["pods"], 1)} for k, v in sorted(fam.items())}
    fam0 = defaultdict(lambda: [0, 0])
    for r in ran:
        if r["d"] == 0:
            fam0[r["family"]][0] += 1
            fam0[r["family"]][1] += r["outcome"] == "ok"
    out["at_label_by_family"] = {k: {"pods": v[0], "ok": v[1]} for k, v in sorted(fam0.items())}
    # repeat consistency: the three repeats of a (run, cell) agree?
    trip = defaultdict(list)
    for r in ran:
        trip[(r["run_id"], r["d"])].append(r["outcome"] == "ok")
    out["repeat_disagreement"] = {dd: sum(1 for (rid, x), v in trip.items() if x == dd and 0 < sum(v) < len(v))
                                  for dd in (0, 1, 2)}
    # the OOM line: the fail_div that best separates survival below the label
    below = [r for r in ran if r["d"] > 0]
    best = None
    for fd in np.arange(1.0, 2.01, 0.01):
        acc = float(np.mean([(r["need_mib"] / fd <= r["cell_mib"]) == (r["outcome"] == "ok") for r in below])) if below else 0
        if best is None or acc > best[1] + 1e-12:
            best = (float(fd), acc)
    out["fail_div_fit"] = {"fail_div": best[0] if best else None, "accuracy": best[1] if best else None,
                           "accuracy_at_1": float(np.mean([(r["need_mib"] <= r["cell_mib"]) == (r["outcome"] == "ok") for r in below])) if below else None,
                           "accuracy_at_1.05": float(np.mean([(r["need_mib"] / 1.05 <= r["cell_mib"]) == (r["outcome"] == "ok") for r in below])) if below else None,
                           "accuracy_cg": float(np.mean([r["cg_fits"] == (r["outcome"] == "ok") for r in below])) if below else None,
                           "accuracy_cg105": float(np.mean([r["cg105_fits"] == (r["outcome"] == "ok") for r in below])) if below else None}
    # the cgroup label against the corpus label
    cells = []
    for rid in {r["run_id"] for r in recs}:
        rr = [r for r in recs if r["run_id"] == rid]
        cg = rr[0]["cg_peak_mib"]
        if math.isfinite(cg):
            cells.append(int(d["rows"][rid]["label_mem"]) - grid.mem_cell(cg * 1.05))
    out["label_minus_cg_label_cells"] = {str(k): cells.count(k) for k in sorted(set(cells))}
    out["records"] = recs
    return out


def analyze_c(d: dict) -> dict:
    """C-1c: measured against predicted stretch under CPU limits."""
    import numpy as np
    from resource_tuner.bench_all import scoring
    from resource_tuner.bench_all import sim2real as s2r
    from resource_tuner.bench_all.k8s_probe import c1c_limits

    res, recs = d["results"], []
    for rid in d["samples"]["c"]:
        wr = wall_ref(d, rid)
        if wr is None:
            continue
        row = _row(d, rid)
        lim = c1c_limits(row)
        for role, cores in lim.items():
            for rep in (0, 1):
                x = res.get(f"{rid}|c|{cores}|{rep}")
                if not _ok(x):
                    continue
                pred = scoring.stretch(row, cores)
                meas_st = realized_stretch(d, rid, f"{rid}|c|{cores}|{rep}", x, wr)
                if meas_st is None:
                    continue
                cj = x.get("cpu_job") or {}
                recs.append({"run_id": rid, "family": row["family"], "source": row["source"], "split": row["split"],
                             "role": role, "rep": rep, "cores": cores, "need_cores": float(row["need_cores"]),
                             "below_window": cores < float(row["need_cores"]) - 1e-9, "pred": pred,
                             "meas": meas_st, "wall_s": float(x["wall_s"]), "wall_ref_s": wr,
                             "wall_stretch": float(x["wall_s"]) / wr,
                             "throttled_s": cj.get("throttled_usec", 0) / 1e6, "nr_throttled": cj.get("nr_throttled", 0),
                             "nr_periods": cj.get("nr_periods", 0), "cpu_s": cj.get("usage_usec", 0) / 1e6})
    out: dict = {"n_pods": len(recs), "n_runs": len({r["run_id"] for r in recs})}
    if not recs:
        return out
    ratio = np.array([r["meas"] / r["pred"] for r in recs])

    def stats(m):
        v = ratio[m]
        return {"n": int(m.sum()), "median": float(np.median(v)), "p10": float(np.percentile(v, 10)),
                "p90": float(np.percentile(v, 90))} if m.any() else {"n": 0}

    src = np.array([r["source"] for r in recs])
    below = np.array([r["below_window"] for r in recs])
    role = np.array([r["role"] for r in recs])
    long = np.array([r["wall_ref_s"] >= 10 for r in recs])
    out["meas_over_pred"] = {"all": stats(np.ones(len(recs), bool)), "cpu": stats(src == "cpu"), "mem": stats(src == "mem"),
                             "below_window": stats(below), "at_or_above_window": stats(~below),
                             "ref_ge_10s": stats(long), **{f"role={k}": stats(role == k) for k in sorted(set(role))},
                             "cpu_below": stats((src == "cpu") & below), "mem_below": stats((src == "mem") & below)}
    pred = np.array([r["pred"] for r in recs])
    meas = np.array([r["meas"] for r in recs])
    out["fit_all"] = s2r.fit_throttle(pred, meas, below)
    out["fit_cpu"] = s2r.fit_throttle(pred[src == "cpu"], meas[src == "cpu"], below[src == "cpu"])
    out["fit_mem"] = s2r.fit_throttle(pred[src == "mem"], meas[src == "mem"], below[src == "mem"])
    out["fit_ref_ge_10s"] = s2r.fit_throttle(pred[long], meas[long], below[long])
    # repeat noise
    pairs = defaultdict(list)
    for r in recs:
        pairs[(r["run_id"], r["cores"])].append(r["meas"])
    diffs = [abs(v[0] - v[1]) / max(min(v), 1e-9) for v in pairs.values() if len(v) == 2]
    out["repeat_rel_diff"] = {"n": len(diffs), "median": float(np.median(diffs)) if diffs else None,
                              "p90": float(np.percentile(diffs, 90)) if diffs else None}
    out["records"] = recs
    return out


def cheapest_cpu_shift(d: dict, variant: dict, rids: list[str]) -> dict:
    """The share of rows whose cheapest request's CPU cell (or the whole request) moves under ``variant``."""
    from resource_tuner.bench_all import offline_sim as osim
    import numpy as np

    v0, v1 = osim.Variant(), osim.Variant.from_dict(variant)
    moved_cpu = moved = 0
    for rid in rids:
        row = _row(d, rid)
        a = np.unravel_index(int(np.argmin(osim.RowCosts(row, v0).table)), osim.RowCosts(row, v0).table.shape)
        t1 = osim.RowCosts(_row(d, rid), v1).table
        b = np.unravel_index(int(np.argmin(t1)), t1.shape)
        moved_cpu += a[1] != b[1]
        moved += tuple(a) != tuple(b)
    return {"n": len(rids), "cpu_cell_moved": moved_cpu / max(len(rids), 1), "request_moved": moved / max(len(rids), 1)}


def analyze_g(d: dict) -> dict:
    """C-1g: test-retest. Each row's two generous references as two labels; each scored as a
    request against the other's row (the noise-floor regret), per corpus."""
    import numpy as np
    from resource_tuner.bench_all import grid, k8s, scoring
    from resource_tuner.bench_all import sim2real as s2r

    res, recs = d["results"], []
    for rid, row0 in d["rows"].items():
        refs = [res.get(f"{rid}|ref|{k}") for k in (0, 1)]
        if not all(_ok(x) for x in refs):
            continue
        row = _row(d, rid)
        reps = []
        for x in refs:
            tm = 0.0
            if k8s.is_tmpfs(row["staging"]):
                tm = max(float(x.get("shmem_staged") or 0), float((x.get("peak") or {}).get("shmem", 0))) / 2**20
            reps.append({"own_hwm_mib": float(x.get("own_hwm_mib") or 0), "tmpfs_mib": tm, "series": x.get("series") or [],
                         "wall_s": float(x["wall_s"]), "cpu_s": float((x.get("cpu_job") or {}).get("usage_usec", 0)) / 1e6,
                         "cg_mib": cg_peak_mib(x)})
        ra, rb = s2r.replicate_row(row, reps[0]), s2r.replicate_row(row, reps[1])
        regs = []
        for truth, other in ((ra, rb), (rb, ra)):
            t = {k: v for k, v in truth.items() if not k.startswith("_")}
            mn = scoring.min_cost(t)
            lab = scoring.cost(t, int(t["label_mem"]), int(t["label_cpu"]), grid.NO_GPU).cost / mn
            oth = scoring.cost(t, int(other["label_mem"]), int(other["label_cpu"]), grid.NO_GPU).cost / mn
            regs.append(100 * (oth - lab))
        recs.append({"run_id": rid, "task_id": row["task_id"], "source": row["source"], "split": row["split"],
                     "family": row["family"], "noise_regret": float(np.mean(regs)),
                     "mem_cells_diff": int(ra["label_mem"]) - int(rb["label_mem"]),
                     "cpu_cells_diff": int(ra["label_cpu"]) - int(rb["label_cpu"]),
                     "hwm_rel_diff": abs(reps[0]["own_hwm_mib"] - reps[1]["own_hwm_mib"]) / max(min(reps[0]["own_hwm_mib"], reps[1]["own_hwm_mib"]), 1e-9),
                     "cg_rel_diff": abs(reps[0]["cg_mib"] - reps[1]["cg_mib"]) / max(min(reps[0]["cg_mib"], reps[1]["cg_mib"]), 1e-9),
                     "wall_rel_diff": abs(reps[0]["wall_s"] - reps[1]["wall_s"]) / max(min(reps[0]["wall_s"], reps[1]["wall_s"]), 1e-9),
                     "corpus_label_minus_rep": int(row["label_mem"]) - int(ra["label_mem"]),
                     "corpus_cpu_minus_rep": int(row["label_cpu"]) - int(ra["label_cpu"])})
    out: dict = {"n": len(recs)}
    for src in ("mem", "cpu", "all"):
        rr = [r for r in recs if src == "all" or r["source"] == src]
        if not rr:
            continue
        out[src] = {"n": len(rr), "noise_regret": boot_mean([r["noise_regret"] for r in rr], [1] * len(rr), [r["task_id"] for r in rr]),
                    "mem_same_cell": float(np.mean([r["mem_cells_diff"] == 0 for r in rr])),
                    "cpu_same_cell": float(np.mean([r["cpu_cells_diff"] == 0 for r in rr])),
                    "hwm_rel_diff_median": float(np.median([r["hwm_rel_diff"] for r in rr])),
                    "cg_rel_diff_median": float(np.median([r["cg_rel_diff"] for r in rr])),
                    "wall_rel_diff_median": float(np.median([r["wall_rel_diff"] for r in rr])),
                    "wall_rel_diff_p90": float(np.percentile([r["wall_rel_diff"] for r in rr], 90)),
                    "corpus_vs_rep_mem": {str(k): sum(1 for r in rr if r["corpus_label_minus_rep"] == k)
                                          for k in sorted({r["corpus_label_minus_rep"] for r in rr})},
                    "corpus_vs_rep_cpu": {str(k): sum(1 for r in rr if r["corpus_cpu_minus_rep"] == k)
                                          for k in sorted({r["corpus_cpu_minus_rep"] for r in rr})}}
    out["records"] = recs
    return out


def cmd_analyze(dst: str, name: str, rerun: str = "") -> None:
    d = _load(dst, name)
    if rerun:  # RightSizeCPU's work counts: re-measured runs of the same keys, results captured
        r2 = _load(dst, rerun)
        d["work"] = {k: _work(x) for k, x in r2["results"].items() if x.get("outcome") == "ok"}
        d["rerun_outcomes"] = dict(Counter(x["outcome"] for x in r2["results"].values()))
    outcomes = defaultdict(lambda: defaultdict(int))
    for x in d["results"].values():
        outcomes[x["leg"]][x["outcome"]] += 1
    rep = {"meta": d["meta"], "outcomes": {k: dict(v) for k, v in outcomes.items()},
           "rerun_outcomes": d.get("rerun_outcomes"), "n_work": len(d.get("work") or {}),
           "pods": {"n": len(d.get("pods", [])), "retried": sum(1 for p in d.get("pods", []) if p["tries"] > 1),
                    "lost": sum(1 for p in d.get("pods", []) if not p["ok"])}}
    a = analyze_a(d) if d["samples"]["a"] else {}
    b = analyze_b(d) if d["samples"]["b"] else {}
    c = analyze_c(d) if d["samples"]["c"] else {}
    g = analyze_g(d)
    rep.update(a=a.get("summary"), b={k: v for k, v in b.items() if k != "records"},
               c={k: v for k, v in c.items() if k != "records"}, g={k: v for k, v in g.items() if k != "records"})
    # the recalibrated throttle's effect on the cheapest request, over the sample's rows
    if c.get("fit_all"):
        rids = list(d["rows"])
        rep["cheapest_shift"] = {
            "throttle_excess": cheapest_cpu_shift(d, {"throttle_excess": c["fit_all"]["throttle_excess"]}, rids),
            "throttle_mult": cheapest_cpu_shift(d, {"throttle_mult": c["fit_all"]["throttle_mult"]}, rids)
            if math.isfinite(c["fit_all"]["throttle_mult"]) else None}
    with open(os.path.join(dst, "c1-summary.json"), "w") as f:
        json.dump(rep, f, indent=1, default=float)
    for nm, rows in (("c1a-pods.csv", a.get("rows")), ("c1b-runs.csv", b.get("records")),
                     ("c1c-runs.csv", c.get("records")), ("c1g-pairs.csv", g.get("records"))):
        if rows:
            with open(os.path.join(dst, nm), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    print(json.dumps({k: v for k, v in rep.items() if k != "meta"}, indent=1, default=float)[:20000])


def cmd_rescore(dst: str, variants_json: str, suffix: str = "c1") -> None:
    """The k8s-2 leaderboards (three seeds) under the variants C-1 fitted: ``offline_sim.osim_run``
    with ``variants_json`` (a JSON list of ``Variant`` dicts; the default model is added)."""
    flyte = _init()
    from resource_tuner.bench_all.offline_sim import osim_run
    seeds = {"k2s1": "rsk-k8s-2", "k2s2": "rsk-k8s-2-s2", "k2s3": "rsk-k8s-2-s3"}
    variants = [{"name": "base"}] + json.loads(open(variants_json).read())
    task = osim_run.override(interruptible=True, retries=2, timeout=flyte.Timeout(max_runtime=3 * 3600),
                             resources=flyte.Resources(cpu=2, memory="16Gi"))
    runs = []
    for tag, run in seeds.items():
        corpus, dirs = release_inputs(run)
        name = f"rt-k8sval-3-osim-{tag}-{suffix}"
        r = flyte.with_runcontext(name=name).run(task, corpus=corpus, arm_dirs=dirs, variants_json=json.dumps(variants),
                                                 ci=True, n_boot=1000)
        print(name, r.url, flush=True)
        runs.append((tag, name, r))
    for tag, name, r in runs:
        r.wait(quiet=True)
        v = load_out(name)
        with open(os.path.join(dst, f"osim-{tag}-{suffix}.json"), "w") as f:
            f.write(gzip.decompress(base64.b64decode(v)).decode())
        print(tag, "done", flush=True)


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"run": cmd_run, "fetch": cmd_fetch, "analyze": cmd_analyze, "rescore": cmd_rescore}[cmd](*rest)
