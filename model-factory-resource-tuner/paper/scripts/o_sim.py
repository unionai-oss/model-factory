"""Round 25 offline simulation driver (O-1, O-2, O-3, O-8, O-9): ``bench_all.offline_sim``.

    uv run python paper/scripts/o_sim.py o1 <dst>              # rt-k8spod-1 -> <dst>/o1-boundary.json (local)
    uv run python paper/scripts/o_sim.py sim <dst> [suffix]    # one osim_run per k8s-2 seed -> <dst>/osim-<tag>.json
    uv run python paper/scripts/o_sim.py report <dst>          # Kendall tau, contrasts, CSVs -> <dst>/*.csv, summary.json

``o1`` and the replicates for O-9 are read from finished runs' inline outputs (the control
plane serves them; no data-plane credentials needed). ``sim`` runs one read-only CPU task
per seed on spot (run names ``rt-osim-<tag>[-suffix]``); each loads its release's corpus
and arm directories in the cluster and returns compact tables inline.
"""
import asyncio
import base64
import csv
import gzip
import json
import os
import sys

sys.path.insert(0, ".")

SEEDS = {"k2s1": "rsk-k8s-2", "k2s2": "rsk-k8s-2-s2", "k2s3": "rsk-k8s-2-s3"}
NAMES = {"static": "static", "rules": "rules", "rules-sized": "rules-sized", "zeroshot-27b": "zero-shot 27B",
         "zeroshot-27b-json": "zero-shot 27B, JSON", "gbt-dist": "trees", "jev-pointer": "decision",
         "rl-pointer-argmax": "RL, argmax", "pool-jev-pointer": "pool x decision",
         "pool-rl-pointer-argmax": "pool x RL, argmax", "gate-rl-pointer": "gate", "label": "label request"}


def sync(x):
    return asyncio.run(x) if asyncio.iscoroutine(x) else x


def _init():
    import flyte
    flyte.init_from_config(".flyte/config.yaml")
    return flyte


def run_output(name: str):
    from flyte.remote import Run
    o = sync(sync(Run.get(name)).outputs())
    return o[0] if isinstance(o, (list, tuple)) else o


def cmd_o1(dst: str) -> None:
    from resource_tuner.bench_all import offline_sim as osim
    _init()
    d = json.loads(run_output("rt-k8spod-1"))
    t = osim.boundary_table(d["meta"], d["results"])
    json.dump(t, open(os.path.join(dst, "o1-boundary.json"), "w"), indent=1, default=float)
    a = t["all"]
    print("non-bottom", a["non_bottom"], "survival", a["survival"], "cg fits", a["share_cg_fits_below"],
          "headroom band", a["share_headroom_band"])


def cmd_sim(dst: str, suffix: str = "") -> None:
    flyte = _init()
    from flyte.remote import Action
    from resource_tuner.bench_all.offline_sim import osim_run

    reps = [{k: x.get(k) for k in ("run_id", "ok", "family", "staging", "control_own_hwm_mib", "job_own_hwm_mib",
                                   "corpus_peak_mib")} for x in json.loads(run_output("rt-k8sval-2"))]
    task = osim_run.override(interruptible=True, retries=2, timeout=flyte.Timeout(max_runtime=3 * 3600),
                             resources=flyte.Resources(cpu=2, memory="16Gi"))
    runs = []
    for tag, run in SEEDS.items():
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
        print(tag, "corpus", corpus is not None, "dirs", len(dirs), flush=True)
        name = f"rt-osim-{tag}" + (f"-{suffix}" if suffix else "")
        r = flyte.with_runcontext(name=name).run(task, corpus=corpus, arm_dirs=dirs, ci=True,
                                                 replicates_json=json.dumps(reps) if tag == "k2s1" else "",
                                                 n_boot=2000 if tag == "k2s1" else 1000)
        print(tag, r.url, flush=True)
        runs.append((tag, r))
    for tag, r in runs:
        r.wait(quiet=True)
        v = sync(r.outputs())
        v = v[0] if isinstance(v, (list, tuple)) else v
        with open(os.path.join(dst, f"osim-{tag}.json"), "w") as f:
            json.dump(json.loads(gzip.decompress(base64.b64decode(v))), f, default=float)
        print(tag, "done", flush=True)


# ── report ───────────────────────────────────────────────────────────────


def _r(t, a, split):
    x = (t.get(a) or {}).get(split)
    return None if x is None else x["r"][0]


def cmd_report(dst: str) -> None:
    from resource_tuner.bench_all.offline_sim import LEAD, TRAINED, kendall_tau

    S = {tag: json.load(open(os.path.join(dst, f"osim-{tag}.json"))) for tag in SEEDS
         if os.path.exists(os.path.join(dst, f"osim-{tag}.json"))}
    summary: dict = {"tau": {}, "contrast": {}, "best_trained": {}, "top": {}}
    lb_rows = []
    for tag, out in S.items():
        base = out["variants"]["base"]["table"]
        groups = [("variant", k, v) for k, v in out["variants"].items()] + [("subset", k, v) for k, v in out["subsets"].items()]
        for kind, name, v in groups:
            t = v["table"]
            key = f"{tag}/{name}"
            summary["tau"][key], summary["contrast"][key], summary["best_trained"][key], summary["top"][key] = {}, {}, {}, {}
            for split in ("test", "ood"):
                apps = [a for a in LEAD if _r(t, a, split) is not None and _r(base, a, split) is not None]
                summary["tau"][key][split] = kendall_tau([_r(base, a, split) for a in apps], [_r(t, a, split) for a in apps])
                summary["top"][key][split] = sorted(apps, key=lambda a: _r(t, a, split))[:3]
                # the pairs whose order differs from the default's
                summary.setdefault("swaps", {}).setdefault(key, {})[split] = [
                    f"{NAMES.get(a, a)} / {NAMES.get(b2, b2)}" for i, a in enumerate(apps) for b2 in apps[i + 1:]
                    if (_r(base, a, split) - _r(base, b2, split)) * (_r(t, a, split) - _r(t, b2, split)) < 0]
                tr = [a for a in TRAINED if _r(t, a, split) is not None]
                best = min(tr, key=lambda a: _r(t, a, split))
                summary["best_trained"][key][split] = best
                d = v["diff"].get(f"rules-sized - {best}", {}).get(split, {})
                summary["contrast"][key][split] = {"best": best, "diff": d.get("r"), "diff_fam": d.get("fam"),
                                                   "rules_sized": _r(t, "rules-sized", split), "best_regret": _r(t, best, split)}
            for a in (*LEAD, "label"):
                row = {"seed": tag, "kind": kind, "setting": name, "approach": NAMES.get(a, a)}
                for split in ("test", "ood"):
                    x = (t.get(a) or {}).get(split)
                    if x is None:
                        continue
                    row[f"{split}"] = round(100 * x["r"][0], 2)
                    if len(x["r"]) == 3:
                        row[f"{split}_lo"], row[f"{split}_hi"] = round(100 * x["r"][1], 2), round(100 * x["r"][2], 2)
                    if "fam" in x:
                        row[f"{split}_fam_lo"], row[f"{split}_fam_hi"] = round(100 * x["fam"][1], 2), round(100 * x["fam"][2], 2)
                    if "dollar" in x:
                        row[f"{split}_dollar"] = round(100 * x["dollar"], 2)
                lb_rows.append(row)
    cols = ["seed", "kind", "setting", "approach", "test", "test_lo", "test_hi", "test_dollar", "ood", "ood_lo",
            "ood_hi", "ood_fam_lo", "ood_fam_hi", "ood_dollar"]
    with open(os.path.join(dst, "leaderboards.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(lb_rows)
    # one row per (seed, setting): tau and the unseen contrast
    with open(os.path.join(dst, "tau_contrast.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "setting", "tau_test", "tau_ood", "best_trained_ood", "rules_sized_ood", "best_ood",
                    "diff_ood", "diff_ood_lo", "diff_ood_hi", "diff_ood_fam_lo", "diff_ood_fam_hi", "sign_vs_base",
                    "top3_test", "top3_ood"])
        for key in summary["tau"]:
            tag, name = key.split("/", 1)
            c = summary["contrast"][key]["ood"]
            b = summary["contrast"][f"{tag}/base"]["ood"]
            d, db = c["diff"] or [None] * 3, b["diff"] or [None]
            fam = c["diff_fam"] or [None] * 3
            sign = "same" if d[0] is not None and db[0] is not None and (d[0] > 0) == (db[0] > 0) else "FLIPS"
            w.writerow([tag, name, round(summary["tau"][key]["test"], 3), round(summary["tau"][key]["ood"], 3),
                        NAMES.get(c["best"], c["best"]), round(100 * c["rules_sized"], 2), round(100 * c["best_regret"], 2),
                        *[None if x is None else round(100 * x, 2) for x in (d + [None, None])[:3]],
                        *[None if x is None else round(100 * x, 2) for x in fam[1:3]], sign,
                        "; ".join(NAMES.get(a, a) for a in summary["top"][key]["test"]),
                        "; ".join(NAMES.get(a, a) for a in summary["top"][key]["ood"])])
    # O-2: the label-oracle column by corpus (seed 1)
    if "k2s1" in S:
        with open(os.path.join(dst, "o2_corpus.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["setting", "approach", "split/corpus", "n", "regret_vs_cheapest", "regret_vs_label"])
            for name, tab in S["k2s1"]["corpus"].items():
                for a, cells in tab.items():
                    for k, x in cells.items():
                        w.writerow([name, NAMES.get(a, a), k, x["n"], round(100 * x["cheapest"], 2), round(100 * x["label"], 2)])
        if "o9" in S["k2s1"]:
            json.dump(S["k2s1"]["o9"], open(os.path.join(dst, "o9_noise_floor.json"), "w"), indent=1)
    summary["meta"] = {tag: out["meta"] for tag, out in S.items()}
    json.dump(summary, open(os.path.join(dst, "summary.json"), "w"), indent=1, default=float)
    for key in summary["tau"]:
        c = summary["contrast"][key]["ood"]
        print(f"{key:32s} tau test {summary['tau'][key]['test']:+.2f} ood {summary['tau'][key]['ood']:+.2f} | "
              f"unseen rules-sized {100 * c['rules_sized']:.1f} vs {NAMES.get(c['best'])} {100 * c['best_regret']:.1f} "
              f"diff {[round(100 * x, 1) for x in (c['diff'] or [])]}")


if __name__ == "__main__":
    cmd, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    {"o1": lambda: cmd_o1(dst), "sim": lambda: cmd_sim(dst, *sys.argv[3:4]), "report": lambda: cmd_report(dst)}[cmd]()
