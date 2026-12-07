"""Round 25, O-12 and O-18: launch the in-cluster readers, then bootstrap and tabulate locally.

    uv run python paper/scripts/o12.py launch <raw dir> [k2s1,k2s2,k2s3] [decode,cf]
    uv run python paper/scripts/o12.py analyze <raw dir> <out dir>

``launch`` finds each seed's corpus, arm directories and staging-counterfactual output in its
factory run (as ``export.py`` / ``export_cf.py`` do), the per-pod distributions in the O-0 artifact
``rt-paper-probs-<tag>``, and runs ``offline_decode.o12_decode`` / ``o12_counterfactual`` on spot
CPU (run names ``rt-o12-<tag>-decode`` / ``-cf``). The inline payloads land in <raw dir>.
``analyze`` writes small JSON/CSV results to <out dir>.
"""
from __future__ import annotations

import asyncio
import base64
import csv
import gzip
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, ".")  # run from the subproject root, like export.py (Flyte names the task module from it)
from resource_tuner.bench_all import offline_decode as od  # noqa: E402

RUNS = {"k2s1": "rsk-k8s-2", "k2s2": "rsk-k8s-2-s2", "k2s3": "rsk-k8s-2-s3"}


def sync(x):
    return asyncio.run(x) if asyncio.iscoroutine(x) else x


# ── launch ──────────────────────────────────────────────────────────────


def inputs(run: str):
    from flyte.remote import Action

    corpus, dirs, cf = None, [], None
    for a in Action.listall(for_run_name=run):
        t = str(a.task_name)
        if "SUCCEEDED" not in str(a.phase):
            continue
        if t.endswith(("join_corpora", "fit_all_arm", "rl_all_policy", "pool_all_arms", "gate_all_arms",
                       "staging_counterfactual")):
            o = sync(sync(a.details()).outputs())
            v = o[0] if isinstance(o, (list, tuple)) else o
            if t.endswith("join_corpora"):
                corpus = v
            elif t.endswith("staging_counterfactual"):
                cf = v
            else:
                dirs.append(v)
    return corpus, dirs, cf


def launch(raw: str, tags: list[str], parts: list[str], sfx: str = "") -> None:
    import flyte
    import flyte.io
    from flyte.remote import Artifact

    from pathlib import Path

    # root_dir pins the task's module name to resource_tuner.bench_all.offline_decode (the first
    # attempt, without it, named it from this script's directory: "No module named 'paper.scripts.'")
    flyte.init_from_config(".flyte/config.yaml", root_dir=Path(".").resolve())
    common = dict(interruptible=True, retries=2)
    dec = od.o12_decode.override(resources=flyte.Resources(cpu=4, memory="24Gi"),
                                 timeout=flyte.Timeout(max_runtime=3 * 3600), **common)
    cft = od.o12_counterfactual.override(resources=flyte.Resources(cpu=2, memory="16Gi"),
                                         timeout=flyte.Timeout(max_runtime=2 * 3600), **common)
    runs = []
    for tag in tags:
        corpus, dirs, cf = inputs(RUNS[tag])
        print(tag, "corpus", corpus is not None, "dirs", len(dirs), "cf", cf is not None, flush=True)
        if "decode" in parts:
            uri = sync(Artifact.get(f"rt-paper-probs-{tag}")).pb2.spec.value.scalar.blob.uri
            r = flyte.with_runcontext(name=f"rt-o12-{tag}-decode{sfx}").run(
                dec, corpus=corpus, probs=flyte.io.File.from_existing_remote(uri), arm_dirs=dirs)
            runs.append((tag, "decode", r))
        if "cf" in parts and cf is not None:
            r = flyte.with_runcontext(name=f"rt-o12-{tag}-cf{sfx}").run(cft, corpus=corpus, cf=cf, arm_dirs=dirs)
            runs.append((tag, "cf", r))
    for tag, p, r in runs:
        print(tag, p, r.url, flush=True)
    for tag, p, r in runs:
        r.wait(quiet=True)
        try:
            o = sync(r.outputs())
        except Exception as e:  # a failed run: report it, keep collecting the others
            print(tag, p, "FAILED", r.url, repr(e)[:300], flush=True)
            continue
        v = o[0] if isinstance(o, (list, tuple)) else o
        if v is None:
            print(tag, p, "FAILED (no output)", r.url, flush=True)
            continue
        with open(os.path.join(raw, f"{tag}-{p}.b64"), "w") as f:
            f.write(v)
        print(tag, p, "done", len(v), flush=True)


# ── analyze ─────────────────────────────────────────────────────────────

LABEL = {"jev-pointer": "decision", "rl-pointer": "RL", "gbt-dist": "trees", "pool-jev-pointer": "pool x decision",
         "pool-rl-pointer": "pool x RL", "jev-pointer-k8s": "decision, Job-only",
         "jev-pointer-flyte": "decision, Flyte-only", "jev-pointer-flyte-adapt": "adapter (Flyte rendition)",
         "jev-pointer-flyte-adapt-prompt": "adapter (Job prompt)"}
COST_DECODERS = ("cost", "joint-syn", "joint-syn@theta", "joint-emp", "joint-emp@theta")


class Seed:
    def __init__(self, payload: dict):
        self.p = payload
        rw = payload["rows"]
        self.split = np.array(rw["split"])
        self.plat = np.array(rw["platform"])
        self.cluster = np.array(rw["cluster"])
        self.family = np.array(rw["family"])
        self.source = np.array(rw["source"])

    def v(self, key):
        return od.unvec(self.p["vectors"][key])

    def mask(self, split, plat=None):
        m = self.split == split
        return m & (self.plat == plat) if plat else m

    def est(self, key, split, plat="k8s", fam=False, B=2000):
        x = self.v(key)
        m = self.mask(split, plat)
        out = {"n": int(m.sum()), "regret": [y - 1 for y in od.boot(x[m], self.cluster[m], B)]}
        if fam:
            out["regret_fam"] = [y - 1 for y in od.boot(x[m], self.family[m], B)]
        return out

    def diff(self, a, b, split, plat="k8s", B=2000, xa=None, xb=None):
        xa = self.v(a) if xa is None else xa
        xb = self.v(b) if xb is None else xb
        m = self.mask(split, plat)
        d = xa[m] - xb[m]
        return {"diff": od.boot(d, self.cluster[m], B), "diff_fam": od.boot(d, self.family[m], B)}


def fmt(ci, pct=True):
    k = 100 if pct else 1
    return f"{ci[0] * k:.1f} [{ci[1] * k:.1f}, {ci[2] * k:.1f}]"


def analyze(raw: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    seeds = {}
    for tag in RUNS:
        f = os.path.join(raw, f"{tag}-decode.b64")
        if os.path.exists(f):
            seeds[tag] = Seed(od.decode_payload(open(f).read()))
    res: dict = {"seeds": {}}
    lines = []
    for tag, s in seeds.items():
        r = res["seeds"][tag] = {"reproduce": s.p["combos"].get("_reproduce"), "emp_cells": s.p["emp_cells"],
                                 "missing_probs": s.p.get("missing_probs"), "metas": s.p.get("metas"),
                                 "table": {}, "selected_cost": {}, "rule1": {}, "temps": {}, "gate": {},
                                 "pool2": s.p["pool2"].get("_best"), "c": s.p["c"], "o18": {},
                                 "gate_routes": s.p["gate"].get("routes")}
        # (a) every variant x decoder: theta, val regret, Job / Flyte test and unseen with CIs
        for key, c in s.p["combos"].items():
            if key.startswith("_"):
                continue
            r["table"][key] = {"theta": c["theta"], "val": c["val_regret"],
                               **{f"{sp}/{pl}": s.est(key, sp, pl, fam=(sp == "ood"))
                                  for sp in ("test", "ood") for pl in ("k8s", "flyte")}}
        for v, st in s.p["stored"].items():
            r["table"][f"{v}|stored"] = {"val": st["val_regret"],
                                         **{f"{sp}/{pl}": s.est(f"{v}|stored", sp, pl, fam=(sp == "ood"))
                                            for sp in ("test", "ood") for pl in ("k8s", "flyte")}}
        # the cost read-out each model would ship: the cost decoder with the lowest val regret
        for v in od.VARIANTS:
            cands = [(s.p["combos"][f"{v}|{d}"]["val_regret"], d) for d in COST_DECODERS
                     if f"{v}|{d}" in s.p["combos"]]
            if cands:
                r["selected_cost"][v] = min(cands)[1]
        # decision rule 1: SFT decoded by cost against RL argmax, Job test (and unseen)
        sft = f"jev-pointer|{r['selected_cost'].get('jev-pointer')}"
        for name, a in (("sft-cost(val-selected)", sft), *((f"sft-{d}", f"jev-pointer|{d}") for d in COST_DECODERS)):
            if a.split("|")[1] == "None":
                continue
            r["rule1"][name] = {sp: {"sft": s.est(a, sp, fam=(sp == "ood")),
                                     "rl_argmax": s.est("rl-pointer-argmax|stored", sp, fam=(sp == "ood")),
                                     "diff": s.diff(a, "rl-pointer-argmax|stored", sp)}
                                for sp in ("test", "ood")}
        rl_cost = f"rl-pointer|{r['selected_cost'].get('rl-pointer')}"
        r["rule1"]["rl-cost(val-selected)"] = {sp: {"rl_cost": s.est(rl_cost, sp, fam=(sp == "ood")),
                                                    "diff_vs_rl_argmax": s.diff(rl_cost, "rl-pointer-argmax|stored", sp)}
                                               for sp in ("test", "ood")}
        # (b) RL's temperature: val regret per T' and decoder; the val-chosen T' per decoder
        for T, rec in s.p["temps"].items():
            for d, x in rec.items():
                r["temps"].setdefault(d, {})[T] = {"theta": x["theta"], "val": x["val_regret"],
                                                   "ood/k8s": s.est(f"rl-pointer@T{T}|{d}", "ood", fam=True),
                                                   "test/k8s": s.est(f"rl-pointer@T{T}|{d}", "test"),
                                                   "gate_ood/k8s": s.est(f"gate@T{T}|{d}", "ood", fam=True),
                                                   "gate_test/k8s": s.est(f"gate@T{T}|{d}", "test"),
                                                   "gate_amb": s.p["gate"].get(f"T{T}|{d}|amb-out-minus-in")}
        for d, byT in r["temps"].items():
            T = min(byT, key=lambda t: byT[t]["val"])
            r["temps"][d]["_chosen"] = T
        if "pool2-trees-rl|best" in s.p["vectors"]:
            r["pool2"] = {**r["pool2"], **{f"{sp}/k8s": s.est("pool2-trees-rl|best", sp, fam=(sp == "ood"))
                                           for sp in ("test", "ood")}}
        # O-18: the adapter's gap to the Job-trained model, by axis
        for key, vv in s.p["o18"].items():
            x = {k: od.unvec(y) for k, y in vv.items()}
            o = r["o18"][key] = {}
            for sp in ("test", "ood"):
                o[sp] = {"gap": s.diff(None, None, sp, xa=x["adapter"], xb=x["ref"])}
                m = s.mask(sp, "k8s")
                o[sp]["adapter"] = od.boot(x["adapter"][m] - 1, s.cluster[m])
                o[sp]["ref"] = od.boot(x["ref"][m] - 1, s.cluster[m])
                for ax in ("mem", "cpu", "gpu"):
                    # gap left with this axis at the cheapest cell in both; the gap the axis carries
                    left = x[f"adapter-cheapest-{ax}"] - x[f"ref-cheapest-{ax}"]
                    carried = (x["adapter"] - x["ref"]) - left
                    swap = x["adapter"] - x[f"adapter-ref-{ax}"]  # the gap closed by taking ref's cell on this axis
                    o[sp][ax] = {"gap_left": od.boot(left[m], s.cluster[m]), "carried": od.boot(carried[m], s.cluster[m]),
                                 "closed_by_ref_axis": od.boot(swap[m], s.cluster[m])}
                    o[sp][f"{ax}_by_source"] = {src: float(carried[m & (s.source == src)].mean())
                                                for src in ("mem", "cpu", "gpu") if (m & (s.source == src)).any()}
    # O-12(d)
    cf = {}
    for tag in RUNS:
        f = os.path.join(raw, f"{tag}-cf.b64")
        if os.path.exists(f):
            cf[tag] = counterfactual(od.decode_payload(open(f).read()))
    res["cf"] = cf
    json.dump(res, open(os.path.join(out_dir, "o12-o18.json"), "w"), default=float)
    write_csv(res, out_dir)
    print("wrote", out_dir)


CF_LABEL = ["static", "rules", "rules-sized", "gbt-dist", "jev-pointer", "jev-pointer-k8s", "jev-pointer-flyte",
            "rl-pointer", "rl-pointer-argmax", "pool-jev-pointer", "pool-rl-pointer-argmax"]
MEDIUM = {"init": (("init-disk", "init-tmpfs"),), "boto3": (("boto3-disk", "boto3-tmpfs"),),
          "both": (("init-disk", "init-tmpfs"), ("boto3-disk", "boto3-tmpfs"))}


def counterfactual(p: dict) -> dict:
    rows = p["rows"]
    rend = [r for r in rows if r["kind"] == "rendition"]
    named = [r for r in rows if r["kind"] == "named"]
    out = {"check": p["check"], "n_runs": p["n_runs"], "variants": {}}
    for v in [x for x in CF_LABEL if x in p["ratio"]] + [x for x in p["ratio"] if x not in CF_LABEL]:
        rat = p["ratio"][v]
        mem = {rid: x[0] for rid, x in rat.items()}
        rec = out["variants"][v] = {}
        for excl in ("all", "no-mmap"):
            rr = rend if excl == "all" else [r for r in rend if not r["mmap"]]
            for split in ("test", "ood"):
                sub = [r for r in rr if r["split"] == split]
                k = f"{split}/{excl}"
                rec[k] = {}
                for fetch, pairs in MEDIUM.items():
                    ms = od.moved_stats(sub, mem, pairs)
                    rec[k][f"medium/{fetch}"] = {m: od.summarize(x, B=1000) for m, x in ms.items()}
                for fetch in ("init", "boto3"):
                    rec[k][f"tmpfs-minus-disk/{fetch}"] = od.summarize(od.tmpfs_minus_disk(sub, rat, fetch), B=1000)
                    rec[k][f"tmpfs-minus-disk-label/{fetch}"] = od.summarize(
                        od.tmpfs_minus_disk(sub, rat, fetch, col=2), B=1000)
                ms = od.moved_stats(sub, mem, (("init-disk", "boto3-disk"), ("init-tmpfs", "boto3-tmpfs")))
                rec[k]["fetcher"] = {m: od.summarize(x, B=1000) for m, x in ms.items()}
                for st in ("init-disk", "init-tmpfs", "boto3-disk", "boto3-tmpfs"):
                    xs = [(rat[r["run_id"]][1] - 1, r["base"]) for r in sub if r["staging"] == st and r["run_id"] in rat]
                    rec[k][f"staging={st}"] = od.summarize(xs, B=1000)
        # the name test against the cheapest request
        for split in ("test", "ood"):
            a, b = [], []
            for r in named:
                if r["split"] != split or r["run_id"] not in rat or r["run_id"] + "-neutral" not in rat:
                    continue
                a.append((rat[r["run_id"]][1] - 1, r["base"].split("@")[0]))
                b.append((rat[r["run_id"] + "-neutral"][1] - rat[r["run_id"]][1], r["base"].split("@")[0]))
            rec[f"names/{split}"] = {"named": od.summarize(a, B=1000), "neutral_minus_named": od.summarize(b, B=1000),
                                     "named_label": float(np.mean([rat[r["run_id"]][2] - 1 for r in named
                                                                   if r["split"] == split and r["run_id"] in rat]))
                                     if a else None}
    return out


def write_csv(res: dict, out_dir: str) -> None:
    with open(os.path.join(out_dir, "o12a-decoders.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "variant", "decoder", "theta", "val", "test_job", "test_job_lo", "test_job_hi",
                    "unseen_job", "unseen_job_lo", "unseen_job_hi", "unseen_job_fam_lo", "unseen_job_fam_hi",
                    "test_flyte", "unseen_flyte"])
        for tag, r in res["seeds"].items():
            for key, x in r["table"].items():
                v, d = key.split("|", 1)
                t, u = x["test/k8s"]["regret"], x["ood/k8s"]["regret"]
                w.writerow([tag, v, d, x.get("theta"), round(x["val"] * 100, 2), *(round(y * 100, 2) for y in t),
                            *(round(y * 100, 2) for y in u), *(round(y * 100, 2) for y in x["ood/k8s"]["regret_fam"][1:]),
                            round(x["test/flyte"]["regret"][0] * 100, 2), round(x["ood/flyte"]["regret"][0] * 100, 2)])

    def p(ci):
        return [round(y * 100, 2) for y in ci]

    with open(os.path.join(out_dir, "o12b-rl-temperature.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "decoder", "T", "chosen", "theta", "val", "rl_test_job", "rl_test_lo", "rl_test_hi",
                    "rl_unseen_job", "rl_unseen_lo", "rl_unseen_hi", "gate_test_job", "gate_test_lo", "gate_test_hi",
                    "gate_unseen_job", "gate_unseen_lo", "gate_unseen_hi", "gate_unseen_fam_lo", "gate_unseen_fam_hi"])
        for tag, r in res["seeds"].items():
            for d, byT in r["temps"].items():
                for T, x in byT.items():
                    if T.startswith("_"):
                        continue
                    w.writerow([tag, d, T, T == byT["_chosen"], x["theta"], round(x["val"] * 100, 2),
                                *p(x["test/k8s"]["regret"]), *p(x["ood/k8s"]["regret"]), *p(x["gate_test/k8s"]["regret"]),
                                *p(x["gate_ood/k8s"]["regret"]), *p(x["gate_ood/k8s"]["regret_fam"][1:])])
    with open(os.path.join(out_dir, "o18-adapter-axes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "adapter", "reference", "decoder", "split", "adapter_job", "ref_job", "gap", "lo", "hi",
                    "mem_carried", "cpu_carried", "gpu_carried", "mem_closed_by_ref", "cpu_closed_by_ref", "gpu_closed_by_ref"])
        for tag, r in res["seeds"].items():
            for key, o in r["o18"].items():
                a, ref, d = key.split("|")
                for sp, z in o.items():
                    w.writerow([tag, a, ref, d, sp, round(z["adapter"][0] * 100, 2), round(z["ref"][0] * 100, 2),
                                *p(z["gap"]["diff"]), *(round(z[ax]["carried"][0] * 100, 2) for ax in ("mem", "cpu", "gpu")),
                                *(round(z[ax]["closed_by_ref_axis"][0] * 100, 2) for ax in ("mem", "cpu", "gpu"))])
    with open(os.path.join(out_dir, "o12d-counterfactual.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "variant", "split", "rows", "contrast", "label_moved", "moved_direction", "moved_exact",
                    "moved_exact_lo", "moved_exact_hi", "unmoved_kept", "over_move", "tmpfs_minus_disk", "lo", "hi",
                    "tmpfs_minus_disk_vs_label"])
        for tag, c in res["cf"].items():
            for v, rec in c["variants"].items():
                for k, x in rec.items():
                    if k.startswith("names"):
                        continue
                    for fetch in ("init", "boto3", "both"):
                        m = x[f"medium/{fetch}"]
                        g = (lambda s: round(s["est"][0] * 100, 2) if s.get("n") else None)
                        tmd = x.get(f"tmpfs-minus-disk/{fetch}", {})
                        tml = x.get(f"tmpfs-minus-disk-label/{fetch}", {})
                        w.writerow([tag, v, *k.split("/"), f"medium/{fetch}", g(m["label_moved"]), g(m["moved_direction"]),
                                    g(m["moved_exact"]), *(p(m["moved_exact"]["est"][1:]) if m["moved_exact"].get("n") else [None, None]),
                                    g(m["unmoved_kept"]), g(m["over_move"]),
                                    *(p(tmd["est"]) if tmd.get("n") else [None] * 3), g(tml) if tml else None])
    with open(os.path.join(out_dir, "o12d-names.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "variant", "split", "named_vs_cheapest", "neutral_minus_named", "lo", "hi", "named_vs_label"])
        for tag, c in res["cf"].items():
            for v, rec in c["variants"].items():
                for sp in ("test", "ood"):
                    x = rec[f"names/{sp}"]
                    if x["named"].get("n"):
                        w.writerow([tag, v, sp, round(x["named"]["est"][0] * 100, 2), *p(x["neutral_minus_named"]["est"]),
                                    round(x["named_label"] * 100, 2)])
    json.dump({tag: r["c"] for tag, r in res["seeds"].items()}, open(os.path.join(out_dir, "o12c-contamination.json"), "w"),
              indent=1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "launch":
        tags = sys.argv[3].split(",") if len(sys.argv) > 3 else list(RUNS)
        parts = sys.argv[4].split(",") if len(sys.argv) > 4 else ["decode", "cf"]
        launch(sys.argv[2], tags, parts, sys.argv[5] if len(sys.argv) > 5 else "")
    else:
        analyze(sys.argv[2], sys.argv[3])
