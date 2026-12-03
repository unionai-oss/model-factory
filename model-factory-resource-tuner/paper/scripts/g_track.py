"""Round 25, G-1 / G-2 / G-12: launch the G-track runs, fetch their outputs, tabulate.

    uv run python paper/scripts/g_track.py prep <seed>                      # rt-g-prep-s<seed>
    uv run python paper/scripts/g_track.py arm <seed> <arm> [<arm> ...]     # rt-g-<arm>-s<seed>
        arms: g1 (CE to the cheapest request), g2cap (E[min(ratio, 20)]), g2unc (uncapped),
              g2usd (dollar-weighted, cap 20), g12 (Job-only, sample-matched, from the base model, L4)
    uv run python paper/scripts/g_track.py score <seed> <raw dir> [<arm> ...] # rt-g-eval-s<seed>[-<sfx>]
    uv run python paper/scripts/g_track.py analyze <raw dir> <out dir>

Seed k reads the k8s-2 training of that seed (rsk-k8s-2, -s2, -s3): its corpus and arm
directories, found in the factory run as ``o12.py`` finds them. Every task is in
``resource_tuner.bench_all.g_track``.
"""
from __future__ import annotations

import asyncio
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")  # run from the subproject root (Flyte names the task module from it)
from resource_tuner.bench_all import g_track as gt  # noqa: E402
from resource_tuner.bench_all import offline_decode as od  # noqa: E402

RUNS = {1: "rsk-k8s-2", 2: "rsk-k8s-2-s2", 3: "rsk-k8s-2-s3"}
ARMS = {"g1": dict(objective="costsens"), "g2cap": dict(objective="expcost", cap=20.0),
        "g2unc": dict(objective="expcost", cap=0.0), "g2usd": dict(objective="expcost", cap=20.0, weighting="dollar"),
        "g12": dict(objective="sft-jobsm", l4=True)}
VARIANT = {"g1": "g1-costsens", "g2cap": "g2-cap20", "g2unc": "g2-uncapped", "g2usd": "g2-dollar-cap20",
           "g12": "g12-jobsm-k8s"}
BASELINES = ("jev-pointer", "rl-pointer", "jev-pointer-k8s")
STORED = ("jev-pointer", "jev-pointer-argmax", "rl-pointer", "rl-pointer-argmax", "jev-pointer-k8s",
          "jev-pointer-k8s-argmax", "rules-sized", "pool-jev-pointer", "gate-rl-pointer")
#: Relaunches (a run name cannot be reused): (arm, seed) -> the suffix of the run that counts.
RELAUNCH = {("g2cap", 1): "-2", ("g2unc", 1): "-2", ("g2usd", 1): "-2"}
URL = "https://demo.hosted.unionai.cloud/v2/domain/development/project/resource-tuner-model-factory/runs/"


def sync(x):
    return asyncio.run(x) if asyncio.iscoroutine(x) else x


def init():
    import flyte

    flyte.init_from_config(".flyte/config.yaml", root_dir=Path(".").resolve())


def inputs(run: str):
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


def run_name(arm: str, seed: int) -> str:
    return f"rt-g-{arm}-s{seed}{RELAUNCH.get((arm, seed), '')}"


def output(run_name: str):
    from flyte.remote import Run

    o = sync(sync(Run.get(run_name)).outputs())
    return o[0] if isinstance(o, (list, tuple)) else o


def launch_prep(seed: int):
    import flyte

    corpus, dirs = inputs(RUNS[seed])
    task = gt.g_prep.override(resources=flyte.Resources(cpu=8, memory="16Gi"), interruptible=True, retries=2,
                              timeout=flyte.Timeout(max_runtime=3 * 3600))
    r = flyte.with_runcontext(name=f"rt-g-prep-s{seed}").run(task, corpus=corpus, arm_dirs=dirs)
    print("prep", seed, r.url, flush=True)


def launch_arms(seed: int, arms: list[str]):
    import flyte

    corpus, dirs = inputs(RUNS[seed])
    print("corpus", corpus is not None, "dirs", len(dirs), flush=True)
    for arm in arms:
        kw = dict(ARMS[arm])
        if kw["objective"] != "sft-jobsm":
            kw.update(arm_dirs=dirs, prep=output(f"rt-g-prep-s{seed}"))
        r = flyte.with_runcontext(name=run_name(arm, seed)).run(gt.g_arm, corpus=corpus, seed=seed, **kw)
        print(arm, seed, r.url, flush=True)


def launch_eval(seed: int, raw: str, arms: list[str], sfx: str = ""):
    import flyte

    corpus, dirs = inputs(RUNS[seed])
    new = [output(run_name(a, seed)) for a in arms]
    variants = [*BASELINES, *(VARIANT[a] for a in arms)]
    task = gt.g_eval.override(resources=flyte.Resources(cpu=4, memory="24Gi"), interruptible=True, retries=2,
                              timeout=flyte.Timeout(max_runtime=4 * 3600))
    name = f"rt-g-eval-s{seed}{sfx}"
    r = flyte.with_runcontext(name=name).run(task, corpus=corpus, arm_dirs=[*dirs, *new], variants=variants,
                                              stored=list(STORED))
    print("eval", seed, r.url, flush=True)
    r.wait(quiet=True)
    v = sync(r.outputs())
    v = v[0] if isinstance(v, (list, tuple)) else v
    os.makedirs(raw, exist_ok=True)
    with open(os.path.join(raw, f"{name}.b64"), "w") as f:
        f.write(v)
    print("saved", name, len(v), flush=True)


# ── analyze ─────────────────────────────────────────────────────────────

COST_DECODERS = ("cost", "joint-syn", "joint-syn@theta", "joint-emp", "joint-emp@theta")
LABEL = {"jev-pointer": "SFT (decision)", "rl-pointer": "RL", "jev-pointer-k8s": "SFT, Job-only (13,968 x 2 epochs)",
         "g1-costsens": "G-1 CE to cheapest", "g2-cap20": "G-2 E[min(ratio,20)]", "g2-uncapped": "G-2 E[ratio]",
         "g2-dollar-cap20": "G-2 dollar-weighted", "g12-jobsm-k8s": "G-12 Job-only, sample-matched"}


class Seed:
    def __init__(self, p: dict, cap4: bool = False):
        self.p = p
        self.c = p["cap4"] if cap4 else p
        rw = p["rows"]
        self.split, self.plat = np.array(rw["split"]), np.array(rw["platform"])
        self.cluster, self.family = np.array(rw["cluster"]), np.array(rw["family"])

    def v(self, key):
        return od.unvec(self.c["vectors"][key])

    def has(self, key):
        return key in self.c["vectors"]

    def mask(self, split, plat):
        return (self.split == split) & (self.plat == plat)

    def est(self, key, split, plat="k8s", fam=False, B=2000):
        x, m = self.v(key), self.mask(split, plat)
        o = {"n": int(m.sum()), "task": [y - 1 for y in od.boot(x[m], self.cluster[m], B)]}
        if fam:
            o["fam"] = [y - 1 for y in od.boot(x[m], self.family[m], B)]
        return o

    def diff(self, a, b, split, plat="k8s", B=2000):
        m = self.mask(split, plat)
        d = self.v(a)[m] - self.v(b)[m]
        return {"task": od.boot(d, self.cluster[m], B), "fam": od.boot(d, self.family[m], B)}

    def selected(self, v):
        c = [(self.c["combos"][f"{v}|{d}"]["val_regret"], d) for d in COST_DECODERS if f"{v}|{d}" in self.c["combos"]]
        return min(c)[1] if c else None


def readouts(s: Seed, v: str) -> dict[str, str]:
    """The read-outs reported per variant: the paper's (stations at the meta threshold), argmax,
    joint-emp (O-12's headline) and the cost decoder validation selects."""
    out = {"paper": f"{v}|stations@meta", "argmax": f"{v}|argmax", "joint-emp": f"{v}|joint-emp"}
    sel = s.selected(v)
    if sel:
        out["cost(val-selected)"] = f"{v}|{sel}"
    return {k: x for k, x in out.items() if s.has(x)}


def analyze(raw: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    payloads = {}
    for f in sorted(os.listdir(raw)):
        if f.startswith("rt-g-eval-s") and f.endswith(".b64"):
            payloads[f[:-4]] = od.decode_payload(open(os.path.join(raw, f)).read())
    res: dict = {}
    table = []
    for name, p in payloads.items():
        seed = int(name.split("-s")[1].split("-")[0])
        for cm in ("cap6", "cap4"):
            if cm == "cap4" and "cap4" not in p:
                continue
            s = Seed(p, cap4=(cm == "cap4"))
            r = res.setdefault(name, {}).setdefault(cm, {"metas": p.get("metas"), "missing": p.get("missing_probs"),
                                                          "reproduce": p["combos"].get("_reproduce"), "rows": {},
                                                          "diffs": {}})
            keys = {}
            for v in [*BASELINES, *[x for x in VARIANT.values()]]:
                for ro, key in readouts(s, v).items():
                    keys[(v, ro)] = key
            for st in ("rl-pointer-argmax", "jev-pointer", "rules-sized", "gate-rl-pointer", "pool-jev-pointer"):
                if s.has(f"{st}|stored"):
                    keys[(st, "stored")] = f"{st}|stored"
            for (v, ro), key in keys.items():
                combo = s.c["combos"].get(key, s.c["stored"].get(key.split("|")[0], {}))
                row = {"seed": seed, "cost_model": cm, "variant": v, "readout": ro, "key": key,
                       "theta": combo.get("theta"), "val": combo.get("val_regret")}
                for sp in ("test", "ood"):
                    for pl in ("k8s", "flyte"):
                        e = s.est(key, sp, pl, fam=(sp == "ood"))
                        row[f"{sp}/{pl}"] = e
                r["rows"][f"{v}|{ro}"] = row
                table.append(row)
            # paired differences against the comparators: RL argmax (stored) and SFT decoded by cost
            sft_cost = keys.get(("jev-pointer", "cost(val-selected)"))
            for v in [x for x in VARIANT.values()] + ["rl-pointer"]:
                for ro in ("argmax", "joint-emp", "cost(val-selected)", "paper"):
                    a = keys.get((v, ro))
                    if not a:
                        continue
                    for cname, b in (("rl-argmax", "rl-pointer-argmax|stored"), ("sft-cost", sft_cost),
                                     ("sft-jev-joint-emp", keys.get(("jev-pointer", "joint-emp")))):
                        if not b or a == b:
                            continue
                        for sp in ("test", "ood"):
                            for pl in ("k8s", "flyte"):
                                r["diffs"][f"{v}|{ro} - {cname} | {sp}/{pl}"] = s.diff(a, b, sp, pl)
            # G-12 against the both-pod-types model, read-out for read-out
            for ro in ("paper", "argmax", "joint-emp", "cost(val-selected)"):
                a, b = keys.get(("g12-jobsm-k8s", ro)), keys.get(("jev-pointer", ro))
                c = keys.get(("jev-pointer-k8s", ro))
                for sp in ("test", "ood"):
                    for pl in ("k8s", "flyte"):
                        if a and b:
                            r["diffs"][f"g12|{ro} - both|{ro} | {sp}/{pl}"] = s.diff(a, b, sp, pl)
                        if a and c:
                            r["diffs"][f"g12|{ro} - jobonly2ep|{ro} | {sp}/{pl}"] = s.diff(a, c, sp, pl)
    json.dump(res, open(os.path.join(out_dir, "g-track.json"), "w"), default=float)
    with open(os.path.join(out_dir, "g-track-regret.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "cost_model", "variant", "readout", "theta", "val", "test_job", "lo", "hi",
                    "unseen_job", "lo", "hi", "fam_lo", "fam_hi", "test_flyte", "lo", "hi", "unseen_flyte", "lo", "hi"])
        for row in table:
            pct = (lambda c: [round(x * 100, 2) for x in c])
            w.writerow([row["seed"], row["cost_model"], row["variant"], row["readout"], row["theta"],
                        None if row["val"] is None else round(row["val"] * 100, 2), *pct(row["test/k8s"]["task"]),
                        *pct(row["ood/k8s"]["task"]), *pct(row["ood/k8s"]["fam"][1:]), *pct(row["test/flyte"]["task"]),
                        *pct(row["ood/flyte"]["task"])])
    with open(os.path.join(out_dir, "g-track-paired.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "cost_model", "comparison", "diff", "task_lo", "task_hi", "fam_lo", "fam_hi"])
        for name, byc in res.items():
            for cm, r in byc.items():
                for k, d in r["diffs"].items():
                    w.writerow([name, cm, k, *[round(x * 100, 2) for x in d["task"]],
                                *[round(x * 100, 2) for x in d["fam"][1:]]])
    print("wrote", out_dir)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "analyze":
        analyze(sys.argv[2], sys.argv[3])
        sys.exit(0)
    init()
    if cmd == "prep":
        launch_prep(int(sys.argv[2]))
    elif cmd == "arm":
        launch_arms(int(sys.argv[2]), sys.argv[3:])
    elif cmd == "score":
        launch_eval(int(sys.argv[2]), sys.argv[3], sys.argv[4:], os.environ.get("G_SFX", ""))
    else:
        raise SystemExit(__doc__)
