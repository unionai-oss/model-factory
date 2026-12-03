"""Round 25, G-15 (decision-model LOFO): launch the fold trainings and the scoring, fetch the
inline outputs, analyze.

    uv run python paper/scripts/g15.py plan                              # the folds, from O-11's family counts
    uv run python paper/scripts/g15.py train <name> <fold> [<fold> ...]  # rt-g15-<name>: g15_train(folds)
    uv run python paper/scripts/g15.py score <dir> <name> <cal> <run> [<run> ...]
        # rt-g15-<name>: g15_score of the k8s-2 model and the folds trained by the given runs, under <cal>
    uv run python paper/scripts/g15.py fetch <dir> <name>                # save rt-g15-<name>'s output
    uv run python paper/scripts/g15.py analyze <dir>                     # -> <dir>/g15-analysis.{json,md}

Every task is in ``resource_tuner.bench_all.g15``. The corpus is rsk-k8s-2's (as O-11's), the
k8s-2 model's stored distributions the ``rt-paper-probs-k2s1`` export (O-0).
"""
from __future__ import annotations

import base64
import glob
import gzip
import importlib.util
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)
from resource_tuner.bench_all import g15  # noqa: E402

_spec = importlib.util.spec_from_file_location("o_lofo", os.path.join(os.path.dirname(__file__), "o_lofo.py"))
o_lofo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(o_lofo)

CONSOLE = o_lofo.CONSOLE
OLOFO = os.path.join(ROOT, "research_log", "2026-12-02-round-25-o-lofo")


def olofo_counts() -> dict[str, int]:
    """Usable rows per family, from O-11's folds (n_eval = every row of the held family)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(OLOFO, "lofo-*.json.gz"))):
        for fo in json.load(gzip.open(f))["folds"]:
            out[fo["held"]] = fo["n_eval"]
    return out


def olofo_nested() -> dict[str, dict]:
    """family -> O-11's nested-protocol arms (cells per slice)."""
    out = {}
    for f in sorted(glob.glob(os.path.join(OLOFO, "lofo-*.json.gz"))):
        for fo in json.load(gzip.open(f))["folds"]:
            if fo["protocol"] == "nested":
                out[fo["held"]] = fo["arms"]
    return out


def local_plan() -> dict:
    counts = olofo_counts()
    folds = g15.make_folds(counts, o_lofo.UNSEEN)
    return {"unseen": sorted(o_lofo.UNSEEN), "folds": folds,
            "held": {g15.K2: sorted(o_lofo.UNSEEN), **{j + 1: f for j, f in enumerate(folds)}}}


# ── cluster ─────────────────────────────────────────────────────────────


def _cluster():
    import asyncio

    import flyte
    import flyte.io
    from flyte.remote import Artifact

    os.chdir(ROOT)
    flyte.init_from_config(".flyte/config.yaml")

    def sync(x):
        return asyncio.run(x) if asyncio.iscoroutine(x) else x

    k2 = flyte.io.File.from_existing_remote(sync(Artifact.get("rt-paper-probs-k2s1")).pb2.spec.value.scalar.blob.uri)
    return flyte, flyte.io.File.from_existing_remote(o_lofo.CORPUS), k2, sync


def launch_train(name: str, folds: list[int]) -> None:
    flyte, corpus, _k2, _sync = _cluster()
    r = flyte.with_runcontext(name=f"rt-g15-{name}").run(g15.g15_train, corpus=corpus, folds=folds)
    print(f"rt-g15-{name}", r.url, folds, flush=True)


def _outputs(run: str, sync):
    from flyte.remote import Run

    o = sync(sync(Run.get(run)).outputs())
    return o[0] if isinstance(o, (list, tuple)) and len(o) == 1 and isinstance(o[0], list) else o


def _save(dst: str, name: str, r, sync) -> None:
    r.wait(quiet=True)
    o = sync(r.outputs())
    v = o[0] if isinstance(o, (list, tuple)) else o
    data = base64.b64decode(v)  # before opening the file: a failed run must not leave an empty one
    with open(os.path.join(dst, f"{name}.json.gz"), "wb") as f:
        f.write(data)
    print(name, "saved", len(v), flush=True)


def launch_score(dst: str, name: str, cal: str, runs: list[str]) -> None:
    import flyte as _f

    flyte, corpus, k2, sync = _cluster()
    folds, dirs = [], []
    plan = local_plan()
    for run in runs:  # "rt-g15-<x>:1,2,3": the run and the folds it trained, in order
        rn, fl = run.split(":")
        out = _outputs(rn, sync)
        ks = [int(x) for x in fl.split(",")]
        assert len(out) == len(ks), (rn, len(out), ks)
        folds += ks
        dirs += list(out)
    task = g15.g15_score.override(resources=_f.Resources(cpu=8, memory="32Gi"), interruptible=True, retries=4,
                                  timeout=_f.Timeout(max_runtime=4 * 3600))
    r = flyte.with_runcontext(name=f"rt-g15-{name}").run(task, corpus=corpus, k2_probs=k2, fold_dirs=dirs, folds=folds,
                                                         calibration=cal)
    print(f"rt-g15-{name}", r.url, cal, folds, plan["folds"], flush=True)
    os.makedirs(dst, exist_ok=True)
    _save(dst, name, r, sync)


def fetch(dst: str, name: str) -> None:
    from flyte.remote import Run

    _flyte, _c, _k, sync = _cluster()
    _save(dst, name, Run.get(f"rt-g15-{name}"), sync)


# ── analysis ────────────────────────────────────────────────────────────

#: Selection groups: the configurations each LOFO-selected row chooses among.
def groups(keys: list[str]) -> dict[str, list[str]]:
    base = ("static", "rules", "rules-sized", "trees", "trees-argmax", "trees|joint-emp", "dec|paper@meta",
            "dec|paper", "dec|argmax", "dec|joint-emp", "dec|joint-emp@theta", "pool-val|paper", "pool-val|joint-emp")
    return {
        "decision-readout": ["dec|paper@meta", "dec|paper", "dec|argmax", "dec|joint-emp", "dec|joint-emp@theta"],
        "pool-paper": [k for k in keys if k.startswith("pool|") and "|t=" in k],
        "pool-joint-emp": [k for k in keys if k.startswith("pool|") and k.endswith("|joint-emp")],
        "pool-any": [k for k in keys if k.startswith("pool|")],
        "gate": [k for k in keys if k.startswith("gate|")],
        "gate-small": [k for k in keys if k.startswith("gate|") and k.endswith("|knn|q=0.95")],
        "gate-rules-outer": [k for k in keys if k.startswith("gate|") and "|rules-sized|" in k],
        "router": [k for k in keys if k.startswith("router|")],
        "any": [k for k in keys if k in base or k.startswith(("pool|", "gate|", "router|"))],
    }


#: The fixed approaches reported per family.
FIXED = {"static": "static", "rules": "rules", "rules-sized": "rules-sized", "trees": "trees",
         "trees, argmax": "trees-argmax", "trees, joint-emp": "trees|joint-emp",
         "decision, paper read-out": "dec|paper@meta", "decision, paper decoder, theta re-tuned": "dec|paper",
         "decision, argmax": "dec|argmax", "decision, joint-emp": "dec|joint-emp",
         "decision, joint-emp@theta": "dec|joint-emp@theta",
         "pool x decision, paper (w, theta on val)": "pool-val|paper",
         "pool x decision, joint-emp (w on val)": "pool-val|joint-emp",
         "gate pool(joint-emp) -> rules-sized, kNN q 0.95": "gate|pool-val|joint-emp|rules-sized|knn|q=0.95",
         "C6 router: rules-sized with history, decision joint-emp otherwise": "router|dec|joint-emp"}


def _cell(models: dict, m: int, f: str, key: str, sl: str):
    c = models[str(m)]["families"].get(f, {}).get("configs", {}).get(key, {}).get(sl)
    return c


def select(models: dict, plan: dict, target: str, keys: list[str], strict: bool = True) -> str:
    """The configuration among `keys` with the lowest pod-mean regret (all pods) on the
    selection set (``g15.selection_set``); ties to the first in `keys`."""
    S = g15.selection_set(plan, target, strict)
    best = None
    for k in keys:
        n = s = 0.0
        for m, g in S:
            c = _cell(models, m, g, k, "all")
            if c:
                n += c[0]
                s += c[1]
        if n and (best is None or s / n < best[0] - 1e-12):
            best = (s / n, k)
    return best[1]


def cells_for(models, plan, key_of_family: dict[str, str], sl: str) -> dict[str, list]:
    hb = g15.held_by(plan)
    return {f: _cell(models, hb[f], f, k, sl) for f, k in key_of_family.items()}


def analyze(d: str) -> None:
    from collections import Counter

    out: dict = {}
    md: list[str] = ["# G-15 analysis", ""]
    nested = olofo_nested()
    for path in sorted(glob.glob(os.path.join(d, "score-*.json.gz"))):
        res = json.load(gzip.open(path))
        cal = res["calibration"]
        plan = res["plan"]
        plan["held"] = {int(k): v for k, v in plan["held"].items()}
        models = res["models"]
        if set(models) != {str(m) for m in plan["held"]}:
            print(path, "incomplete:", sorted(models))
            continue
        hb = g15.held_by(plan)
        fams = sorted(hb)
        keys = sorted(next(iter(models["0"]["families"].values()))["configs"])
        G = groups(keys)
        res_out = out.setdefault(cal, {"approaches": {}, "paired": {}, "chosen": {}, "per_family": {}})
        rows_by: dict[str, dict] = {}
        for label, key in FIXED.items():
            rows_by[label] = {f: key for f in fams}
        for gname, gkeys in G.items():
            for strict in (True, False):
                ch = {f: select(models, plan, f, gkeys, strict) for f in fams}
                label = f"LOFO-selected {gname}" + ("" if strict else " (cross-fold)")
                rows_by[label] = ch
                res_out["chosen"][label] = dict(Counter(ch.values()).most_common())
        for sl in ("all", "k8s", "flyte"):
            stats = {}
            cells = {label: cells_for(models, plan, kf, sl) for label, kf in rows_by.items()}
            if cal == "k8s-2":
                for label, arm in (("O-11 static (nested)", "static"), ("O-11 rules-sized (nested)", "rules-sized"),
                                   ("O-11 trees (nested)", "trees"),
                                   ("O-11 LOFO-selected (nested)", "lofo-selected")):
                    cells[label] = {f: nested[f][arm].get(sl) for f in fams}
            for label, c in cells.items():
                st = o_lofo.fam_stats(c)
                st7 = o_lofo.fam_stats({f: c[f] for f in plan["unseen"]})
                st26 = o_lofo.fam_stats({f: c[f] for f in fams if f not in plan["unseen"]})
                stats[label] = {"33": st, "7": st7, "26": st26}
            res_out["approaches"][sl] = stats
            ref = cells["rules-sized"]
            pairs = {}
            for label, c in cells.items():
                if label == "rules-sized":
                    continue
                pairs[label] = {
                    "33": o_lofo.paired(c, ref),
                    "26": o_lofo.paired({f: c[f] for f in fams if f not in plan["unseen"]}, ref),
                    "7": o_lofo.paired({f: c[f] for f in plan["unseen"]}, ref)}
            res_out["paired"][sl] = pairs
            if sl == "k8s":
                res_out["per_family"] = {label: {f: o_lofo.reg(c[f]) for f in fams} for label, c in cells.items()}
        # the unseen families under every model that held them out (k8s-2 and the five folds)
        u = {}
        for m in sorted(plan["held"]):
            for key in ("rules-sized", "trees", "dec|paper@meta", "dec|joint-emp", "pool-val|joint-emp"):
                c = {f: _cell(models, m, f, key, "k8s") for f in plan["unseen"]}
                u.setdefault(key, {})[m] = o_lofo.fam_stats(c)
        res_out["unseen_by_model"] = u
        res_out["knobs"] = {m: {k: v for k, v in models[m]["knobs"].items()} for m in models}
        res_out["plan"] = plan
        # markdown
        md += [f"## Calibration `{cal}`", ""]
        for sl in ("k8s", "flyte", "all"):
            md += [f"### {sl} pods: 33 families, each held out once (regret %)", "",
                   "| approach | family mean [t 95%] | pod mean [family bootstrap] | median | IQR | 7 unseen / 26 newly held out (family means) | − rules-sized, 33 fams: mean [t 95%], sign-flip p, wins | − rules-sized, 26 fams | − rules-sized, 7 fams |",
                   "|---|---|---|---|---|---|---|---|---|"]
            for label, st in res_out["approaches"][sl].items():
                a = st["33"]
                p = res_out["paired"][sl].get(label)

                def pr(x):
                    return (f"{100 * x['mean']:+.1f} [{100 * x['ci'][0]:+.1f}, {100 * x['ci'][1]:+.1f}], "
                            f"p={x['sign_flip_p']:.3g}, {x['wins']}/{x['k']}") if x else "--"
                md.append(f"| {label} | {100 * a['fam_mean']:.1f} [{100 * a['fam_ci'][0]:.1f}, {100 * a['fam_ci'][1]:.1f}] | "
                          f"{100 * a['pod_mean']:.1f} [{100 * a['pod_ci'][0]:.1f}, {100 * a['pod_ci'][1]:.1f}] | "
                          f"{100 * a['median']:.1f} | {100 * a['q1']:.1f}–{100 * a['q3']:.1f} | "
                          f"{100 * st['7']['fam_mean']:.1f} / {100 * st['26']['fam_mean']:.1f} | "
                          f"{pr(p['33']) if p else '--'} | {pr(p['26']) if p else '--'} | {pr(p['7']) if p else '--'} |")
            md.append("")
        md += ["### LOFO choices (strict selection; how often each configuration was chosen over 33 families)", ""]
        for label, ch in res_out["chosen"].items():
            if "cross-fold" in label:
                continue
            md.append(f"- **{label}**: " + ", ".join(f"`{k}` ×{v}" for k, v in list(ch.items())[:6]))
        md += ["", "### The 7 unseen families under each model (Job pods, family mean %)", "",
               "| config | " + " | ".join(f"model {m}" for m in sorted(plan["held"])) + " |",
               "|---|" + "---|" * len(plan["held"])]
        for key, by in u.items():
            md.append(f"| {key} | " + " | ".join(f"{100 * by[m]['fam_mean']:.1f}" for m in sorted(plan["held"])) + " |")
        md += ["", "### Per family (Job pods, regret %)", "",
               "| family | model | " + " | ".join(PF) + " |", "|---|---|" + "---|" * len(PF)]
        for f in fams:
            md.append(f"| {f} | {hb[f]} | " + " | ".join(_fmt(res_out['per_family'].get(l, {}).get(f)) for l in PF) + " |")
        md.append("")
    with open(os.path.join(d, "g15-analysis.json"), "w") as f:
        json.dump(out, f, default=float)
    with open(os.path.join(d, "g15-analysis.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("wrote", d)


PF = ("static", "rules-sized", "trees", "decision, paper read-out", "decision, joint-emp", "pool x decision, joint-emp (w on val)",
      "LOFO-selected pool-joint-emp", "LOFO-selected gate", "LOFO-selected router", "LOFO-selected any")


def _fmt(x):
    return "--" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}"


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "plan":
        p = local_plan()
        c = olofo_counts()
        for j, f in enumerate(p["folds"], start=1):
            print(j, sum(c[x] for x in f), f)
        print(0, sum(c[x] for x in p["unseen"]), p["unseen"])
    elif cmd == "train":
        launch_train(sys.argv[2], [int(x) for x in sys.argv[3:]])
    elif cmd == "score":
        launch_score(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5:])
    elif cmd == "fetch":
        fetch(sys.argv[2], sys.argv[3])
    elif cmd == "analyze":
        analyze(sys.argv[2])
    else:
        raise SystemExit(__doc__)
