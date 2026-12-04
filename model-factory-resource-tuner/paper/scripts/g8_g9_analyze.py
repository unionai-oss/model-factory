"""Round 25, G-8 / G-9: tables from the ``rt-g8-eval-s<k>`` payloads (``g8_g9.py analyze``).

Writes ``g8-g9-regret.csv`` (every variant x read-out x cost model x seed), ``g8-g9-paired.csv``
(the success-criterion differences), ``g8-g9-calibration.csv`` (PIT and 80% coverage) and
``g8-g9.md`` (the headline tables), plus ``g8-g9.json``.
"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, ".")
from resource_tuner.bench_all import offline_decode as od  # noqa: E402

COST = ("cost", "joint-syn", "joint-syn@theta", "joint-emp", "joint-emp@theta")
#: The comparators' keys.
POOL, RLA, RULE, SFT = "pool-jev-pointer|stored", "rl-pointer-argmax|stored", "rules-sized|stored", "jev-pointer|joint-emp"


class Seed:
    def __init__(self, p: dict, cm: str):
        self.p = p
        self.c = p if cm == p.get("cost_model", "k8s-2") else p[cm]
        rw = p["rows"]
        self.split, self.plat = np.array(rw["split"]), np.array(rw["platform"])
        self.cluster, self.family = np.array(rw["cluster"]), np.array(rw["family"])

    def has(self, k):
        return k in self.c["vectors"]

    def v(self, k):
        return od.unvec(self.c["vectors"][k])

    def mask(self, split, plat):
        return (self.split == split) & ((self.plat == plat) if plat != "all" else True)

    def est(self, k, split, plat="k8s", B=2000):
        x, m = self.v(k), self.mask(split, plat)
        o = {"task": [y - 1 for y in od.boot(x[m], self.cluster[m], B)]}
        if split == "ood":
            o["fam"] = [y - 1 for y in od.boot(x[m], self.family[m], B)]
        return o

    def diff(self, a, b, split, plat="k8s", B=2000):
        m = self.mask(split, plat)
        d = self.v(a)[m] - self.v(b)[m]
        return {"task": od.boot(d, self.cluster[m], B), "fam": od.boot(d, self.family[m], B)}

    def val(self, k):
        v, ro = k.split("|")
        if ro == "stored":
            return self.c["stored"].get(v, {}).get("val_regret")
        return self.c["combos"].get(k, {}).get("val_regret")

    def selected(self, v):
        c = [(self.c["combos"][f"{v}|{d}"]["val_regret"], d) for d in COST if f"{v}|{d}" in self.c["combos"]]
        return f"{v}|{min(c)[1]}" if c else None


def keys(s: Seed) -> dict[str, str]:
    """label -> vector key: every decoded variant at paper / argmax / joint-syn / joint-emp / val-selected, and every stored pick."""
    out = {}
    variants = sorted({k.split("|")[0] for k in s.c["combos"] if "|" in k and not k.startswith("_")})
    for v in variants:
        for ro in ("stations@meta", "argmax", "joint-syn", "joint-emp"):
            if s.has(f"{v}|{ro}"):
                out[f"{v}|{ro}"] = f"{v}|{ro}"
        sel = s.selected(v)
        if sel:
            out[f"{v}|cost(val-selected={sel.split('|')[1]})"] = sel
    for v in s.c["stored"]:
        out[f"{v}|stored"] = f"{v}|stored"
    return out


#: The success-criterion comparisons: (a, b) by key, reported on test and unseen, Job and Flyte pods.
def comparisons(s: Seed) -> list[tuple[str, str]]:
    g8 = ["g8-density|joint-emp", "g8-density|joint-syn", "gbt-dist|joint-emp", "gbt-dist|joint-syn", "g8-ce|joint-emp"]
    g9 = ["g9-trees-point|stored", "g9-trees|joint-emp", "g9-trees@k0|joint-emp", "g9-trees-point@k0|stored",
          "g9-ptr|joint-emp", "g9-ptr@k0|joint-emp", "g9-ptr-point|stored", "g9-ptr-point@k0|stored",
          "g9-trees-point@rule|stored"]
    for v in ("g8-density", "g9-trees", "g9-ptr"):
        sel = s.selected(v)
        if sel:
            (g8 if v == "g8-density" else g9).append(sel)
    out = []
    for a in g8:
        for b in (POOL, RLA, SFT):
            out.append((a, b))
    for a in g9:
        for b in (RULE, POOL, SFT):
            out.append((a, b))
    return [(a, b) for a, b in dict.fromkeys(out) if s.has(a) and s.has(b) and a != b]


def fmt(c):
    return f"{100 * c[0]:.1f} [{100 * c[1]:.1f}, {100 * c[2]:.1f}]"


def analyze(raw: str, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    payloads = {f[:-4]: od.decode_payload(open(os.path.join(raw, f)).read())
                for f in sorted(os.listdir(raw)) if f.startswith("rt-g8-eval-s") and f.endswith(".b64")}
    res, regret_rows, paired_rows, cal_rows = {}, [], [], []
    md = ["# G-8 / G-9 tables", "", "Regret %, mean per pod over the cheapest request; [task-clustered 95% CI], "
          "{family-clustered} on unseen.", ""]
    for name, p in payloads.items():
        seed = int(name.split("-s")[1].split("-")[0])
        cms = ["k8s-2"] + [k for k in ("rt-k8sval-3",) if k in p]
        r = res.setdefault(name, {"select": p.get("select"), "novelty": p.get("novelty"),
                                  "numeric_meta": p.get("numeric_meta"), "trees_info": {
                                      k: v for k, v in (p.get("trees_info") or {}).items() if k != "table"},
                                  "calibration": p.get("calibration"), "by_cost_model": {}})
        for cm in cms:
            s = Seed(p, cm)
            rr = r["by_cost_model"].setdefault(cm, {"rows": {}, "diffs": {}})
            ks = keys(s)
            for label, k in ks.items():
                row = {"seed": seed, "cost_model": cm, "variant": label, "val": s.val(k)}
                for sp in ("test", "ood"):
                    for pl in ("k8s", "flyte"):
                        row[f"{sp}/{pl}"] = s.est(k, sp, pl)
                rr["rows"][label] = row
                regret_rows.append(row)
            for a, b in comparisons(s):
                for sp in ("test", "ood"):
                    for pl in ("k8s", "flyte"):
                        d = s.diff(a, b, sp, pl)
                        rr["diffs"][f"{a} - {b} | {sp}/{pl}"] = d
                        paired_rows.append([seed, cm, a, b, sp, pl, *[round(100 * x, 2) for x in d["task"]],
                                            *[round(100 * x, 2) for x in d["fam"][1:]]])
            if True:
                md += [f"## {name}, cost model {cm}", "",
                       "| variant / read-out | val | Job test | Job unseen | {family} | Flyte test | Flyte unseen |",
                       "|---|---|---|---|---|---|---|"]
                for label, row in sorted(rr["rows"].items(), key=lambda kv: kv[1]["test/k8s"]["task"][0]):
                    if not any(x in label for x in ("g8", "g9", "gbt-dist", "pool", "rules-sized", "rl-pointer-argmax",
                                                    "jev-pointer|joint-emp", "gate")):
                        continue
                    fam = row["ood/k8s"]["fam"]
                    val = "" if row["val"] is None else f"{100 * row['val']:.1f}"
                    md.append(f"| {label} | {val} | "
                              f"{fmt(row['test/k8s']['task'])} | {fmt(row['ood/k8s']['task'])} | "
                              f"{{{100 * fam[1]:.1f}, {100 * fam[2]:.1f}}} | {fmt(row['test/flyte']['task'])} | "
                              f"{fmt(row['ood/flyte']['task'])} |")
                md += ["", "Paired differences, Job pods: test [task CI]; unseen [task CI] {family CI}.", "",
                       "| a - b | test | unseen | unseen {family} |", "|---|---|---|---|"]
                for a, b in comparisons(s):
                    t = rr["diffs"][f"{a} - {b} | test/k8s"]["task"]
                    u = rr["diffs"][f"{a} - {b} | ood/k8s"]
                    md.append(f"| {a} - {b} | {fmt(t)} | {fmt(u['task'])} | {{{100 * u['fam'][1]:.1f}, "
                              f"{100 * u['fam'][2]:.1f}}} |")
                md.append("")
        for model, axes in (p.get("calibration") or {}).items():
            for ax, by in axes.items():
                for key, x in by.items():
                    if x.get("n"):
                        cal_rows.append([seed, model, ax, key, x["n"], *(round(x[k], 4) for k in
                                                                       ("mean", "below10", "above90", "cov80", "ks"))])
        md += [f"## {name}: calibration (PIT; 80% coverage should be 0.80), Job pods", "",
               "| model | axis | val cov80 | test cov80 | unseen cov80 | unseen below 0.1 / above 0.9 | unseen KS |",
               "|---|---|---|---|---|---|---|"]
        for model, axes in (p.get("calibration") or {}).items():
            for ax, by in axes.items():
                v, t, u = (by.get(f"{sp}/k8s", {}) for sp in ("val", "test", "ood"))
                if not u.get("n"):
                    continue
                md.append(f"| {model} | {ax} | {v.get('cov80', float('nan')):.3f} | {t.get('cov80', float('nan')):.3f} | "
                          f"{u['cov80']:.3f} | {u['below10']:.3f} / {u['above90']:.3f} | {u['ks']:.3f} |")
        md.append("")
    json.dump(res, open(os.path.join(out_dir, "g8-g9.json"), "w"), default=float)
    with open(os.path.join(out_dir, "g8-g9-regret.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "cost_model", "variant", "val", "test_job", "lo", "hi", "unseen_job", "lo", "hi", "fam_lo",
                    "fam_hi", "test_flyte", "lo", "hi", "unseen_flyte", "lo", "hi"])
        for row in regret_rows:
            pct = (lambda c: [round(100 * x, 2) for x in c])
            w.writerow([row["seed"], row["cost_model"], row["variant"],
                        None if row["val"] is None else round(100 * row["val"], 2), *pct(row["test/k8s"]["task"]),
                        *pct(row["ood/k8s"]["task"]), *pct(row["ood/k8s"]["fam"][1:]), *pct(row["test/flyte"]["task"]),
                        *pct(row["ood/flyte"]["task"])])
    with open(os.path.join(out_dir, "g8-g9-paired.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "cost_model", "a", "b", "split", "platform", "diff", "task_lo", "task_hi", "fam_lo", "fam_hi"])
        w.writerows(paired_rows)
    with open(os.path.join(out_dir, "g8-g9-calibration.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "model", "axis", "split/platform", "n", "mean_pit", "below10", "above90", "cov80", "ks"])
        w.writerows(cal_rows)
    open(os.path.join(out_dir, "g8-g9.md"), "w").write("\n".join(md))
    print("wrote", out_dir)
