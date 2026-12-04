"""O-20: conformal risk control (CRC) of the first-attempt memory OOM rate.

One parameter per model moves its memory request up or down: a shift of
lambda cells on its decoded memory cell (every model), or the memory cell at
the lambda-quantile of its predicted distribution (models with one). The loss
of a pod is 1 if its first attempt is OOM-killed, and it does not increase in
lambda. CRC (Angelopoulos et al., 2022) picks the smallest lambda with

    (n * R_n(lambda) + B) / (n + 1) <= eps,      B = 1,

which bounds E[loss] on a new exchangeable pod by eps. The calibration pods
are either validation (seen families, new tasks) or out-of-family: O-11's
LOFO predictions of the 26 training families (trees and rules), or the other
six unseen families (every model; the decision models have no other
out-of-family predictions). Mondrian variants calibrate one lambda per source,
per pod type, or per both.

The tables come from ``resource_tuner.bench_all.offline_lofo.crc_counts``:
``{kind: {"split|family|source/platform": [[pods, OOMs, sum of cost ratios], ...]}}``
with one entry per lambda (``SHIFTS`` for ``shift``, ``LEVELS`` for ``level``).

    uv run python paper/scripts/conformal.py <o-lofo results dir>   -> <dir>/o20-conformal.json and .md
"""
from __future__ import annotations

import gzip
import json
import os
import sys

import numpy as np

SHIFTS = tuple(range(-3, 9))
LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.975, 0.99, 0.995, 0.999)
EPS = (0.01, 0.02, 0.05)


def crc_index(n: int, losses: list[float], eps: float, B: float = 1.0) -> int | None:
    """The first lambda (index into an ascending grid whose total loss `losses`
    does not increase) with (L(lambda) + B) / (n + 1) <= eps; None if none is."""
    for j, L in enumerate(losses):
        if (L + B) / (n + 1) <= eps:
            return j
    return None


def key_parts(k: str) -> dict:
    split, fam, grp = k.split("|")
    src, plat = grp.split("/")
    return {"split": split, "family": fam, "source": src, "platform": plat}


GROUPINGS = {
    "pooled": lambda p: "all",
    "source": lambda p: p["source"],
    "pod": lambda p: p["platform"],
    "source x pod": lambda p: f"{p['source']}/{p['platform']}",
}


def aggregate(tables: list[dict], kind: str, keep, group) -> dict[str, np.ndarray]:
    """group -> [n_lambda, 3] sums of [pods, OOMs, ratio sums] over the keys `keep` accepts."""
    out: dict[str, np.ndarray] = {}
    for t in tables:
        for k, v in t.get(kind, {}).items():
            p = key_parts(k)
            if not keep(p):
                continue
            g = group(p)
            a = np.asarray(v, dtype=float)
            out[g] = out.get(g, 0) + a
    return out


def calibrate(cal: dict[str, np.ndarray], eps: float) -> dict[str, int | None]:
    return {g: crc_index(int(a[0, 0]), list(a[:, 1]), eps) for g, a in cal.items()}


def evaluate(ev: dict[str, np.ndarray], lam: dict[str, int | None], fallback: int | None = None) -> dict:
    """Realized OOM rate and CPU-node regret on `ev` with each group's lambda (a
    group with no feasible lambda, or none calibrated, takes the grid's top)."""
    n = oom = rsum = 0.0
    for g, a in ev.items():
        j = lam.get(g, fallback)
        j = len(a) - 1 if j is None else j
        n += a[j, 0]
        oom += a[j, 1]
        rsum += a[j, 2]
    return {"n": int(n), "oom": oom / max(n, 1), "regret": rsum / max(n, 1) - 1}


def base(ev: dict[str, np.ndarray], j0: int) -> dict:
    return evaluate(ev, {g: j0 for g in ev})


def run_crc(cal_tables, ev_tables, kind, cal_keep, ev_keep, grouping, eps) -> dict:
    grp = GROUPINGS[grouping]
    cal = aggregate(cal_tables, kind, cal_keep, grp)
    lam = calibrate(cal, eps)
    ev = aggregate(ev_tables, kind, ev_keep, grp)
    res = evaluate(ev, lam)
    res["by_group"] = {g: evaluate({g: a}, lam) for g, a in ev.items()}
    grid = SHIFTS if kind == "shift" else LEVELS
    res["lambda"] = {g: (None if j is None else grid[j]) for g, j in lam.items()}
    res["n_cal"] = {g: int(a[0, 0]) for g, a in cal.items()}
    return res


# ── the driver ──────────────────────────────────────────────────────────


def _load(path):
    return json.load(gzip.open(path))


def main(d: str) -> None:
    lm = _load(os.path.join(d, "lm.json.gz"))
    folds = []
    for f in sorted(os.listdir(d)):
        if f.startswith("lofo-") and f.endswith(".json.gz"):
            folds += _load(os.path.join(d, f))["folds"]
    folds = list({(fo["protocol"], fo["held"]): fo for fo in folds}.values())  # a fold re-run in pieces counts once
    unseen = sorted({fo["held"] for fo in folds if all(k.startswith("ood|") for m in fo["crc"].values()
                                                       for k in m["shift"])})
    seen_lofo = {p: [fo["crc"] for fo in folds if fo["protocol"] == p and fo["held"] not in unseen]
                 for p in ("flat", "nested")}
    seeds = lm["seeds"]
    out = {"unseen": unseen, "rows": []}
    j0 = SHIFTS.index(0)
    models = [("static", "1"), ("rules", "1"), ("rules-sized", "1"), ("trees", "1"), ("trees-argmax", "1")]
    models += [(m, s) for s in sorted(seeds) for m in ("jev", "rl", "rl-argmax", "pool-jev", "pool-rl-argmax", "gate")]
    for model, s in models:
        tab = seeds[s]["crc"].get(model)
        if tab is None:
            continue
        kinds = ["shift"] + (["level"] if tab.get("level") else [])
        for kind in kinds:
            for eps in EPS:
                for grouping in GROUPINGS:
                    row = {"model": model, "seed": s, "kind": kind, "eps": eps, "grouping": grouping}
                    # base (no shift): the model as decoded
                    if kind == "shift" and grouping == "pooled":
                        for split in ("test", "ood"):
                            b = base(aggregate([tab], kind, lambda p, s_=split: p["split"] == s_, GROUPINGS["pooled"]), j0)
                            row[f"base_{split}"] = b
                    # (i) calibrated on validation, scored on test and unseen
                    for split in ("test", "ood"):
                        row[f"val->{split}"] = run_crc([tab], [tab], kind, lambda p: p["split"] == "val",
                                                       lambda p, s_=split: p["split"] == s_, grouping, eps)
                    # (ii) calibrated on the training families' LOFO predictions (trees and rules), scored
                    #      with the paper's model on test and unseen
                    for proto, tabs in seen_lofo.items():
                        lofo_tabs = [t[model] for t in tabs if model in t]
                        if lofo_tabs and (kind == "shift" or lofo_tabs[0].get("level")):
                            for split in ("test", "ood"):
                                row[f"lofo-{proto}->{split}"] = run_crc(lofo_tabs, [tab], kind, lambda p: True,
                                                                        lambda p, s_=split: p["split"] == s_, grouping, eps)
                    # (iii) leave one unseen family out: calibrated on the other six, scored on the seventh
                    agg = {"n": 0, "oom_n": 0.0, "reg_n": 0.0, "per_family": {}}
                    for f in unseen:
                        r = run_crc([tab], [tab], kind, lambda p, f_=f: p["split"] == "ood" and p["family"] != f_,
                                    lambda p, f_=f: p["split"] == "ood" and p["family"] == f_, grouping, eps)
                        agg["per_family"][f] = {"oom": r["oom"], "n": r["n"], "lambda": r["lambda"]}
                        agg["n"] += r["n"]
                        agg["oom_n"] += r["oom"] * r["n"]
                        agg["reg_n"] += (r["regret"] + 1) * r["n"]
                    if agg["n"]:
                        row["lofo6->ood"] = {"n": agg["n"], "oom": agg["oom_n"] / agg["n"], "regret": agg["reg_n"] / agg["n"] - 1,
                                             "per_family": agg["per_family"]}
                    out["rows"].append(row)
    with open(os.path.join(d, "o20-conformal.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    with open(os.path.join(d, "o20-conformal.md"), "w") as fh:
        fh.write(markdown(out))
    print(markdown(out))


def _pct(x):
    return "--" if x is None else f"{100 * x:.1f}"


def _cell(x, key="oom"):
    return "--" if not x else _pct(x[key])


def markdown(out: dict) -> str:
    """Pooled lambda, memory-cell shift, seed 1 (seeds 2-3 and the Mondrian and
    quantile read-out variants are in the JSON). OOM = realized first-attempt
    OOM rate on CPU-node pods; regret = their mean regret at that lambda."""
    base = {(r["model"], r["seed"]): r for r in out["rows"] if r["kind"] == "shift" and r["grouping"] == "pooled" and r["eps"] == EPS[0]}
    lines = ["| model | eps | base OOM test / unseen | base regret test / unseen | val: lambda | val: OOM test / unseen | "
             "val: regret test / unseen | LOFO-26: lambda | LOFO-26: OOM test / unseen | LOFO-26: regret test / unseen | "
             "other-6-unseen: OOM / regret |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out["rows"]:
        if r["grouping"] != "pooled" or r["kind"] != "shift" or r["seed"] != "1":
            continue
        b = base[(r["model"], r["seed"])]
        bt, bu = b.get("base_test"), b.get("base_ood")
        vt, vu = r["val->test"], r["val->ood"]
        lt, lu = r.get("lofo-flat->test"), r.get("lofo-flat->ood")
        u6 = r.get("lofo6->ood")
        lines.append(
            f"| {r['model']} | {r['eps']:.0%} | {_cell(bt)} / {_cell(bu)} | {_cell(bt, 'regret')} / {_cell(bu, 'regret')} | "
            f"{vt['lambda'].get('all')} | {_cell(vt)} / {_cell(vu)} | {_cell(vt, 'regret')} / {_cell(vu, 'regret')} | "
            f"{lt['lambda'].get('all') if lt else '--'} | {_cell(lt)} / {_cell(lu)} | {_cell(lt, 'regret')} / {_cell(lu, 'regret')} | "
            f"{_cell(u6)} / {_cell(u6, 'regret')} |")
    lines += ["", "Mondrian (one lambda per source x pod type), seed 1, shift: realized OOM, overall and worst group",
              "", "| model | eps | val -> test (worst) | val -> unseen (worst) | LOFO-26 -> unseen (worst) | other-6 -> unseen |",
              "|---|---|---|---|---|---|"]
    for r in out["rows"]:
        if r["grouping"] != "source x pod" or r["kind"] != "shift" or r["seed"] != "1":
            continue

        def w(x):
            if not x:
                return "--"
            return f"{_pct(x['oom'])} ({_pct(max(v['oom'] for v in x['by_group'].values()))})"

        lines.append(f"| {r['model']} | {r['eps']:.0%} | {w(r['val->test'])} | {w(r['val->ood'])} | {w(r.get('lofo-flat->ood'))} | "
                     f"{_cell(r.get('lofo6->ood'))} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main(sys.argv[1])
