"""The numbers behind the HTML report's interactive charts (scripts/report.js).

Each chart is drawn in the browser from the same numbers the paper prints, so a rebuild
picks up regenerated tables:

- regret:          scripts/fig_regret.py (ROWS, RULE), read with ast; it is the chart's own source
- tradeoff:        generated/tab_leaderboard.tex (seed 1: test, unseen and by-family intervals)
- penalty:         generated/tab_sens.tex (seed 1)
- counterfactual:  generated/tab_cf.tex (seed 1)
- coverage:        figures/fig_coverage.svg, the bar heights read back through its y-axis ticks
                   (the label counts come from rsk-k8s-2-rows.json.gz, which is not kept locally)

Approach classes and markers follow scripts/figures.py: baselines gray, trees slot 1, language
models slot 2, combinations slot 3.
"""
import ast
import os
import re

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

#: display name -> (class, marker); names as the generated tables print them
CLASS = {
    "static": ("base", "square"), "static request": ("base", "square"), "rules": ("base", "square"),
    "rules-sized": ("base", "square"), "zero-shot 27B": ("base", "diamond"),
    "trees": ("trees", "circle"),
    "decision": ("lm", "triangle"), "decision model": ("lm", "triangle"), "decision model*": ("lm", "triangle"),
    "decision, Job-only": ("lm", "triangle"), "decision, Flyte-only": ("lm", "triangle-down"),
    "RL": ("lm", "triangle"), "RL, argmax": ("lm", "triangle"),
    "pool × decision": ("combo", "diamond"), "pool × RL, argmax": ("combo", "diamond"), "gate": ("combo", "plus"),
}


def _read(p):
    with open(os.path.join(HERE, p)) as f:
        return f.read()


def _clean(cell):
    cell = re.sub(r"\\textbf\{([^}]*)\}", r"\1", cell)
    cell = cell.replace("$\\times$", "×").replace("$^\\dagger$", "").replace("\\,", " ")
    return " ".join(cell.split())


def _num(s):
    m = re.match(r"\s*([+-]?[\d.]+)", s)
    return float(m.group(1)) if m else None


def _ci(s):
    m = re.search(r"\[([+-]?[\d.]+),\s*([+-]?[\d.]+)\]", s)
    return [float(m.group(1)), float(m.group(2))] if m else None


def _rows(table):
    """The body rows of a generated booktabs table, as lists of raw cells."""
    body = _read(f"generated/{table}.tex")
    body = body[body.index("\\midrule") + 8:body.index("\\bottomrule")]
    return [[c.strip() for c in r.split("&")] for r in body.split("\\\\") if r.strip()]


def regret():
    src = _read("scripts/fig_regret.py")
    vals = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("ROWS", "RULE"):
            vals[node.targets[0].id] = ast.literal_eval(node.value)
    rows = [{"group": g, "name": n, "cls": c,
             "test": list(t) if t else None, "unseen": list(u) if u else None, "private": list(p) if p else None}
            for g, n, c, t, u, p in vals["ROWS"]]
    return {"rows": rows, "rule": vals["RULE"],
            "panels": [["test", "familiar families (test)"], ["unseen", "reused held-out families (unseen, 7)"],
                       ["private", "private holdout (7 new families, one look)"]]}


def tradeoff():
    keep = ["static", "rules", "rules-sized", "zero-shot 27B", "trees", "decision", "RL, argmax",
            "pool × decision", "pool × RL, argmax", "gate"]
    pts = []
    for r in _rows("tab_leaderboard"):
        name = _clean(r[0])
        if name not in keep:
            continue
        cls, mk = CLASS[name]
        pts.append({"name": name, "cls": cls, "marker": mk, "hollow": name.startswith("zero-shot"),
                    "test": _num(_clean(r[1])), "testCI": _ci(r[1]), "unseen": _num(_clean(r[2])),
                    "unseenCI": _ci(r[2]), "famCI": _ci(r[3])})
    return {"points": pts}


def penalty():
    keep = ["rules-sized", "trees", "RL, argmax", "pool × decision", "gate"]
    pens = [0, 1, 5, 20]
    series = []
    for r in _rows("tab_sens"):
        name = _clean(r[0])
        if name not in keep:
            continue
        v = [_num(_clean(c)) for c in r[1:]]
        cls, mk = CLASS[name]
        series.append({"name": name, "cls": cls, "marker": mk, "dashed": name == "gate",
                       "test": v[0::2], "unseen": v[1::2]})
    series.sort(key=lambda s: keep.index(s["name"]))
    return {"penalties": pens, "series": series}


def counterfactual():
    keep = ["static", "rules", "trees", "decision", "decision, Job-only", "decision, Flyte-only", "RL", "pool × decision"]
    rows = []
    for r in _rows("tab_cf"):
        name = _clean(r[0])
        if name not in keep:
            continue
        v = [_num(c) for c in r[1:]]
        cls, mk = CLASS[name]
        rows.append({"name": name, "cls": cls, "marker": mk,
                     "test": {"moved": v[0], "kept": v[1]}, "unseen": {"moved": v[3], "kept": v[4]}})
    rows.sort(key=lambda s: keep.index(s["name"]))
    return {"rows": rows}


def _options():
    try:
        import sys
        sys.path.insert(0, os.path.join(HERE, ".."))
        from resource_tuner.bench_all import grid as g
        from resource_tuner.bench_gpu.grid import DEVICES
        return list(g.MEM_OPTIONS), list(g.CPU_OPTIONS), [d.name for d in DEVICES]
    except Exception:  # the report still builds without the package; the options are the prompt's
        return (["256Mi", "384Mi", "512Mi", "768Mi", "1Gi", "1.5Gi", "2Gi", "3Gi", "4Gi", "6Gi", "8Gi", "12Gi", "16Gi",
                 "24Gi", "32Gi", "48Gi", "64Gi"],
                ["0.25", "0.5", "0.75", "1", "1.25", "1.5", "1.75", "2", "2.5", "3", "3.5", "4", "5", "6", "7", "8"],
                ["T4", "L4", "A10G", "L40S", "4xL4", "8xT4", "4xL40S"])


def coverage():
    """Recover the stacked label counts from the matplotlib SVG: each bar's top and bottom through its axis's ticks."""
    svg = _read("figures/fig_coverage.svg")
    mem, cpu, gpu = _options()
    colors = {"2a78d6": "RightSizeMem", "eb6834": "RightSizeCPU", "1baf7a": "RightSizeGPU"}
    axes = re.split(r'<g id="axes_\d+">', svg.split('<g id="legend_')[0])[1:]
    panels = []
    for ax, labels, title in zip(axes, (mem, cpu, gpu),
                                 ("memory label (Job pods)", "CPU label", "cheapest GPU machine")):
        ticks = []
        for blk in re.findall(r'<g id="ytick_\d+">(.*?)</text>', ax, re.S):
            y = re.search(r'y="([\d.]+)"', blk)
            t = re.search(r">([\d,.]+)$", blk.strip())
            if y and t:
                ticks.append((float(y.group(1)), float(t.group(1).replace(",", ""))))
        (y0, v0), (y1, v1) = ticks[0], ticks[-1]
        val = lambda y: v0 + (y - y0) * (v1 - v0) / (y1 - y0)  # noqa: E731
        bars = {}
        for d, col in re.findall(r'<g id="patch_\d+">\s*<path d="([^"]+)"[^>]*fill: #([0-9a-f]{6})', ax):
            if col not in colors:
                continue
            xs = [float(a) for a in re.findall(r"([\d.]+) [\d.]+", d)]
            ys = [float(b) for b in re.findall(r"[\d.]+ ([\d.]+)", d)]
            n = round(val(min(ys)) - val(max(ys)))
            if n <= 0:
                continue
            bars.setdefault(round((min(xs) + max(xs)) / 2, 1), {})[colors[col]] = n
        xs = sorted(bars)
        # bars sit at integer positions 0..n-1; recover the slot from the spacing
        step = min(b - a for a, b in zip(xs, xs[1:])) if len(xs) > 1 else 1
        slot = {x: round((x - xs[0]) / step) for x in xs}
        first = 0
        cells = [{"label": lab, "counts": {}} for lab in labels]
        if title.startswith("memory") or title.startswith("CPU"):
            # the first drawn bar may not be cell 0: anchor on the x tick labels (every 3rd/4th cell)
            tick_x = {t: float(x) for x, t in re.findall(r'<g id="xtick_\d+">.*?x="([\d.]+)"[^>]*>([^<]+)</text>', ax, re.S)}
            anchor = next((lab for lab in labels if lab in tick_x), None)
            if anchor is not None:
                first = labels.index(anchor) - round((tick_x[anchor] - xs[0]) / step)
        for x in xs:
            i = first + slot[x]
            if 0 <= i < len(cells):
                cells[i]["counts"] = bars[x]
        panels.append({"title": title, "cells": cells})
    return {"panels": panels, "sources": ["RightSizeMem", "RightSizeCPU", "RightSizeGPU"]}


CHARTS = {"fig_regret": regret, "fig_tradeoff": tradeoff, "fig_penalty": penalty,
          "fig_counterfactual": counterfactual, "fig_coverage": coverage}


if __name__ == "__main__":
    import json
    for k, f in CHARTS.items():
        print(k, json.dumps(f())[:600])
