"""H-2's aggregates (``score_private``'s JSON) as Markdown tables for the research log."""

from __future__ import annotations

from .score import APPROACHES, CALIBRATIONS, REFERENCES


def _pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}"


def _ci(p: dict) -> str:
    return f"{100 * p['diff']:+.1f} [{100 * p['ci'][0]:+.1f}, {100 * p['ci'][1]:+.1f}], p = {p['p_signflip']:.3f}"


def markdown(agg: dict) -> str:
    out = []
    pr = agg["primary"]
    out += ["## Primary comparison", "",
            f"- {pr['comparison']}: **{_ci(pr)}** ({pr['n']} pods, {pr['n_families']} families, "
            f"{pr['families_below_zero']} below zero)",
            f"- decision: **{pr['decision']}**"]
    if pr.get("rt-k8sval-3"):
        out.append(f"- rt-k8sval-3: {_ci(pr['rt-k8sval-3'])}; rule 4 (sign flips): {pr['rule 4: rt-k8sval-3 flips the sign']}")
    out.append("")
    for sl, title in (("job", "Job pods"), ("flyte", "Flyte pods"), ("all", "all pods"), ("job-first", "Job pods, first runs")):
        if sl not in agg.get(CALIBRATIONS[0], {}):
            continue
        out += [f"## {title}", "", "| approach | " + " | ".join(
            f"regret {c} | dollar {c} | 1st-attempt fail {c}" for c in CALIBRATIONS) + " |",
            "|---|" + "---|" * (3 * len(CALIBRATIONS))]
        for a in APPROACHES:
            cells = []
            for c in CALIBRATIONS:
                s = agg[c][sl]["approaches"].get(a)
                cells += [_pct(s["regret"]), _pct(s["dollar_regret"]), _pct(s["first_attempt_fail"])] if s else ["", "", ""]
            out.append(f"| {a} | " + " | ".join(cells) + " |")
        out.append("")
        for ref in REFERENCES:
            out += [f"Paired differences vs {ref}, {title} (points, family-clustered 95% CI, sign-flip p):", "",
                    "| approach | " + " | ".join(CALIBRATIONS) + " |", "|---|" + "---|" * len(CALIBRATIONS)]
            for a in APPROACHES:
                if a == ref:
                    continue
                key = f"{a} - {ref}"
                out.append(f"| {a} | " + " | ".join(_ci(agg[c][sl]["paired"][key]) for c in CALIBRATIONS) + " |")
            out.append("")
    job = agg[CALIBRATIONS[0]]["job"]["approaches"]
    fams = sorted(job[APPROACHES[0]]["family_regret"])
    out += ["## Per-family regret, Job pods, k8s-2 (%)", "", "| approach | " + " | ".join(fams) + " |",
            "|---|" + "---|" * len(fams)]
    for a in APPROACHES:
        out.append(f"| {a} | " + " | ".join(_pct(job[a]["family_regret"][f]) for f in fams) + " |")
    out.append("| pods | " + " | ".join(str(job[APPROACHES[0]]["family_n"][f]) for f in fams) + " |")
    out.append("")
    rec = agg[CALIBRATIONS[1]]["job"]["approaches"]
    out += ["## Per-family regret, Job pods, rt-k8sval-3 (%)", "", "| approach | " + " | ".join(fams) + " |",
            "|---|" + "---|" * len(fams)]
    for a in APPROACHES[:2]:
        out.append(f"| {a} | " + " | ".join(_pct(rec[a]["family_regret"][f]) for f in fams) + " |")
    out.append("")
    return "\n".join(out)
