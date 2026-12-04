"""The key-results chart: mean per-pod regret of every approach, on familiar and on held-out families.

    uv run --project .. --with matplotlib python scripts/fig_regret.py
        -> figures/fig_regret.pdf (the paper) and figures/fig_regret.svg (the HTML report)

The numbers are typed in from the paper's tables, not read from the analysis files, because the seed-2 and
seed-3 analysis JSONs are not local. Every number is a Job-pod mean over three trainings under the six-attempt
scorer, with the range over trainings as the bar:

- the stored read-outs: tab:rank (generated/tab_o5_rank.tex) for the means, tab:leaderboard / tab:decode for
  the ranges;
- the expected-cost read-outs: tab:decode (the per-seed values, averaged here);
- the private holdout: research_log/2026-12-03-round-25-h2-private-holdout/h2-score.md (one look, seed 1);
- the residuals on the rule: research_log/2026-12-03-round-25-g8-g9.md (the trees are deterministic, so one
  value; the decision-model residual was trained on seed 1 only).

Zero-shot is left out: it is scored on a 130/150-pod sample under the four-attempt scorer (tab:zs).
Palette and styling follow scripts/figures.py, so to_html.py can swap the colors for the report's theme.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "figures")

INK, MUTED, GRID, PANEL = "#1F2328", "#6A737D", "#DCDFE8", "#FFFFFF"
S1, S2, S3, BASE = "#2A78D6", "#EB6834", "#1BAF7A", "#8A8FA0"
CLASS = {"base": (BASE, "s"), "trees": (S1, "o"), "lm": (S2, "^"), "combo": (S3, "D")}

#: (group, label, class, (test mean, lo, hi), (unseen mean, lo, hi), private or None = not scored);
#: lo/hi None = one training
ROWS = [
    ("Baselines", "static request", "base", (98.0, None, None), (121.9, None, None), (77.7, None, None)),
    ("Baselines", "rules", "base", (49.3, None, None), (54.1, None, None), (22.9, None, None)),
    ("Baselines", "rules-sized", "base", (44.6, None, None), (43.5, None, None), (24.6, None, None)),
    ("Stored read-out", "trees", "trees", (16.8, None, None), (73.8, None, None), (79.3, None, None)),
    ("Stored read-out", "decision model", "lm", (18.9, 17.9, 20.3), (53.9, 48.3, 61.0), None),
    ("Stored read-out", "RL, argmax", "lm", (13.4, 13.1, 13.6), (49.3, 45.5, 51.5), (82.6, None, None)),
    ("Stored read-out", "pool × decision", "combo", (11.9, 11.7, 12.0), (59.9, 56.3, 62.5), None),
    ("Stored read-out", "pool × RL, argmax", "combo", (14.0, 12.1, 17.5), (94.6, 83.5, 116.0), None),
    ("Stored read-out", "gate", "combo", (15.0, 13.3, 18.4), (41.7, 39.4, 43.6), (68.4, None, None)),
    ("Expected cost", "trees", "trees", (7.2, None, None), (60.1, None, None), (12.9, None, None)),
    ("Expected cost", "decision model", "lm", (9.4, 9.0, 10.1), (30.3, 29.0, 32.1), (24.5, None, None)),
    ("Expected cost", "RL", "lm", (12.8, 12.3, 13.8), (31.5, 30.2, 32.4), None),
    ("Expected cost", "pool × decision", "combo", (6.7, 6.4, 7.2), (30.3, 28.8, 31.4), (14.3, None, None)),
    ("Residual on the rule", "trees", "trees", (6.9, None, None), (32.2, None, None), (12.6, None, None)),
    ("Residual on the rule", "decision model*", "lm", (15.6, None, None), (34.7, None, None), None),
]
RULE = {"test": 44.6, "unseen": 43.5, "private": 24.6}

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False, "svg.fonttype": "none",
    "text.color": INK, "legend.frameon": False, "figure.facecolor": PANEL, "axes.facecolor": PANEL,
    "savefig.facecolor": PANEL,
})


def main():
    # y positions: rows top to bottom, with a gap and a header line before each group
    ys, heads, y, prev = [], [], 0.0, None
    for g, *_ in ROWS:
        if g != prev:
            y -= 0.6 if prev else 0.0
            heads.append((g, y))
            y -= 1.0
            prev = g
        ys.append(y)
        y -= 1.0
    fig, axes = plt.subplots(1, 3, figsize=(6.3, 4.3), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (key, title, i) in zip(axes, (("test", "familiar families\n(test)", 3),
                                          ("unseen", "reused held-out families\n(unseen, 7)", 4),
                                          ("private", "private holdout\n(7 new families, one look)", 5))):
        ax.axvline(RULE[key], color=MUTED, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
        ax.text(RULE[key], heads[0][1] + 0.1, " rules-sized", color=MUTED, fontsize=7, ha="left", va="center")
        best = min(r[i][0] for r in ROWS if r[i])
        for r, yy in zip(ROWS, ys):
            if r[i] is None:
                ax.text(4, yy, "not scored", fontsize=6.5, color=MUTED, va="center", ha="left", style="italic")
                continue
            m, lo, hi = r[i]
            col, mk = CLASS[r[2]]
            if lo is not None:
                ax.plot([lo, hi], [yy, yy], color=col, alpha=0.35, linewidth=4, solid_capstyle="round", zorder=2)
            ax.plot([m], [yy], marker=mk, ms=5.5, color=col, mec=col, linestyle="none", zorder=3)
            ax.annotate(f"{m:.1f}", (hi or m, yy), xytext=(6, 0), textcoords="offset points", fontsize=6.8,
                        va="center", ha="left", color=INK, fontweight="bold" if round(m, 1) == round(best, 1) else "normal")
        ax.set_xlim(0, 150)
        ax.set_xticks([0, 50, 100])
        ax.grid(True, axis="x", color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
        ax.set_title(title, fontsize=8, color=INK, pad=4)
        ax.set_xlabel("regret (%)")
    axes[0].set_yticks(ys, [r[1] for r in ROWS])
    for g, yy in heads:
        axes[0].annotate(g, (0, yy), xycoords=("axes fraction", "data"), xytext=(-4, 0), textcoords="offset points",
                         ha="right", va="center", fontsize=8.5, fontweight="bold", color=INK, annotation_clip=False)
        for ax in axes:
            ax.axhline(yy + 0.45, color=GRID, linewidth=0.6, zorder=0) if g != heads[0][0] else None
    axes[0].set_ylim(ys[-1] - 0.7, heads[0][1] + 0.7)
    save(fig, "fig_regret")


def save(fig, name):
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", name)


if __name__ == "__main__":
    main()
