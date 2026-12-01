"""Rebuild the six deck figures in the TabPFN-3.5 figure language.

Writes to figures_v2/.  Nothing here touches figures/ or the .tex decks.
Run:  python3 figv2/make_charts.py
"""
import os
import sys
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S
import data as D

S.use()
OUT = os.path.join(D.ROOT, "figures_v2")
CHECKS = []


def check(name, got, want, tol):
    ok = abs(got - want) <= tol
    CHECKS.append((ok, f"{name}: {got:+.3f} (source says {want:+.3f})"))


# =====================================================================  1
def final_model():
    d = D.final_model()
    rows = []
    for k in D.LABEL:
        gb, pb = D.final_model_gain(d, k, "tuned_sigma_x3")
        ge, _ = D.final_model_gain(d, k, "tuned_x3")
        gs, _ = D.final_model_gain(d, k, "tuned_sigma")
        rows.append((k, gb, pb, ge, gs))
    rows.sort(key=lambda r: -r[1])

    fig, ax = plt.subplots(figsize=(9.4, 4.2))
    for i, (k, gb, pb, ge, gs) in enumerate(rows):
        sig = pb < 0.05
        ax.barh(i, gb, height=0.56, color=S.NAVY if sig else S.LAV,
                edgecolor="none", zorder=3)
        ax.plot(ge, i, "o", ms=7, mfc=S.ROSE, mec="white", mew=1.3, zorder=5)
        ax.plot(gs, i, "D", ms=5.5, mfc=S.YELLOW, mec=S.INK2, mew=0.8, zorder=5)
        x = max(gb, ge, gs, 0) + 0.2
        ax.text(x, i, f"{gb:+.2f}%", va="center", ha="left", fontsize=10.5,
                fontweight="bold" if sig else "normal",
                color=S.NAVY if sig else S.MUTED)
        check(f"final_model {k}", gb, EXPECT_FINAL[k], 0.01)

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([D.LABEL[r[0]] for r in rows])
    ax.invert_yaxis()
    ax.axvline(0, color=S.INK, lw=1.2, zorder=4)
    ax.set_xlim(-0.9, 8.6)
    ax.set_xlabel("improvement over the single tuned model  (%)", labelpad=9)
    S.dotted_grid(ax, "x")
    ax.spines["left"].set_visible(False)

    S.legend_above(ax, ncol=4, y=1.03, handles=[
        Patch(fc=S.NAVY, ec="none"), Patch(fc=S.LAV, ec="none"),
        Line2D([], [], ls="", marker="o", ms=7, mfc=S.ROSE, mec="white", mew=1.3),
        Line2D([], [], ls="", marker="D", ms=5.5, mfc=S.YELLOW, mec=S.INK2, mew=0.8),
    ], labels=["swept $\\sigma$ + 3 seeds  (p < 0.05)", "not significant",
               "3 seeds alone", "swept $\\sigma$ alone"])
    S.save(fig, "final_model", OUT)
    plt.close(fig)


EXPECT_FINAL = {"CA": 4.840, "AD": 0.213, "HI": 0.577, "JA": 0.342,
                "YE": 1.791, "FB": 6.636, "SA": 0.089, "CO": 0.504}


# =====================================================================  2
def final_sigma():
    fig, ax = plt.subplots(figsize=(9.2, 3.3))
    rows = D.SIGMA
    for i, (k, sg, g) in enumerate(rows):
        live = g > 0.05
        ax.barh(i, g, height=0.52, color=S.NAVY if live else S.LAV,
                edgecolor="none", zorder=3)
        ax.text(-0.72, i, "$\\sigma$ = " + f"{sg:g}" + (".0" if sg == 1 else ""),
                va="center", ha="left",
                fontsize=10, color=S.INK2 if live else S.MUTED)
        if live:
            ax.text(g + 0.05, i, f"+{g:.2f}%", va="center", fontsize=10.5,
                    fontweight="bold", color=S.NAVY)
        else:
            ax.text(0.06, i, "the search kept the old default" if sg == 0.1
                    else f"+{g:.2f}%", va="center", fontsize=10,
                    color=S.MUTED, style="italic" if sg == 0.1 else "normal")

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([D.SHORT[k] for k, _, _ in rows])
    ax.invert_yaxis()
    ax.axvline(0, color=S.INK, lw=1.2, zorder=4)
    ax.set_xlim(-0.80, 3.0)
    ax.set_xlabel("improvement over one global $\\sigma$ = 0.1  (%)", labelpad=9)
    S.dotted_grid(ax, "x")
    ax.spines["left"].set_visible(False)
    S.title_block(ax, "Every dataset wants its own embedding scale",
                  "chosen $\\sigma$ spans 0.003 to 1.0 — a factor of 333",
                  y=1.09)
    S.save(fig, "final_sigma", OUT)
    plt.close(fig)


# =====================================================================  3
def final_combiners():
    rows = D.COMBINERS
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 3.5),
                                 gridspec_kw={"wspace": 0.30})
    y = np.arange(len(rows))
    h = 0.34
    for i, (k, tr, gr, gap, sig) in enumerate(rows):
        a1.barh(i - h / 2, tr, height=h, color=S.NAVY, edgecolor="none", zorder=3)
        a1.barh(i + h / 2, gr, height=h, color=S.ROSE, edgecolor="none", zorder=3)
        a1.text(tr + 0.15, i - h / 2, f"+{tr:.1f}%", va="center", fontsize=9.5,
                color=S.NAVY)
        a1.text(gr + 0.15, i + h / 2, f"+{gr:.1f}%", va="center", fontsize=9.5,
                color=S.ROSE_D)
        a2.barh(i, gap, height=0.5, color=S.NAVY if sig else S.LAV,
                edgecolor="none", zorder=3)
        off = 0.025 if gap >= 0 else -0.025
        a2.text(gap + off, i, f"{gap:+.2f}%" + ("*" if sig else ""), va="center",
                ha="left" if gap >= 0 else "right", fontsize=9.5,
                fontweight="bold" if sig else "normal",
                color=S.NAVY if sig else S.MUTED)

    for ax in (a1, a2):
        ax.set_yticks(y)
        ax.set_yticklabels([D.SHORT[k] for k, *_ in rows])
        ax.invert_yaxis()
        S.dotted_grid(ax, "x")
        ax.spines["left"].set_visible(False)
    a1.set_xlim(0, 11.5)
    a2.set_xlim(-0.25, 0.95)
    a2.axvline(0, color=S.INK, lw=1.2, zorder=4)
    a1.set_xlabel("better than averaging all 16 experts  (%)", labelpad=9)
    a2.set_xlabel("trainable weights minus greedy selection  (%)", labelpad=9)
    S.title_block(a1, "Both beat plain averaging", "by a wide margin", y=1.21)
    S.title_block(a2, "Against each other, almost nothing",
                  "* = significant over 5 seeds", y=1.21)
    S.legend_above(a1, ncol=2, y=1.02, handles=[
        Patch(fc=S.NAVY, ec="none"), Patch(fc=S.ROSE, ec="none")],
        labels=["trainable weights", "greedy selection"])
    S.save(fig, "final_combiners", OUT)
    plt.close(fig)


# =====================================================================  4
def weighting_null():
    d = D.weighting_null()
    keys = ["CA", "AD", "HI", "SA"]
    arms = [("meanpool", "Mean-pool (embedding)", S.NAVY),
            ("conf_dynamic", "Softmax weights", S.PERI),
            ("conf_sigmoid", "Sigmoid weights", S.ROSE),
            ("conf_gumbel", "Gumbel weights", S.YELLOW)]

    fig, ax = plt.subplots(figsize=(10.0, 3.9))
    w = 0.19
    for j, (arm, lab, col) in enumerate(arms):
        xs, vs = [], []
        for i, k in enumerate(keys):
            g = D.pct_gain(d, k, arm, "conf_uniform").mean()
            xs.append(i + (j - 1.5) * w)
            vs.append(g)
            check(f"weighting_null {k}/{arm}", g, EXPECT_NULL[(k, arm)], 0.02)
        ax.bar(xs, vs, width=w, color=col, edgecolor="none", zorder=3, label=lab)
        for x, v in zip(xs, vs):
            ax.text(x, v + (0.10 if v >= 0 else -0.10), f"{v:+.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8.6,
                    color=col if col != S.YELLOW else "#A98C00")

    for i in range(1, len(keys)):
        ax.axvline(i - 0.5, color=S.RULE, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.axhline(0, color=S.INK, lw=1.2, zorder=4)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([D.LABEL[k] for k in keys])
    ax.set_xlim(-0.55, len(keys) - 0.45)
    ax.set_ylim(-4.6, 1.3)
    ax.set_ylabel("difference from weighting the experts equally  (%)", labelpad=9)
    S.dotted_grid(ax, "y")
    ax.spines["bottom"].set_visible(True)
    ax.spines["bottom"].set_color(S.RULE)
    S.title_block(ax, "Four ways of learning expert weights",
                  "none of them beats weighting the experts equally", y=1.20)
    S.legend_above(ax, ncol=4, y=1.02)
    ax.text(0.0, -0.155,
            "4 benchmarks × 5 seeds, identical experts and training budget.   "
            "Softmax and sigmoid are statistically\nindistinguishable from the control "
            "(pooled Wilcoxon p = 0.65 and 0.20); Gumbel is significantly worse "
            "(p = 0.006).",
            transform=ax.transAxes, fontsize=9.3, color=S.MUTED, va="top")
    S.save(fig, "final_weighting_null", OUT)
    plt.close(fig)


EXPECT_NULL = {("CA", "meanpool"): -1.41, ("CA", "conf_dynamic"): 0.11,
               ("CA", "conf_sigmoid"): -0.53, ("CA", "conf_gumbel"): -3.92,
               ("AD", "meanpool"): -0.09, ("AD", "conf_dynamic"): -0.07,
               ("AD", "conf_sigmoid"): -0.05, ("AD", "conf_gumbel"): 0.07,
               ("HI", "meanpool"): -0.01, ("HI", "conf_dynamic"): -0.17,
               ("HI", "conf_sigmoid"): -0.12, ("HI", "conf_gumbel"): -0.75,
               ("SA", "meanpool"): 0.04, ("SA", "conf_dynamic"): 0.00,
               ("SA", "conf_sigmoid"): 0.01, ("SA", "conf_gumbel"): -0.03}


# =====================================================================  5
def blindness():
    d = D.blindness_sweep()
    fracs = [0.2, 0.4, 0.7, 1.0]
    # column overlap between two experts drawing a fraction f of d columns
    overlap = {"CA": [28, 37, 75, 100], "HI": [22, 38, 71, 100]}

    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.6),
                             gridspec_kw={"wspace": 0.28})
    for ax, k in zip(axes, ["CA", "HI"]):
        means = []
        for i, f in enumerate(fracs):
            g = D.pct_gain(d, k, "conf_dynamic", "conf_uniform", by=("frac", f))
            means.append(g.mean())
            ax.plot(np.full(len(g), i), g.values, "o", ms=5, mfc=S.LAV,
                    mec="white", mew=0.8, zorder=4, alpha=0.9)
            check(f"blindness {k}/{f}", g.mean(), EXPECT_BLIND[(k, f)], 0.01)
        ax.plot(range(len(fracs)), means, "-o", color=S.NAVY, lw=2.0, ms=7,
                mfc=S.NAVY, mec="white", mew=1.2, zorder=6)
        ax.axhline(0, color=S.INK, lw=1.2, zorder=5)
        ax.set_xticks(range(len(fracs)))
        ax.set_xticklabels([f"{f:.1f}\n{o}% overlap" for f, o in
                            zip(fracs, overlap[k])], fontsize=10)
        ax.set_xlim(-0.35, len(fracs) - 0.65)
        ax.set_xlabel("fraction of columns each expert sees\n"
                      "left = blinder experts", labelpad=8)
        ax.margins(y=0.10)
        S.dotted_grid(ax, "y")
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color(S.RULE)
        S.title_block(ax, D.LABEL[k], None, y=1.04)
    axes[0].set_ylabel("weighting advantage  (% of the control)", labelpad=9)
    axes[0].annotate("above 0 = weighting helps", xy=(0.04, 0.93),
                     xycoords="axes fraction", fontsize=9.5, color=S.MUTED)
    S.save(fig, "feature_frac_sweep", OUT)
    plt.close(fig)


EXPECT_BLIND = {("CA", 0.2): 4.247, ("CA", 0.4): 1.942, ("CA", 0.7): 0.105,
                ("CA", 1.0): -0.153, ("HI", 0.2): 0.198, ("HI", 0.4): 0.039,
                ("HI", 0.7): -0.165, ("HI", 1.0): -0.212}


# =====================================================================  6
def budget():
    ours = D.our_trials()
    keys = [k for k in ["CA", "AD", "CO", "JA", "HI", "FB", "SA", "YE"] if k in ours]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.6, 3.6),
                                 gridspec_kw={"width_ratios": [2.3, 1],
                                              "wspace": 0.30})
    h = 0.34
    for i, k in enumerate(keys):
        a1.barh(i - h / 2, ours[k], height=h, color=S.NAVY, edgecolor="none", zorder=3)
        a1.text(ours[k] + 2.5, i - h / 2, str(ours[k]), va="center", fontsize=9.5,
                color=S.NAVY)
        t = D.THEIR_TRIALS[k]
        if t is None:
            a1.text(3, i + h / 2, "not in their benchmark", va="center",
                    fontsize=9.2, color=S.MUTED, style="italic")
        else:
            a1.barh(i + h / 2, t, height=h, color=S.ROSE, edgecolor="none", zorder=3)
            a1.text(t + 2.5, i + h / 2, str(t), va="center", fontsize=9.5,
                    color=S.ROSE_D)
        check(f"budget {k}", ours[k], EXPECT_BUDGET[k], 0)

    a1.set_yticks(range(len(keys)))
    a1.set_yticklabels([D.SHORT[k] for k in keys])
    a1.invert_yaxis()
    a1.set_xlim(0, 152)
    a1.set_xlabel("hyperparameter search trials", labelpad=9)
    S.dotted_grid(a1, "x")
    a1.spines["left"].set_visible(False)
    S.title_block(a1, "We search as hard, or harder",
                  "trials the search was given on each dataset", y=1.21)
    S.legend_above(a1, ncol=2, y=1.02, handles=[
        Patch(fc=S.NAVY, ec="none"), Patch(fc=S.ROSE, ec="none")],
        labels=["ours", "RTDL / TabR / TabM"])

    a2.bar([0], [D.OUR_SEEDS], width=0.46, color=S.NAVY, edgecolor="none", zorder=3)
    a2.bar([1], [D.THEIR_SEEDS], width=0.46, color=S.ROSE, edgecolor="none", zorder=3)
    for x, v, c in [(0, D.OUR_SEEDS, S.NAVY), (1, D.THEIR_SEEDS, S.ROSE_D)]:
        a2.text(x, v + 0.4, str(v), ha="center", fontsize=13, fontweight="bold", color=c)
    a2.set_xticks([0, 1])
    a2.set_xticklabels(["ours", "theirs"])
    a2.set_xlim(-0.6, 1.6)
    a2.set_ylim(0, 18.5)
    a2.set_yticks([0, 5, 10, 15])
    a2.set_ylabel("seeds behind the reported score", labelpad=9)
    S.dotted_grid(a2, "y")
    a2.spines["bottom"].set_visible(True)
    a2.spines["bottom"].set_color(S.RULE)
    S.title_block(a2, "But on a third", "of the seeds", y=1.21)
    S.save(fig, "budget_comparison", OUT)
    plt.close(fig)


EXPECT_BUDGET = {"CA": 120, "AD": 120, "CO": 120, "HI": 102, "JA": 102,
                 "SA": 60, "FB": 60, "YE": 42}


if __name__ == "__main__":
    for fn in (final_model, final_sigma, final_combiners, weighting_null,
               blindness, budget):
        fn()
    bad = [m for ok, m in CHECKS if not ok]
    print(f"\n{len(CHECKS) - len(bad)}/{len(CHECKS)} value checks passed")
    for m in bad:
        print("  FAIL", m)
    assert not bad, "a figure disagrees with its source"
