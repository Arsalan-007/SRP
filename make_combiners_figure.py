"""Rebuild slide 10's figure: trainable weights vs greedy selection.

Left  - both methods against plain averaging, so the audience sees the big picture first.
Right - the two against each other, which is the question the slide actually asks.
The legend sits above the plot area in both panels, so it cannot land on a bar.

Source: v4_server/runs_21/21_results_*.csv  (notebook 21, 6 datasets x 5 seeds)
Run:    python3 make_combiners_figure.py
"""
import os
import glob
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

NAVY, SKY, GREY, RED = "#0C2D59", "#00A3E0", "#B8BFC8", "#C0392B"
INK, INK2 = "#1A1A1A", "#5A6472"

LABEL = {"CA": "California", "AD": "Adult", "JA": "Jannis",
         "HI": "Higgs", "YE": "YearPred.", "CO": "Covertype"}
HIB = {"CA": False, "AD": True, "JA": True, "HI": True, "YE": False, "CO": True}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5,
    "axes.edgecolor": "#D4D8DD", "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
})


def load():
    files = glob.glob(os.path.join(HERE, "v4_server", "runs_21", "21_results_*.csv"))
    d = pd.concat([pd.read_csv(f) for f in files])
    return d.drop_duplicates(["pool", "key", "seed", "combiner"])


def gain(d, k, a, b):
    w = d[(d.key == k) & (d.combiner.isin([a, b]))].pivot(
        index="seed", columns="combiner", values="score")
    sign = 1.0 if HIB[k] else -1.0
    g = sign * (w[a] - w[b]) / w[b].abs() * 100
    p = stats.ttest_rel(w[a], w[b]).pvalue if np.ptp(w[a] - w[b]) > 0 else np.nan
    return g.mean(), p


def main():
    d = load()
    keys = sorted(LABEL, key=lambda k: -gain(d, k, "layer_l1", "uniform")[0])
    y = np.arange(len(keys))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3),
                                   gridspec_kw={"width_ratios": [1.25, 1]})

    # ---- left: both methods vs plain averaging -------------------------------
    h = 0.34
    gl = [gain(d, k, "layer_l1", "uniform")[0] for k in keys]
    gg = [gain(d, k, "greedy", "uniform")[0] for k in keys]
    ax1.barh(y + h / 2, gl, height=h, color=NAVY, zorder=3, label="trainable weights")
    ax1.barh(y - h / 2, gg, height=h, color=SKY, zorder=3, label="greedy selection")
    for i, (a, b) in enumerate(zip(gl, gg)):
        ax1.text(a + 0.18, i + h / 2, f"{a:+.1f}%", va="center", fontsize=9, color=NAVY)
        ax1.text(b + 0.18, i - h / 2, f"{b:+.1f}%", va="center", fontsize=9, color=INK2)
    ax1.set_yticks(y); ax1.set_yticklabels([LABEL[k] for k in keys])
    ax1.set_xlim(0, 13.0)
    ax1.set_title("Both beat plain averaging, by a lot", fontsize=11, pad=24,
                  color=INK, loc="left")
    ax1.set_xlabel("better than averaging all 16 experts  (%)", fontsize=10)
    ax1.legend(frameon=False, fontsize=9.5, loc="lower left",
               bbox_to_anchor=(0.0, 1.0), ncol=2)

    # ---- right: the two against each other ----------------------------------
    gd = [gain(d, k, "layer_l1", "greedy") for k in keys]
    vals = [g for g, _ in gd]
    sig = [p < 0.05 for _, p in gd]
    ax2.barh(y, vals, height=0.52, zorder=3,
             color=[NAVY if s else GREY for s in sig])
    for i, (v, s) in enumerate(zip(vals, sig)):
        ax2.text(v + (0.02 if v >= 0 else -0.02), i, f"{v:+.2f}%" + ("*" if s else ""),
                 va="center", ha="left" if v >= 0 else "right", fontsize=9,
                 fontweight="bold" if s else "normal", color=NAVY if s else INK2)
    ax2.set_yticks(y); ax2.set_yticklabels([])
    ax2.axvline(0, color=INK, lw=1.4, zorder=4)
    ax2.set_xlim(-0.30, 0.95)
    ax2.set_title("Against each other, the gap is tiny", fontsize=11, pad=24,
                  color=INK, loc="left")
    ax2.set_xlabel("trainable weights, better than greedy  (%)", fontsize=10)
    ax2.text(0.0, 1.03, "* = statistically significant", transform=ax2.transAxes,
             fontsize=9.5, color=INK2)

    for ax in (ax1, ax2):
        ax.invert_yaxis()
        ax.grid(axis="x", color="#EDEFF2", lw=0.9, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"final_combiners.{ext}"), bbox_inches="tight")
    print("wrote figures/final_combiners.pdf")

    exp = {"CA": 9.14, "AD": 0.23, "JA": 2.21, "HI": 1.24, "YE": 1.31, "CO": 4.07}
    ok = True
    for k in keys:
        got = gain(d, k, "layer_l1", "uniform")[0]
        diff = abs(got - exp[k]); ok &= diff < 0.02
        print(f"  [{'PASS' if diff < 0.02 else 'FAIL'}] {k} layer_l1 vs uniform "
              f"{got:+.2f}% (expected {exp[k]:+.2f}%)")
    assert ok


if __name__ == "__main__":
    main()
