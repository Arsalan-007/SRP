"""Rebuild slide 8's figure: diverse experts + validation selection vs plain mean-pooling.

The original plotted six vertical bars on one shared axis. Covertype's -8.15% then set the
scale, squashing the other five into an unreadable sliver, and the size-class legend sat on
top of the seed dots. This version is horizontal, sorted, and states each dataset's verdict
in words next to its bar, so the chart can be read aloud without decoding a legend.

Source: v4_server/runs_hetero/20_results_20261123_130742.csv  (notebook 20, 5 seeds)
Run:    python3 make_slide8_figure.py
"""
import os
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
CSV = os.path.join(HERE, "v4_server", "runs_hetero", "20_results_20261123_130742.csv")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

NAVY, SKY, GREY, RED = "#0C2D59", "#00A3E0", "#B8BFC8", "#C0392B"
INK, INK2 = "#1A1A1A", "#5A6472"

LABEL = {"CA": "California Housing", "AD": "Adult", "JA": "Jannis",
         "HI": "Higgs Small", "YE": "YearPredictionMSD", "CO": "Covertype"}
SIZE = {"CA": "small", "AD": "small", "JA": "medium",
        "HI": "medium", "YE": "large", "CO": "large"}
HIB = {"CA": False, "AD": True, "JA": True, "HI": True, "YE": False, "CO": True}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.edgecolor": "#D4D8DD", "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
})


def gains(a="hetero_select", b="meanpool"):
    d = pd.read_csv(CSV)
    rows = []
    for k in LABEL:
        w = d[(d.key == k) & (d.arm.isin([a, b]))].pivot(
            index="seed", columns="arm", values="score")
        sign = 1.0 if HIB[k] else -1.0
        g = sign * (w[a] - w[b]) / w[b].abs() * 100
        p = stats.ttest_rel(w[a], w[b]).pvalue
        rows.append({"key": k, "mean": g.mean(), "seeds": g.values, "p": p,
                     "verdict": ("better" if p < 0.05 and g.mean() > 0 else
                                 "worse" if p < 0.05 and g.mean() < 0 else
                                 "no real difference")})
    return pd.DataFrame(rows)


def main():
    G = gains().sort_values("mean", ascending=False).reset_index(drop=True)
    colour = {"better": NAVY, "worse": RED, "no real difference": GREY}

    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    y = np.arange(len(G))

    for i, r in G.iterrows():
        c = colour[r["verdict"]]
        ax.barh(i, r["mean"], height=0.56, color=c, zorder=3)
        # individual seeds, so the spread is visible without a legend
        ax.plot(r["seeds"], [i] * len(r["seeds"]), "o", ms=3.4, color="#2B2B2B",
                alpha=0.55, zorder=5, clip_on=False)
        # verdict in words, in a reserved column clear of every bar and seed dot
        ax.text(3.1, i, f"{r['mean']:+.2f}%   {r['verdict']}   (p={r['p']:.3f})",
                va="center", ha="left", fontsize=10.5, zorder=6,
                color=c if r["verdict"] != "no real difference" else INK2,
                fontweight="bold" if r["verdict"] != "no real difference" else "normal")

    ax.set_yticks(y)
    ax.set_yticklabels([f"{LABEL[k]}\n{SIZE[k]}" for k in G.key], fontsize=10.5)
    ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=1.6, zorder=4)
    ax.set_xlim(-9.5, 11.5)
    ax.set_xticks([-8, -6, -4, -2, 0, 2])
    ax.set_xlabel("diverse experts + selection, compared with plain mean-pooling  (%)",
                  fontsize=11.5, labelpad=9)
    ax.grid(axis="x", color="#EDEFF2", lw=0.9, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)

    # no legend and no orientation key: every row states its own verdict in words
    ax.set_ylim(len(G) - 0.4, -0.6)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"hetero_select_by_size.{ext}"), bbox_inches="tight")
    print("wrote figures/hetero_select_by_size.pdf")

    # self-check: the figure must reproduce the numbers quoted on the slide
    exp = {"AD": 0.94, "JA": 0.42, "HI": -0.71, "CO": -8.15, "CA": 2.40, "YE": -0.02}
    ok = True
    for _, r in G.iterrows():
        d = abs(r["mean"] - exp[r["key"]])
        ok &= d < 0.02
        print(f"  [{'PASS' if d < 0.02 else 'FAIL'}] {r['key']}: {r['mean']:+.2f}% "
              f"(slide says {exp[r['key']]:+.2f}%)")
    assert ok, "figure does not reproduce the slide's numbers"


if __name__ == "__main__":
    main()
