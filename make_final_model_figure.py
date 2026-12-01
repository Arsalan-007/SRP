"""Rebuild the final-model figure for the presentation.

The notebook's own version put a legend in the lower right, where it lands on California
Housing's bars, and used three series that need the legend to decode. This version drops
the legend: each dataset gets one bar for the thing we are proposing, and the two
ingredients are shown as small markers on the same row, labelled once at the top.

Source: v4_server/runs_28/28_results_20261130_144258_2176971.csv  (notebook 28, 5 seeds)
Run:    python3 make_final_model_figure.py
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
CSV = sorted(glob.glob(os.path.join(HERE, "v4_server", "runs_28", "28_results_*.csv")))[-1]
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

NAVY, SKY, GREY = "#0C2D59", "#00A3E0", "#AAB2BD"
INK, INK2 = "#1A1A1A", "#5A6472"

LABEL = {"CA": "California Housing", "FB": "FB Comments", "YE": "YearPredictionMSD",
         "HI": "Higgs Small", "CO": "Covertype", "JA": "Jannis",
         "AD": "Adult", "SA": "Santander"}
HIB = {"CA": False, "AD": True, "HI": True, "JA": True,
       "YE": False, "FB": False, "SA": True, "CO": True}

POSTER = os.environ.get("POSTER") == "1"
plt.rcParams.update({
    "font.family": "Nimbus Sans" if POSTER else "DejaVu Sans",
    "font.size": 15 if POSTER else 11,
    "axes.edgecolor": "#D4D8DD", "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
})


def gain(d, k, a, b="tuned"):
    w = d[(d.key == k) & (d.arm.isin([a, b]))].pivot(
        index="seed", columns="arm", values="test")
    sign = 1.0 if HIB[k] else -1.0
    g = sign * (w[a] - w[b]) / w[b].abs() * 100
    p = stats.ttest_rel(w[a], w[b]).pvalue if np.ptp(w[a] - w[b]) > 0 else np.nan
    return g.mean(), p


def main():
    d = pd.read_csv(CSV)
    rows = []
    for k in LABEL:
        gb, pb = gain(d, k, "tuned_sigma_x3")
        ge, _ = gain(d, k, "tuned_x3")
        gs, _ = gain(d, k, "tuned_sigma")
        rows.append({"key": k, "both": gb, "p": pb, "ens": ge, "sig": gs})
    G = pd.DataFrame(rows).sort_values("both", ascending=False).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(9.6, 5.6) if POSTER else (9.6, 4.8))
    for i, r in G.iterrows():
        sig = r["p"] < 0.05
        ax.barh(i, r["both"], height=0.58, color=NAVY if sig else GREY, zorder=3)
        # the two ingredients, as markers on the same row - no legend needed, see note below
        ax.plot(r["ens"], i, "o", ms=7, mfc=SKY, mec="white", mew=1.4, zorder=5)
        ax.plot(r["sig"], i, "D", ms=5.5, mfc="#FFFFFF", mec=INK2, mew=1.4, zorder=5)
        xlab = max(r["both"], r["ens"], r["sig"], 0) + 0.18   # clear of bar AND markers
        ax.text(xlab, i, f"{r['both']:+.2f}%" + ("*" if sig else ""),
                va="center", ha="left", fontsize=14 if POSTER else 10.5,
                fontweight="bold" if sig else "normal",
                color=NAVY if sig else INK2)

    ax.set_yticks(range(len(G)))
    ax.set_yticklabels([LABEL[k] for k in G.key], fontsize=15 if POSTER else 11)
    ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=1.6, zorder=4)
    ax.set_xlim(-0.9, 8.4)
    ax.set_xlabel("improvement over the single tuned model  (%)", fontsize=15 if POSTER else 11.5, labelpad=10)
    ax.grid(axis="x", color="#EDEFF2", lw=0.9, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(len(G) - 0.4, -1.15)

    # inline key, on its own row above the bars so it cannot sit on any data
    ax.barh(-0.85, 0.42, height=0.3, color=NAVY, zorder=3)
    ax.text(0.52, -0.85, "both  (* = p < 0.05)", va="center", fontsize=13 if POSTER else 9.5, color=INK2)
    ax.plot(2.55, -0.85, "o", ms=7, mfc=SKY, mec="white", mew=1.4, zorder=5)
    ax.text(2.72, -0.85, "ensemble alone", va="center", fontsize=13 if POSTER else 9.5, color=INK2)
    ax.plot(4.75, -0.85, "D", ms=5.5, mfc="#FFFFFF", mec=INK2, mew=1.4, zorder=5)
    ax.text(4.92, -0.85, "swept $\\sigma$ alone", va="center", fontsize=13 if POSTER else 9.5, color=INK2)

    fig.tight_layout()
    stem = "final_model_poster" if POSTER else "final_model"
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{stem}.{ext}"), bbox_inches="tight")
    print(f"wrote figures/{stem}.pdf")

    # self-check against the verdict the notebook printed
    exp = {"CA": 4.840, "AD": 0.213, "HI": 0.577, "JA": 0.342,
           "YE": 1.791, "FB": 6.636, "SA": 0.089, "CO": 0.504}
    ok = True
    for _, r in G.iterrows():
        diff = abs(r["both"] - exp[r["key"]])
        ok &= diff < 0.01
        print(f"  [{'PASS' if diff < 0.01 else 'FAIL'}] {r['key']}: {r['both']:+.3f}% "
              f"(notebook says {exp[r['key']]:+.3f}%)")
    assert ok, "figure does not reproduce the notebook's verdict"


if __name__ == "__main__":
    main()
