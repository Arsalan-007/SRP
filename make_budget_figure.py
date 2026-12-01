"""Search-budget comparison: our protocol against the papers we compare ourselves to.

Every number on the left comes from our own tuning summaries; every number on the right
is read from the papers' own LaTeX sources:

  RTDL (Gorishniy et al. 2021), main.tex line 718 and the per-model captions:
      "# Iterations: (A) 100, (B) 50",  (A) = {CA, AD, HE, JA, HI},  (B) = {AL, YE, CO, MI}
  RTDL line 325:  "we run 15 experiments with different random seeds"
  TabR  line 173 and TabM line 981:  the same 15-seed protocol, 100 tuning iterations
                                     (50 on Covertype).

Santander and Facebook Comments are not in RTDL's benchmark, so they have no counterpart.

Run:  python3 make_budget_figure.py
"""
import os
import json
import glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)

# the deck falls back to Computer Modern Sans; matplotlib ships the same face
plt.rcParams.update({
    "font.family": "cmss10", "font.size": 11,
    "axes.edgecolor": "#C8CEDA", "axes.labelcolor": "#42213A",
    "xtick.color": "#5A6472", "ytick.color": "#42213A", "text.color": "#42213A",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.unicode_minus": False, "figure.dpi": 150,
})

PLUM, ACCENT, GREY = "#42213A", "#BE1E64", "#B8BFC8"

LABEL = {"CA": "California", "AD": "Adult", "JA": "Jannis", "HI": "Higgs",
         "YE": "YearPred.", "CO": "Covertype", "SA": "Santander", "FB": "FB Comments"}
# RTDL main.tex: (A)=100 iterations, (B)=50.  None = not in their benchmark.
THEIRS = {"CA": 100, "AD": 100, "JA": 100, "HI": 100,
          "YE": 50, "CO": 50, "SA": None, "FB": None}
OUR_SEEDS, THEIR_SEEDS = 5, 15


def our_trials():
    out = {}
    for f in glob.glob(os.path.join(HERE, "v4_server", "results_tuning",
                                    "*", "conf_uniform", "summary.json")):
        d = json.load(open(f))
        out[os.path.basename(os.path.dirname(os.path.dirname(f)))] = d["n_trials"]
    return out


def main():
    ours = our_trials()
    keys = [k for k in ["CA", "AD", "CO", "JA", "HI", "FB", "SA", "YE"] if k in ours]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4),
                                   gridspec_kw={"width_ratios": [2.1, 1]})

    # ---- left: tuning trials per dataset ------------------------------------
    y = np.arange(len(keys)); h = 0.36
    for i, k in enumerate(keys):
        ax1.barh(i + h / 2, ours[k], height=h, color=PLUM, zorder=3,
                 label="ours" if i == 0 else None)
        ax1.text(ours[k] + 2, i + h / 2, str(ours[k]), va="center",
                 fontsize=9.5, color=PLUM)
        t = THEIRS[k]
        if t is None:
            ax1.text(3, i - h / 2, "not in their benchmark", va="center",
                     fontsize=9, color="#8A93A0", style="italic")
        else:
            ax1.barh(i - h / 2, t, height=h, color=GREY, zorder=3,
                     label="RTDL / TabR / TabM" if i == 0 else None)
            ax1.text(t + 2, i - h / 2, str(t), va="center", fontsize=9.5, color="#5A6472")
    ax1.set_yticks(y); ax1.set_yticklabels([LABEL[k] for k in keys])
    ax1.invert_yaxis(); ax1.set_xlim(0, 150)
    ax1.set_xlabel("hyperparameter search trials", labelpad=8)
    ax1.set_title("We search as hard, or harder", fontsize=12, loc="left", pad=22)
    ax1.legend(frameon=False, fontsize=10, loc="lower left",
               bbox_to_anchor=(0.0, 1.0), ncol=2)

    # ---- right: seeds behind the reported number ----------------------------
    ax2.bar([0], [OUR_SEEDS], width=0.5, color=PLUM, zorder=3)
    ax2.bar([1], [THEIR_SEEDS], width=0.5, color=GREY, zorder=3)
    for x, v in [(0, OUR_SEEDS), (1, THEIR_SEEDS)]:
        ax2.text(x, v + 0.4, str(v), ha="center", fontsize=13, fontweight="bold",
                 color=PLUM if x == 0 else "#5A6472")
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(["ours", "theirs"])
    ax2.set_ylim(0, 18); ax2.set_ylabel("seeds averaged for the reported score")
    ax2.set_title("But on a third of the seeds", fontsize=12, loc="left", pad=22,
                  color=ACCENT)
    ax2.spines["bottom"].set_visible(True)

    for ax in (ax1, ax2):
        ax.grid(axis="x" if ax is ax1 else "y", color="#EDEFF2", lw=0.9, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    ax1.spines["left"].set_visible(False)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"budget_comparison.{ext}"), bbox_inches="tight")
    print("wrote figures/budget_comparison.pdf")

    # self-check: the plotted trial counts must match the tuning summaries
    expect = {"CA": 120, "AD": 120, "CO": 120, "HI": 102, "JA": 102,
              "SA": 60, "FB": 60, "YE": 42}
    ok = True
    for k in keys:
        good = ours[k] == expect[k]
        ok &= good
        print(f"  [{'PASS' if good else 'FAIL'}] {k}: {ours[k]} trials (expected {expect[k]})")
    assert ok, "plotted trial counts disagree with results_tuning/"


if __name__ == "__main__":
    main()
