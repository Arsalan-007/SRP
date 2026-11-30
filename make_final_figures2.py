"""Two new figures for the final presentation: the coupling result and the sigma result.

Numbers are hard-coded from the analyses of
  v4_server/runs_23/22mc_results_20261129_190207.csv      (coupling, notebook 22)
  v4_server/runs_23/23_results_20261130_003900_1134862.csv (sigma,    notebook 23)
so the figure can be regenerated without the CSVs. Self-check at the bottom re-derives
them from the CSVs when those files are present.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG, exist_ok=True)

NAVY, SKY, GREY, RED = "#0C2D59", "#00A3E0", "#AAB2BD", "#C0392B"
INK, INK2 = "#1A1A1A", "#5A6472"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11,
    "axes.edgecolor": "#D4D8DD", "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
})


def _finish(ax, xlabel, note):
    ax.axvline(0, color=INK, lw=1.4, zorder=4)
    ax.set_xlabel(xlabel, fontsize=11.5, labelpad=8)
    ax.grid(axis="x", color="#EDEFF2", lw=0.9, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.spines["left"].set_visible(False)
    if note:
        ax.text(0, -0.17, note, transform=ax.transAxes, fontsize=9.5,
                color=INK2, va="top")


# ---------------------------------------------------------------- figure 1
# Training the pack jointly (beta=1) vs independently (beta=0), same architecture.
# Positive = coupled training is better. Adult is the single loss.
def coupling():
    rows = [  # label,      beta=1 gain %, beta=0.5 gain %, beta=1 significant
        ("California",  11.73, 10.22, True),
        ("Jannis",       2.87,  2.90, True),
        ("YearPred.",    2.82,  1.50, True),
        ("Higgs",        2.50,  1.82, True),
        ("Adult",       -0.34, -0.18, True),
    ]
    fig, ax = plt.subplots(figsize=(9.0, 3.9))
    y = range(len(rows))
    h = 0.36
    for i, (lab, g1, ghalf, sig) in enumerate(rows):
        ax.barh(i + h / 2, g1, height=h, color=NAVY if g1 > 0 else RED,
                zorder=3, label="fully coupled  ($\\beta=1$)" if i == 0 else None)
        ax.barh(i - h / 2, ghalf, height=h, color=SKY if ghalf > 0 else "#E8A0A0",
                zorder=3, label="half coupled  ($\\beta=0.5$)" if i == 0 else None)
        # negative labels also sit to the RIGHT of zero, so they cannot collide
        # with the dataset name in the y-axis margin.
        ax.text(max(g1, 0) + 0.25, i + h / 2, f"{g1:+.1f}%", va="center", ha="left",
                fontsize=10.5, fontweight="bold", color=NAVY if g1 > 0 else RED)
        ax.text(max(ghalf, 0) + 0.25, i - h / 2, f"{ghalf:+.1f}%", va="center",
                ha="left", fontsize=9.5, color=INK2)
    ax.set_yticks(list(y))
    ax.set_yticklabels([r[0] for r in rows], fontsize=11.5)
    ax.invert_yaxis()
    ax.set_xlim(-1.2, 14.5)
    ax.legend(frameon=False, fontsize=10.5, loc="center right",
              bbox_to_anchor=(1.0, 0.62))
    _finish(ax, "improvement over training the same 16 experts independently  (%)", None)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"final_coupling.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/final_coupling.pdf")


# ---------------------------------------------------------------- figure 2
# Per-dataset sigma vs the single global sigma=0.1 the project had used throughout.
def sigma():
    rows = [  # label, gain % over fixed 0.1, chosen sigma, significant
        ("California",   2.594, "0.5",   True),
        ("Covertype",    0.592, "1.0",   True),
        ("Jannis",       0.581, "0.003", True),
        ("Adult",        0.547, "1.0",   True),
        ("YearPred.",    0.021, "0.03",  False),
        ("Santander",    0.013, "0.3",   False),
        ("Higgs",        0.0,   "0.1",   None),
        ("FB Comments",  0.0,   "0.1",   None),
    ]
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    for i, (lab, g, s, sig) in enumerate(rows):
        if sig is None:
            ax.plot([0], [i], marker="|", ms=16, mew=2.4, color=GREY, zorder=3)
            ax.text(0.09, i, "search chose the old default", va="center",
                    fontsize=10, color=INK2, style="italic")
        else:
            ax.barh(i, g, height=0.52, color=NAVY if sig else GREY, zorder=3)
            ax.text(g + 0.045, i, f"{g:+.2f}%", va="center", fontsize=10.5,
                    fontweight="bold" if sig else "normal",
                    color=NAVY if sig else INK2)
        ax.text(-0.09, i, f"$\\sigma={s}$", va="center", ha="right",
                fontsize=10, color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=11.5)
    ax.invert_yaxis()
    ax.set_xlim(-0.95, 3.25)
    _finish(ax, "improvement over the single global $\\sigma=0.1$  (%)", None)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"final_sigma.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/final_sigma.pdf")


def _selfcheck():
    """Re-derive the plotted numbers from the CSVs when they are present."""
    import glob
    import numpy as np
    import pandas as pd
    base = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "v4_server", "runs_23")
    ok = True
    f = glob.glob(os.path.join(base, "22mc_results_*.csv"))
    if f:
        d = pd.read_csv(sorted(f)[-1])
        w = d[(d.key == "CA") & (d.arm.isin(["joint_uniform", "hetero_uniform"]))] \
            .pivot(index="seed", columns="arm", values="score")
        got = -(w["joint_uniform"] - w["hetero_uniform"]) / w["hetero_uniform"].abs() * 100
        ok &= abs(got.mean() - 11.73) < 0.05
        print(f"  [{'PASS' if abs(got.mean()-11.73)<0.05 else 'FAIL'}] "
              f"coupling CA = {got.mean():+.2f}% (expected +11.73%)")
    f = glob.glob(os.path.join(base, "23_results_*.csv"))
    if f:
        d = pd.read_csv(sorted(f)[-1])
        w = d[(d.key == "CA") & (d.arm.isin(["periodic@0.5", "periodic@0.1"]))] \
            .pivot(index="seed", columns="arm", values="test")
        got = -(w["periodic@0.5"] - w["periodic@0.1"]) / w["periodic@0.1"].abs() * 100
        ok &= abs(got.mean() - 2.594) < 0.05
        print(f"  [{'PASS' if abs(got.mean()-2.594)<0.05 else 'FAIL'}] "
              f"sigma CA = {got.mean():+.3f}% (expected +2.594%)")
    return ok


if __name__ == "__main__":
    coupling()
    sigma()
    print("self-check:")
    _selfcheck()
