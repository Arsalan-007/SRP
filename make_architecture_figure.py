"""Architecture diagram for slide 3 of the final presentation.

Corrects four things the hand-drawn version got wrong against the code:
  * depth is 1, not 2            (weak_learners.default_ens)
  * activation is GELU, not ReLU (default_ens)
  * feature bagging keeps 70% of columns, with coverage guaranteed
  * the per-column PLR embedding was missing entirely

and reframes the combiner panel: the three rules are what this talk COMPARES,
not three interchangeable options.

Run:  python3 make_architecture_figure.py
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG, exist_ok=True)

NAVY, SKY = "#0C2D59", "#00A3E0"
GREY, GREEN, LILAC = "#F0F2F5", "#D8F5E3", "#EDE7F6"
EDGE, INK, INK2 = "#C8CEDA", "#12263F", "#5A6472"

plt.rcParams.update({"font.family": "DejaVu Sans"})

fig, ax = plt.subplots(figsize=(16, 9))
ax.set_xlim(0, 164); ax.set_ylim(0, 90); ax.axis("off")


def box(x, y, w, h, fc=GREY, ec=EDGE, lw=1.3, r=1.6, z=2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, zorder=z))


def txt(x, y, s, size=11, w="normal", c=INK, ha="center", va="center", z=5, style="normal"):
    ax.text(x, y, s, fontsize=size, fontweight=w, color=c, ha=ha, va=va,
            zorder=z, style=style)


def arrow(x1, y, x2, c=NAVY):
    ax.add_patch(FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>", mutation_scale=18,
                                 lw=2.0, color=c, zorder=6))


# ---------------------------------------------------------------- title
box(30, 82, 100, 7, fc=NAVY, ec=NAVY, r=2)
txt(80, 85.5, "Bagged Expert Ensembles (BEE)", size=19, w="bold", c="white")

# ---------------------------------------------------------------- 1 input
box(2, 40, 21, 34)
txt(12.5, 71, "Tabular Input", size=13, w="bold", c=NAVY)
box(5, 55, 15, 11, fc="white")
for i in range(4):
    ax.plot([5, 20], [55 + i * 3.6, 55 + i * 3.6], color=EDGE, lw=0.9, zorder=4)
for i in range(4):
    ax.plot([5 + i * 3.75, 5 + i * 3.75], [55, 66], color=EDGE, lw=0.9, zorder=4)
txt(12.5, 50, r"$x \in \mathbb{R}^{\,n \times d}$", size=13)
txt(12.5, 45, "numerical and\ncategorical columns", size=9.5, c=INK2)
arrow(23.5, 57, 27.5)

# ---------------------------------------------------------------- 2 embedding
box(28, 40, 22, 34, fc="#E8F4FB")
txt(39, 71, "PLR Embedding", size=13, w="bold", c=NAVY)
txt(39, 66.5, "every column separately", size=9.5, c=INK2)
for i, lab in enumerate(["column 1", "column 2", "column d"]):
    yy = 59 - i * 6.5
    box(31, yy, 16, 4.6, fc="white")
    txt(39, yy + 2.3, lab, size=9.5)
txt(39, 43.5, "sin/cos features, then a\nsmall linear layer", size=9, c=INK2, style="italic")
arrow(50.5, 57, 54.5)

# ---------------------------------------------------------------- 3 bagging
box(55, 40, 23, 34, fc=GREY)
txt(66.5, 71, "Feature Bagging", size=13, w="bold", c=NAVY)
txt(66.5, 66, "each expert sees a\nrandom 70% of columns", size=9, c=INK2)
for i, (lab, fc) in enumerate([(r"$S_1$", "#DCEBF7"), (r"$S_2$", GREEN), (r"$S_{16}$", LILAC)]):
    yy = 55 - i * 6.0
    box(58, yy, 18, 4.4, fc=fc)
    txt(67, yy + 2.2, lab + r"$\;\subset\;\{1,\dots,d\}$", size=10)
txt(66.5, 42.5, "no column is ever dropped", size=9, c=INK2, style="italic")
arrow(78.5, 57, 82.5)

# ---------------------------------------------------------------- 4 experts
ax.add_patch(FancyBboxPatch((83, 40), 36, 34, boxstyle="round,pad=0,rounding_size=1.6",
                            fc="white", ec=NAVY, lw=1.4, ls="--", zorder=2))
txt(101, 71, "16 MLP Experts", size=13, w="bold", c=NAVY)
for i, lab in enumerate([r"MLP$_1$", r"MLP$_2$", r"MLP$_{16}$"]):
    yy = 57 - i * 6.6
    box(86, yy, 11, 4.8, fc="#DCEBF7")
    txt(91.5, yy + 2.4, lab, size=10.5, w="bold", c=NAVY)
    box(99, yy, 7.5, 4.8, fc="white"); txt(102.7, yy + 2.4, "Linear", size=9)
    box(107, yy, 5.5, 4.8, fc="white"); txt(109.7, yy + 2.4, "GELU", size=9)
    box(113, yy, 4.5, 4.8, fc=LILAC)
    txt(115.2, yy + 2.4, r"$\hat{y}_{%s}$" % ("1" if i == 0 else "2" if i == 1 else "16"), size=10)
txt(91.5, 49.5, r"$\vdots$", size=13)
txt(101, 42.6, "depth 1, hidden 16, embedding dim 32", size=9, c=INK2, style="italic")
arrow(119.5, 57, 123.5)

# ---------------------------------------------------------------- 5 combiner
box(124, 36, 24, 38, fc="white", ec=NAVY, lw=1.6)
txt(136, 71, "Combining Them", size=13, w="bold", c=NAVY)
txt(136, 67, "what this talk compares", size=9.5, c=INK2, style="italic")
combiners = [
    ("Simple average", r"$\hat{y}=\frac{1}{16}\sum_i \hat{y}_i$", "#DCEBF7"),
    ("Learned weights", r"$\hat{y}=\sum_i \alpha_i\,\hat{y}_i$", GREEN),
    ("Greedy selection", r"$\hat{y}=\frac{1}{|S|}\sum_{i \in S} \hat{y}_i$", LILAC),
]
for i, (name, formula, fc) in enumerate(combiners):
    yy = 56 - i * 9.5
    box(126, yy, 20, 8, fc=fc)
    txt(136, yy + 5.5, name, size=10.5, w="bold")
    txt(136, yy + 2.3, formula, size=10)
arrow(148.5, 55, 152.5)

# ---------------------------------------------------------------- 6 output
box(151, 47, 11, 16, fc="#DCEBF7", ec=NAVY, lw=1.5)
txt(156.5, 59, "Final\nprediction", size=9.8, w="bold", c=NAVY)
txt(156.5, 51.5, r"$\hat{y}$", size=15, w="bold")

# ---------------------------------------------------------------- bottom panels
box(2, 4, 48, 29, fc=GREY)
txt(6, 29, "Starting point, before tuning", size=12, w="bold", c=NAVY, ha="left")
for i, s in enumerate(["16 experts, depth 1, hidden 16",
                       "embedding dimension 32",
                       "70% of columns per expert",
                       "PLR embedding, $\\sigma = 0.1$ everywhere"]):
    ax.plot([6.5], [24 - i * 4.6], marker="s", ms=4, color=NAVY, zorder=5)
    txt(9, 24 - i * 4.6, s, size=10, ha="left")

box(54, 4, 50, 29, fc=GREY)
txt(58, 29, "What we changed, one at a time", size=12, w="bold", c=NAVY, ha="left")
for i, s in enumerate(["learned weights, four kinds",
                       "heterogeneous experts (TabPack)",
                       "greedy selection on held-out data",
                       "per-dataset tuning, then seed averaging"]):
    ax.plot([58.5], [24 - i * 4.6], marker="s", ms=4, color=NAVY, zorder=5)
    txt(61, 24 - i * 4.6, s, size=10, ha="left")

box(108, 4, 54, 29, fc=GREEN)
txt(112, 29, "The question", size=12, w="bold", c=NAVY, ha="left")
txt(112, 19, "Averaging the experts is the simplest\n"
             "way to combine them.\n\nIs it the best one?",
    size=11.5, ha="left", va="center")

fig.savefig(os.path.join(FIG, "architecture_bee.pdf"), bbox_inches="tight", dpi=200)
fig.savefig(os.path.join(FIG, "architecture_bee.png"), bbox_inches="tight", dpi=150)
print("wrote figures/architecture_bee.pdf")
