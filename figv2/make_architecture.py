"""The BEE architecture, drawn in the TabPFN-3.5 cell-encoding-flow style.

Top-to-bottom flow, a stage rail down the left, rounded boxes with a bold title over
grey detail lines, thin orthogonal arrows with small labels beside them, and the three
combining rules shown as the thing the project compares rather than as three
interchangeable options.

Every constant it states is checked against v4/weak_learners.default_ens() at the
bottom of this file.

Run:  python3 figv2/make_architecture.py
"""
import os
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import style as S
import data as D

S.use()
OUT = os.path.join(D.ROOT, "figures_v2")

K, DEPTH, HIDDEN, EDIM, FRAC, SEEDS = 16, 1, 16, 32, 0.7, 3

W_IN, H_IN = 10.6, 7.6
X0, X1, Y0, Y1 = -12.0, 101.0, -20.0, 113.0
fig, ax = plt.subplots(figsize=(W_IN, H_IN))
ax.set_xlim(X0, X1)
ax.set_ylim(Y0, Y1)
ax.axis("off")

PT_PER_Y = H_IN * 72 / (Y1 - Y0)          # ~4.8 pt per vertical unit
TITLE_PT, DET_PT = 11.5, 9.2
TITLE_H = TITLE_PT * 1.45 / PT_PER_Y      # line heights, in y units
DET_H = DET_PT * 1.42 / PT_PER_Y
PAD = 1.7


def box_height(n_details, dh=DET_H):
    return 2 * PAD + TITLE_H + n_details * dh


def box(cx, top, w, title, details=(), fc=S.FILL_NEUTRAL, ec=S.RULE, lw=1.1,
        tcolor=S.INK, tsize=TITLE_PT, dsize=DET_PT, dh_scale=1.0):
    """Draw a box whose height follows its number of detail lines. Returns its bottom.

    dh_scale > 1 buys headroom for a line of maths, whose summation limits sit lower
    than an ordinary descender.
    """
    dh = DET_H * dh_scale
    h = box_height(len(details), dh)
    ax.add_patch(FancyBboxPatch(
        (cx - w / 2, top - h), w, h,
        boxstyle="round,pad=0,rounding_size=1.3", fc=fc, ec=ec, lw=lw, zorder=2))
    y = top - PAD - TITLE_H / 2
    ax.text(cx, y, title, ha="center", va="center", fontsize=tsize,
            fontweight="bold", color=tcolor, zorder=5)
    y -= TITLE_H / 2
    for d in details:
        y -= dh
        ax.text(cx, y + dh / 2, d, ha="center", va="center", fontsize=dsize,
                color=S.INK2, zorder=5)
    return top - h


def down(x, y0, y1, color=S.MUTED, lw=1.2):
    ax.add_patch(FancyArrowPatch((x, y0), (x, y1), arrowstyle="-|>",
                                 mutation_scale=11, lw=lw, color=color,
                                 shrinkA=0, shrinkB=0, zorder=4))


def _spine(xs, y_src, y_mid, color):
    for x in xs:
        ax.plot([x, x], [y_src, y_mid], color=color, lw=1.2, zorder=3,
                solid_capstyle="butt")
    ax.plot([min(xs), max(xs)], [y_mid, y_mid], color=color, lw=1.2, zorder=3,
            solid_capstyle="round")


def fan_out(x_src, y_src, xs, y_dst, label=None, color=S.MUTED):
    y_mid = (y_src + y_dst) / 2
    _spine([x_src], y_src, y_mid, color)
    _spine(xs, y_mid, y_mid, color)
    ax.plot([min(xs), max(xs)], [y_mid, y_mid], color=color, lw=1.2, zorder=3)
    for x in xs:
        down(x, y_mid, y_dst, color=color)
    if label:
        ax.text(x_src + 2.2, (y_src + y_mid) / 2, label, ha="left", va="center",
                fontsize=8.8, color=S.MUTED, zorder=5)


def fan_in(xs, y_src, x_dst, y_dst, label=None, color=S.MUTED):
    y_mid = (y_src + y_dst) / 2
    _spine(xs, y_src, y_mid, color)
    ax.plot([min(xs + [x_dst]), max(xs + [x_dst])], [y_mid, y_mid], color=color,
            lw=1.2, zorder=3, solid_capstyle="round")
    down(x_dst, y_mid, y_dst, color=color)
    if label:
        ax.text(x_dst + 2.2, (y_mid + y_dst) / 2, label, ha="left", va="center",
                fontsize=8.8, color=S.MUTED, zorder=5)


def rail(y_bot, y_top, label):
    ax.plot([-9.0, -9.0], [y_bot, y_top], color=S.RULE, lw=1.3, zorder=1,
            solid_capstyle="round")
    ax.text(-10.8, (y_bot + y_top) / 2, label, rotation=90, ha="center",
            va="center", fontsize=8.2, color=S.MUTED, fontweight="bold", zorder=5)


# =====================================================================  flow
GAP = 7.0
top = 110.0

b = box(50, top, 46, "Tabular input",
        [r"$x \in \mathbb{R}^{\,n \times d}$,   numerical and categorical columns"])
down(50, b, b - GAP)

b = box(50, b - GAP, 58, "PLR embedding  —  every column on its own",
        [r"$\phi(x_j) = W\,[\sin(2\pi c\,x_j);\ \cos(2\pi c\,x_j)] + b$,"
         r"   $c \sim \mathcal{N}(0, \sigma^2)$",
         f"$\\sigma$ tuned per dataset;   embedding dimension $E$ = {EDIM}"],
        fc=S.FILL_NAVY, ec=S.NAVY)
down(50, b, b - GAP)

b = box(50, b - GAP, 58, "Feature bagging",
        [f"expert $i$ draws a random {FRAC:.0%} of the $d$ columns",
         "the draw is repaired until every column is covered"])

XS = [16, 50, 84]
exp_top = b - 11.0
fan_out(50, b, XS, exp_top,
        label=f"$K$ = {K} experts,  each on its own subset $S_i$")

for x, name in zip(XS, [r"MLP$_1$", r"MLP$_2$", r"MLP$_{%d}$" % K]):
    exp_bot = box(x, exp_top, 26, name,
                  ["Linear → GELU → Linear",
                   f"depth {DEPTH},  hidden width {HIDDEN}"],
                  fc=S.FILL_PURPLE, ec=S.PURPLE, tcolor=S.PURPLE, tsize=11)
for x in (33, 67):
    ax.text(x, (exp_top + exp_bot) / 2, r"$\cdots$", ha="center", va="center",
            fontsize=15, color=S.MUTED)

comb_top = exp_bot - 15.0
fan_in(XS, exp_bot, 50, comb_top,
       label="all $K$ outputs,  trained together end to end")
ax.text(3, comb_top + 1.4, "the three combining rules this project compares",
        ha="left", va="bottom", fontsize=9.3, color=S.MUTED, style="italic")

rules = [
    (16, "Simple average", [r"$\hat{y} = (1/K)\,\sum_i \hat{y}_i$",
                            "the baseline"], S.FILL_NEUTRAL, S.RULE, S.INK),
    (50, "Trainable weights", [r"$\hat{y} = \sum_i \alpha_i\,\hat{y}_i$",
                               "four variants tested"],
     S.FILL_NAVY, S.NAVY, S.NAVY),
    (84, "Greedy selection", [r"$\hat{y} = (1/|S|)\,\sum_{i \in S}\hat{y}_i$",
                              "chosen on held-out data"],
     S.FILL_ROSE, S.ROSE, S.ROSE_D),
]
for x, name, det, fc, ec, tc in rules:
    comb_bot = box(x, comb_top, 28, name, det, fc=fc, ec=ec, tcolor=tc, tsize=11,
                   dsize=9.6, dh_scale=1.45)

pred_top = comb_bot - 10.0
fan_in([16, 50, 84], comb_bot, 50, pred_top)
pred_bot = box(50, pred_top, 46, "Prediction",
               [r"$\hat{y}$,   averaged over " + f"{SEEDS} seeds in the final model"],
               fc=S.FILL_YELLOW, ec=S.YELLOW)

# =====================================================================  rails
rail(b - 1.5, 110.5, "E M B E D D I N G")
rail(exp_bot - 1.5, b - 3.5, "E X P E R T S")
rail(pred_bot, exp_bot - 3.5, "C O M B I N I N G")

S.save(fig, "architecture_bee", OUT)
plt.close(fig)

# ------------------------------------------------------------------ self-check
sys.path.insert(0, os.path.join(D.ROOT, "v4"))  # v4 modules import each other flat
from weak_learners import default_ens  # noqa: E402

cfg = default_ens()
checks = [("K experts", cfg["num_learners"], K),
          ("depth", cfg["depth"], DEPTH),
          ("hidden width", cfg["hidden_dim"], HIDDEN),
          ("embedding dim", cfg["embed_dim"], EDIM),
          ("feature_frac", cfg["feature_frac"], FRAC),
          ("activation is GELU", cfg["activation"], "gelu"),
          ("coverage guaranteed", cfg["ensure_coverage"], True)]
bad = 0
for label, got, want in checks:
    ok = got == want
    bad += not ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}: diagram says {want}, "
          f"default_ens() says {got}")
assert not bad, "the diagram disagrees with v4/weak_learners.default_ens()"
