"""Shared plot style, copied from the TabPFN-3.5 paper's figure language.

Palette sampled directly from their rendered figures
(`Related Work Research Papers/TabPFN 3.5 figures and content/figures/`), so the
hex values here are theirs, not a guess:

    beyondarena-tfm-splits-per-method...pdf  ->  series colours
    architecture/cell-encoding-flow.pdf      ->  box fills and borders

Their text face is Saans, which is proprietary; Lato is the closest humanist sans
installed here and is what every figure in this folder uses.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---- series colours (from beyondarena-tfm-splits-per-method) ----------------
NAVY = "#101075"
PERI = "#58589E"
LAV = "#9393C1"
ROSE = "#B6698D"
ROSE_D = "#8E526E"
YELLOW = "#FFD400"
GREY = "#646464"

# ---- ink and furniture (from the same figures) ------------------------------
INK = "#101010"
INK2 = "#454545"
MUTED = "#747474"
RULE = "#CACACA"
GRID = "#D1D1D1"

# ---- box fills (from cell-encoding-flow) ------------------------------------
FILL_NEUTRAL = "#F4F4F4"
FILL_NAVY = "#E7E7F1"
FILL_PURPLE = "#EEEBF2"
FILL_ROSE = "#F5EAEF"
FILL_YELLOW = "#FFF3B8"
PURPLE = "#3F2670"

FONT = "Lato"


def use():
    plt.rcParams.update({
        "font.family": FONT,
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": RULE,
        "axes.linewidth": 0.9,
        "axes.labelsize": 11.5,
        "axes.titlesize": 12.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
        "legend.frameon": False,
        "legend.fontsize": 10.5,
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "mathtext.fontset": "custom",
        "mathtext.rm": FONT,
        "mathtext.it": f"{FONT}:italic",
        "mathtext.bf": f"{FONT}:bold",
        "mathtext.cal": f"{FONT}:italic",
        "mathtext.sf": FONT,
        "mathtext.tt": "DejaVu Sans Mono",
        "axes.unicode_minus": False,
    })


def dotted_grid(ax, axis="y"):
    """Their grid: dotted, light, always behind the marks."""
    ax.grid(axis=axis, color=GRID, lw=0.8, ls=(0, (1, 2.6)), zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def legend_above(ax, handles=None, labels=None, ncol=4, y=1.02, x=0.0):
    """Frameless legend sitting above the axes, left-aligned, like theirs."""
    kw = dict(loc="lower left", bbox_to_anchor=(x, y), ncol=ncol,
              frameon=False, handlelength=1.1, handleheight=1.1,
              columnspacing=1.6, handletextpad=0.6, borderpad=0.0)
    return ax.legend(handles, labels, **kw) if handles else ax.legend(**kw)


def title_block(ax, title, subtitle=None, x=0.0, y=1.13, size=13):
    """Their headings: title on top, a smaller grey subtitle a fixed gap below.

    The gap is in points, not axes fraction, so a short axes does not stretch it.
    """
    t = ax.annotate(title, xy=(x, y), xycoords="axes fraction",
                    fontsize=size, fontweight="bold", color=INK,
                    va="bottom", ha="left")
    if subtitle:
        ax.annotate(subtitle, xy=(x, y), xycoords="axes fraction",
                    xytext=(0, -4), textcoords="offset points",
                    fontsize=size - 2.5, color=MUTED, va="top", ha="left")
    return t


def save(fig, stem, outdir):
    import os
    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"{stem}.{ext}"), bbox_inches="tight",
                    facecolor="white")
    print(f"  wrote {stem}.pdf / .png")
