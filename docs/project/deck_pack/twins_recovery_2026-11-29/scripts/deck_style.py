"""Shared style of the twins' deck figures: colour roles, typography, sizes, savers.

Colours follow the dataviz reference palette (light surface). Each campaign keeps one colour in every
figure; comparison charts show the reference run (tw5, blue) against ONE test run, a pairing checked
with the dataviz validator (validate_palette.js --pairs all: every pair with blue passes). The four
campaign colours together do not pass the all-pairs check, so a chart that shows all four puts them in
separate panels with direct labels.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

PALETTE = dict(
    ink="#191919",          # primary text
    ink2="#666666",         # secondary text, ticks, legends
    grid="#e7e7e7",         # gridlines
    axis="#c2c2c2",         # baselines and axes
    band="#f0f0f0",         # tolerance bands, neutral fills
    surface="#ffffff",
    tw5="#257de0",          # reference: five parameters, right model, right morphology   (slot 1, blue)
    tw6="#f47230",          # six parameters                                              (slot 2, orange)
    tw8="#00b894",          # unmodelled shift of the activation curve                    (slot 3, aqua)
    tw7="#ee7fac",          # wrong diameters                                             (slot 5, magenta)
    tw5_light="#cce3fd", tw6_light="#fde3d6", tw8_light="#ccf1e9", tw7_light="#fbe5ee",
    tw5_dark="#1757ac", tw6_dark="#b4501c", tw8_dark="#00806a", tw7_dark="#b8467a",
    seq=["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)

CAMPAIGN_LABEL = dict(
    tw5="Reference test: right model, right shape",
    tw6="Six-parameter fit",
    tw8="Hidden shift of the h-current",
    tw7="Wrong dendrite thickness",
)
CAMPAIGN_SHORT = dict(tw5="Reference", tw6="Six parameters", tw8="Hidden shift", tw7="Wrong thickness")

PARAM_LABEL = {"Cm": r"$C_m$", "Rm": r"$R_m$", "Ra": r"$R_a$", "gbar": r"$\bar g_h$", "kappa_tau": r"$\kappa_\tau$",
               "dv_h": r"$\Delta v_h$"}
PARAM_PLAIN = {"Cm": "membrane\ncapacitance", "Rm": "membrane\nresistance", "Ra": "axial\nresistance",
               "gbar": "h-channel\ndensity", "kappa_tau": "h-current\ntime scale", "dv_h": "h-curve\nshift"}
LOG_PARAMS = ("Cm", "Rm", "Ra", "gbar", "kappa_tau")

FIG_WIDE = (13.33, 6.2)     # a full-width chart on a 16:9 slide
FIG_HALF = (6.6, 6.2)       # half a slide
DPI = 240


def setup():
    """Global matplotlib settings: Inter if installed, thin marks, recessive axes, editable SVG text."""
    names = {f.name for f in font_manager.fontManager.ttflist}
    family = "Inter" if "Inter" in names else "DejaVu Sans"
    plt.rcParams.update({
        "font.family": family, "font.size": 14, "axes.titlesize": 15, "axes.labelsize": 14,
        "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12,
        "axes.edgecolor": PALETTE["axis"], "axes.labelcolor": PALETTE["ink"], "text.color": PALETTE["ink"],
        "xtick.color": PALETTE["ink2"], "ytick.color": PALETTE["ink2"], "axes.linewidth": 1.0,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "mathtext.fontset": "custom", "mathtext.rm": family, "mathtext.it": family + ":italic",
        "mathtext.bf": family + ":bold", "mathtext.cal": family, "mathtext.sf": family,
        "svg.fonttype": "none", "pdf.fonttype": 42,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "lines.solid_capstyle": "round",
    })
    return family


def grid_y(ax):
    ax.grid(axis="y", color=PALETTE["grid"], linewidth=1.0)
    ax.set_axisbelow(True)


def grid_xy(ax):
    ax.grid(axis="both", color=PALETTE["grid"], linewidth=1.0)
    ax.set_axisbelow(True)


def factor_axis(ax, lo, hi, ticks=(0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)):
    """A log y-axis of estimate/truth, labelled as factors ("x0.5", "x1", "x2")."""
    ax.set_yscale("log")
    ax.set_ylim(lo, hi)
    tk = [t for t in ticks if lo <= t <= hi]
    ax.set_yticks(tk)
    ax.set_yticklabels([("×%g" % t) for t in tk])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def save(fig, out_dir, name):
    """PNG (slide resolution) and SVG (editable text) of one figure."""
    fig.savefig(out_dir / (name + ".png"), dpi=DPI)
    fig.savefig(out_dir / (name + ".svg"))
    plt.close(fig)
    return name


def plain_log_ticks(axis, ticks):
    """Decimal labels (0.01, 0.1, 1, 10) on a log axis instead of powers of ten."""
    axis.set_ticks(ticks)
    axis.set_ticklabels([("%g" % t) for t in ticks])
    axis.set_minor_locator(matplotlib.ticker.NullLocator())


def spread(values, min_gap, log=True):
    """Label positions: the values moved apart just enough to keep min_gap between neighbours
    (in log10 units when log). Returns the positions in the input order."""
    import numpy as np
    v = np.log10(values) if log else np.asarray(values, float)
    order = np.argsort(v)
    pos = v[order].copy()
    for i in range(1, pos.size):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    shift = (pos - v[order]).mean()
    pos -= shift / 2
    out = np.empty_like(pos)
    out[order] = pos
    return 10 ** out if log else out
