"""The figure one_blur_in_focus.png of this folder: (a) the blur in focus that makes Allen's diameter right, node by node, against the node's depth in
its stack; (b) the kernels that the near fit gives back on simulated nodes that differ in focus as the real ones do.

    python3 figure.py DEPTH.csv            (the CSV that "focus_width.py depth" writes; output_simulated.txt is read from this folder)

Standalone check, not pipeline code. Pure ASCII.
"""
import csv, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st
from allen_diameter.analysis import step2_render
from allen_diameter.config import default_config
from allen_diameter.model import kernel

INK, ORANGE, BLUE = "#222222", "#C4501B", "#1F6FB4"
KNOTS, TRUE = np.array([0.0, 0.28, 0.56, 0.84]), np.array([0.080, 0.1536, 0.3924, 0.5620])        # um
plt.rcParams.update({"font.size": 11, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.titlelocation": "left"})
rows = list(csv.DictReader(open(sys.argv[1])))
z, excess = (np.array([float(r[k]) for r in rows]) for k in ("depth_um", "excess_um2"))
far = np.array([r["set"] == "far" for r in rows])
blur = np.sqrt(np.maximum(excess + TRUE[0] ** 2, 0.0))
block = open(os.path.join(HERE, "output_simulated.txt")).read().split("the same, and every plane")[1]


def line_of(name):
    m = re.search(r"    %s\s+mean error \[(.*?)\], spread \[(.*?)\]" % re.escape(name), block)
    return [np.array([float(v) for v in g.split()]) for g in m.groups()]


def sigma(table, x):
    cfg = default_config()
    return kernel.sigma_r(x, step2_render.trial_renderer(cfg.renderer, float(table[0]), tuple(float(v) for v in table[1:]), None, cfg.step2, "near"))


fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.4), gridspec_kw=dict(width_ratios=(1.12, 1.0)))
a.plot(z[~far], blur[~far], "o", ms=5, color=INK, alpha=0.75, mec="none", label="near node (%d)" % (~far).sum(), zorder=3)
a.plot(z[far], blur[far], "s", ms=5.5, mfc="white", mec=INK, mew=1.1, label="far node (%d)" % far.sum(), zorder=3)
trend, zz = st.theilslopes(excess, z), np.linspace(z.min(), z.max(), 100)
a.plot(zz, np.sqrt(trend[1] + trend[0] * zz + TRUE[0] ** 2), "-", color=INK, lw=1.8, label="trend over all nodes", zorder=2)
a.axhline(TRUE[0], color=ORANGE, lw=2.0, ls="--", zorder=1)
a.text(79, 0.07, "one value, held: 0.080", color=ORANGE, ha="right", va="top", fontsize=10)
a.set(xlim=(0, 80), ylim=(-0.015, 0.56), xlabel="depth of the node in the stack ($\\mu$m)", ylabel="blur in focus that fits the node ($\\mu$m)",
      title="The blur in focus is not one number:\nit varies between nodes and grows with depth")
x = np.linspace(0, KNOTS[-1], 200)
b.plot(x, sigma(TRUE, x), "--", color=INK, lw=1.8, label="true kernel", zorder=2)
for name, c, m, label, dx in (("agreed", ORANGE, "s", "fit as agreed: one value for all", 0.008), ("own, noise and scatter", BLUE, "o", "fit with each node's own value", -0.008)):
    error, spread = line_of(name)
    table = np.r_[TRUE[0], TRUE[1:] + error]
    b.plot(x, sigma(table, x), "-", color=c, lw=2.0, zorder=3)
    b.errorbar(KNOTS[1:] + dx, table[1:], yerr=spread, fmt=m, color=c, ms=6.5, mec="white", mew=0.7, elinewidth=1.4, capsize=3, label=label, zorder=4)
b.set(xlim=(0, 0.9), ylim=(0, 0.66), xticks=KNOTS, xlabel="distance from the plane in focus ($\\mu$m)", ylabel="width of the blur $\\sigma_\\mathrm{r}$ ($\\mu$m)",
      title="Simulated nodes that differ like yours:\none value for all bends the fitted kernel")
for ax in (a, b):
    ax.legend(loc="upper left", fontsize=10, handletextpad=0.5)
fig.tight_layout(w_pad=2.5)
fig.savefig(os.path.join(HERE, "one_blur_in_focus.png"), dpi=200)
