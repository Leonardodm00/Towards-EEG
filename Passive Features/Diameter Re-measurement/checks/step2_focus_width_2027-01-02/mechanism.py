"""Why the near fit fails with one blur in focus for all nodes: the numbers and the figure why_the_fit_fails.png (2027-01-02).

    python3 mechanism.py SURVEY NODES.csv FITS.json      (SURVEY: <id>/calibration/scans_<id>.json; FITS.json: written by "focus_width.py fits")

Prints (1) for every near candidate with a scan, in the list of nodes or not: the width by distance from the sharpest plane, the blur in focus that
makes Allen's diameter right, its correlation with the node's depth, and the blur 0.28 um away that the widths' growth shows; (2) for the nodes of
"fits": where the kernel that the fit returns reaches the blur that the sharpest plane needs, beside the shift the fit gave the twins' axes.
Standalone check, not pipeline code. Pure ASCII.
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.stats as st
from scipy.optimize import brentq
from allen_diameter.analysis import step2_render, step2_twins as T
from allen_diameter.config import default_config
from allen_diameter.loading import step2_io
from allen_diameter.model import kernel

PER_D, HELD, K = 0.362, 0.080, np.array([0.28, 0.56, 0.84])        # a twin's width in focus over its diameter (focus_width.py); um; um
EXAMPLE = (571624532, 19937)
survey, listed, fits = sys.argv[1], step2_io.read_chosen_nodes(sys.argv[2]), json.load(open(sys.argv[3]))
cfg, near = default_config(), []
for s in sorted(os.listdir(survey)):
    cell = step2_io.load_cell(int(s), os.path.join(survey, s, "calibration", "scans_%s.json" % s))
    for t in T.build_twins(int(s), cell.scans, cell.nodes, sorted({c.node_id for c in cell.scans})):
        if t.set == "near":
            w, j = np.sqrt(np.asarray(t.omega_um2, float)), np.abs(np.asarray(t.ks) - t.k_star)
            by = [np.sqrt(np.nanmean(w[j == m] ** 2)) if np.isfinite(w[j == m]).any() else np.nan for m in range(4)]
            near.append(dict(key=(int(s), t.node_id), d=t.d_um, z=t.z_sub_um, off=np.asarray(t.ks) - t.k_star, by=by))


def sigma(table, x):
    r = step2_render.trial_renderer(cfg.renderer, float(table[0]), tuple(float(v) for v in table[1:]), None, cfg.step2, "near")
    return kernel.sigma_r(np.atleast_1d(np.asarray(x, float)), r)


def read_off(rs):
    """(the kernel table of 0.080 um in focus plus the median growth of the squared width, the blur each node needs in focus); finite widths in focus only"""
    w = np.array([r["by"] for r in rs])
    d = np.array([r["d"] for r in rs])
    need = np.sqrt(np.maximum(w[:, 0] ** 2 - (PER_D * d) ** 2 + HELD ** 2, 0.0))
    return np.r_[HELD, np.sqrt(HELD ** 2 + np.nanmedian(w[:, 1:] ** 2 - w[:, :1] ** 2, axis=0))], need


near = [r for r in near if np.isfinite(r["by"][0])]
inside = [r for r in near if r["key"][1] in listed.get(r["key"][0], ())]
for name, rs in (("every near candidate", near), ("those of the list", inside), ("those not in the list", [r for r in near if r not in inside])):
    table, need = read_off(rs)
    rho = st.spearmanr([r["z"] for r in rs], need)
    print("%-22s %3d nodes of %2d cells: widths at 0, 0.28, 0.56, 0.84 um %s um (medians); blur needed in focus, 5/50/95 %%: %s um, above 0.080 in %.0f %%; with depth rho %.2f (p %.0e); kernel read off the planes %s um" % (
        name, len(rs), len({r["key"][0] for r in rs}), np.round(np.nanmedian([r["by"] for r in rs], axis=0), 3), np.round(np.percentile(need, [5, 50, 95]), 3), 100 * np.mean(need > HELD), rho[0], rho[1], np.round(table[1:], 3)))
fit = [f for f in fits["fits"] if (f["fit"], f["weights"]) == ("agreed", "inverse_variance")][0]
same = [r for r in near if r["key"] in {(n[0], n[1]) for n in fits["nodes"]}]
table, need = read_off(same)
agreed, level, shift = np.r_[HELD, fit["theta_um"]], float(np.median(need)), np.abs(fit["dz_um"])


def reaches(t):
    return brentq(lambda d: float(sigma(t, d)[0]) - level, 1e-3, K[-1] - 1e-3)
print("the %d nodes of the fit: blur needed in focus %.3f um (median); the kernel the fit returns %s reaches it %.3f um from focus, the one read off their planes %s at %.3f um; the fit moved the axes by %.3f um (median)" % (
    len(same), level, np.round(agreed[1:], 3), reaches(agreed), np.round(table[1:], 3), reaches(table), np.median(shift)))
i = [(n[0], n[1]) for n in fits["nodes"]].index(EXAMPLE)
real, twin, off = np.array(fits["real_width_um"][i]), np.array(fits["start_width_um"][i]), [r for r in near if r["key"] == EXAMPLE][0]["off"]
k0 = list(off).index(0)
print("node %d of cell %d, Allen's diameter %.3f um: width in focus %.3f um, its twin's %.3f; blur needed in focus %.3f um" % (EXAMPLE[1], EXAMPLE[0], fits["nodes"][i][2], real[k0], twin[k0], np.sqrt(real[k0] ** 2 - twin[k0] ** 2 + HELD ** 2)))

INK, ORANGE, GREY, MU = "#222222", "#C4501B", "#6B6B6B", "($\\mu$m)"
plt.rcParams.update({"font.size": 11, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.frameon": False, "legend.fontsize": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.titlelocation": "left"})
fig, (a, b) = plt.subplots(1, 2, figsize=(9.8, 4.5))
a.plot(off * 0.28, real, "o", ms=7, color=INK, zorder=4, label="measured on the real dendrite")
a.plot(off * 0.28, twin, "-s", ms=5.5, lw=1.8, color=ORANGE, label="measured on its twin")
a.annotate("%.2f" % real[k0], (0, real[k0]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=10, color=INK)
a.annotate("%.2f" % twin[k0], (0, twin[k0]), xytext=(0, -17), textcoords="offset points", ha="center", fontsize=10, color=ORANGE)
a.set(xlim=(-0.92, 0.92), ylim=(0, 0.86), xticks=off * 0.28, xlabel="distance of the plane from the sharpest one " + MU, ylabel="width of the dark profile " + MU,
      title="In the sharpest plane the real dendrite\nlooks wider than its twin (node %d)" % EXAMPLE[1])
a.legend(loc="upper center")
x, at = np.linspace(0, 0.84, 300), reaches(agreed)
b.axhline(level, color=GREY, lw=1.2, ls=":")
b.text(0.885, level - 0.014, "blur needed\nin focus: %.2f" % level, ha="right", va="top", fontsize=10, color=GREY)
b.plot(x, sigma(table, x), "--", color=INK, lw=1.8)
b.plot(K, table[1:], "o", ms=6.5, color=INK, label="kernel read off the planes' widths")
b.plot(x, sigma(agreed, x), "-", color=ORANGE, lw=2.0)
b.errorbar(K, agreed[1:], yerr=fit["se_um"], fmt="s", ms=6.5, color=ORANGE, mec="white", mew=0.7, elinewidth=1.4, capsize=3, zorder=4, label="kernel that the fit returns")
b.plot([0], [HELD], "D", ms=7, color=GREY, zorder=5, clip_on=False, label="held at 0.080 in focus")
b.plot([at, at], [0, level], "-", color=ORANGE, lw=1.2)
b.annotate("the twins sit here: %.2f" % at, (at, 0.035), xytext=(7, 0), textcoords="offset points", ha="left", va="center", fontsize=10, color=ORANGE)
b.set(xlim=(0, 0.9), ylim=(0, 0.72), xticks=np.r_[0, K], xlabel="distance of the tube's axis from the plane " + MU, ylabel="width of the blur $\\sigma_\\mathrm{r}$ " + MU,
      title="The fit gets that width by moving the twins\nout of focus and bending the kernel up")
b.legend(loc="upper left")
fig.tight_layout(w_pad=2.5)
fig.savefig(os.path.join(HERE, "why_the_fit_fails.png"), dpi=200)
