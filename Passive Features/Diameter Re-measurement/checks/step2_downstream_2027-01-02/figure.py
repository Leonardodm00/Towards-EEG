"""The figure of this folder: what a node of unknown diameter gets, when the blur in focus differs from node to node. Plotted from the saved fits (hidden_diameter.py
curves) and from simulated dendrites: python3 figure.py CURVES.json OUT.png. Pure ASCII.
"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
sys.path.insert(0, HERE)
import numpy as np
import matplotlib.pyplot as plt
import hidden_diameter as H

BLUE, ORANGE, INK, GREY = "#1F5FA8", "#C8641B", "#222222", "#6B6B6B"


def draw(curves):
    """Three panels: one node's fits; the rules on the sheet's near nodes; simulated dendrites with the blur fitted together with the diameter."""
    import contextlib, io
    with open(curves) as g:
        q = json.load(g)
    x = np.array(q["blurs"])
    with contextlib.redirect_stdout(io.StringIO()):
        by_rule, nodes = H.rules(curves)
    allen = np.array([r["allen_um"] for r in nodes])
    fig = plt.figure(figsize=(10.2, 4.0), layout="constrained")
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.25, 1.05], height_ratios=[2.1, 1.0])
    a, a2, b, c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[:, 1]), fig.add_subplot(gs[:, 2])
    # a: one node, many diameters
    r = next(r for r in nodes if (r["cell"], r["node"]) == (571624532, 19937))
    m = x <= 0.32
    a.plot(x[m], np.array(r["d"])[m], "-o", color=BLUE, ms=3.5, lw=1.6)
    a.axhline(r["allen_um"], color=INK, lw=1, ls=(0, (4, 3)))
    a.text(0.045, r["allen_um"] - 0.03, "Allen's 0.53", color=INK, va="top", fontsize=9)
    a.set(ylim=(0, 0.95), xlim=(0.03, 0.33), ylabel="Diameter fitted (\u00b5m)", title="One node, the same images")
    a.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    a.tick_params(labelbottom=False)
    a2.plot(x[m], np.array(r["misfit"])[m], "-o", color=GREY, ms=3.5, lw=1.6)
    a2.set(ylim=(0, 6), xlim=(0.03, 0.33), xlabel="Blur in focus assumed (\u00b5m)", ylabel="Misfit\n(grey levels)")
    a2.set_yticks([0, 2, 4, 6])
    # b: rules learned on other nodes
    # the last entry: False for a rule that is GIVEN the node's true diameter (open markers), True for one that is not
    rows = [("today: 0.080 um", "Blur 0.080 \u00b5m\n(today)", BLUE, True), ("one blur for all", "One blur\nfor all", BLUE, True), ("blur from the depth", "Blur from\nthe depth", BLUE, True),
            ("blur from the depth and the cell", "Blur from depth\nand cell", BLUE, True), ("blur from the depth and the true diameter", "Blur from depth\nand true diameter", BLUE, False),
            ("absorption of the cell", "Absorption\nof the cell", ORANGE, True)]
    rng = np.random.default_rng(3)
    for i, (k, name, col, blind) in enumerate(rows):
        t = (by_rule[k] / allen)[np.isfinite(by_rule[k])]
        y = -i + np.linspace(-0.26, 0.26, t.size)[(rng if blind else np.random.default_rng(4)).permutation(t.size)]   # the other rows keep their draws
        if blind:
            b.plot(t, y, "o", ms=3.2, color=col, alpha=0.45, mew=0)
        else:
            b.plot(t, y, "o", ms=3.2, mfc="none", mec=col, mew=0.8, alpha=0.8)
        lo, mid, hi = np.percentile(t, [16, 50, 84])
        b.plot([lo, hi], [-i - 0.38] * 2, color=INK, lw=1.8, solid_capstyle="butt")
        b.plot([mid], [-i - 0.38], "D", color=INK, ms=4.5)
        b.text(3.46, -i, "%d %%" % round(100 * np.mean(abs(t - 1) <= 0.2)), ha="left", va="center", fontsize=9)
    b.axvspan(0.8, 1.2, color="#EDEDED", zorder=0, lw=0)
    b.axvline(1, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
    b.text(3.46, 0.52, "within\n20 %", ha="left", va="bottom", fontsize=9)
    b.text(3.18, -len(rows) + 1.0, "open circles: the rule\nis given the node's\ntrue diameter", ha="right", va="center", fontsize=9, color=GREY)
    b.set_xticks([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    b.set(xlim=(0, 3.4), ylim=(-len(rows) + 0.35, 1.05), xlabel="Diameter inferred / Allen's", title="Known diameters hidden")
    b.set_yticks([-i for i in range(len(rows))], [r[1] for r in rows])
    b.tick_params(axis="y", length=0)
    # c: the blur fitted together with the diameter, by size (the two outputs of "separate")
    def sizes(name):
        with open(os.path.join(HERE, name)) as g:
            return np.array([[float(z) for z in re.match(r"\s+d ([\d.]+) um: d fitted / true median ([\d.]+), 16 to 84 % ([\d.]+) to ([\d.]+)", s).groups()] for s in g if s.startswith("  d ")])
    dark, faint = sizes("output_separate.txt"), sizes("output_separate_faint.txt")
    c.axhspan(0.8, 1.2, color="#EDEDED", zorder=0, lw=0)
    c.axhline(1, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
    c.fill_between(dark[:, 0], dark[:, 2], dark[:, 3], color=BLUE, alpha=0.28, lw=0)
    c.plot(dark[:, 0], dark[:, 1], "-D", color=BLUE, ms=4.5, lw=1.6)
    for k in (2, 3):
        c.plot(faint[:, 0], faint[:, k], "--", color=GREY, lw=1.4)
    c.text(0.50, 2.05, "fainter dendrites\n(0.3 per \u00b5m)", color=GREY, fontsize=9, va="center")
    c.text(0.405, 1.74, "0.8\nper \u00b5m", color="#174A84", fontsize=9, va="center")
    c.set_xscale("log")
    c.set_xticks([0.4, 0.5, 0.6, 0.8, 1, 1.2, 1.6, 2], ["0.4", "0.5", "0.6", "0.8", "1", "1.2", "1.6", "2"])
    c.xaxis.set_minor_locator(plt.NullLocator())
    c.set(xlim=(0.38, 2.1), ylim=(0.5, 2.95), xlabel="True diameter (\u00b5m)", ylabel="Diameter inferred / true", title="Simulated, blur fitted too")
    c.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5])
    return fig


if __name__ == "__main__":
    draw(sys.argv[1]).savefig(sys.argv[2], dpi=200)
