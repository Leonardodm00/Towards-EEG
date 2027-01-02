"""Allen's dendrite diameters by distance from the soma, how much of the dendrite is 1 um thick or more, and at how many
nodes the diameter was set rather than interpolated.

Standalone check, not pipeline code. Input: a folder with the reconstructions of the Allen Cell Types Database of the
cells in CELLS, named <cell name>_<reconstruction id>_m.swc (SWC columns: id, type, x, y, z, radius, parent; um).
Diameter = 2 x radius. Distance = path length along the tree from the centre of the soma (the distance of D-210).

    python3 allen_diameter_by_distance.py selftest
    python3 allen_diameter_by_distance.py table SWC_DIR
    python3 allen_diameter_by_distance.py figure SWC_DIR OUT.png
"""
import glob
import os
import sys

import numpy as np

CELLS = {  # specimen id: (Allen cell name, layer, panel row)
    541563728: ("H16.03.007.01.01.08.07", "L2", 0),
    529878215: ("H16.06.010.01.03.05.03", "L3", 0),
    541545716: ("H16.03.007.01.01.04.03", "L3", 0),
    529889679: ("H16.06.010.01.01.10.01", "L3", 0),
    528636794: ("H16.06.009.01.02.03.01", "L5", 1),
    529863215: ("H16.06.010.01.03.05.02", "L5", 1),
}
SOMA, AXON, DENDRITES = 1, 2, (3, 4)  # SWC types; 3 basal, 4 apical
STEP_UM = 20.0        # width of a step of distance
MIN_NODES = 15        # a step with fewer nodes is left out
LIMIT_UM = 250.0      # D-210's limit of the refinement, set on the pilot
CROSS_UM = (50, 100, 250, 400, 600, 800)  # distances at which the dendrites are counted
SIZES_UM = (1.0, 1.0 / 1.3)  # the size from which the images give the diameter; the same if every true diameter is 1.3 times Allen's
STRAIGHT_UM = 5e-4    # a node lies on the line between its neighbours' diameters to this (um): the files round the radius to 1e-4 um,
                      # which puts up to 4e-4 um into the second difference of three diameters
GRID_UM = 0.18 * 0.1144  # the commonest diameters are whole multiples of this (0.0206 um; 0.1144 um is the pixel)
ON_GRID_UM = 2.5e-4   # a diameter is on that grid to this (um), again the files' rounding; by chance 2 % of them are
LINE_UM = 0.003       # a stretch of a dendrite counts as one straight line if no diameter leaves it by more than this (um)
PILOT = 529878215


# ---- loading -----------------------------------------------------------------------------------------------------
def read_swc(path):
    rows = [line.split()[:7] for line in open(path) if line.strip() and not line.startswith("#")]
    a = np.array(rows, float)
    row = {int(i): k for k, i in enumerate(a[:, 0])}
    parent = np.array([row.get(int(p), -1) for p in a[:, 6]])
    return dict(type=a[:, 1].astype(int), xyz=a[:, 2:5], d=2.0 * a[:, 5], parent=parent)


def load(folder):
    cells = {}
    for c, (name, _, _) in CELLS.items():
        files = glob.glob(os.path.join(glob.escape(folder), name + "_*_m.swc"))
        if len(files) != 1:
            raise SystemExit("%d files for cell %d (%s) in the folder" % (len(files), c, name))
        cells[c] = measure(read_swc(files[0]))
    return cells


# ---- analysis ----------------------------------------------------------------------------------------------------
def measure(t):
    """Adds seg, the length from a node to its parent, and x, the path distance from the soma's node (um)."""
    p = t["parent"]
    t["seg"] = np.where(p >= 0, np.linalg.norm(t["xyz"] - t["xyz"][np.maximum(p, 0)], axis=1), 0.0)
    soma = int(np.flatnonzero((t["type"] == SOMA) & (p < 0))[0])
    children = [[] for _ in p]
    for k, q in enumerate(p):
        if q >= 0:
            children[q].append(k)
    t["x"] = np.full(len(p), np.nan)
    t["x"][soma] = 0.0
    todo = [soma]
    while todo:
        k = todo.pop()
        for c in children[k]:
            t["x"][c] = t["x"][k] + t["seg"][c]
            todo.append(c)
    t["n_children"] = np.array([len(c) for c in children])
    t["dendrite"] = np.isin(t["type"], DENDRITES) & np.isfinite(t["x"])
    return t


def by_distance(t):
    """Rows (centre of the step, mean, SD over the nodes, nodes)."""
    x, d = t["x"][t["dendrite"]], t["d"][t["dendrite"]]
    step = (x // STEP_UM).astype(int)
    rows = [((b + 0.5) * STEP_UM, d[step == b].mean(), d[step == b].std(ddof=1), (step == b).sum())
            for b in range(step.max() + 1) if (step == b).sum() >= MIN_NODES]
    return np.array(rows)


def share(t, size_um, limit_um):
    """Share of the dendrite within limit_um with Allen's diameter of size_um or more: of the length, of the membrane."""
    m = t["dendrite"] & (t["x"] <= limit_um)
    thick = m & (t["d"] >= size_um)
    area = t["seg"] * t["d"]
    return t["seg"][thick].sum() / t["seg"][m].sum(), area[thick].sum() / area[m].sum()


def branches(t, x_um):
    """Dendrites that cross the distance x_um."""
    k = np.flatnonzero(t["dendrite"])
    return int(((t["x"][k] > x_um) & (t["x"][t["parent"][k]] <= x_um)).sum())


def breaks(t):
    """inner: dendrite nodes with one child and a parent of their own type. off: those of them whose diameter leaves the
    line through the two neighbours' diameters by more than STRAIGHT_UM."""
    p = t["parent"]
    inner = t["dendrite"] & (p >= 0) & (t["n_children"] == 1) & (t["type"][np.maximum(p, 0)] == t["type"])
    k = np.flatnonzero(inner)
    child = np.full(len(p), -1)
    child[p[p >= 0]] = np.flatnonzero(p >= 0)
    up = (t["d"][k] - t["d"][p[k]]) / np.maximum(t["seg"][k], 1e-9)
    down = (t["d"][child[k]] - t["d"][k]) / np.maximum(t["seg"][child[k]], 1e-9)
    off = np.zeros(len(p), bool)
    off[k] = np.abs(down - up) * np.median(t["seg"][t["dendrite"]]) > STRAIGHT_UM
    return inner, off


def tracing(t):
    """Share of the dendrites' length, branch points aside, where the diameter follows a straight line; share of nodes on
    the grid of set values at the breaks, and between them where the diameter changes."""
    inner, off = breaks(t)
    grid = np.abs(t["d"] / GRID_UM - np.round(t["d"] / GRID_UM)) * GRID_UM < ON_GRID_UM
    slope = inner & ~off & (np.abs(t["d"] - t["d"][np.maximum(t["parent"], 0)]) > 1.5e-4)
    return (t["seg"][inner & ~off].sum() / t["seg"][inner].sum(),
            grid[off].mean() if off.any() else np.nan, grid[slope].mean() if slope.any() else np.nan)


def path_to(t, k):
    """The dendrite nodes from the soma out to node k, branch points included."""
    path = []
    while t["dendrite"][k]:
        path.append(k)
        k = t["parent"][k]
    return np.array(path[::-1])


def lines(x, d):
    """Cuts the profile d(x) of one path into straight lines, each as long as it holds to LINE_UM: the indices of their ends."""
    ends, i, last = [0], 0, len(x) - 1
    while i < last:
        j = i + 1
        while j < last and np.abs(d[i:j + 2] - np.interp(x[i:j + 2], x[[i, j + 1]], d[[i, j + 1]])).max() < LINE_UM:
            j += 1
        ends.append(j)
        i = j
    return np.array(ends)


def longest_lines(t):
    """For every dendrite tip, the longest stretch between soma and tip that one straight line describes (um)."""
    out = []
    for k in np.flatnonzero(t["dendrite"] & (t["n_children"] == 0)):
        x, d = t["x"][path_to(t, k)], t["d"][path_to(t, k)]
        if len(x) > 1:
            out.append(np.diff(x[lines(x, d)]).max())
    return np.array(out)


# ---- output ------------------------------------------------------------------------------------------------------
def table(cells):
    at = (10, 50, 110, 150, 250)
    print("mean +- SD of Allen's diameter (um) over the dendrite nodes of a %g um step, by the step's centre" % STEP_UM)
    print("%-10s %-3s " % ("cell", "") + " ".join("%13s" % ("%d um" % q) for q in at) + "   last step      below 1 um from")
    for c, t in cells.items():
        r = by_distance(t)
        text = ["%.2f +- %.2f" % tuple(r[np.argmin(abs(r[:, 0] - q)), 1:3]) for q in at]
        above = np.flatnonzero(r[:, 1] >= 1.0)
        print("%-10d %-3s " % (c, CELLS[c][1]) + " ".join("%13s" % z for z in text)
              + "   %.2f at %d um" % (r[-1, 1], r[-1, 0]) + "   %d um" % (r[above[-1], 0] + STEP_UM / 2 if len(above) else 0))
    print("\nshare of the dendrite within %g um of the soma, by Allen's diameter" % LIMIT_UM)
    print("%-10s %-3s %10s" % ("cell", "", "length mm") + "".join("   >= %.2f um: length, membrane" % s for s in SIZES_UM))
    for c, t in cells.items():
        m = t["dendrite"] & (t["x"] <= LIMIT_UM)
        print("%-10d %-3s %10.2f" % (c, CELLS[c][1], t["seg"][m].sum() / 1000)
              + "".join("   %14.1f %% %9.1f %%" % tuple(100 * z for z in share(t, s, LIMIT_UM)) for s in SIZES_UM))
    print("\nhow the diameters were traced")
    print("%-10s %-3s smallest dendrite | axon: smallest, median, nodes at the median | dendrite length where the diameter follows a straight line, branch points aside"
          " | longest stretch on one line from soma to tip: median over the tips, largest | on the %.4f um grid: nodes at breaks, between breaks on a slope"
          " | dendrites crossing %s um" % ("cell", "", GRID_UM, ", ".join("%d" % x for x in CROSS_UM)))
    for c, t in cells.items():
        axon = t["d"][t["type"] == AXON]
        line, at_break, on_slope = tracing(t)
        stretch = longest_lines(t)
        print("%-10d %-3s %.4f um | %.4f, %.4f um, %.0f %% | %.0f %% | %.0f, %.0f um | %.0f %%, %.0f %% | %s" % (
            c, CELLS[c][1], t["d"][t["dendrite"]].min(), axon.min(), np.median(axon), 100 * (abs(axon - np.median(axon)) < 1e-4).mean(),
            100 * line, np.median(stretch), stretch.max(), 100 * at_break, 100 * on_slope, ", ".join("%d" % branches(t, x) for x in CROSS_UM)))
    t = cells[PILOT]
    path = path_to(t, int(np.nanargmax(np.where(t["dendrite"], t["x"], np.nan))))
    x, d = t["x"][path], t["d"][path]
    print("\nthe pilot's longest dendrite as straight lines (to %g um): distance and diameter (um) at their ends" % LINE_UM)
    print("; ".join("%.0f: %.3f" % (x[k], d[k]) for k in lines(x, d)))


def figure(cells, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                         "font.size": 9, "axes.titlesize": 11, "axes.labelsize": 11})
    blue, grey = "#1F5FA8", "#6B6B6B"
    fig = plt.figure(figsize=(10, 7), layout="constrained")
    rows = fig.add_gridspec(2, 1, height_ratios=[2, 4])
    for i, (ymax, widths) in enumerate(((2, [1, 1, 1, 1]), (4, [1180, 1740]))):
        ids = [c for c in CELLS if CELLS[c][2] == i]
        grid = rows[i].subgridspec(1, len(ids), width_ratios=widths)
        for j, c in enumerate(ids):
            ax = fig.add_subplot(grid[0, j])
            r = by_distance(cells[c])
            ax.fill_between(r[:, 0], r[:, 1] - r[:, 2], r[:, 1] + r[:, 2], color=blue, alpha=0.25, lw=0)
            ax.plot(r[:, 0], r[:, 1], color=blue, lw=1.8)
            ax.axhline(SIZES_UM[0], color=grey, lw=1, ls=(0, (4, 3)))
            ax.axvline(LIMIT_UM, color=grey, lw=1, ls=(0, (1, 2)))
            ax.set(ylim=(0, ymax), yticks=np.arange(0, ymax + 0.01, 0.5), xlim=(0, 720 if i == 0 else r[-1, 0] + 40),
                   title="%d, %s%s" % (c, CELLS[c][1], " (pilot)" if c == 529878215 else ""))
            ax.grid(axis="y", color="#E6E6E6", lw=0.6)
            ax.set_axisbelow(True)
            ax.tick_params(labelleft=j == 0)
            if i == 1 and j == 0:
                ax.annotate("mean \u00b1 SD", xy=(62, 1.28), xytext=(300, 2.2), fontsize=10, color="#174A84", va="center",
                            arrowprops=dict(arrowstyle="-", color="#174A84", lw=0.8))
                ax.text(265, 3.72, "250 \u00b5m: limit of the re-measurement\nset for the pilot", fontsize=10, color=grey, va="center")
                ax.text(265, 1.06, "1 \u00b5m: thinnest the images can give", fontsize=10, color=grey, va="bottom")
    fig.supxlabel("Distance from the soma along the dendrite (\u00b5m)")
    fig.supylabel("Diameter in Allen's reconstruction (\u00b5m)")
    fig.savefig(out, dpi=200, bbox_inches="tight")


def selftest():
    """A soma with one stem of 30 um that forks into branches of 40 and 100 um, nodes every 10 um, diameters known."""
    nodes = [(1, 1, 0, 0, 0, 6.0, -1)]
    nodes += [(2 + k, 3, 10.0 * (k + 1), 0, 0, 1.0, 1 + k) for k in range(3)]                 # stem, 2 um thick
    nodes += [(5 + k, 3, 30.0, 10.0 * (k + 1), 0, 0.3, 4 if k == 0 else 4 + k) for k in range(4)]  # 40 um, 0.6 um thick
    nodes += [(9 + k, 4, 30.0, -10.0 * (k + 1), 0, 0.2, 4 if k == 0 else 8 + k) for k in range(10)]  # 100 um, 0.4 um
    a = np.array(nodes, float)
    row = {int(i): k for k, i in enumerate(a[:, 0])}
    t = measure(dict(type=a[:, 1].astype(int), xyz=a[:, 2:5], d=2 * a[:, 5], parent=np.array([row.get(int(p), -1) for p in a[:, 6]])))
    assert np.allclose(t["x"][1:4], (10, 20, 30)) and np.isclose(t["x"][7], 70) and np.isclose(t["x"][17], 130)
    assert np.allclose(share(t, 1.0, 1e9), (30 / 170, 60 / (60 + 24 + 40)))
    assert np.allclose(share(t, 1.0, 50), (30 / 70, 60 / (60 + 12 + 8)))  # each branch has 20 um within 50 um
    assert [branches(t, x) for x in (25, 45, 95)] == [1, 2, 1]
    inner, off = breaks(t)
    assert inner.sum() == 12 and list(np.flatnonzero(off)) == [4]  # only the first node after the fork leaves the line
    assert np.isclose(tracing(t)[0], 11 / 12)
    path = path_to(t, 17)
    assert list(path) == [1, 2, 3] + list(range(8, 18))
    assert list(lines(t["x"][path], t["d"][path])) == [0, 2, 3, 12]  # the stem, the jump at the fork, the thin branch
    assert sorted(longest_lines(t)) == [30, 90]
    print("selftest passed")


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "selftest":
        selftest()
    elif what == "table" and len(sys.argv) == 3:
        table(load(sys.argv[2]))
    elif what == "figure" and len(sys.argv) == 4:
        figure(load(sys.argv[2]), sys.argv[3])
    else:
        raise SystemExit(__doc__)
