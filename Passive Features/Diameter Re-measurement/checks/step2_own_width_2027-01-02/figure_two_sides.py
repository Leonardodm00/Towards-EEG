"""Figure of two_sides.py: the real core widths by distance from the sharpest plane, the two sides apart. Plotting only: the
numbers come from two_sides.side_table and two_sides.straightness. Standalone check, not pipeline code. Pure ASCII.
"""
import numpy as np

import two_sides as T

NEAR_BLUE, NEAR_LIGHT = "#1B5FA6", "#5A8FCB"      # near nodes: the working sheet's, the candidates with a clear focus
FAR_ORANGE, FAR_GREY = "#B85C00", "#6B6B6B"       # far nodes: the working sheet's, all candidates


def _level(recs, j, rng):
    """sqrt of the median squared core width at +j and at -j (um), nodes with both, and the 5-95 % interval of each (cells resampled)."""
    a = T.pairs(recs, j)
    out = []
    for col in (1, 2):
        stat = lambda x, c=col: float(np.sqrt(np.median(x[:, c])))
        lo, hi = T._boot(a, stat, rng)
        out.append((stat(a), lo, hi))
    return out


def build(sets, dz):
    """The figure (matplotlib Figure): (a) width against distance, sides apart; (b) relative difference between the sides."""
    import matplotlib.pyplot as plt

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.0, 4.6), layout="constrained", gridspec_kw=dict(width_ratios=(1.15, 1.0)))
    rng = np.random.default_rng(T.SEED)

    # (a) width by distance, the working sheet's nodes
    handles = []
    for name, jmax, colour, marker in (("far, sheet", T.FAR_J, FAR_ORANGE, "o"), ("near, sheet", T.NEAR_J, NEAR_BLUE, "^")):
        recs = sets[name]
        js = [j for j in range(1, jmax + 1) if T.pairs(recs, j).shape[0] >= 2]
        lev = [_level(recs, j, rng) for j in js]
        x = np.array(js) * dz
        for side, fill, shift in ((0, colour, +0.03), (1, "white", -0.03)):
            y = np.array([v[side][0] for v in lev])
            err = np.array([[v[side][0] - v[side][1], v[side][2] - v[side][0]] for v in lev]).T
            h = ax.errorbar(x + shift, y, yerr=err, fmt=marker, ms=5.5, mfc=fill, mec=colour, ecolor=colour, elinewidth=0.8, capsize=0,
                            color=colour, lw=0, zorder=3,
                            label="%s nodes of the working sheet, planes %s the sharpest" % (name.split(",")[0], "after" if side == 0 else "before"))
            handles.append(h)
    rows = T.side_table(sets["far, sheet"], T.FAR_J)
    s = T.straightness(rows, dz, "both", "median")
    xs = np.array([T.FAR_FROM_J * dz, T.FAR_J * dz])
    line, = ax.plot(xs, s["intercept"] + s["slope"] * xs, "--", color="#6B6B6B", lw=1.2, zorder=2,
                    label="straight line through the far nodes' two sides together, 1.12 to 4.48 um")
    handles.append(line)
    ax.axvline(0.84, color="#BBBBBB", lw=0.8, zorder=1)
    ax.text(0.90, 0.02, "last near knot, 0.84 um", transform=ax.get_xaxis_transform(), color="#6B6B6B", va="bottom", ha="left",
            fontsize=plt.rcParams["xtick.labelsize"])
    ax.set_xlabel("distance from the sharpest plane (um)")
    ax.set_ylabel("core width of the dark profile,\nmedian over the nodes (um)")
    ax.set_title("Real widths by distance, the two sides apart")
    ax.set_xlim(0, 4.75)
    ax.set_ylim(0, None)
    ax.grid(axis="y", color="#E6E6E6", lw=0.6, zorder=0)

    # (b) relative difference between the sides
    for name, jmax, colour, marker, shift in (("far, all", T.FAR_J, FAR_GREY, "D", +0.05), ("far, sheet", T.FAR_J, FAR_ORANGE, "o", -0.05),
                                             ("near, clear focus", T.NEAR_J, NEAR_LIGHT, "s", +0.05), ("near, sheet", T.NEAR_J, NEAR_BLUE, "^", -0.05)):
        rows = T.side_table(sets[name], jmax)
        x = np.array([r["j"] for r in rows]) * dz + shift
        y = 100 * np.array([r["rel_med"] for r in rows])
        lo = 100 * np.array([r["rel_med_ci"][0] for r in rows])
        hi = 100 * np.array([r["rel_med_ci"][1] for r in rows])
        label = {"far, all": "all far candidates (%d)", "far, sheet": "far nodes of the working sheet (%d)",
                 "near, clear focus": "near candidates with a clear focus (%d)", "near, sheet": "near nodes of the working sheet (%d)"}[name] % len(sets[name])
        h = bx.errorbar(x, y, yerr=np.array([y - lo, hi - y]), fmt=marker, ms=4.5, color=colour, mec=colour, ecolor=colour, elinewidth=0.8,
                        capsize=0, lw=0, zorder=3, label=label)
        handles.append(h)
    bx.axhline(0, color="#6B6B6B", lw=0.9, zorder=2)
    bx.set_ylim(-100, 60)
    bx.set_xlim(0, 4.75)
    bx.set_xlabel("distance from the sharpest plane (um)")
    bx.set_ylabel("after - before, share of the level (%)")
    bx.set_title("Squared core width: difference between the sides")
    bx.grid(axis="y", color="#E6E6E6", lw=0.6, zorder=0)
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    return fig


def draw(sets, dz, out):
    """Build the figure with plain matplotlib settings and save it."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 11, "legend.fontsize": 10, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left",
                         "savefig.dpi": 300, "savefig.bbox": "tight"})
    fig = build(sets, dz)
    fig.savefig(out)
    plt.close(fig)
