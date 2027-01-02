"""The real widths on the two sides of the sharpest plane, node by node and by distance (check for the plan of D-296, after the
user's two adjustments of 2027-01-02, 16:58: one interpolation over the near and the far field; the two sides of focus apart).

Model-free: only the scans' own numbers are read (calibrate_kernel.py's scans files), nothing is rendered or fitted but a
straight line. For node i, plane k and j = k - k*_i (k*_i the sharpest plane): omega_{i,k} (um2) the squared core width of the
dark profile, depth_{i,k} (grey levels) the depth of its dip. "after" = j > 0, the planes of higher index than the sharpest;
"before" = j < 0. Which of the two lies deeper in the tissue is not verified (acquisition.light_direction: NOT VERIFIED).

    python3 two_sides.py table  SURVEY_DIR SHEET.csv            the numbers (-> output_two_sides.txt)
    python3 two_sides.py knots  SURVEY_DIR SHEET.csv            far knots against a straight far field (-> output_far_knots.txt)
    python3 two_sides.py figure SURVEY_DIR SHEET.csv OUT.png    the figure

SURVEY_DIR holds <cell>/calibration/scans_<cell>.json; SHEET.csv the user's working sheet (specimen_id, node_id; NOT the
final list of calibration nodes, D-295). Standalone check, not pipeline code. Pure ASCII.
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))

from allen_diameter.config import DiameterConfig  # noqa: E402
from allen_diameter.loading import calibration_io  # noqa: E402

# ---- settings -------------------------------------------------------------------------------------------------
SEED = 20270102            # the cells' resampling
N_BOOT = 2000              # resamplings of the cells
NEAR_J = 3                 # planes of a near scan on each side (D-263.1)
FAR_J = 16                 # planes of a far scan on each side (D-074)
FAR_FROM_J = 4             # first plane of the far stage (D-229.2)
SETS = ("near, sheet", "near, clear focus", "near, all", "far, sheet", "far, all")


# ---- loading ----------------------------------------------------------------------------------------------------
def load(survey, sheet_csv):
    """({cell: [PlaneScan]}, {(cell, node)} of the working sheet, dz in um)."""
    scans = {}
    for s in sorted(os.listdir(survey)):
        path = os.path.join(survey, s, "calibration", "scans_%s.json" % s)
        if os.path.exists(path):
            scans[int(s)] = calibration_io.load_scans(path)[0]
    with open(sheet_csv) as f:
        rows = list(csv.DictReader(line for line in f if not line.lstrip().startswith("#")))
    sheet = {(int(r["specimen_id"]), int(r["node_id"])) for r in rows}
    return scans, sheet, float(DiameterConfig().acquisition.dz_um)


def nodes(scans, which, keep=None, clear=False):
    """One record per scan of the set: cell, node, om and dk = {j: omega (um2)}, {j: dip depth (gl)}. clear: only the scans whose
    sharpest plane is also the narrowest and the darkest of the planes j = -3..3."""
    out = []
    for cell, some in scans.items():
        for sc in some:
            if sc.set != which or (keep is not None and (cell, int(sc.node_id)) not in keep):
                continue
            off = (np.asarray(sc.ks) - sc.k_star).astype(int).tolist()
            om = dict(zip(off, np.asarray(sc.omega_um2, dtype=float).tolist()))
            dk = dict(zip(off, np.asarray(sc.depth_gl, dtype=float).tolist()))
            if clear:
                w = np.array([om.get(j, np.nan) for j in range(-3, 4)])
                d = np.array([dk.get(j, np.nan) for j in range(-3, 4)])
                if not (np.isfinite(w[2:5]).all() and np.nanargmin(w) == 3 and np.nanargmax(d) == 3):
                    continue
            out.append(dict(cell=cell, node=int(sc.node_id), om=om, dk=dk))
    return out


def all_sets(scans, sheet):
    return {"near, sheet": nodes(scans, "near", sheet), "near, clear focus": nodes(scans, "near", None, True),
            "near, all": nodes(scans, "near"), "far, sheet": nodes(scans, "far", sheet), "far, all": nodes(scans, "far")}


# ---- analysis ---------------------------------------------------------------------------------------------------
def pairs(recs, j, key="om", minus_focus=False):
    """(n, 3): cell, the value at +j, the value at -j, for the nodes that have both (and the value at 0 when it is subtracted)."""
    a = np.array([[r["cell"], r[key].get(j, np.nan) - (r[key].get(0, np.nan) if minus_focus else 0.0),
                   r[key].get(-j, np.nan) - (r[key].get(0, np.nan) if minus_focus else 0.0)] for r in recs], dtype=float).reshape(-1, 3)
    return a[np.isfinite(a[:, 1]) & np.isfinite(a[:, 2])]


def _by_cell(a):
    return {c: a[a[:, 0] == c] for c in np.unique(a[:, 0])}


def _boot(a, stat, rng):
    """5 and 95 % of stat over resamplings of the cells (all the cells' nodes together)."""
    by = _by_cell(a)
    cells = np.array(sorted(by))
    if cells.size < 2:
        return np.nan, np.nan
    draws = [stat(np.concatenate([by[c] for c in rng.choice(cells, cells.size)])) for _ in range(N_BOOT)]
    return tuple(np.nanpercentile(draws, [5, 95]))


def difference(a):
    """Mean over the nodes of (value after - value before)."""
    return float(np.mean(a[:, 1] - a[:, 2]))


def relative(a):
    """(mean after - mean before) / the mean of the two means."""
    p, m = a[:, 1].mean(), a[:, 2].mean()
    return float((p - m) / (0.5 * (p + m)))


def relative_median(a):
    """Median over the nodes of (value after - value before) / the median over the nodes of the two sides' mean: as relative(), but a few
    nodes with a neighbour in one side's planes do not carry it."""
    return float(np.median(a[:, 1] - a[:, 2]) / np.median(0.5 * (a[:, 1] + a[:, 2])))


def side_table(recs, jmax, key="om", minus_focus=False):
    """Per j = 1..jmax: j, nodes, mean after, mean before, mean paired difference with its interval, relative difference with its
    interval, median paired difference, share of the nodes whose value after is the larger."""
    rng = np.random.default_rng(SEED)
    out = []
    for j in range(1, jmax + 1):
        a = pairs(recs, j, key, minus_focus)
        if a.shape[0] < 2:
            continue
        d = a[:, 1] - a[:, 2]
        out.append(dict(j=j, n=int(a.shape[0]), cells=int(np.unique(a[:, 0]).size), after=float(a[:, 1].mean()), before=float(a[:, 2].mean()),
                        diff=difference(a), diff_ci=_boot(a, difference, rng), rel=relative(a), rel_ci=_boot(a, relative, rng),
                        median=float(np.median(d)), share=float(np.mean(d > 0)), med_after=float(np.median(a[:, 1])),
                        med_before=float(np.median(a[:, 2])), rel_med=relative_median(a), rel_med_ci=_boot(a, relative_median, rng)))
    return out


def straightness(rows, dz, col, centre="mean"):
    """A line through width = sqrt(mean or median squared core width) against distance, planes FAR_FROM_J on: slope (um/um), intercept
    (um), RMS and largest residual (um), the widths' range (um), the quadratic term of a parabola (um/um2). col: "after", "before" or
    "both"; centre: "mean" or "median" over the nodes."""
    far = [r for r in rows if r["j"] >= FAR_FROM_J]
    x = np.array([r["j"] * dz for r in far])
    a, b = ("after", "before") if centre == "mean" else ("med_after", "med_before")
    y = np.sqrt(np.array([0.5 * (r[a] + r[b]) if col == "both" else r[a if col == "after" else b] for r in far]))
    line = np.polyfit(x, y, 1)
    res = y - np.polyval(line, x)
    return dict(slope=float(line[0]), intercept=float(line[1]), rms=float(np.sqrt(np.mean(res ** 2))), largest=float(np.abs(res).max()),
                lo=float(y.min()), hi=float(y.max()), quadratic=float(np.polyfit(x, y, 2)[0]))


# ---- commands ---------------------------------------------------------------------------------------------------
def table(survey, sheet_csv):
    scans, sheet, dz = load(survey, sheet_csv)
    sets = all_sets(scans, sheet)
    print("%d cells; plane spacing %.2f um; after = planes of higher index than the sharpest, before = lower" % (len(scans), dz))
    for name in SETS:
        print("  %-18s %4d nodes of %2d cells" % (name, len(sets[name]), len({r["cell"] for r in sets[name]})))
    for name in SETS:
        jmax = NEAR_J if name.startswith("near") else FAR_J
        rows = side_table(sets[name], jmax)
        print("\n== %s: squared core width (um2); intervals 5 to 95 %%, cells resampled" % name)
        print("   j  dist(um) nodes cells   after   before   after - before (interval)          relative (interval)     median   after wider")
        for r in rows:
            print("  %2d   %5.2f   %4d  %3d   %7.4f  %7.4f   %+8.4f (%+.4f to %+.4f)   %+5.0f %% (%+.0f to %+.0f %%)   %+8.4f   %3.0f %%" % (
                r["j"], r["j"] * dz, r["n"], r["cells"], r["after"], r["before"], r["diff"], r["diff_ci"][0], r["diff_ci"][1],
                100 * r["rel"], 100 * r["rel_ci"][0], 100 * r["rel_ci"][1], r["median"], 100 * r["share"]))
        print("   medians over the nodes: j: after, before (um2); median paired difference / median level (interval)")
        for r in rows:
            print("     %2d: %7.4f, %7.4f; %+5.0f %% (%+.0f to %+.0f %%)" % (r["j"], r["med_after"], r["med_before"], 100 * r["rel_med"],
                                                                         100 * r["rel_med_ci"][0], 100 * r["rel_med_ci"][1]))
        if name.startswith("near"):
            print("   growth from the sharpest plane, omega(+-j) - omega(0) (um2):")
            for r in side_table(sets[name], jmax, minus_focus=True):
                print("     %.2f um, %3d nodes: after %.4f, before %.4f; relative %+.0f %% (%+.0f to %+.0f %%)" % (
                    r["j"] * dz, r["n"], r["after"], r["before"], 100 * r["rel"], 100 * r["rel_ci"][0], 100 * r["rel_ci"][1]))
        else:
            for centre in ("mean", "median"):
                for col in ("after", "before", "both"):
                    s = straightness(rows, dz, col, centre)
                    print("   width (sqrt of the %s) against distance, planes %d to %d, %-6s: line %.3f um/um, intercept %.3f um; residual RMS %.3f um, "
                          "largest %.3f um (widths %.2f to %.2f um); quadratic term %+.3f um/um2" % (
                              centre, FAR_FROM_J, FAR_J, col, s["slope"], s["intercept"], s["rms"], s["largest"], s["lo"], s["hi"], s["quadratic"]))
        d = side_table(sets[name], min(jmax, 8), key="dk")
        print("   depth of the dip (gl), after - before, of the two sides' mean: " + "; ".join(
            "%d: %+.1f of %.1f (%+.1f to %+.1f)" % (r["j"], r["diff"], 0.5 * (r["after"] + r["before"]), r["diff_ci"][0], r["diff_ci"][1]) for r in d))


FAR_KNOT_SETS = ((4.48,), (2.24, 4.48), (1.68, 2.80, 4.48), (1.40, 2.24, 3.36, 4.48), (1.12, 1.68, 2.24, 2.80, 3.36, 3.92, 4.48))


def knots(survey, sheet_csv):
    """How well a curve through a few far knots follows the real widths by distance: the not-a-knot cubic spline (scipy CubicSpline)
    of the squared core width through its values at 0.28, 0.56, 0.84 um and at a set of far knots, against the curve's other plane
    distances; and a straight line in width from the last near knot with one fitted slope (the far law of step 2 as it is). The
    curve: the median over the nodes of the squared core width, the two sides together. A knot here is one value of that curve,
    with its noise; in step 2 a knot is fitted to every plane, so this bounds what far knots can add from above."""
    from scipy.interpolate import CubicSpline

    scans, sheet, dz = load(survey, sheet_csv)
    sets = all_sets(scans, sheet)
    print("error = curve through the knots - real curve at the other plane distances, as a width: sqrt(.) - sqrt(.) (um)")
    for name in ("far, all", "far, sheet"):
        rows = side_table(sets[name], FAR_J)
        x = np.array([r["j"] for r in rows]) * dz
        y = np.array([0.5 * (r["med_after"] + r["med_before"]) for r in rows])
        print("\n%s: %d nodes, widths %.2f to %.2f um" % (name, len(sets[name]), np.sqrt(y[0]), np.sqrt(y[-1])))
        for far in FAR_KNOT_SETS:
            idx = [int(np.argmin(np.abs(x - k))) for k in np.r_[0.28, 0.56, 0.84, far]]
            rest = np.setdiff1d(np.arange(x.size), idx)
            err = np.sqrt(np.maximum(CubicSpline(x[idx], y[idx], bc_type="not-a-knot")(x[rest]), 0.0)) - np.sqrt(y[rest])
            print("   spline, far knots %-46s RMS %.3f um, largest %.3f um at %.2f um" % (
                far, np.sqrt(np.mean(err ** 2)), np.abs(err).max(), x[rest][np.argmax(np.abs(err))]))
        m = x >= FAR_FROM_J * dz
        slope = np.linalg.lstsq((x[m] - 0.84)[:, None], np.sqrt(y[m]) - np.sqrt(y[2]), rcond=None)[0][0]
        err = np.sqrt(y[2]) + slope * (x[m] - 0.84) - np.sqrt(y[m])
        print("   straight line in width from 0.84 um, one slope (%.3f um/um):        RMS %.3f um, largest %.3f um at %.2f um" % (
            slope, np.sqrt(np.mean(err ** 2)), np.abs(err).max(), x[m][np.argmax(np.abs(err))]))


def figure(survey, sheet_csv, out):
    import figure_two_sides
    scans, sheet, dz = load(survey, sheet_csv)
    figure_two_sides.draw(all_sets(scans, sheet), dz, out)


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "table":
        table(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 4 and sys.argv[1] == "knots":
        knots(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 5 and sys.argv[1] == "figure":
        figure(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(__doc__)
