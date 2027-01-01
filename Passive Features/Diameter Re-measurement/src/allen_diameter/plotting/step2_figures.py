"""Step 2's figures -- Block 60 in specs/SPEC.md (section 5, "Step 2, wave 2"; D-292; amendment 1).

Takes Block 59's outputs and returns matplotlib Figures; computes only the quartiles and the means it draws. curve: the arrays
of step2_report.kernel_curve; rows: the dicts of residual_rows; summary: the dict of summary, as it is or read back from step 2's
JSON.

  figure_kernel     the kernel's width against defocus, calibrated (with its SE) and start, near focus and over the whole range;
                    below, the calibrated minus the start one
  figure_residuals  the residual width by distance from focus, near and far set: medians and quartiles of the training and of the
                    validation twins, and the start table's medians
  figure_cells      every cell's mean residual with its SE over the cell's twins, near and far set; a removed cell marked
  figure_nodes      a page of twins: real and twin widths plane by plane
  write_all         the PNG files of a run

Look: calibration_figures' palette and axes. Blue: the calibrated kernel and the training twins; orange: the validation twins and
a removed cell; dark grey, dashed or open: the start table, which the figures call the start kernel. Colour never stands alone:
marker, line style or label say the same.

Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

import math
import os
from typing import List, Sequence, Tuple

import numpy as np

from .calibration_figures import BLUE, GREY, INK, INK2, ORANGE, SURFACE, _plt, _style

SETS = ("near", "far")
TWINS_PER_PAGE = 20
DPI = 150
UM = "$\\mu$m"
RESIDUAL = "residual width: real minus twin (%s)" % UM
TWIN = ("A twin is the node's straight tube rendered with the kernel, then imaged and measured like the real one; a width is the SD "
        "of the Gaussian fitted to the core of the dark profile across the dendrite.")


def _wrapped(text, width_in):
    """(text in lines no wider than width_in, their height in inches) at 8 points, each word measured in the font in use. A formula
    must hold no blank: it would be broken there."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import text_to_path
    font = FontProperties(size=8)

    def width(word):
        return text_to_path.get_text_width_height_descent(word, font, "$" in word)[0] / 72.0

    blank, lines = width("n n") - width("nn"), []
    for paragraph in text.split("\n"):
        line, length = [], 0.0
        for word in paragraph.split():
            if line and length + blank + width(word) > width_in:
                lines.append(" ".join(line))
                line, length = [], 0.0
            line.append(word)
            length += blank + width(word)
        lines.append(" ".join(line))
    return "\n".join(lines), 0.165 * len(lines)


def _words(fig, cell, text, handles=()):
    """The words under the panels and, with handles, a legend of one line below them, in an axes of their own, whose row keeps room
    for their height. The layout does not read their width, which would narrow the panels."""
    ax = fig.add_subplot(cell)
    ax.set_axis_off()
    ax.text(0.0, 1.0, text, transform=ax.transAxes, ha="left", va="top", fontsize=8, color=INK2, linespacing=1.45,
            gid="words").set_in_layout(False)
    if handles:
        ax.legend(handles=handles, frameon=False, fontsize=8, loc="lower left", ncol=len(handles), borderaxespad=0.0).set_in_layout(False)


def _nan(x):
    return float("nan") if x is None else float(x)


def _count(n, noun):
    return "%d %s%s" % (n, noun, "" if n == 1 else "s")


def _with_se(record, unit):
    """'0.1760 +- 0.0032 um' of an unknown of the summary: its reported SE with two figures, the value to the same digits. An
    unknown without an SE says why."""
    value, se = record["value"], record["se"]
    if se is None or se <= 0.0:
        return "%.3f %s (%s)" % (value, unit, "at its bound, no SE" if record["at_bound"] else "no SE")
    digits = max(0, 1 - int(math.floor(math.log10(se))))
    return "%.*f $\\pm$ %.*f %s" % (digits, value, digits, se, unit)


def _se_words(summary):
    """Whose SE the band and the bars are, in words, and the SEs of the other unit ("larger": of both)."""
    def taken(unit):
        return "the %ss taken as independent samples (%d near, %d far)" % (unit, *(summary["fits"][s]["n_%ss" % unit] for s in SETS))

    def ses(unit):
        knots = [record["se_by_" + unit] for record in summary["unknowns"]["near"].values()]
        slope = summary["unknowns"]["far"]["gamma"]["se_by_" + unit]
        if slope is None and all(se is None for se in knots):
            return "no SE"
        return "%s %s at the knots, %s for the slope" % (
            ", ".join("no SE" if se is None else "%.4f" % se for se in knots), UM, "no SE" if slope is None else "%.3f" % slope)

    if summary["se_unit"] == "larger":
        return "$\\pm$1 SE, at each point the larger of two, since the cells are few: with %s, %s; with %s, %s." % (
            taken("twin"), ses("twin"), taken("cell"), ses("cell"))
    other = "twin" if summary["se_unit"] == "cell" else "cell"
    return "$\\pm$1 SE, %s. With %s: %s." % (taken(summary["se_unit"]), taken(other), ses(other))


def _kernel_words(summary, band_broken, band_narrows):
    """The lines under figure_kernel: what is drawn, whose SE it is, what the slope's holds, and sigma_r(0), held and fitted."""
    of_se = ["Band and bars: " + _se_words(summary)]
    if summary["unknowns"]["far"]["gamma"]["se"] is not None:
        of_se.append("The slope's SE holds the uncertainty of the knots too.")
    if band_narrows:
        of_se.append("The slope falls when the last knot rises, so the band narrows just past that knot.")
    if band_broken:
        of_se.append("No band where the kernel moves with an unknown that ended at its bound.")
    return "\n".join([
        "$\\sigma_\\mathrm{r}$: SD of the Gaussian that blurs light at this distance from the plane in focus. Dotted line: the last "
        "knot, past which the kernel is a straight line.",
        " ".join(of_se),
        "$\\sigma_\\mathrm{r}(0)$ = %.3f %s is held, not fitted, so the band closes at focus; fitted in a comparison run: %s."
        % (summary["kernel"]["sigma0_held_um"], UM, _with_se(summary["unknowns"]["near_sigma0_free"]["sigma0"], UM))])


def figure_kernel(curve, knots_um, summary):
    """sigma_r against defocus: the calibrated kernel with its +-1 SE band, the start table dashed, the knots with their SE bars,
    the slope's value and SE in words. Every SE is the reported one (curve's se_um, the summary's se); the caption says whose.

    Left: near focus, to 1.5 times the last knot; right: the whole range of curve, when it goes well past that. Below each, the
    calibrated minus the start kernel, on a scale that shows the band and the knots' bars."""
    plt = _plt()
    delta, sigma, se, start = (np.asarray(curve[name], dtype=float) for name in ("delta_um", "sigma_um", "se_um", "sigma_start_um"))
    knots = np.asarray(knots_um, dtype=float)
    theta = [summary["unknowns"]["near"]["theta%d" % (m + 1)] for m in range(knots.size)]
    fitted, bar = (np.array([_nan(record[name]) for record in theta]) for name in ("value", "se"))
    gamma, start_table = summary["unknowns"]["far"]["gamma"], summary["kernel"]["start"]
    # [[FIG-S2DIFF-01]] calibrated minus start kernel
    shown = {"kernel": (sigma, start, fitted),
             "difference": (sigma - start, np.zeros(delta.size), fitted - np.array(start_table["theta_um"], dtype=float))}
    # [[/FIG-S2DIFF]]
    spans = [1.5 * knots[-1]]
    if delta.max() > 1.5 * spans[0]:
        spans.append(float(delta.max()))
    values = ["\n".join("%.2f %s from focus: %s" % (k, UM, _with_se(record, UM)) for k, record in zip(knots, theta))]
    slope = "slope past %.2f %s: %s\n(start kernel: %s)" % (
        knots[-1], UM, _with_se(gamma, "%s per %s" % (UM, UM)),
        "along its tangent" if start_table["gamma"] is None else "%.3f" % start_table["gamma"])
    values = [values[0], slope] if len(spans) > 1 else [values[0] + "\n" + slope]

    wide = 10.8 if len(spans) > 1 else 7.6
    narrows = bool(np.any(se[delta > knots[-1]] < 0.95 * bar[-1]))    # only a slope that falls when the last knot rises does this
    words, foot = _wrapped(_kernel_words(summary, bool(np.any(np.isnan(se))), narrows), wide - 0.8)
    fig = plt.figure(figsize=(wide, 6.5 + foot), facecolor=SURFACE, layout="constrained")
    gs = fig.add_gridspec(3, len(spans), height_ratios=(3.3, 1.9, foot))
    for i, span in enumerate(spans):
        seen = delta <= span
        axes = {"kernel": fig.add_subplot(gs[0, i]), "difference": fig.add_subplot(gs[1, i])}
        for name, ax in axes.items():
            line, base, at_knots = shown[name]
            _style(ax)
            ax.axvline(knots[-1], color=GREY, lw=1.0, ls=":", zorder=1)
            ax.fill_between(delta[seen], (line - se)[seen], (line + se)[seen], color=BLUE, alpha=0.22, lw=0, gid="band|" + name)
            ax.plot(delta[seen], base[seen], "--", color=INK2, lw=1.5, label="start kernel (step 1)", gid="start|" + name)
            ax.plot(delta[seen], line[seen], "-", color=BLUE, lw=2.0, label="calibrated kernel (step 2)", gid="calibrated|" + name)
            bars = ax.errorbar(knots, at_knots, yerr=bar, fmt="o", color=BLUE, ms=5.5, mec=SURFACE, mew=0.8, ecolor=INK,
                               elinewidth=1.3, capsize=3.5, zorder=5, label="its fitted knots, $\\pm$1 SE")
            bars.lines[0].set_gid("knots|" + name)
            bars.lines[2][0].set_gid("se|" + name)
            ax.set_xlim(0.0, span)
        top, low = axes["kernel"], axes["difference"]
        top.set_ylim(0.0, 1.06 * max((sigma + np.nan_to_num(se))[seen].max(), start[seen].max()))
        top.tick_params(labelbottom=False)
        top.set_title("(%s) %s" % ("ab"[i], "near focus" if i == 0 else "the whole range"), fontsize=9, loc="left", color=INK)
        top.text(0.985, 0.04, values[i], transform=top.transAxes, ha="right", va="bottom", fontsize=8, color=INK, linespacing=1.45,
                 zorder=6, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=2.0), gid="values")
        top.set_ylabel("kernel width $\\sigma_\\mathrm{r}$ (%s)" % UM, fontsize=9)
        low.set_ylabel("calibrated minus start (%s)" % UM, fontsize=9)
        low.set_xlabel("defocus $|\\delta|$: distance from the plane in focus (%s)" % UM, fontsize=9)
        if i == 0:
            top.legend(frameon=False, fontsize=8, loc="upper left")
    _words(fig, gs[2, :], words)
    fig.suptitle("Step 2: the width of the defocus kernel, calibrated on rendered twins of the chosen nodes", fontsize=10, color=INK)
    return fig


# [[FIG-S2BINS-01]] median and quartiles of the residual width by offset
def _bins(rows, set_, role, field):
    """(offsets (m,), quartiles (3, m) um): per |k - k*| the 25th, 50th and 75th percentile (numpy, linear) of width_um - field
    over the planes of this set and role that count in their stage and have a twin width in field; every plane once."""
    groups = {}
    for row in rows:
        if row["set"] == set_ and row["role"] == role and row["entered"] and row[field] is not None:
            groups.setdefault(abs(row["offset"]), []).append(row["width_um"] - row[field])
    offsets = sorted(groups)
    return np.array(offsets, dtype=int), np.array([np.percentile(groups[j], (25, 50, 75)) for j in offsets]).reshape(-1, 3).T
# [[/FIG-S2BINS]]


def _residual_title(summary, s):
    """The set's name, its twins and cells by role, and the validation twins' RMS residual under the two kernels."""
    counts = []
    for name, role in (("training", "train"), ("validation", "validation")):
        found = summary["residuals"][s][role]["fitted"]
        counts.append("no %s twin" % name if found is None else "%s (%s)" % (
            _count(found["all_offsets"]["n_twins"], name + " twin"), _count(found["all_offsets"]["n_cells"], "cell")))
    both = summary["validation"][s]
    return "%s set\n%s\n%s" % (s, ", ".join(counts), "validation RMS: none" if both is None else
                               "validation RMS: %.3f %s, with the start kernel %.3f %s" % (both["rms_fitted_um"], UM, both["rms_start_um"], UM))


def figure_residuals(rows, summary):
    """The residual width (um) by |offset|, near and far panels: training and validation twins, medians and quartiles; the start
    table's medians in grey.

    The start table's are over the validation twins: the rows hold no start width of a training twin."""
    plt = _plt()
    planes = summary["planes"]
    removed = [len({(row["cell_id"], row["node_id"]) for row in rows
                    if row["set"] == s and row["role"] == "validation" and row["removed"]}) for s in SETS]
    words, foot = _wrapped(
        "Above 0 the real dendrite's profile is wider than its twin's, as with a kernel too narrow at that distance. A mark is the "
        "median over the planes of all the twins, a bar spans the 25th to the 75th percentile.%s %s" % (
            " Validation twins include those of cells removed from the fit (%d near, %d far)." % tuple(removed) if any(removed) else "",
            TWIN), 11.8)
    fig = plt.figure(figsize=(12.6, 5.9 + foot), facecolor=SURFACE, layout="constrained")
    gs = fig.add_gridspec(2, 2, width_ratios=(1.0, 1.45), height_ratios=(4.6, foot + 0.3))
    series = (("train", "twin_width_um", -0.2, "training twins, calibrated kernel", dict(color=BLUE, marker="o", ls="-")),
              ("validation", "twin_width_um", 0.0, "validation twins, calibrated kernel", dict(color=ORANGE, marker="s", ls="-")),
              ("validation", "twin_width_start_um", 0.2, "the same validation twins, start kernel (median only)",
               dict(color=INK2, marker="s", ls="--", mfc=SURFACE)))
    for i, s in enumerate(SETS):
        ax = fig.add_subplot(gs[0, i])
        _style(ax)
        ax.axhline(0.0, color=INK2, lw=0.9, zorder=1)
        for role, field, shift, label, look in series:
            offsets, (low, median, high) = _bins(rows, s, role, field)
            if field == "twin_width_um":
                ax.vlines(offsets + shift, low, high, color=look["color"], lw=2.2, alpha=0.55, zorder=2, gid="quartiles|" + role)
            ax.plot(offsets + shift, median, lw=1.0, ms=5.5, zorder=3, label=label, gid="%s|%s" % (role, field), **look)
        ax.set_xlim(planes[s][0] - 0.6, planes[s][1] + 0.6)
        ax.set_xticks(range(planes[s][0], planes[s][1] + 1))
        ax.set_xlabel("distance from the sharpest plane, $|k - k^*|$ (planes of %.2f %s)" % (planes["spacing_um"], UM), fontsize=9)
        ax.set_ylabel(RESIDUAL, fontsize=9)
        ax.set_title("(%s) %s" % ("ab"[i], _residual_title(summary, s)), fontsize=9, loc="left", color=INK)
    _words(fig, gs[1, :], words, ax.get_legend_handles_labels()[0])
    fig.suptitle("Step 2: how far the widths of the real nodes lie from those of their rendered twins", fontsize=10, color=INK)
    return fig


# [[FIG-S2CELLS-01]] a cell's mean residual and its SE over the cell's twins
def _cell_means(rows, set_):
    """{cell_id: (mean um, SE um, twins)} of the cells kept in this set. A twin's value is its mean residual over the planes that
    count in the stage; a cell's the mean over its twins, training and validation; SE = SD (ddof 1) / sqrt(twins), NaN for one."""
    twins = {}
    for row in rows:
        if row["set"] == set_ and row["entered"] and not row["removed"] and row["residual_um"] is not None:
            twins.setdefault(row["cell_id"], {}).setdefault(row["node_id"], []).append(row["residual_um"])
    out = {}
    for cell, nodes in twins.items():
        values = np.array([np.mean(r) for r in nodes.values()])
        se = float(np.std(values, ddof=1)) / math.sqrt(values.size) if values.size > 1 else float("nan")
        out[cell] = (float(np.mean(values)), se, int(values.size))
    return out
# [[/FIG-S2CELLS]]


def figure_cells(rows, summary):
    """Each cell's mean residual (um) with its SE over the cell's twins, near and far panels; a removed cell marked.

    A removed cell is drawn at its value in the test that removed it (the summary's record: its training twins, in the fit made
    with them), since its training twins have no width under the final table."""
    plt = _plt()
    means = {s: _cell_means(rows, s) for s in SETS}
    gone = {s: {c["cell_id"]: (_nan(c["mean_um"]), _nan(c["se_um"]), c["n_twins"]) for c in summary["cells"][s]["tested"] if c["removed"]}
            for s in SETS}
    cells = sorted({cell for s in SETS for group in (means[s], gone[s]) for cell in group})
    height = 0.24 * max(len(cells), 8) + 0.3
    words, foot = _wrapped(
        "A mark is the mean over the cell's twins of each twin's mean residual, a bar $\\pm$1 SE over the twins (none for a single "
        "twin). Above 0 the real profiles are wider.\nBlue circles: cells in the fit, training and validation twins together, with the "
        "calibrated kernel.%s" % ("" if not (gone["near"] or gone["far"]) else
                                  " Open orange diamonds: cells removed because they stand out, at their value in the test that removed "
                                  "them (their training twins, with the kernel fitted with them)."), 9.5)
    fig = plt.figure(figsize=(11.0, height + foot + 1.4), facecolor=SURFACE, layout="constrained")
    gs = fig.add_gridspec(2, 2, height_ratios=(height, foot))
    first = None
    for i, s in enumerate(SETS):
        ax = first = fig.add_subplot(gs[0, i], sharey=first)
        _style(ax)
        ax.axvline(0.0, color=INK2, lw=0.9, zorder=1)
        for group, look, name in ((means[s], dict(color=BLUE, marker="o", ms=6), "kept"),
                                  (gone[s], dict(color=ORANGE, marker="D", ms=6, mfc=SURFACE, mew=1.5), "removed")):
            if not group:
                continue
            y = np.array([cells.index(cell) for cell in group], dtype=float)
            mean, se, n = (np.array(a, dtype=float) for a in zip(*group.values()))
            ax.hlines(y, mean - se, mean + se, color=look["color"], lw=1.8, zorder=2, gid="se|" + name)
            ax.plot(mean, y, ls="none", zorder=3, gid=name, **look)
            for yi, ni in zip(y, n):
                ax.text(1.01, yi, "%d" % ni, transform=ax.get_yaxis_transform(), fontsize=8, va="center", color=INK2, gid="n_twins")
        ax.text(1.01, 1.0, "twins", transform=ax.transAxes, fontsize=8, va="bottom", color=INK2)
        ax.set_ylim(max(len(cells), 1) - 0.4, -0.6)                   # the lowest specimen number on top
        ax.set_yticks(range(len(cells)))
        ax.set_yticklabels(["%d" % cell for cell in cells])
        ax.tick_params(labelleft=i == 0)
        ax.margins(x=0.08)
        ax.set_xlabel("mean " + RESIDUAL, fontsize=9)
        ax.set_title("(%s) %s set: %s%s" % ("ab"[i], s, _count(len(means[s]) + len(gone[s]), "cell"), "" if not gone[s] else
                                           ", %d removed from the fit" % len(gone[s])), fontsize=9, loc="left", color=INK)
        if i == 0:
            ax.set_ylabel("cell (Allen's specimen number)", fontsize=9)
    _words(fig, gs[1, :], words)
    fig.suptitle("Step 2: the residual width cell by cell", fontsize=10, color=INK)
    return fig


def _pieces(offsets, widths):
    """The line through the planes that have a width, cut where more than two planes in a row have none."""
    have = np.isfinite(widths)
    offsets, widths = offsets[have], widths[have]
    cuts = np.flatnonzero(np.diff(offsets) > 3) + 1
    return [piece for piece in zip(np.split(offsets, cuts), np.split(widths, cuts)) if piece[0].size]


def _one_twin(ax, rows):
    """One twin's panel of figure_nodes: the real widths and their SE, the twin's line and the start table's."""
    rows = sorted(rows, key=lambda row: row["offset"])
    offsets = np.array([row["offset"] for row in rows], dtype=int)
    width, se, twin, start = (np.array([_nan(row[name]) for row in rows], dtype=float) for name in
                              ("width_um", "se_width_um", "twin_width_um", "twin_width_start_um"))
    entered = np.array([row["entered"] for row in rows], dtype=bool)
    for widths, look in ((start, dict(ls="--", color=INK2, lw=1.3, mew=1.3, zorder=2, gid="start")),
                         (twin, dict(ls="-", color=BLUE, lw=1.6, mew=1.6, zorder=3, gid="twin"))):
        for x, y in _pieces(offsets, widths):
            ax.plot(x, y, marker="_" if x.size == 1 else "None", ms=8, **look)      # a plane alone: a dash, for a line has no length
    ax.vlines(offsets, width - se, width + se, color=INK, lw=1.0, zorder=4, gid="se")
    for some, face, name in ((entered, INK, "real"), (~entered, SURFACE, "real, left out")):
        if np.any(some):
            ax.plot(offsets[some], width[some], "o", ms=3.0, mec=INK, mew=0.8, mfc=face, zorder=5, gid=name)
    drawn = np.concatenate([width, width + se, twin, start])
    ax.set_ylim(0.0, 1.08 * np.max(drawn[np.isfinite(drawn)], initial=0.0) or 1.0)


def figure_nodes(rows, keys: Sequence[Tuple[int, int]], title: str):
    """A page of at most 20 twins: the real widths with their SE and the twin's line by plane offset, the start table's dashed.

    keys: (cell_id, node_id), a panel each, in this order; one range of planes for the page, each panel its own range of widths.
    Open marks: planes that do not count in the twin's stage. Only validation twins have a start line. ValueError: no key, or more
    than 20."""
    from matplotlib.lines import Line2D
    plt = _plt()
    by_key = {(int(cell), int(node)): [] for cell, node in keys}
    if not 1 <= len(by_key) <= TWINS_PER_PAGE:
        raise ValueError("a page holds 1 to %d twins, got %d" % (TWINS_PER_PAGE, len(by_key)))
    for row in rows:
        if (row["cell_id"], row["node_id"]) in by_key:
            by_key[(row["cell_id"], row["node_id"])].append(row)
    reach = max([abs(row["offset"]) for mine in by_key.values() for row in mine] or [1])
    step = 1 if reach <= 4 else int(math.ceil(reach / 2.0))
    ncol = min(5, len(by_key))
    nrow = int(math.ceil(len(by_key) / ncol))
    wide = max(2.55 * ncol, 10.2)                                     # at least the legend's width
    bare = any(mine and all(row["twin_width_um"] is None for row in mine) for mine in by_key.values())
    words, foot = _wrapped(TWIN + " $k^*$: the node's sharpest plane." + (
        " A panel without a line: that twin has no width with the calibrated kernel; the last fit leaves out the training twins of a "
        "removed cell." if bare else ""), wide - 0.7)
    fig = plt.figure(figsize=(wide, 2.45 * nrow + foot + 0.9), facecolor=SURFACE, layout="constrained")
    gs = fig.add_gridspec(nrow + 1, ncol, height_ratios=[1.75] * nrow + [foot + 0.3])
    for i, (key, mine) in enumerate(by_key.items()):
        ax = fig.add_subplot(gs[i // ncol, i % ncol])
        _style(ax)
        _one_twin(ax, mine)
        what = "no plane with a width" if not mine else "%s%s" % (
            {"train": "training", "validation": "validation"}[mine[0]["role"]], ", cell removed from the fit" if mine[0]["removed"] else "")
        ax.set_title("cell %d, node %d\n%s" % (key[0], key[1], what), fontsize=8, loc="left", color=INK)
        ax.set_xlim(-1.06 * reach - 0.2, 1.06 * reach + 0.2)
        ax.set_xticks(range(-step * (reach // step), reach + 1, step))
        if i % ncol == 0:
            ax.set_ylabel("width (%s)" % UM, fontsize=9)
        if i + ncol >= len(by_key):
            ax.set_xlabel("plane offset $k - k^*$ (planes)", fontsize=9)
    looks = {"real": dict(ls="none", marker="o", ms=4.0, mec=INK, mfc=INK, label="real node, $\\pm$1 SE"),
             "real, left out": dict(ls="none", marker="o", ms=4.0, mec=INK, mfc=SURFACE, label="the same, in a plane that the fit leaves out"),
             "twin": dict(color=BLUE, lw=1.6, label="its twin, calibrated kernel"),
             "start": dict(color=INK2, lw=1.3, ls="--", label="its twin, start kernel (validation twins only)")}
    drawn = {line.get_gid() for ax in fig.axes for line in ax.get_lines()}
    _words(fig, gs[nrow, :], words, [Line2D([], [], **look) for name, look in looks.items() if name in drawn])
    fig.suptitle(title, fontsize=10, color=INK)
    return fig


def write_all(out_dir, rows, curve, knots_um, summary) -> List[str]:
    """Every figure as PNG in out_dir (the twins' pages by set, then cell, then node); the paths written.

    step2_kernel.png, step2_residuals.png, step2_cells.png, step2_twins_<set>_<page>.png (pages from 01; a page holds one set)."""
    plt = _plt()
    os.makedirs(out_dir, exist_ok=True)
    jobs = [("step2_kernel.png", lambda: figure_kernel(curve, knots_um, summary)),
            ("step2_residuals.png", lambda: figure_residuals(rows, summary)),
            ("step2_cells.png", lambda: figure_cells(rows, summary))]
    for s in SETS:
        keys = sorted({(row["cell_id"], row["node_id"]) for row in rows if row["set"] == s})
        pages = [keys[i:i + TWINS_PER_PAGE] for i in range(0, len(keys), TWINS_PER_PAGE)]
        for p, page in enumerate(pages, 1):
            title = "Step 2, %s set, page %d of %d: the width of each chosen node and of its twin, plane by plane" % (s, p, len(pages))
            jobs.append(("step2_twins_%s_%02d.png" % (s, p), lambda page=page, title=title: figure_nodes(rows, page, title)))
    written = []
    for name, draw in jobs:
        fig = draw()
        path = os.path.join(str(out_dir), name)
        fig.savefig(path, dpi=DPI, facecolor=SURFACE, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    return written
