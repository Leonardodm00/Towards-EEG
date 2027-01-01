"""Smoke test for step 2's figures -- Block 60 in specs/SPEC.md (section 5, "Step 2, wave 2"; D-292):
plotting.step2_figures.figure_kernel, figure_residuals, figure_cells, figure_nodes and write_all.

The results drawn are those of test_smoke_step2_report.py (hand_result: nine twins by hand; synthetic_result: many cells, near and
far, training and validation, one cell removed), through Block 59's functions. Text is set in matplotlib's own font, DejaVu Sans,
so that the layout checked is the one a machine without settings of its own draws.

Checks
    test_known_answer   the kernel's lines, band, knots and bars are the curve's and the summary's numbers, its words hold the
                        slope and the knots with their SEs; on hand_result the medians, the cells' means and SEs, and a twin's page
                        are the values derived in the comments; a removed cell is drawn at its value in the test
    test_reported_se    the band, the bars and the numbers of figure_kernel are the SE reported, by cell, by twin or the larger of
                        the two; its words say which, with the numbers of twins and cells, and give the other unit's SEs
    test_reference      the medians and quartiles drawn against numpy's over the rows, collected plane by plane, and against the
                        summary's medians; the cells' means and SEs against a loop over the rows
    test_convergence    plotting only (SkipTest)
    test_invariants     shuffled rows draw the same numbers; a summary read back from JSON draws the same figures; nothing given is
                        changed
    test_contract       every panel's axes are labelled with their unit; no text overlaps another or leaves the canvas, and the panels
                        keep their share of it; write_all: the files, their names and order, every twin on one page of its set
    test_determinism    the same results, the same figure: its numbers exactly, its pixels but for rounding
    test_edge_cases     a page of no twin, or of 21, is refused; an unknown at its bound, a start along its tangent and a short curve are
                        told in words; no validation twin; a twin without any width; one twin alone

Run (from Passive Features/Diameter Re-measurement/)
    python3 tests/smoke/test_smoke_step2_figures.py
    python3 -m pytest tests/smoke/test_smoke_step2_figures.py -q

Pure ASCII, for the cluster.
"""
from __future__ import annotations

import copy
import dataclasses
import importlib.metadata
import json
import math
import platform
import re
import sys
import tempfile
import time
import traceback
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal  # noqa: F401

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.text import Text  # noqa: E402

from allen_diameter.analysis import step2_report as R  # noqa: E402
from allen_diameter.plotting import step2_figures as F  # noqa: E402
from test_smoke_step2_report import (CFG, DISPLACED, GAMMA, S2, SE_CELL, SE_TWIN, START, THETA, Trial, at_its_bound,  # noqa: E402
                                     hand_result, synthetic_result, with_rule)

matplotlib.rcParams["font.family"] = "DejaVu Sans"
SEED = 20270101
REPORT_PACKAGES = ("numpy", "scipy", "matplotlib")
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
_SAVED_ARTIFACTS = []  # files written by check_close during this run

DELTA = np.linspace(0.0, 4.48, 113)                                   # um, to 16 planes from focus
KNOTS = S2.knots_um


# --------------------------------------------------------------- helpers ---

def make_rng(seed: int = SEED) -> np.random.Generator:
    """Fresh generator, to be passed explicitly to the code under test."""
    return np.random.default_rng(seed)


def check_close(name, actual, expected, rtol=1e-12, atol=0.0):
    """numpy.testing.assert_allclose that keeps the evidence on failure.

    On failure both arrays are saved to ARTIFACT_DIR/<name>.npz before the
    AssertionError propagates. Justify rtol and atol at the call site
    (float64 roundoff, discretisation-error estimate, statistical spread).
    """
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    try:
        assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=name)
    except AssertionError:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        path = ARTIFACT_DIR / f"{safe_name}.npz"
        np.savez(path, actual=actual, expected=expected)
        _SAVED_ARTIFACTS.append(path)
        raise


def report_of(twins, res, delta=DELTA, cfg=CFG):
    return R.residual_rows(res, twins), R.kernel_curve(res, cfg, S2, delta), R.summary(res, twins, cfg, S2)


def panels(fig):
    """The axes that hold data, in the order drawn (the words' axes is off)."""
    return [ax for ax in fig.axes if ax.axison]


def xy(ax, gid):
    """(n, 2): the points of the one line of an axes with this gid."""
    lines = [line for line in ax.get_lines() if line.get_gid() == gid]
    assert len(lines) == 1, (gid, len(lines))
    return np.column_stack([np.asarray(lines[0].get_xdata(), dtype=float), np.asarray(lines[0].get_ydata(), dtype=float)])


def segments(ax, gid):
    """(n, 2, 2): the segments of the one LineCollection of an axes with this gid; NaN where a bar is not drawn."""
    found = [c for c in ax.collections if c.get_gid() == gid]
    assert len(found) == 1, (gid, len(found))
    return np.array([np.asarray(path.vertices, dtype=float) for path in found[0].get_paths()]).reshape(-1, 2, 2)


def words(fig):
    return " ".join(t.get_text() for ax in fig.axes for t in ax.texts if t.get_gid() in ("words", "values")).replace("\n", " ")


def check_layout(name, fig):
    """Labels with units, texts apart and on the canvas, the words within the box that savefig keeps, panels not squeezed."""
    fig.canvas.draw()
    renderer, width, height = fig.canvas.get_renderer(), fig.bbox.width, fig.bbox.height
    shown = panels(fig)
    # every text but the numbers at the ticks: titles, labels, legends, words
    ticks = {id(t) for ax in fig.axes for axis in (ax.xaxis, ax.yaxis) for t in axis.get_ticklabels(which="both")}
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and id(t) not in ticks]
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in texts]
    assert {"words"} <= {t.get_gid() for t in texts} and any(t in fig.texts for t in texts) and len(texts) >= 6, (name, len(texts))
    for text, box in boxes:
        assert box.x0 >= -1 and box.y0 >= -1 and box.x1 <= width + 1 and box.y1 <= height + 1, (name, "off the canvas", text)
    for i, (a, box_a) in enumerate(boxes):
        for b, box_b in boxes[:i]:
            apart = (box_a.x0 >= box_b.x1 - 1 or box_b.x0 >= box_a.x1 - 1 or box_a.y0 >= box_b.y1 - 1 or box_b.y0 >= box_a.y1 - 1)
            assert apart, (name, "texts overlap", a, b)
    for t in texts:                                                   # the layout and bbox_inches="tight" do not read the words' size
        if t.get_gid() == "words":
            box, room = t.get_window_extent(renderer), t.axes.get_window_extent(renderer)
            assert box.x0 >= room.x0 - 1 and box.x1 <= room.x1 + 1 and box.y0 >= room.y0 - 0.1 * fig.dpi, (name, "words cut", box, room)
    top = max(ax.get_position().y1 for ax in shown)
    row = [ax.get_position() for ax in shown if ax.get_position().y1 > top - 1e-3]
    assert sum(p.width for p in row) > 0.72, (name, "the panels of the first row hold %.2f of the width" % sum(p.width for p in row))
    assert max(p.x1 for p in row) > 0.94, (name, "the panels end at %.2f of the width" % max(p.x1 for p in row))
    for ax in shown:
        label = ax.get_xlabel()
        assert label == "" or "mu$m" in label or "planes" in label, (name, label)
        assert ax.get_ylabel() == "" or "mu$m" in ax.get_ylabel() or "specimen number" in ax.get_ylabel(), (name, ax.get_ylabel())
    assert any(ax.get_xlabel() for ax in shown) and any(ax.get_ylabel() for ax in shown), name


# ---------------------------------------------------------------- checks ---

def test_known_answer():
    twins, res = hand_result()
    rows, curve, s = report_of(twins, res)
    fig = F.figure_kernel(curve, KNOTS, s)
    near_top, near_low, far_top, far_low = panels(fig)
    for top, low, end in ((near_top, near_low, 1.5 * 0.84), (far_top, far_low, 4.48)):
        seen = DELTA <= end                                           # the same floats: the lines are drawn as given
        assert_array_equal(xy(top, "calibrated|kernel"), np.column_stack([DELTA, curve["sigma_um"]])[seen])
        assert_array_equal(xy(top, "start|kernel"), np.column_stack([DELTA, curve["sigma_start_um"]])[seen])
        assert_array_equal(xy(low, "calibrated|difference")[:, 1], (curve["sigma_um"] - curve["sigma_start_um"])[seen])
        assert not np.any(xy(low, "start|difference")[:, 1])
        for ax, at in ((top, np.array(THETA)), (low, np.array(THETA) - np.array(START.theta_um))):
            what = "kernel" if ax is top else "difference"
            check_close("knots", xy(ax, "knots|" + what), np.column_stack([KNOTS, at]), rtol=1e-15)
            bars = segments(ax, "se|" + what)                         # value -+ SE, one float64 addition each
            check_close("knots' bars", bars[:, :, 1], np.column_stack([at - SE_TWIN[:3], at + SE_TWIN[:3]]), rtol=1e-14)
            band = next(c for c in ax.collections if c.get_gid() == "band|" + what).get_paths()[0].vertices
            line = xy(ax, "calibrated|" + what)
            q = int(np.argmin(np.abs(DELTA[seen] - 0.56)))            # a grid point at the second knot: its SE is the knot's
            edges = np.sort(np.unique(band[np.abs(band[:, 0] - line[q, 0]) < 1e-9][:, 1]))
            check_close("band at 0.56 um", edges, [line[q, 1] - curve["se_um"][q], line[q, 1] + curve["se_um"][q]], rtol=1e-12)
    said = words(fig)
    for text in ("0.1760 $\\pm$ 0.0032", "0.4310 $\\pm$ 0.0046", "0.6020 $\\pm$ 0.0048", "0.845 $\\pm$ 0.012", "start kernel: 0.790",
                 "0.0950 $\\pm$ 0.0060", "held, not fitted"):
        assert text in said, (text, said)
    plt.close(fig)

    # the residuals, by test_smoke_step2_report.hand_result: medians 0.01, 0.02 (training), 0.025, 0.035 (validation), 0.045, 0.065
    # (start) at offsets 0, 1; far -0.05, 0.10 (training, offsets 4, 5), -0.005 and 0.11 (validation and start, offset 4).
    # Quartiles of (-0.02, 0.01, 0.03): -0.005, 0.02; of (0.02, -0.02, 0.05, 0.06): 0.01, 0.0525 (numpy's linear rule)
    fig = F.figure_residuals(rows, s)
    near, far = panels(fig)
    for ax, gid, want in ((near, "train|twin_width_um", [0.01, 0.02]), (near, "validation|twin_width_um", [0.025, 0.035]),
                          (near, "validation|twin_width_start_um", [0.045, 0.065]), (far, "train|twin_width_um", [-0.05, 0.10]),
                          (far, "validation|twin_width_um", [-0.005]), (far, "validation|twin_width_start_um", [0.11])):
        check_close(gid, xy(ax, gid)[:, 1], want, rtol=0.0, atol=1e-15)
    check_close("quartiles, training at focus", segments(near, "quartiles|train")[0, :, 1], [-0.005, 0.02], rtol=0.0, atol=1e-15)
    check_close("quartiles, validation at 1", segments(near, "quartiles|validation")[1, :, 1], [0.01, 0.0525], rtol=0.0, atol=1e-15)
    assert "3 training twins (2 cells), 2 validation twins (2 cells)" in near.get_title("left")
    assert "1 training twin (1 cell), 1 validation twin (1 cell)" in far.get_title("left")
    assert "removed from the fit (1 near, 0 far)" in words(fig)
    plt.close(fig)

    # the cells. Near, cell 11: its twins' means are 0.05 / 3, -0.015 and (validation) 0.01 / 3; cell 12: one twin, 0.08 / 3; cell
    # 13, removed: 0.12 +- 0.02 in the test. Far: one twin each, 0.025 and -0.005
    fig = F.figure_cells(rows, s)
    near, far = panels(fig)
    values = np.array([0.05 / 3, -0.015, 0.01 / 3])
    mean = values.sum() / 3
    se = math.sqrt(((values - mean) ** 2).sum() / 2 / 3)
    check_close("kept cells, near", xy(near, "kept"), [[mean, 0], [0.08 / 3, 1]], rtol=1e-12)
    check_close("their bars", segments(near, "se|kept")[:, :, 0], [[mean - se, mean + se], [np.nan, np.nan]], rtol=1e-12)
    check_close("removed cell", xy(near, "removed"), [[0.12, 2]], rtol=1e-12)
    check_close("its bar", segments(near, "se|removed")[:, :, 0], [[0.10, 0.14]], rtol=1e-12)
    check_close("kept cells, far", xy(far, "kept"), [[0.025, 0], [-0.005, 1]], rtol=1e-12)
    assert [t.get_text() for t in near.texts if t.get_gid() == "n_twins"] == ["3", "1", "2"]
    assert near.get_title("left").endswith("3 cells, 1 removed from the fit") and far.get_title("left").endswith("2 cells")
    assert [t.get_text() for t in near.get_yticklabels()] == ["11", "12", "13"]
    plt.close(fig)

    # a page: a training twin, a validation twin, a removed one, a far twin (its line in two pieces, its focus plane open)
    fig = F.figure_nodes(rows, [(11, 1), (11, 3), (13, 7), (11, 20)], "a page")
    a, b, c, d = panels(fig)
    check_close("real widths", xy(a, "real"), [[-1, 0.30], [0, 0.20], [1, 0.31]], rtol=1e-15)
    check_close("their SE", segments(a, "se")[1], [[0, 0.19], [0, 0.21]], rtol=1e-12)        # 0.004 um2 / (2 x 0.20 um) = 0.01 um
    check_close("the twin", xy(a, "twin"), [[-1, 0.30], [0, 0.19], [1, 0.27]], rtol=1e-15)
    check_close("the start table", xy(b, "start"), [[-1, 0.26], [0, 0.18], [1, 0.36]], rtol=1e-15)
    assert {line.get_gid() for line in a.get_lines()} == {"real", "twin"} and {line.get_gid() for line in c.get_lines()} == {"real"}
    check_close("the far twin", xy(d, "real"), [[-5, 1.10], [4, 0.90]], rtol=1e-15)
    check_close("its focus plane", xy(d, "real, left out"), [[0, 0.25]], rtol=1e-15)
    pieces = [(np.asarray(line.get_xdata()).tolist(), line.get_marker()) for line in d.get_lines() if line.get_gid() == "twin"]
    assert pieces == [([-5], "_"), ([4], "_")], pieces                # nine planes apart: not joined, each a dash to be seen
    assert [line.get_marker() for line in a.get_lines() if line.get_gid() == "twin"] == ["None"]
    assert [ax.get_title("left") for ax in (a, b, c)] == ["cell 11, node 1\ntraining", "cell 11, node 3\nvalidation",
                                                          "cell 13, node 7\ntraining, cell removed from the fit"]
    assert "A panel without a line" in words(fig)                     # the removed cell's training twin: real widths alone
    check_layout("a page with a panel without a line", fig)
    plt.close(fig)


def test_reported_se():
    hand, many = hand_result(), synthetic_result()
    both = {"twin": "0.0032, 0.0046, 0.0048 $\\mu$m at the knots, 0.012 for the slope",
            "cell": "0.0028, 0.0064, 0.0067 $\\mu$m at the knots, 0.019 for the slope"}
    n_far = sum(t.set == "far" and t.role == "train" for t in many[0])                                 # no cell is removed there
    n_near = sum(t.set == "near" and t.role == "train" and t.cell_id != DISPLACED for t in many[0])
    for (twins, res), cfg, unit, se, twin_counts, cell_counts in (
            (hand, CFG, "twin", SE_TWIN, (3, 1), (2, 1)), (many, CFG, "cell", SE_CELL, (n_near, n_far), (10, 11)),
            (many, with_rule(bootstrap_cell_min=11), "larger", np.maximum(SE_TWIN, SE_CELL), (n_near, n_far), (10, 11))):
        _rows, curve, s = report_of(twins, res, cfg=cfg)
        fig = F.figure_kernel(curve, KNOTS, s)
        _top, low = panels(fig)[:2]
        at = np.array(THETA) - np.array(START.theta_um)
        check_close("bars, " + unit, segments(low, "se|difference")[:, :, 1], np.column_stack([at - se[:3], at + se[:3]]), rtol=1e-13)
        line = xy(low, "calibrated|difference")                       # the band's two edges, point by point, are the line -+ se_um
        band = next(c for c in low.collections if c.get_gid() == "band|difference").get_paths()[0].vertices
        for (x, y), e in list(zip(line, curve["se_um"]))[1:]:
            edges = band[np.abs(band[:, 0] - x) < 1e-9][:, 1]
            check_close("band, " + unit, [edges.min(), edges.max()], [y - e, y + e], rtol=0.0, atol=1e-15)
        said = words(fig)
        taken = {"twin": "the twins taken as independent samples (%d near, %d far)" % twin_counts,
                 "cell": "the cells taken as independent samples (%d near, %d far)" % cell_counts}
        other = {"twin": "cell", "cell": "twin"}.get(unit)
        if other:
            assert "$\\pm$1 SE, %s. With %s: %s." % (taken[unit], taken[other], both[other]) in said, said
        else:
            assert "the larger of two" in said and all("with %s, %s" % (taken[u], both[u]) in said for u in both), said
        assert "The slope's SE holds the uncertainty of the knots too." in said and "No band where" not in said
        assert "The slope falls when the last knot rises, so the band narrows just past that knot." in said, said
        assert "0.1760 $\\pm$ %.4f" % se[0] in said and "0.845 $\\pm$ %.3f" % se[3] in said, said
        check_layout("kernel, " + unit, fig)
        plt.close(fig)


def test_reference():
    twins, res = synthetic_result()
    rows, _curve, s = report_of(twins, res)
    fig = F.figure_residuals(rows, s)
    for ax, set_ in zip(panels(fig), ("near", "far")):
        for role in ("train", "validation"):
            for field, table in (("twin_width_um", "fitted"), ("twin_width_start_um", "start")):
                if role == "train" and table == "start":
                    continue                                          # the rows hold no such width
                drawn = xy(ax, "%s|%s" % (role, field))
                offsets = list(range(4)) if set_ == "near" else list(range(4, 17))
                brute = [[r["width_um"] - r[field] for r in rows if (r["set"], r["role"], abs(r["offset"])) == (set_, role, j)
                          and r["entered"] and r[field] is not None] for j in offsets]
                check_close("medians", drawn[:, 1], [np.median(x) for x in brute], rtol=0.0, atol=1e-15)
                check_close("medians, summary", drawn[:, 1], [x["median_um"] for x in s["residuals"][set_][role][table]["by_offset"]],
                            rtol=0.0, atol=1e-15)
                assert_array_equal(np.round(drawn[:, 0]), offsets)
                if table == "fitted":
                    bars = segments(ax, "quartiles|" + role)[:, :, 1]
                    check_close("quartiles", bars, [np.quantile(x, [0.25, 0.75]) for x in brute], rtol=0.0, atol=1e-15)
    plt.close(fig)

    fig = F.figure_cells(rows, s)
    for ax, set_ in zip(panels(fig), ("near", "far")):
        want = {}
        for t in twins:                                               # a twin's mean, then its cell's mean and SE
            mine = [r["residual_um"] for r in rows if (r["cell_id"], r["node_id"]) == (t.cell_id, t.node_id) and r["entered"]
                    and r["residual_um"] is not None]
            if t.set == set_ and not (set_ == "near" and t.cell_id == DISPLACED):
                want.setdefault(t.cell_id, []).append(sum(mine) / len(mine))
        cells = [int(t.get_text()) for t in panels(fig)[0].get_yticklabels()]
        assert cells == sorted({t.cell_id for t in twins})
        drawn, bars = xy(ax, "kept"), segments(ax, "se|kept")
        assert [cells[int(y)] for y in drawn[:, 1]] == list(want)
        for (x, _y), bar, v in zip(drawn, bars, want.values()):
            check_close("a cell's mean", x, sum(v) / len(v), rtol=1e-12)
            se = math.sqrt(sum((a - sum(v) / len(v)) ** 2 for a in v) / (len(v) - 1) / len(v))
            check_close("a cell's SE", (bar[1, 0] - bar[0, 0]) / 2, se, rtol=1e-9)        # the difference of two nearby floats
    near, far = panels(fig)
    removed = [c for c in s["cells"]["near"]["tested"] if c["removed"]]
    check_close("the removed cell", xy(near, "removed"), [[removed[0]["mean_um"], cells.index(DISPLACED)]], rtol=1e-12)
    assert not [line for line in far.get_lines() if line.get_gid() == "removed"]
    plt.close(fig)


def test_convergence():
    raise unittest.SkipTest("plotting only: nothing is discretised")


def _numbers(fig):
    """Every line's and collection's points, by axes and gid."""
    return [[(line.get_gid(), np.asarray(line.get_xydata()).tolist()) for line in ax.get_lines() if line.get_gid()]
            + [(c.get_gid(), [np.asarray(p.vertices).tolist() for p in c.get_paths()]) for c in ax.collections if c.get_gid()] for ax in panels(fig)]


def test_invariants():
    twins, res = synthetic_result()
    rows, curve, s = report_of(twins, res)
    before = copy.deepcopy((rows, curve, s))
    shuffled = [rows[i] for i in make_rng().permutation(len(rows))]
    back = json.loads(json.dumps(s, sort_keys=True))                  # as calibration_io writes it
    keys = sorted({(r["cell_id"], r["node_id"]) for r in rows if r["set"] == "far"})[:3]
    for draw in (lambda a, b: F.figure_residuals(a, b), lambda a, b: F.figure_nodes(a, keys, "x"), lambda a, b: F.figure_kernel(curve, KNOTS, b)):
        one, two = draw(rows, s), draw(shuffled, back)
        assert repr(_numbers(one)) == repr(_numbers(two)) and words(one) == words(two)
        plt.close(one)
        plt.close(two)
    one, two = F.figure_cells(rows, s), F.figure_cells(shuffled, back)
    for a, b in zip(panels(one), panels(two)):                        # the cells come in the order of the rows: compared by cell
        for gid in {line.get_gid() for line in a.get_lines() if line.get_gid()}:
            p, q = (v[np.argsort(v[:, 1])] for v in (xy(a, gid), xy(b, gid)))
            check_close("cells, shuffled", p, q, rtol=1e-12)          # a mean over another order: roundoff
    plt.close(one)
    plt.close(two)
    assert repr(before) == repr((rows, curve, s))


def test_contract():
    twins, res = synthetic_result()
    rows, curve, s = report_of(twins, res)
    by_set = {set_: sorted({(t.cell_id, t.node_id) for t in twins if t.set == set_}) for set_ in ("near", "far")}
    gone = [key for key in by_set["near"] if key[0] == DISPLACED]
    plt.close("all")                                                  # what a failed check before this one left open
    for name, fig in (("kernel", F.figure_kernel(curve, KNOTS, s)), ("residuals", F.figure_residuals(rows, s)), ("cells", F.figure_cells(rows, s)),
                      ("a far page", F.figure_nodes(rows, by_set["far"][:20], "Step 2, far set, page 1 of 2")),
                      ("a removed cell", F.figure_nodes(rows, gone, "a removed cell")), ("one twin", F.figure_nodes(rows, by_set["far"][2:3], "one"))):
        assert isinstance(fig, matplotlib.figure.Figure)
        check_layout(name, fig)
        plt.close(fig)
    with tempfile.TemporaryDirectory() as tmp:
        seen = []                                                     # the pages, as write_all asks for them
        original = F.figure_nodes
        F.figure_nodes = lambda r, keys, title: seen.append((list(keys), title)) or original(r, keys[:1], title)     # one panel: for time
        try:
            paths = F.write_all(Path(tmp) / "figures", rows, curve, KNOTS, s)
        finally:
            F.figure_nodes = original
        names = [Path(p).name for p in paths]
        assert names == ["step2_kernel.png", "step2_residuals.png", "step2_cells.png", "step2_twins_near_01.png", "step2_twins_near_02.png",
                         "step2_twins_near_03.png", "step2_twins_far_01.png", "step2_twins_far_02.png"], names
        assert all(type(p) is str and Path(p).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for p in paths)
    assert [key for keys, _ in seen for key in keys] == by_set["near"] + by_set["far"]         # by set, then cell, then node
    assert [len(keys) for keys, _ in seen] == [20, 20, 6, 20, 20], [len(keys) for keys, _ in seen]        # 46 near twins, 40 far
    assert "near set, page 2 of 3" in seen[1][1] and "far set, page 2 of 2" in seen[4][1]
    assert not plt.get_fignums()                                      # write_all closes every figure it draws


def test_determinism():
    twins, res = synthetic_result()
    rows, curve, s = report_of(twins, res)
    for draw in (lambda: F.figure_kernel(curve, KNOTS, s), lambda: F.figure_residuals(rows, s)):
        drawn = []
        for _ in range(2):
            fig = draw()
            fig.canvas.draw()
            drawn.append((repr(_numbers(fig)), words(fig), np.asarray(fig.canvas.buffer_rgba()).astype(int)))
            plt.close(fig)
        (numbers, said, pixels), (numbers2, said2, pixels2) = drawn
        assert numbers == numbers2 and said == said2
        # matplotlib's layout solver gives the panels' places with an uncertain last bit (1e-16 of the figure), which now and then
        # turns a pixel at a line's edge by 1 of 255 [run 2027-01-01: 196 of 3 million pixels in 2 drawings of 17]
        assert pixels.shape == pixels2.shape and np.abs(pixels - pixels2).max() <= 2
        assert np.mean(np.any(pixels != pixels2, axis=-1)) < 1e-3


def test_edge_cases():
    twins, res = hand_result()
    rows, _curve, s = report_of(twins, res)
    for keys in ([], [(1, i) for i in range(21)]):
        try:
            F.figure_nodes(rows, keys, "")
        except ValueError as e:
            assert "1 to 20" in str(e)
        else:
            raise AssertionError("%d twins on a page were not refused" % len(keys))
    # theta_1 and the slope at their bounds: no band and no bar there, and the words say why
    _rows, curve, t = report_of(twins, at_its_bound(at_its_bound(res, 0), 3))
    fig = F.figure_kernel(curve, KNOTS, t)
    said = words(fig)
    assert said.count("at its bound, no SE") == 2 and "No band where" in said, said
    assert "no SE, 0.0064, 0.0067 $\\mu$m at the knots, no SE for the slope" in said and "The slope's SE holds" not in said, said
    assert np.isnan(segments(panels(fig)[1], "se|difference")[0, :, 1]).all()
    check_layout("kernel at a bound", fig)
    plt.close(fig)
    # a slope that does not follow the last knot: the band narrows nowhere, and the words do not say that it does
    joint = dataclasses.replace(res.joint, cov_cluster=np.diag(np.diag(res.joint.cov_cluster)))
    _rows, curve, t = report_of(twins, dataclasses.replace(res, joint=joint))
    fig = F.figure_kernel(curve, KNOTS, t)
    assert "narrows" not in words(fig)
    plt.close(fig)
    # no SE by cell at all, as with one cell: said once
    joint = dataclasses.replace(res.joint, cov_cell=np.full((4, 4), np.nan), se_cell=np.full(4, np.nan))
    _rows, curve, t = report_of(twins, dataclasses.replace(res, joint=joint))
    fig = F.figure_kernel(curve, KNOTS, t)
    assert "With the cells taken as independent samples (2 near, 1 far): no SE." in words(fig), words(fig)
    plt.close(fig)
    # a curve that ends near the last knot: one column, the slope still in words; a start that goes on along its tangent
    tangent = dataclasses.replace(res, start=Trial("near", START.sigma0_um, START.theta_um, None))
    _rows, curve, t = report_of(twins, tangent, np.linspace(0.0, 1.2, 61))
    fig = F.figure_kernel(curve, KNOTS, t)
    assert len(panels(fig)) == 2 and "%.3f $\\pm$ %.3f" % (GAMMA, SE_TWIN[3]) in words(fig) and "along its tangent" in words(fig)
    check_layout("a short curve", fig)
    plt.close(fig)
    # no validation twin: the panels and the titles without them; few twins
    kept = [t for t in twins if t.role == "train"]
    rows2, _curve, t = report_of(kept, dataclasses.replace(res, held_out=()))
    fig = F.figure_residuals(rows2, t)
    near, _far = panels(fig)
    assert xy(near, "validation|twin_width_um").size == 0 and "no validation twin" in near.get_title("left") and "RMS: none" in near.get_title("left")
    assert "removed from the fit" not in words(fig)
    check_layout("no validation twin", fig)
    plt.close(fig)
    fig = F.figure_cells(rows, s)
    check_layout("three cells", fig)
    plt.close(fig)
    # a twin without any real width has no row: its panel says so
    fig = F.figure_nodes(rows, [(11, 1), (99, 9)], "a page")
    assert panels(fig)[1].get_title("left") == "cell 99, node 9\nno plane with a width" and "without a line" not in words(fig)
    check_layout("a twin without a width", fig)
    plt.close(fig)


# ---------------------------------------------------------------- runner ---

def _environment():
    parts = [f"python {platform.python_version()}"]
    for package in REPORT_PACKAGES:
        try:
            parts.append(f"{package} {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            parts.append(f"{package} (not installed)")
    parts.append(platform.platform())
    parts.append(f"seed {SEED}")
    return " | ".join(parts)


def main():
    checks = [(name, obj) for name, obj in globals().items()
              if name.startswith("test_") and callable(obj)]
    print(f"== {Path(__file__).name}")
    print(_environment())

    results = []
    for name, func in checks:
        start = time.perf_counter()
        try:
            func()
            status, detail = "PASS", ""
        except unittest.SkipTest as exc:
            status, detail = "SKIP", str(exc)
        except NotImplementedError as exc:
            status, detail = "TODO", str(exc)
        except AssertionError as exc:
            status, detail = "FAIL", str(exc)
        except Exception:  # unexpected errors are reported, never hidden
            status, detail = "ERROR", traceback.format_exc()
        results.append((name, status, time.perf_counter() - start, detail))

    width = max([len(name) for name, _, _, _ in results] + [4])
    for name, status, seconds, detail in results:
        lines = detail.strip().splitlines()
        headline = lines[0] if lines else ""
        print(f"{status:<5}  {name:<{width}}  {seconds:8.3f}s  {headline}".rstrip())

    for name, status, _seconds, detail in results:
        if status in ("FAIL", "ERROR"):
            print(f"\n---- {status}: {name}\n{detail.strip()}")

    counts = {s: sum(1 for r in results if r[1] == s)
              for s in ("PASS", "FAIL", "ERROR", "TODO", "SKIP")}
    print("\n-- " + ", ".join(f"{n} {s.lower()}" for s, n in counts.items()))
    for path in _SAVED_ARTIFACTS:
        print(f"-- arrays from a failed comparison: {path}")
    failed = counts["FAIL"] + counts["ERROR"] + counts["TODO"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
