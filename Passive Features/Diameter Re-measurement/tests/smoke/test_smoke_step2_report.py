"""Smoke test for step 2's report -- Block 59 in specs/SPEC.md (section 5, "Step 2, wave 2"; D-292):
analysis.step2_report.kernel_curve, residual_rows and summary.

The Step2Result is put together here from the contract's dataclasses (Blocks 53, 57 and 58), its joint covariance of the knots and
the slope too: nothing is fitted or rendered, no other block of the wave runs. hand_result: nine twins whose widths, medians and
RMS are written out. synthetic_result: twins in many cells, near and far, training and validation, one cell displaced and removed
from the near set; the twins' widths are omega = sigma_r(|k dz - z|)^2 + w^2 under three tables. test_smoke_step2_figures.py draws
the same results.

Checks
    test_known_answer   kernel_curve: at a knot the knot's value and SEs [1e-6 relative]; at focus sigma_r(0), held, and no SE;
                        past the last knot theta_3 + gamma (delta - 0.84 um) and the SEs' closed form, the covariance of theta_3 and
                        gamma in it. residual_rows and summary on hand_result: rows, medians, RMS, numbers, ratios and a tested
                        cell's SE against the values in the comments
    test_reported_se    whose SE is reported (step 1's rule on the fit with the fewer cells: 1, 2, 9, 10, 12 and 30 cells, and
                        bootstrap_unit "node"), at every defocus and for every unknown of the summary; the slope's SE with the
                        knots held, how it follows them, and the correlations in that unit
    test_reference      the SEs between the knots against the kernel's derivatives in closed form (cardinal splines) [1e-6]; past
                        the last knot against 20 000 draws of the knots and the slope, correlated [3 %]; the start table against
                        kernel.sigma_r on a RendererConfig typed out
    test_convergence    not a discretisation (SkipTest)
    test_invariants     on synthetic_result: one row per finite real width, in order; the planes that count are Block 53's
                        fit_planes; what the result does not hold is None; the removal concerns one set; nothing given is changed
    test_contract       shapes, dtypes, fields, plain Python values; the summary survives json and step2_io.save_step2 unchanged
    test_determinism    two calls agree
    test_edge_cases     an unknown at its bound: no SE where it moves the kernel, the others' SE elsewhere; one cell: no SE by
                        cell; no validation twin; a twin the result does not hold; the refusals

Run (from Passive Features/Diameter Re-measurement/)
    python3 tests/smoke/test_smoke_step2_report.py
    python3 -m pytest tests/smoke/test_smoke_step2_report.py -q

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
from scipy.interpolate import CubicSpline  # noqa: E402

from allen_diameter.analysis import step2_report as R  # noqa: E402
from allen_diameter.analysis.cell_outliers import assess_set  # noqa: E402
from allen_diameter.analysis.step2_pool import Trial  # noqa: E402
from allen_diameter.analysis.step2_stages import (Depth, FarFit, HeldOut, Joint, NearFit, OffsetNoise, Rows,  # noqa: E402
                                                  Step2Result)
from allen_diameter.analysis.step2_twins import Twin, fit_planes  # noqa: E402
from allen_diameter.config import DiameterConfig, RendererConfig, Step2Config  # noqa: E402
from allen_diameter.loading import step2_io  # noqa: E402
from allen_diameter.model import kernel  # noqa: E402

SEED = 20270101
REPORT_PACKAGES = ("numpy", "scipy")
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
_SAVED_ARTIFACTS = []  # files written by check_close during this run

CFG, S2 = DiameterConfig(), Step2Config()
DZ = CFG.acquisition.dz_um                                            # 0.28 um
KNOTS = (0.28, 0.56, 0.84)                                            # Step2Config.knots_um (um)
SIGMA0 = 0.080                                                        # um, held
START = Trial("far", SIGMA0, (0.1536, 0.3924, 0.5620), 0.79)          # the pilot cell's table, with its slope
THETA, GAMMA = (0.1760, 0.4310, 0.6020), 0.845                        # the calibrated table (um; um per um)
FREE = (0.0950, 0.1720, 0.4290, 0.6010)                               # sigma_r(0) free: sigma0, theta (um)
# the uncertainty of theta_1, theta_2, theta_3 (um) and gamma (um per um), by twin and by cell: SEs of which neither is the larger
# for every unknown, and a slope that falls when theta_3 rises (Block 58's amendment 1 found a correlation of -0.94)
NAMES = ("theta1", "theta2", "theta3", "gamma")
SE_TWIN, SE_CELL = np.array([0.0032, 0.0046, 0.0048, 0.0120]), np.array([0.0028, 0.0064, 0.0067, 0.0190])
CORR_TWIN = np.array([[1.0, 0.4, 0.1, -0.10], [0.4, 1.0, 0.5, -0.50], [0.1, 0.5, 1.0, -0.94], [-0.10, -0.50, -0.94, 1.0]])
CORR_CELL = np.array([[1.0, 0.4, 0.1, 0.05], [0.4, 1.0, 0.5, -0.35], [0.1, 0.5, 1.0, -0.90], [0.05, -0.35, -0.90, 1.0]])
SE_HELD = (0.0035, 0.0055)                                            # the far fit's own, by twin and by cell: knots and depths held
PER_KNOT = (0.04, -0.12, -2.30)                                       # the slope's change per um of each knot (um per um, per um)
SE_FREE, SE_FREE_CELL = np.array([0.0060, 0.0035, 0.0050, 0.0053]), np.array([0.0084, 0.0049, 0.0070, 0.0074])        # of FREE (um)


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


def _raises(exc, text, func, *args, **kw):
    try:
        func(*args, **kw)
    except exc as e:
        assert text in str(e), (text, str(e))
        return
    raise AssertionError("%s not raised" % exc.__name__)


# ---------------------------------------------------- a Step2Result by hand ---

def key_of(t):
    return (t.cell_id, t.node_id)


def make_twin(cell, node, set_, role, offsets, widths, se_omega=0.004, k_star=40, status=None):
    """A Twin whose real widths (um) are given at the planes k* + offsets; a NaN width is a plane without one."""
    offsets, widths = np.asarray(offsets, dtype=np.int64), np.asarray(widths, dtype=np.float64)
    n = offsets.size
    status = ["ok" if np.isfinite(w) else "bg_few" for w in widths] if status is None else status
    return Twin(cell_id=cell, node_id=node, set=set_, role=role, d_um=0.5, mu_per_um=1.0, k_star=k_star, z_sub_um=k_star * DZ,
                cx_um=50.0, cy_um=60.0, theta_rad=0.3, phi_rad=0.1, B_pilot_gl=180.0, d_pilot_um=0.55, alpha_pilot=0.5,
                ks=k_star + offsets, B_gl=np.full(n, 180.0), noise_sd_gl=np.full(n, 3.9), omega_um2=widths ** 2,
                se_omega_um2=np.broadcast_to(np.asarray(se_omega, dtype=np.float64), (n,)).copy(), area_gl_um=np.full(n, 20.0),
                status=tuple(status))


def make_rows(twins, which):
    """Block 58's Rows over the planes of the stage that count (Block 53's fit_planes); the weights are not read by the report."""
    at = [(i, q) for i, t in enumerate(twins) for q in np.flatnonzero(fit_planes(t, S2, which))]
    tw, pl = (np.array(a, dtype=np.int64) for a in (zip(*at) if at else ((), ())))
    return Rows(twin=tw, plane=pl, offset=np.array([abs(int(twins[i].ks[q]) - twins[i].k_star) for i, q in at], dtype=np.int64),
                omega_um2=np.array([twins[i].omega_um2[q] for i, q in at]), w=np.ones(len(at)),
                cell=np.array([twins[i].cell_id for i, _ in at], dtype=np.int64))


def _sim(twins, rows, sims, name):
    return np.array([sims[key_of(twins[i])][name][q] for i, q in zip(rows.twin, rows.plane)])


def cov_of(se, corr):
    return np.outer(se, se) * corr


def near_fit(twins, sims, name, x, trial, names=NAMES[:3], se=SE_TWIN[:3], se_cell=SE_CELL[:3], corr=CORR_TWIN[:3, :3], z_bound=(),
             calls=40):
    rows, S = make_rows(twins, "near"), len(x)
    return NearFit(keys=tuple(key_of(t) for t in twins), names=names, x=np.array(x), se_cluster=np.array(se), se_cell=np.array(se_cell),
                   cov_cluster=cov_of(se, corr), at_bound=np.zeros(S, dtype=bool), influence_um=np.zeros((len(twins), S)),
                   z_um=np.array([t.z_sub_um for t in twins]), z_at_bound=np.array([key_of(t) in z_bound for t in twins], dtype=bool),
                   rows=rows, omega_sim_um2=_sim(twins, rows, sims, name), cost=12.5, n_evaluations=calls, success=True,
                   message="`xtol` termination condition is satisfied.", trial=trial)


def far_fit(twins, sims, name, trial, calls=12):
    rows = make_rows(twins, "far")
    return FarFit(keys=tuple(key_of(t) for t in twins), gamma=trial.gamma, se_cluster=SE_HELD[0], se_cell=SE_HELD[1], at_bound=False,
                  rows=rows, omega_sim_um2=_sim(twins, rows, sims, name), cost=30.0, n_evaluations=calls, success=True,
                  message="`ftol` termination condition is satisfied.", trial=trial)


def joint_of(near, far):
    """Block 58's Joint of two fits, with the SEs and the correlations written above."""
    return Joint(names=NAMES, cov_cluster=cov_of(SE_TWIN, CORR_TWIN), cov_cell=cov_of(SE_CELL, CORR_CELL), se_cluster=SE_TWIN.copy(),
                 se_cell=SE_CELL.copy(), dgamma_dtheta=np.array(PER_KNOT), n_twins=(len(near.keys), len(far.keys)),
                 n_cells=tuple(len({cell for cell, _ in fit.keys}) for fit in (near, far)))


def at_its_bound(res, which):
    """The result with theta_1 (which = 0) or the slope (3) at its bound, as Block 58 gives it: NaN in its row and column and for its
    SEs, and no part in how the slope follows the knots."""
    joint = copy.deepcopy(res.joint)
    for cov, se in ((joint.cov_cluster, joint.se_cluster), (joint.cov_cell, joint.se_cell)):
        cov[which, :] = cov[:, which] = se[which] = np.nan
    if which == 3:
        joint.dgamma_dtheta[:] = 0.0
        far = dataclasses.replace(res.far, se_cluster=math.nan, se_cell=math.nan, at_bound=True)
        return dataclasses.replace(res, joint=joint, far=far)
    joint.dgamma_dtheta[which] = 0.0
    near = copy.deepcopy(res.near)
    near.cov_cluster[which, :] = near.cov_cluster[:, which] = near.se_cluster[which] = near.se_cell[which] = np.nan
    near.at_bound[which] = True
    return dataclasses.replace(res, joint=joint, near=near)


def with_cells(res, n_near, n_far):
    """The result with two made-up twins in each of n_near and n_far cells in its two fits, for kernel_curve, which reads their cells
    alone."""
    near, far = (dataclasses.replace(fit, keys=tuple((cell, node) for cell in range(1, n + 1) for node in (1, 2)))
                 for fit, n in ((res.near, n_near), (res.far, n_far)))
    return dataclasses.replace(res, near=near, far=far, joint=joint_of(near, far))


def with_rule(**calibration):
    """The default configuration with other values of the calibration section."""
    return dataclasses.replace(CFG, calibration=dataclasses.replace(CFG.calibration, **calibration))


def twin_values(twins, fit):
    """A twin's value in the cell test: its mean residual (um) over the planes of the fit."""
    r = np.sqrt(fit.rows.omega_um2) - np.sqrt(fit.omega_sim_um2)
    return [t.cell_id for t in twins], np.array([np.mean(r[fit.rows.twin == i]) for i in range(len(twins))])


def assemble(twins, sims, outliers=None, z_bound=()):
    """A Step2Result of these twins. sims: {key: {"fitted", "start", "sigma0_free", "first"}}, the twin's squared widths (n,) under
    each table ("first": the fit made before a cell was removed). outliers: the two records, or None: Block 19.8's own test."""
    of_near, of_far = ([t for t in twins if t.set == s and t.role == "train"] for s in ("near", "far"))
    near_trial, far_trial = Trial("near", SIGMA0, THETA, None), Trial("far", SIGMA0, THETA, GAMMA)
    near_first = near_fit(of_near, sims, "first", np.array(THETA) + 0.002, near_trial)
    far_first = far_fit(of_far, sims, "first", far_trial)
    if outliers is None:
        outliers = {"near": assess_set(*twin_values(of_near, near_first), CFG), "far": assess_set(*twin_values(of_far, far_first), CFG)}
    kept, kept_far = ([t for t in group if t.cell_id not in outliers[s]["removed"]] for s, group in (("near", of_near), ("far", of_far)))
    near, far = near_fit(kept, sims, "fitted", THETA, near_trial, z_bound=z_bound), far_fit(kept_far, sims, "fitted", far_trial)
    held = tuple(HeldOut(key=key_of(t), set=t.set,
                         depth={name: Depth(z_um=t.z_sub_um, se_um=0.01, at_bound=key_of(t) in z_bound, n_planes=7, chi2=5.0)
                                for name in ("fitted", "start", "sigma0_free")},
                         omega_sim_um2={name: sims[key_of(t)][name] for name in ("fitted", "start", "sigma0_free")},
                         entered=fit_planes(t, S2, t.set)) for t in twins if t.role == "validation")
    return Step2Result(
        start=START, near=near, near_first=near_first if len(kept) < len(of_near) else None,
        near_sigma0_free=near_fit(kept, sims, "sigma0_free", FREE, Trial("near", FREE[0], FREE[1:], None),
                                  names=("sigma0",) + NAMES[:3], se=SE_FREE, se_cell=SE_FREE_CELL,
                                  corr=np.full((4, 4), 0.2) + 0.8 * np.eye(4), calls=55),
        far=far, far_first=far_first if len(kept_far) < len(of_far) else None, joint=joint_of(near, far),
        depths={key_of(t): Depth(z_um=t.z_sub_um, se_um=0.01, at_bound=key_of(t) in z_bound, n_planes=7, chi2=5.0) for t in of_far},
        noise={"near": OffsetNoise(np.arange(4), np.array([0.0009, 0.0022, 0.0060, 0.0210]), np.full(4, 9)),
               "far": OffsetNoise(np.arange(4, 17), 0.05 * np.arange(4, 17), np.full(13, 9))},
        outliers=outliers, held_out=held,
        table=dict(kernel_family="gaussian_table_spline", kernel_table_delta_um=(0.0,) + KNOTS, kernel_table_sigma_um=(SIGMA0,) + THETA,
                   sigma_r0_um=SIGMA0, kernel_continuation="linear", kernel_continuation_slope=GAMMA))


def hand_result():
    """(twins, result): the residuals (um) below, written as real width and twin width; cell 13 removed from the near set."""
    nan = np.nan
    table = [  # cell, node, set, role, offsets, real widths, twin widths: fitted, start, sigma_r(0) free, first fit (um)
        (11, 1, "near", "train", (-1, 0, 1), (0.30, 0.20, 0.31), (0.30, 0.19, 0.27), None, (0.29, 0.18, 0.26), (0.30, 0.19, 0.27)),
        (11, 2, "near", "train", (-1, 0, 1), (0.35, 0.25, nan), (0.36, 0.27, nan), None, (0.35, 0.26, nan), (0.36, 0.27, nan)),
        (11, 3, "near", "validation", (-1, 0, 1), (0.32, 0.21, 0.33), (0.30, 0.20, 0.35), (0.26, 0.18, 0.36), (0.31, 0.20, 0.34), None),
        (12, 1, "near", "train", (-1, 0, 1), (0.40, 0.22, 0.41), (0.38, 0.19, 0.38), None, (0.37, 0.18, 0.37), (0.38, 0.19, 0.38)),
        (13, 7, "near", "train", (-1, 0, 1), (0.50, 0.40, 0.50), None, None, None, (0.40, 0.30, 0.40)),
        (13, 8, "near", "train", (-1, 0, 1), (0.54, 0.44, 0.54), None, None, None, (0.40, 0.30, 0.40)),
        (13, 9, "near", "validation", (-1, 0, 1), (0.45, 0.30, 0.46), (0.40, 0.26, 0.40), (0.38, 0.24, 0.39), (0.41, 0.26, 0.41), None),
        (11, 20, "far", "train", (-5, 0, 4), (1.10, 0.25, 0.90), (1.00, nan, 0.95), None, None, (1.00, nan, 0.95)),
        (12, 22, "far", "validation", (-4, 0, 4), (0.92, 0.26, 0.95), (0.90, nan, 0.98), (0.80, nan, 0.85), None, None)]
    twins, sims = [], {}
    for cell, node, set_, role, offsets, real, *widths in table:
        twins.append(make_twin(cell, node, set_, role, offsets, real))
        sims[(cell, node)] = {name: np.full(3, nan) if w is None else np.square(w)
                              for name, w in zip(("fitted", "start", "sigma0_free", "first"), widths)}
    cells = [dict(specimen_id=c, n_nodes=n, mean_um=m, ref_mean_um=0.0, sigma_b2_um2=0.0, sigma_w2_um2=1e-4, sd_um=0.01, z=100.0 * m,
                  p=p, removed=c == 13) for c, n, m, p in ((11, 2, 0.0025 / 3.0, 0.9), (12, 1, 0.08 / 3.0, 0.02), (13, 2, 0.12, 1e-9))]
    record = dict(n_cells=3, applied=True, alpha=0.05, p_threshold=0.05 / 3.0, min_cells=2, anova={}, rows=cells, removed=[13])
    far = dict(n_cells=1, applied=False, alpha=0.05, p_threshold=0.05, min_cells=10, anova={}, removed=[],
               rows=[dict(specimen_id=11, n_nodes=1, mean_um=0.025, ref_mean_um=nan, sigma_b2_um2=nan, sigma_w2_um2=nan, sd_um=nan,
                          z=nan, p=nan, removed=False)])
    return twins, assemble(twins, sims, {"near": record, "far": far})


# made-up cells, numbered outside Allen's specimens so that no figure of them is taken for a result: {cell: (near, far twins)}
CELLS = {900000101: (4, 4), 900000102: (5, 4), 900000103: (4, 3), 900000104: (3, 4), 900000105: (4, 3), 900000106: (5, 4),
         900000107: (4, 4), 900000108: (4, 3), 900000109: (4, 4), 900000110: (5, 4), 900000111: (4, 3)}
DISPLACED = 900000109                                                 # the cell removed from the near set


def synthetic_result(cells=None, displaced=DISPLACED, seed=SEED):
    """(twins, result) of {cell: (near twins, far twins)}. Each node has its own width w = 0.33 d and axis depth z; its real squared
    widths are sigma_r(|k dz - z|)^2 + w^2 under a true table near the calibrated one, plus noise that grows with the distance from
    focus (the SDs of checks/step2_prepared_twin_2027-01-01, output_recovery.txt, for the near planes), a shift of the node and one
    of its cell; the twins' widths are the same law under the calibrated, the start and the sigma_r(0)-free table."""
    rng, twins, sims = make_rng(seed), [], {}
    far_rcfg = {"fitted": (SIGMA0, THETA, GAMMA), "start": (SIGMA0, START.theta_um, START.gamma), "sigma0_free": (FREE[0], FREE[1:], GAMMA),
                "first": (SIGMA0, tuple(np.array(THETA) + 0.002), GAMMA), "true": (SIGMA0, (0.1780, 0.4290, 0.6050), 0.850)}
    rcfg = {name: dataclasses.replace(RendererConfig(), kernel_family="gaussian_table_spline", kernel_table_delta_um=(0.0,) + KNOTS,
                                      kernel_table_sigma_um=(s0,) + tuple(theta), sigma_r0_um=s0, kernel_continuation="linear",
                                      kernel_continuation_slope=g) for name, (s0, theta, g) in far_rcfg.items()}
    for cell, counts in (CELLS if cells is None else cells).items():
        shift_cell = rng.normal(0.0, 0.002)
        for set_, n_twins, reach in zip(("near", "far"), counts, (3, 16)):
            for i in range(n_twins):
                offsets = np.arange(-reach, reach + 1)
                j, k_star, z = np.abs(offsets), int(rng.integers(40, 200)), rng.uniform(-0.12, 0.12)
                own = 0.33 * (rng.uniform(0.38, 0.60) if set_ == "near" else rng.uniform(0.60, 0.80))
                law = {name: kernel.sigma_r(np.abs(offsets * DZ - z), c) ** 2 + own ** 2 for name, c in rcfg.items()}
                sd_omega = np.where(j <= 3, np.array([0.0009, 0.0022, 0.0060, 0.0210])[np.minimum(j, 3)], 0.030 * j * np.sqrt(law["true"]))
                width = np.sqrt(np.maximum(law["true"] + rng.normal(0.0, sd_omega), 1e-4))
                width = width + shift_cell + rng.normal(0.0, 0.004 if set_ == "near" else 0.020)
                width = width + (0.060 if cell == displaced and set_ == "near" else 0.0)
                status = np.array(["ok"] * offsets.size, dtype=object)
                status[rng.random(offsets.size) < 0.04] = "poor_fit"
                if set_ == "far":                                     # the far scan keeps the width of a core fit ended at a bound
                    status[(j > 12) & (rng.random(offsets.size) < 0.10)] = "at_bound"
                width[status == "poor_fit"] = np.nan
                node = 1000 + 37 * i + (5000 if set_ == "far" else 0)
                role = "validation" if (i + cell) % 4 == 1 else "train"
                twins.append(make_twin(cell, node, set_, role, offsets, width, se_omega=0.8 * sd_omega, k_star=k_star, status=status))
                away = j <= 3 if set_ == "far" else np.zeros(offsets.size, dtype=bool)          # not evaluated for a far twin
                sims[(cell, node)] = {name: np.where(away, np.nan, law[name]) for name in ("fitted", "start", "first")}
                sims[(cell, node)]["sigma0_free"] = law["sigma0_free"] if set_ == "near" else np.full(offsets.size, np.nan)
    at_bound = tuple(key_of(next(t for t in twins if t.set == s and t.role == r)) for s, r in
                     (("near", "train"), ("far", "train"), ("near", "validation")))
    return twins, assemble(twins, sims, z_bound=at_bound)


def _plain(x, path="summary"):
    """Every value a dict with string keys, a list, a str, a bool, an int, a finite float or None."""
    if type(x) is dict:
        for k, v in x.items():
            assert type(k) is str, (path, k)
            _plain(v, path + "." + k)
    elif type(x) is list:
        for i, v in enumerate(x):
            _plain(v, "%s[%d]" % (path, i))
    else:
        assert x is None or type(x) in (str, bool, int) or (type(x) is float and math.isfinite(x)), (path, type(x), x)


# ---------------------------------------------------------------- checks ---

def test_known_answer():
    twins, res = hand_result()
    curve = R.kernel_curve(res, CFG, S2, [0.0, 0.28, 0.56, 0.84, 1.00, 1.40, 4.48])
    # at a knot sigma_r is the knot [roundoff of the spline's solve]; at focus sigma_r(0), held; past the last knot a straight line
    x = np.array([1.00, 1.40, 4.48]) - 0.84
    check_close("sigma at the knots", curve["sigma_um"][1:4], THETA, rtol=1e-12)
    check_close("sigma past the last knot", curve["sigma_um"][4:], THETA[2] + GAMMA * x, rtol=1e-12)
    assert curve["sigma_um"][0] == SIGMA0
    for name, se, corr in (("se_twin_um", SE_TWIN, CORR_TWIN), ("se_cell_um", SE_CELL, CORR_CELL)):
        # at a knot the knot's SE [1e-6, SPEC's tolerance; the central difference of a function that is theta_m itself there errs by
        # roundoff / step, about 1e-11]; at focus none [exact: no unknown moves the kernel there]
        check_close(name + " at the knots", curve[name][1:4], se[:3], rtol=1e-6)
        assert curve[name][0] == 0.0
        # past it sigma_r = theta_3 + gamma x is linear in the unknowns, so the first order is the whole SE:
        # Var theta_3 + 2 x Cov(theta_3, gamma) + x^2 Var gamma
        want = np.sqrt(se[2] ** 2 + 2.0 * x * corr[2, 3] * se[2] * se[3] + x ** 2 * se[3] ** 2)
        check_close(name + " past the last knot", curve[name][4:], want, rtol=1e-6)

    rows = R.residual_rows(res, twins)
    assert len(rows) == 9 * 3 - 1                                      # 9 twins of 3 planes, one plane without a real width
    want = {  # (cell, node, offset): residual (um), entered, removed, by the table of hand_result
        (11, 1, -1): (0.00, True, False), (11, 1, 0): (0.01, True, False), (11, 1, 1): (0.04, True, False),
        (11, 2, -1): (-0.01, True, False), (11, 2, 0): (-0.02, True, False),
        (11, 3, -1): (0.02, True, False), (11, 3, 0): (0.01, True, False), (11, 3, 1): (-0.02, True, False),
        (12, 1, -1): (0.02, True, False), (12, 1, 0): (0.03, True, False), (12, 1, 1): (0.03, True, False),
        (13, 7, -1): (None, True, True), (13, 7, 0): (None, True, True), (13, 7, 1): (None, True, True),
        (13, 8, -1): (None, True, True), (13, 8, 0): (None, True, True), (13, 8, 1): (None, True, True),
        (13, 9, -1): (0.05, True, True), (13, 9, 0): (0.04, True, True), (13, 9, 1): (0.06, True, True),
        (11, 20, -5): (0.10, True, False), (11, 20, 0): (None, False, False), (11, 20, 4): (-0.05, True, False),
        (12, 22, -4): (0.02, True, False), (12, 22, 0): (None, False, False), (12, 22, 4): (-0.03, True, False)}
    assert [(r["cell_id"], r["node_id"], r["offset"]) for r in rows] == list(want)        # the twins' order, then their planes'
    for r in rows:
        residual, entered, removed = want[(r["cell_id"], r["node_id"], r["offset"])]
        assert (r["entered"], r["removed"]) == (entered, removed), r
        assert (r["residual_um"] is None) == (residual is None) and (r["twin_width_um"] is None) == (residual is None), r
        if residual is not None:
            check_close("residual", r["residual_um"], residual, rtol=0.0, atol=1e-15)     # roundoff of sqrt(w^2) and one difference
    focus = next(r for r in rows if (r["cell_id"], r["node_id"], r["offset"]) == (11, 1, 0))
    check_close("SE of a width", focus["se_width_um"], 0.004 / (2.0 * 0.20), rtol=1e-15)                     # 0.01 um
    assert focus["twin_width_start_um"] is None                       # a training twin: the result holds no start width
    check_close("start width", next(r for r in rows if r["node_id"] == 3 and r["offset"] == -1)["twin_width_start_um"], 0.26, rtol=1e-15)

    s = R.summary(res, twins, CFG, S2)

    def stat(x, median, sum_sq, n_planes, n_twins, n_cells):
        check_close("median", x["median_um"], median, rtol=0.0, atol=1e-15)
        check_close("rms", x["rms_um"], math.sqrt(sum_sq * 1e-4 / n_planes), rtol=1e-12)
        assert (x["n_planes"], x["n_twins"], x["n_cells"]) == (n_planes, n_twins, n_cells), x

    near, far = s["residuals"]["near"], s["residuals"]["far"]
    # training, near, |offset| 0: 0.01, -0.02, 0.03 -> median 0.01, squares 1 + 4 + 9 (1e-4 um2)
    # |offset| 1: 0.00, 0.04, -0.01, 0.02, 0.03 -> median 0.02, squares 0 + 16 + 1 + 4 + 9; together: median (0.01 + 0.02) / 2
    t = near["train"]
    assert t["n_planes_entered"] == 8 and [x["offset"] for x in t["fitted"]["by_offset"]] == [0, 1] and t["start"] is None
    stat(t["fitted"]["by_offset"][0], 0.01, 14, 3, 3, 2)
    stat(t["fitted"]["by_offset"][1], 0.02, 30, 5, 3, 2)
    stat(t["fitted"]["all_offsets"], 0.015, 44, 8, 3, 2)
    # sigma_r(0) free: every twin width 0.01 um smaller -> 0.02, -0.01, 0.04 at focus, squares 4 + 1 + 16
    stat(t["sigma0_free"]["by_offset"][0], 0.02, 21, 3, 3, 2)
    # validation, near: 0.01, 0.04 at focus; 0.02, -0.02, 0.05, 0.06 beside it; the twin of the removed cell 13 is counted
    v = near["validation"]
    stat(v["fitted"]["by_offset"][0], 0.025, 17, 2, 2, 2)
    stat(v["fitted"]["by_offset"][1], 0.035, 69, 4, 2, 2)
    # the start table there: 0.03, 0.06 at focus; 0.06, -0.03, 0.07, 0.07 beside it, squares 45 and 143
    stat(v["start"]["by_offset"][0], 0.045, 45, 2, 2, 2)
    stat(v["start"]["by_offset"][1], 0.065, 143, 4, 2, 2)
    # far: training 0.10 (|offset| 5), -0.05 (4); validation 0.02, -0.03 (4), the start table 0.12, 0.10; the focus planes do not count
    assert far["train"]["n_planes_entered"] == 2 and [x["offset"] for x in far["train"]["fitted"]["by_offset"]] == [4, 5]
    stat(far["train"]["fitted"]["all_offsets"], 0.025, 125, 2, 1, 1)
    stat(far["validation"]["fitted"]["all_offsets"], -0.005, 13, 2, 1, 1)
    stat(far["validation"]["start"]["all_offsets"], 0.11, 244, 2, 1, 1)
    assert far["train"]["sigma0_free"] is None and far["validation"]["sigma0_free"] is None
    # the validation ratio RMS fitted / RMS start: near sqrt(86 / 188), without cell 13 sqrt(9 / 54); far sqrt(13 / 244)
    for x, ratio, n in ((s["validation"]["near"], 86 / 188, (6, 2, 2)), (s["validation_kept_cells"]["near"], 9 / 54, (3, 1, 1)),
                        (s["validation"]["far"], 13 / 244, (2, 1, 1)), (s["validation_kept_cells"]["far"], 13 / 244, (2, 1, 1))):
        check_close("ratio", x["ratio"], math.sqrt(ratio), rtol=1e-12)
        check_close("ratio of the two RMS", x["rms_fitted_um"] / x["rms_start_um"], x["ratio"], rtol=1e-15)
        assert (x["n_planes"], x["n_twins"], x["n_cells"]) == n
    # the tested cells: in cell 11 the twins' means are 0.05 / 3 and -0.015, SE = half their distance; cell 12 has one twin;
    # in cell 13 they are 0.10 and 0.14 -> SE 0.02
    c = s["cells"]["near"]
    assert c["removed"] == [13] and [x["cell_id"] for x in c["tested"]] == [11, 12, 13] and s["cells"]["far"]["removed"] == []
    check_close("SE of cell 11", c["tested"][0]["se_um"], (0.05 / 3 + 0.015) / 2, rtol=1e-12)
    assert c["tested"][1]["se_um"] is None
    check_close("SE of cell 13", c["tested"][2]["se_um"], 0.02, rtol=1e-12)


def test_reported_se():
    twins, res = hand_result()
    delta = np.linspace(0.0, 4.48, 65)
    both = R.kernel_curve(res, CFG, S2, delta)
    by_twin, by_cell = both["se_twin_um"], both["se_cell_um"]
    larger = np.array([max(a, b) for a, b in zip(by_twin, by_cell)])
    assert np.any(by_twin > by_cell) and np.any(by_cell > by_twin)    # so that the larger is neither of the two
    want = {"twin": by_twin, "cell": by_cell, "larger": larger}
    # step 1's rule: by twin with one cell, the larger from 2 cells, by cell from 10 (bootstrap_cell_min); the fit with fewer decides
    for n_near, n_far, unit in ((1, 30, "twin"), (30, 1, "twin"), (2, 30, "larger"), (30, 2, "larger"), (9, 30, "larger"),
                                (10, 9, "larger"), (10, 12, "cell"), (12, 10, "cell")):
        curve = R.kernel_curve(with_cells(res, n_near, n_far), CFG, S2, delta)
        assert_array_equal(curve["se_um"], want[unit], err_msg="%d and %d cells" % (n_near, n_far))
        assert_array_equal(curve["se_twin_um"], by_twin)
        assert_array_equal(curve["se_cell_um"], by_cell)
    for rule, unit in ((dict(bootstrap_unit="node"), "twin"), (dict(bootstrap_cell_min=13), "larger")):
        assert_array_equal(R.kernel_curve(with_cells(res, 12, 12), with_rule(**rule), S2, delta)["se_um"], want[unit])

    # the summary, in the three units: hand_result has one cell in its far fit, synthetic_result 10 and 11 cells
    many = synthetic_result()
    for (ts, r), cfg, unit, cells, corr, se in (
            ((twins, res), CFG, "twin", dict(near=2, far=1), CORR_TWIN, (0.0032, 0.0046, 0.0048, 0.0120, 0.0060)),
            (many, CFG, "cell", dict(near=10, far=11), CORR_CELL, (0.0028, 0.0064, 0.0067, 0.0190, 0.0084)),
            (many, with_rule(bootstrap_cell_min=11), "larger", dict(near=10, far=11), None,
             (0.0032, 0.0064, 0.0067, 0.0190, 0.0084)),
            (many, with_rule(bootstrap_unit="node"), "twin", dict(near=10, far=11), CORR_TWIN,
             (0.0032, 0.0046, 0.0048, 0.0120, 0.0060))):
        s = R.summary(r, ts, cfg, S2)
        assert (s["se_unit"], s["n_cells"]) == (unit, cells)
        near, gamma, free = s["unknowns"]["near"], s["unknowns"]["far"]["gamma"], s["unknowns"]["near_sigma0_free"]
        assert [near[name]["se"] for name in NAMES[:3]] + [gamma["se"], free["sigma0"]["se"]] == list(se)
        for name, a, b in zip(NAMES, SE_TWIN, SE_CELL):
            x = gamma if name == "gamma" else near[name]
            assert (x["se_by_twin"], x["se_by_cell"]) == (a, b), name
        assert (gamma["se_held_by_twin"], gamma["se_held_by_cell"], gamma["per_knot"]) == (SE_HELD + (list(PER_KNOT),))
        # the curve and the summary agree on the knots' SEs
        check_close("the curve at the knots", R.kernel_curve(r, cfg, S2, KNOTS)["se_um"], se[:3], rtol=1e-6)
        if unit == "larger":
            assert s["correlation"] is None
        else:
            assert s["correlation"]["names"] == list(NAMES)
            check_close("correlations", np.array(s["correlation"]["matrix"]), corr, rtol=1e-12)
        # the notes say which unit, and what the slope's SE holds; nothing of an uncorrelated slope is left
        words = {"twin": "here by twin,", "cell": "here by cell,", "larger": "here the larger of the two,"}[unit]
        twins_fitted = tuple(len(fit.keys) for fit in (r.near, r.far))
        counts = "independent samples (near %d, far %d), se_by_cell the cells (near %d, far %d)" % (twins_fitted + tuple(cells.values()))
        assert [sum(w in n for n in s["notes"]) for w in (words, counts, "The slope's SE holds")] == [1, 1, 1], s["notes"]
        assert not any("uncorrelated" in n or "PROVISIONAL" in n for n in s["notes"])


def test_reference():
    _twins, res = hand_result()
    # between the knots sigma^2 = sigma0^2 + sum_m c_m(delta) (theta_m^2 - sigma0^2), c_m the cardinal not-a-knot splines on the
    # signed knots (the spline is linear in its data), so d sigma / d theta_m = c_m theta_m / sigma; 0 where the growth is floored
    delta = np.array([0.05, 0.16, 0.20, 0.35, 0.42, 0.50, 0.70, 0.80])
    x = np.concatenate([-np.array(KNOTS)[::-1], [0.0], KNOTS])
    c = np.stack([CubicSpline(x, (np.abs(x) == k).astype(float), bc_type="not-a-knot")(delta) for k in KNOTS])
    growth = c.T @ (np.square(THETA) - SIGMA0 ** 2)
    sigma = np.sqrt(SIGMA0 ** 2 + np.maximum(growth, 0.0))
    assert growth[0] < 0.0 < growth[1]                                # one point on the floor, the others off it
    g = np.where(growth > 0.0, c * np.array(THETA)[:, None] / sigma, 0.0)
    curve = R.kernel_curve(res, CFG, S2, delta)
    check_close("sigma between the knots", curve["sigma_um"], sigma, rtol=1e-12)
    for name, se, corr in (("se_twin_um", SE_TWIN, CORR_TWIN), ("se_cell_um", SE_CELL, CORR_CELL)):      # the slope moves nothing here
        # a central difference of step 1e-5 um errs by its second order, about 1e-8 [probe of 2027-01-01: 3e-9 at most]
        want = np.sqrt(np.einsum("im,ij,jm->m", g, cov_of(se[:3], corr[:3, :3]), g))
        check_close(name + " between the knots", curve[name], want, rtol=1e-6)

    # past the last knot against draws of the four unknowns together (the covariance by cell, the one reported from 10 cells on): the
    # SD of 20 000 normal draws has a relative error of 1 / sqrt(40 000) = 0.5 %; SPEC: 3 %
    draws = make_rng().multivariate_normal(THETA + (GAMMA,), cov_of(SE_CELL, CORR_CELL), size=20000)
    delta = np.array([0.90, 1.15, 1.40, 2.00, 3.00, 4.48])            # the SE is least near 1.16 um, where the two errors cancel most
    base = RendererConfig()
    sig = np.stack([kernel.sigma_r(delta, dataclasses.replace(
        base, kernel_family="gaussian_table_spline", kernel_table_delta_um=(0.0,) + KNOTS, sigma_r0_um=SIGMA0,
        kernel_table_sigma_um=(SIGMA0,) + tuple(d[:3]), kernel_continuation="linear", kernel_continuation_slope=d[3])) for d in draws])
    curve = R.kernel_curve(with_cells(res, 10, 10), CFG, S2, delta)
    check_close("SE against draws", curve["se_um"], sig.std(axis=0, ddof=1), rtol=0.03)

    # the start table: the trial's own continuation, the slope for stage "far", the tangent for "near" (the same floats)
    delta = np.linspace(0.0, 4.48, 57)
    typed = dataclasses.replace(base, kernel_family="gaussian_table_spline", kernel_table_delta_um=(0.0, 0.28, 0.56, 0.84),
                                kernel_table_sigma_um=(0.080, 0.1536, 0.3924, 0.5620), sigma_r0_um=0.080, kernel_continuation="linear",
                                kernel_continuation_slope=0.79)
    assert_array_equal(R.kernel_curve(res, CFG, S2, delta)["sigma_start_um"], kernel.sigma_r(delta, typed))
    near_start = dataclasses.replace(res, start=Trial("near", SIGMA0, START.theta_um, None))
    assert_array_equal(R.kernel_curve(near_start, CFG, S2, delta)["sigma_start_um"],
                       kernel.sigma_r(delta, dataclasses.replace(typed, kernel_continuation="tangent")))


def test_convergence():
    raise unittest.SkipTest("not a discretisation: the central difference's error is checked against closed forms in test_reference")


def test_invariants():
    twins, res = synthetic_result()
    # what the data are made for: Block 19.8's test removes the displaced cell from the near set, and none from the far set
    assert (res.outliers["near"]["removed"], res.outliers["far"]["removed"]) == ([DISPLACED], []) and res.near_first is not None
    before = copy.deepcopy((twins, res))
    rows = R.residual_rows(res, twins)
    s = R.summary(res, twins, CFG, S2)
    R.kernel_curve(res, CFG, S2, np.linspace(0.0, 4.5, 10))
    assert repr(before) == repr((twins, res))                         # nothing given is written to
    at = iter(rows)
    for t in twins:                                                   # one row per finite real width, in the twins' and planes' order
        counts = fit_planes(t, S2, t.set)                             # the planes that count, by Block 53's own rule
        out = t.set == "near" and t.cell_id == DISPLACED              # removed from the near set only
        for q in np.flatnonzero(np.isfinite(t.omega_um2)):
            r = next(at)
            assert (r["cell_id"], r["node_id"], r["set"], r["role"], r["offset"]) == (t.cell_id, t.node_id, t.set, t.role, t.ks[q] - t.k_star)
            assert r["entered"] == bool(counts[q]) and r["removed"] == out, r
            evaluated = t.role == "validation" and (t.set == "near" or abs(r["offset"]) > 3) or (t.role == "train" and not out and counts[q])
            assert (r["twin_width_um"] is not None) == evaluated == (r["residual_um"] is not None), r
            assert (r["twin_width_start_um"] is not None) == (evaluated and t.role == "validation"), r
            if evaluated:
                assert r["residual_um"] == r["width_um"] - r["twin_width_um"]
    assert next(at, None) is None
    for set_ in ("near", "far"):                                      # the offsets' planes add up; no plane of a far focus counts
        for role in ("train", "validation"):
            x = s["residuals"][set_][role]
            assert sum(o["n_planes"] for o in x["fitted"]["by_offset"]) == x["fitted"]["all_offsets"]["n_planes"] == x["n_planes_entered"]
            assert [o["offset"] for o in x["fitted"]["by_offset"]] == (list(range(4)) if set_ == "near" else list(range(4, 17)))
    assert s["validation"]["near"]["ratio"] < 1.0 and s["validation"]["far"]["ratio"] < 1.0    # the made-up truth lies by the fit


def test_contract():
    twins, res = synthetic_result()
    delta = np.linspace(0.0, 4.5, 91)
    curve = R.kernel_curve(res, CFG, S2, delta)
    assert list(curve) == ["delta_um", "sigma_um", "se_um", "se_twin_um", "se_cell_um", "sigma_start_um"]
    assert all(a.shape == (91,) and a.dtype == np.float64 and np.all(np.isfinite(a)) for a in curve.values())
    rows = R.residual_rows(res, twins)
    assert all(tuple(r) == R.ROW_FIELDS for r in rows)
    _plain(rows, "rows")
    s = R.summary(res, twins, CFG, S2)
    _plain(s)
    # a JSON round trip, as it stands and through the writer of Block 52
    assert json.loads(json.dumps(s, allow_nan=False)) == s
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "step2.json"
        step2_io.save_step2(path, dataclasses.replace(RendererConfig(), **res.table), s)
        back = step2_io.load_step2(path)
    assert back["step2"] == s and back["kernel"] == s["kernel"]["table"]
    # the numbers are the result's own
    near = s["unknowns"]["near"]
    assert [near["theta%d" % m]["value"] for m in (1, 2, 3)] == list(THETA) == s["kernel"]["table"]["kernel_table_sigma_um"][1:]
    assert all(list(x) == ["value", "se", "se_by_twin", "se_by_cell", "at_bound"] for x in near.values())
    assert s["unknowns"]["far"] == dict(gamma=dict(value=GAMMA, se=0.0190, se_by_twin=0.0120, se_by_cell=0.0190, at_bound=False,
                                                   se_held_by_twin=0.0035, se_held_by_cell=0.0055, per_knot=[0.04, -0.12, -2.30]))
    assert s["unknowns"]["near_sigma0_free"]["sigma0"] == dict(value=FREE[0], se=0.0084, se_by_twin=0.0060, se_by_cell=0.0084,
                                                               at_bound=False)
    assert s["kernel"]["sigma0_held_um"] == SIGMA0
    assert s["kernel"]["start"] == dict(sigma0_um=SIGMA0, theta_um=list(START.theta_um), gamma=START.gamma)
    assert s["cells"]["near"]["removed"] == [DISPLACED] and s["cells"]["far"]["removed"] == []
    tested = {c["cell_id"]: c for c in s["cells"]["near"]["tested"]}
    assert set(tested) == set(CELLS) and [c for c, x in tested.items() if x["removed"]] == [DISPLACED]
    first_near = next(t for t in twins if t.set == "near" and t.role == "train")
    assert s["depths_at_bound"]["near"]["train"] == [[first_near.cell_id, first_near.node_id]]
    assert [len(s["depths_at_bound"][a][b]) for a, b in (("far", "train"), ("near", "validation"), ("far", "validation"))] == [1, 1, 0]
    assert s["evaluations"] == dict(near_first=40, near=40, near_sigma0_free=55, far=12, total=147) and s["fits"]["far_first"] is None
    assert s["fits"]["near_first"]["n_twins"] - s["fits"]["near"]["n_twins"] == tested[DISPLACED]["n_twins"]
    assert s["planes"] == dict(spacing_um=0.28, near=[0, 3], far=[4, 16]) and s["twins_without_result"] == []
    assert any("CR0" in n for n in s["notes"])


def test_determinism():
    (twins, res), (twins2, res2) = synthetic_result(), synthetic_result()
    assert R.residual_rows(res, twins) == R.residual_rows(res2, twins2)
    assert R.summary(res, twins, CFG, S2) == R.summary(res2, twins2, CFG, S2)
    a, b = (R.kernel_curve(r, CFG, S2, np.linspace(0.0, 4.5, 50)) for r in (res, res2))
    for name in a:
        assert_array_equal(a[name], b[name])


def test_edge_cases():
    twins, res = hand_result()
    at = np.array([0.0, 0.28, 0.40, 0.56, 0.84, 2.00])
    ses = ("se_um", "se_twin_um", "se_cell_um")
    full = R.kernel_curve(res, CFG, S2, at)
    # the slope at its bound, 0: no SE past the last knot, the knots' as before
    table0 = dict(res.table, kernel_continuation_slope=0.0)
    stuck = at_its_bound(res, 3)
    stuck = dataclasses.replace(stuck, table=table0, far=dataclasses.replace(stuck.far, gamma=0.0))
    curve = R.kernel_curve(stuck, CFG, S2, at)
    for name in ses:
        check_close(name + " with the slope at its bound", curve[name][:5], full[name][:5], rtol=1e-12)
        assert np.isnan(curve[name][5])
    s = R.summary(stuck, twins, CFG, S2)
    assert s["unknowns"]["far"]["gamma"] == dict(value=0.0, se=None, se_by_twin=None, se_by_cell=None, at_bound=True,
                                                 se_held_by_twin=None, se_held_by_cell=None, per_knot=[0.0, 0.0, 0.0])
    matrix = s["correlation"]["matrix"]
    check_close("correlations of the knots", np.array([row[:3] for row in matrix[:3]]), CORR_TWIN[:3, :3], rtol=1e-12)
    assert matrix[3] == [None] * 4 == [row[3] for row in matrix]
    json.dumps(s, allow_nan=False)
    # theta_1 at its bound: none at 0.28 um nor between the knots, the others' at their knots and past the last
    stuck = at_its_bound(res, 0)
    curve = R.kernel_curve(stuck, CFG, S2, at)
    for name in ses:
        assert_array_equal(np.isnan(curve[name]), [False, True, True, False, False, False])
        check_close(name + " with theta_1 at its bound", curve[name][[0, 3, 4, 5]], full[name][[0, 3, 4, 5]], rtol=1e-6)
    x = R.summary(stuck, twins, CFG, S2)["unknowns"]["near"]["theta1"]
    assert x == dict(value=THETA[0], se=None, se_by_twin=None, se_by_cell=None, at_bound=True)
    # no SE by cell, as Block 58 gives it for one cell: the one by twin is reported, also where the rule asks for the larger of two
    for n in (1, 5):
        r = with_cells(res, n, n)
        joint = dataclasses.replace(r.joint, cov_cell=np.full((4, 4), np.nan), se_cell=np.full(4, np.nan))
        curve = R.kernel_curve(dataclasses.replace(r, joint=joint), CFG, S2, at)
        assert_array_equal(curve["se_um"], full["se_twin_um"])
        assert curve["se_cell_um"][0] == 0.0 and np.all(np.isnan(curve["se_cell_um"][1:]))
    # no validation twin, and a twin that the result does not hold: rows without twin widths, and it is named
    s = R.summary(dataclasses.replace(res, held_out=()), twins, CFG, S2)
    assert s["validation"] == s["validation_kept_cells"] == dict(near=None, far=None)
    assert s["twins_without_result"] == [[11, 3], [13, 9], [12, 22]] and s["residuals"]["near"]["validation"]["fitted"] is None
    # a real width without an SE
    t = dataclasses.replace(twins[0], se_omega_um2=np.full(3, np.nan))
    assert [r["se_width_um"] for r in R.residual_rows(res, [t] + twins[1:])][:3] == [None, None, None]
    # refusals: a table that is not the fits', a defocus below 0 or not finite, a joint covariance in another order, rows that are not
    # the twins', twins missing or twice
    _raises(ValueError, "is not that of the near fit", R.kernel_curve, dataclasses.replace(res, table=table0), CFG, S2, at)
    _raises(ValueError, "delta_um", R.kernel_curve, res, CFG, S2, [-0.1])
    _raises(ValueError, "delta_um", R.kernel_curve, res, CFG, S2, [np.nan])
    other = dataclasses.replace(res, joint=dataclasses.replace(res.joint, names=NAMES[3:] + NAMES[:3]))       # the slope first
    _raises(ValueError, "the joint covariance is of", R.kernel_curve, other, CFG, S2, at)
    _raises(ValueError, "the joint covariance is of", R.summary, other, twins, CFG, S2)
    moved = dataclasses.replace(res.near.rows, twin=res.near.rows.twin[::-1].copy())
    _raises(ValueError, "do not hold that twin's widths", R.residual_rows,
            dataclasses.replace(res, near=dataclasses.replace(res.near, rows=moved)), twins)
    _raises(ValueError, "do not hold that twin's widths", R.residual_rows, res, twins[1:])
    _raises(ValueError, "every validation twin", R.residual_rows, res, twins[:2] + twins[3:])
    _raises(ValueError, "must be different", R.residual_rows, res, twins + twins[:1])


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
