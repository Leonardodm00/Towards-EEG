"""Smoke test for the stages of step 2 -- Block 58 in specs/SPEC.md (section 5, "Step 2, wave 2"; D-292):
analysis.step2_stages, from the plane weights to the validation.

The pool is a stand-in written here (StandIn): a twin's squared core width is a known function of the trial,

    omega_sim[i, k] = sigma_r(|k dz - z_i| | T)^2 + w_i          (um^2),

sigma_r Block 4's kernel on the trial's table, w_i a constant of the twin; no rendering, no Block 57. The real widths are the
same function at a true table and true depths, plus noise of SD s(j) at offset j = |k - k*|.

Checks
    test_known_answer   offset_noise and stage_rows against numbers worked out by hand; from exact data the knots, the knots with
                        sigma_r(0), the slope and the depths come back [1e-6 um]
    test_reference      weights against calibration.cell_weights; the near fit against scipy's least_squares on the formula
                        written out here; se_cell against Block 56's own cluster argument; a held-table depth and its SE
                        against a fine scan of the exact objective; the cells' record against cell_outliers.assess_set
    test_convergence    the depth of a held table read through the spline: its error falls with the grid's spacing
    test_invariants     noisy data: estimates within 4 SE; the SEs against the spread over 200 repetitions [20 %], by twin,
                        and by cell when the twins of a cell share an error; a depth's error against its SE
    test_contract       fields, shapes, dtypes; what the pool is asked, in Python's own numbers and only for the planes of the
                        stage, never j >= 4 for a depth; the order of the run, its releases, the validation's tables
    test_determinism    the same inputs ask the pool the same items in the same order, and still do when the arithmetic
                        differs in its last digits (a run resumed on another processor)
    test_edge_cases     a cell displaced by 10 SD is removed and its stage fitted again without it, a clean set is left whole,
                        fewer than 10 cells are never touched, two cells may share node ids; bounds; starts outside the box;
                        lost planes; twins that cannot be fitted; weights "none"; every refusal

Run (from Passive Features/Diameter Re-measurement/)
    python3 tests/smoke/test_smoke_step2_stages.py
    python3 -m pytest tests/smoke/test_smoke_step2_stages.py -q

Pure ASCII, for the cluster.
"""
from __future__ import annotations

import dataclasses
import importlib.metadata
import math
import platform
import re
import sys
import time
import traceback
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal  # noqa: F401
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from allen_diameter.analysis import cell_outliers, step2_stages as S  # noqa: E402
from allen_diameter.analysis.calibration import cell_weights  # noqa: E402
from allen_diameter.analysis.step2_fit import fit_shared_local  # noqa: E402
from allen_diameter.analysis.step2_pool import Item, Reading, Trial  # noqa: E402
from allen_diameter.analysis.step2_twins import Twin  # noqa: E402
from allen_diameter.config import DiameterConfig, RendererConfig, Step2Config  # noqa: E402
from allen_diameter.model import kernel  # noqa: E402

SEED = 12345
REPORT_PACKAGES = ("numpy", "scipy")
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
_SAVED_ARTIFACTS = []  # files written by check_close during this run

CFG, S2 = DiameterConfig(), Step2Config()
DZ = CFG.acquisition.dz_um
THETA, GAMMA = (0.140, 0.350, 0.600), 0.62            # the true table of the synthetic data (um; um per um)
NEAR, FAR = Trial("near", 0.080, THETA), Trial("far", 0.080, THETA, GAMMA)
# Under THETA, as under the pilot's table, the spline of the growth of sigma_r^2 dips below 0 near focus (|delta| < 0.09 um) and
# is floored there: a kink. This table has no dip:
SMOOTH = (Trial("near", 0.080, (0.200, 0.380, 0.600)), Trial("far", 0.080, (0.200, 0.380, 0.600), GAMMA))
START = dict(kernel_table_delta_um=(0.0, 0.28, 0.56, 0.84), kernel_table_sigma_um=(0.080, 0.1536, 0.3924, 0.5620),
             sigma_r0_um=0.080, gamma=0.79)           # the pilot cell's table, step 1's form
NEAR_START = Trial("near", 0.080, (0.1536, 0.3924, 0.5620))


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


def observed_order(h, err):
    """Least-squares slope p of log e(h) = log C + p * log h.

    h: step sizes (any order); err: positive errors e(h) at those steps.
    """
    h = np.asarray(h, dtype=float)
    err = np.asarray(err, dtype=float)
    if np.any(err <= 0.0):
        raise ValueError("observed_order needs strictly positive errors")
    slope, _intercept = np.polyfit(np.log(h), np.log(err), 1)
    return float(slope)


def with_err(f, *words):
    """f() raises ValueError, and its message holds every word."""
    try:
        f()
    except ValueError as exc:
        assert all(w in str(exc) for w in words), "the message %r lacks one of %s" % (str(exc), words)
        return
    raise AssertionError("no ValueError (%s)" % (words,))


# ------------------------------------------------------ the synthetic world ---

def sigma_r(trial, delta):
    """sigma_r(delta) (um) under a trial: Block 4's kernel on the table the trial stands for, written out from Block 54's entry."""
    rest = dict(kernel_continuation="tangent") if trial.stage == "near" else \
        dict(kernel_continuation="linear", kernel_continuation_slope=trial.gamma)
    return kernel.sigma_r(delta, dataclasses.replace(
        RendererConfig(), kernel_family="gaussian_table_spline", kernel_table_delta_um=(0.0,) + S2.knots_um,
        kernel_table_sigma_um=(trial.sigma0_um,) + tuple(trial.theta_um), sigma_r0_um=trial.sigma0_um, **rest))


def s_of(j):
    """The noise SD of a core width (um^2) at offset j, about what checks/step2_prepared_twin_2027-01-01 measured near focus."""
    j = np.asarray(j, dtype=float)
    return np.where(j <= 3, 0.001 + 0.002 * j ** 2, 0.01 + 0.004 * j)


class StandIn:
    """Block 57's pool as the contract describes it to Block 58: evaluate(items, keep=True) and release(keys=None). It keeps
    every item asked (items), the size of every call and the releases in their order (events)."""

    def __init__(self, twins, extra, lose=None):
        self.extra, self.lose = extra, lose            # w_i by key; lose(item) -> (n,) bool, the planes whose width is lost
        self.z = {S._key(t): np.asarray(t.ks) * DZ for t in twins}
        self.sd = {S._key(t): s_of(np.abs(t.ks - t.k_star)) for t in twins}
        self.items, self.events = [], []

    def evaluate(self, items, keep=True):
        items = list(items)
        self.items += items
        self.events.append(("evaluate", len(items), keep))
        by_trial = {}
        for q, it in enumerate(items):
            by_trial.setdefault(it.trial, []).append(q)
        out = [None] * len(items)
        for trial, qs in by_trial.items():             # one call of the kernel per trial, for speed
            widths = sigma_r(trial, np.concatenate([self.z[items[q].key] - items[q].z_ax_um for q in qs])) ** 2
            a = 0
            for q in qs:
                it = items[q]
                n = len(it.planes)
                omega, a = widths[a:a + n] + self.extra[it.key], a + n
                gone = ~np.array(it.planes)
                if self.lose is not None:
                    gone |= self.lose(it)
                omega[gone] = np.nan
                nan = np.full(n, np.nan)
                out[q] = Reading(omega, np.where(gone, np.nan, self.sd[it.key]), np.where(gone, 0, 4), nan, nan)
        return out

    def release(self, keys=None):
        self.events.append(("release", None if keys is None else tuple(keys)))


def make_twin(cell, node, which, role="train", z_off=0.0, sub=0.0, w=0.04, noise=None, shift_um=0.0, truth=(NEAR, FAR)):
    """A twin whose real widths are the formula's at the true tables (near planes, far planes) and the depth z_sub + z_off;
    noise: a generator or None; shift_um: added to every width (not squared)."""
    k_star = 40 + 7 * (node % 5)
    half = 3 if which == "near" else 16
    ks = np.arange(k_star - half, k_star + half + 1, dtype=np.int64)
    j, z_sub, n = np.abs(ks - k_star), k_star * DZ + sub, ks.size
    delta = ks * DZ - (z_sub + z_off)
    omega = np.where(j <= 3, sigma_r(truth[0], delta), sigma_r(truth[1], delta)) ** 2 + w
    if noise is not None:
        omega = omega + s_of(j) * noise.normal(size=n)
    omega = (np.sqrt(omega) + shift_um) ** 2
    return Twin(cell_id=cell, node_id=node, set=which, role=role, d_um=0.5, mu_per_um=1.0, k_star=k_star, z_sub_um=z_sub,
                cx_um=50.0, cy_um=50.0, theta_rad=0.1, phi_rad=0.0, B_pilot_gl=180.0, d_pilot_um=0.5, alpha_pilot=0.5,
                ks=ks, B_gl=np.full(n, 180.0), noise_sd_gl=np.full(n, 3.0), omega_um2=omega, se_omega_um2=np.full(n, 0.01),
                area_gl_um=np.full(n, 10.0), status=("ok",) * n)


class World:
    """Twins of several cells with their true depths and constants. plan: {(set, role): twins per cell}. Node ids repeat from
    cell to cell."""

    def __init__(self, rng, cells, plan):
        self.rows, node = [], 0
        for (which, role), many in plan.items():
            for m in range(many):
                node += 1
                self.rows += [(1000 + c, node, which, role, rng.uniform(-0.1, 0.1), rng.uniform(-0.14, 0.14),
                               rng.uniform(0.02, 0.06)) for c in range(cells)]
        self.rows.sort(key=lambda r: r[:2])
        self.extra = {r[:2]: r[6] for r in self.rows}

    def twins(self, noise=None, shift=None, truth=(NEAR, FAR)):
        """shift: {(cell, set): um added to every width of that cell's twins of that set}."""
        return [make_twin(c, n, which, role, z, sub, w, noise, (shift or {}).get((c, which), 0.0), truth)
                for c, n, which, role, z, sub, w in self.rows]

    def depth(self, twin):
        return twin.z_sub_um + next(r[4] for r in self.rows if r[:2] == S._key(twin))


def true_noise(which):
    j = np.arange(0, 4) if which == "near" else np.arange(4, 17)
    return S.OffsetNoise(j, s_of(j), np.ones(j.size, dtype=np.int64))


def of(twins, which, role="train"):
    return [t for t in twins if t.set == which and t.role == role]


def near_fit(twins, extra, s2=S2, cfg=CFG, pool=None, **kw):
    near = of(twins, "near")
    return S.near_stage(pool or StandIn(twins, extra), near, S.stage_rows(near, true_noise("near"), s2, cfg, "near"),
                        NEAR_START, s2, **kw)


def far_fit(twins, extra, depths, near=NEAR, s2=S2, pool=None, gamma0=0.79):
    far = of(twins, "far")
    return S.far_stage(pool or StandIn(twins, extra), far, S.stage_rows(far, true_noise("far"), s2, CFG, "far"), near,
                       depths, gamma0, s2)


def quiet(_line):
    pass


# ---------------------------------------------------------------- checks ---

def test_known_answer():
    # (a) offset_noise by hand. Twin 1, planes j = 3 2 1 0 1 2 3; twin 2 the same with its first plane not "ok" and the SD at
    # j = 0 lost. The mean is over planes, of the squares: j 0: {4^2} -> 4; j 1: {3^2, 5^2, 6^2, 6^2} -> sqrt(106/4); j 2:
    # {2^2, 6^2, 1, 1} -> sqrt(42/4); j 3: {1, 7^2, 8^2} (the plane that is not ok does not enter) -> sqrt(114/3)
    one, two = make_twin(1, 1, "near"), make_twin(1, 2, "near")
    two = dataclasses.replace(two, status=("at_bound",) + two.status[1:])
    nan = np.full(7, np.nan)
    sds = ([1.0, 2, 3, 4, 5, 6, 7], [90.0, 1, 6, np.nan, 6, 1, 8])
    readings = [Reading(nan, np.array(sd), np.full(7, 4), nan, nan) for sd in sds]
    got = S.offset_noise([one, two], readings, S2, "near")
    assert_array_equal(got.offsets, [0, 1, 2, 3])
    check_close("offset_noise", got.s_omega_um2, np.sqrt([16.0, 106 / 4, 42 / 4, 114 / 3]), rtol=1e-15)
    assert_array_equal(got.n_planes, [1, 4, 4, 3])

    # (b) the rows by hand: cells 7 (two twins) and 9 (one), N = 3, C = 2: 3 / (2 x 2) and 3 / (2 x 1); a fourth twin without
    # a plane in the stage has no row and is not counted; the plane weight is 1 / s(j)^2
    noise = S.OffsetNoise(np.arange(4), np.array([0.5, 1.0, 2.0, 4.0]), np.ones(4, dtype=np.int64))
    bad = make_twin(9, 4, "near")
    bad = dataclasses.replace(bad, status=("at_bound",) * 7)
    a, b, c = make_twin(7, 1, "near"), make_twin(7, 2, "near"), make_twin(9, 3, "near")
    b = dataclasses.replace(b, omega_um2=np.where(np.arange(7) == 2, np.nan, b.omega_um2))
    rows = S.stage_rows([a, bad, b, c], noise, S2, CFG, "near")
    assert_array_equal(rows.twin, [0] * 7 + [2] * 6 + [3] * 7)
    assert_array_equal(rows.plane, [0, 1, 2, 3, 4, 5, 6, 0, 1, 3, 4, 5, 6, 0, 1, 2, 3, 4, 5, 6])
    assert_array_equal(rows.offset, [3, 2, 1, 0, 1, 2, 3, 3, 2, 0, 1, 2, 3, 3, 2, 1, 0, 1, 2, 3])
    assert_array_equal(rows.cell, [7] * 13 + [9] * 7)
    full = np.array([1 / 16, 1 / 4, 1.0, 4.0, 1.0, 1 / 4, 1 / 16])
    check_close("rows_w", rows.w, np.concatenate([0.75 * full, 0.75 * full[[0, 1, 3, 4, 5, 6]], 1.5 * full]), rtol=1e-15)
    check_close("rows_omega", rows.omega_um2, np.concatenate([a.omega_um2, b.omega_um2[[0, 1, 3, 4, 5, 6]], c.omega_um2]), rtol=0)

    # (c) exact data: everything comes back. 1e-6 um, the SPEC's: the fit ends where its own steps fall under 1e-8 relative,
    # and its numbers are kept to 1e-9 um
    world = World(make_rng(), 4, {("near", "train"): 3, ("far", "train"): 2})
    twins = world.twins()
    fit = near_fit(twins, world.extra)
    assert fit.success and fit.names == ("theta1", "theta2", "theta3"), (fit.message, fit.names)
    check_close("exact_theta", fit.x, THETA, rtol=0, atol=1e-6)
    check_close("exact_near_depths", fit.z_um, [world.depth(t) for t in of(twins, "near")], rtol=0, atol=1e-6)
    free = near_fit(twins, world.extra, free_sigma0=True, x0=(0.12,) + NEAR_START.theta_um)
    assert free.names == ("sigma0", "theta1", "theta2", "theta3")
    check_close("exact_sigma0_theta", free.x, (0.080,) + THETA, rtol=0, atol=1e-6)
    held = {S._key(t): S.Depth(world.depth(t), 0.01, False, 7, 0.0) for t in of(twins, "far")}
    far = far_fit(twins, world.extra, held)
    check_close("exact_gamma", far.gamma, GAMMA, rtol=0, atol=1e-6)
    # a held table's depths: the spline through the grid has an error of its own (test_convergence), 1e-4 um at most with
    # the 15 depths of the settings (2 % of the depth's SE); 1e-6 um needs the grid of 225
    for points, tol in ((S2.depth_grid_points, 1e-4), (225, 1e-6)):
        s2, some = dataclasses.replace(S2, depth_grid_points=points), of(twins, "far")[:4]
        got = S.axis_depths(StandIn(twins, world.extra), some, NEAR, true_noise("near"), s2)
        err = np.array([got[S._key(t)].z_um - world.depth(t) for t in some])
        print("    exact data, %d depths: a held table's depths come back to %.1e um (SE %.1e um)"
              % (points, np.max(np.abs(err)), np.mean([d.se_um for d in got.values()])))
        check_close("exact_held_depths_%d" % points, err, np.zeros(err.size), rtol=0, atol=tol)


def test_reference():
    rng = make_rng(SEED + 1)
    world = World(rng, 5, {("near", "train"): 2, ("far", "train"): 2})
    twins = world.twins(noise=rng)[1:]                       # the first cell has one near twin only: unequal cells
    near, far = of(twins, "near"), of(twins, "far")
    # (a) the weights against step 1's own rule
    for which, some in (("near", near), ("far", far)):
        rows = S.stage_rows(some, true_noise(which), S2, CFG, which)
        by_cell = cell_weights([t.cell_id for t in some], CFG)
        assert by_cell.std() > 0 or which == "far", "the near cells were meant to be unequal"
        check_close("weights_" + which, rows.w, by_cell[rows.twin] / s_of(rows.offset) ** 2, rtol=1e-14)

    # (b) the near fit against scipy on the objective written out: theta, then one depth per twin, the sum of step 2's definition.
    # With steps of 1e-4 and 4e-4 um the differences are the derivatives: 1e-6 um. The steps of the settings (0.005, 0.02 um) reach
    # over the kink where the floored spline leaves 0, and the fit then ends up to a few tenths of an SE beside the minimum; a
    # real twin's width averages the kernel over the tube's thickness, so its kink is smoother than this stand-in's
    fine = dataclasses.replace(S2, diff_step_knot_um=1e-4, diff_step_z_um=4e-4)
    fit, coarse = near_fit(twins, world.extra, s2=fine), near_fit(twins, world.extra)
    n_c = {c: sum(t.cell_id == c for t in near) for c in {t.cell_id for t in near}}

    def residuals(x):
        trial = Trial("near", 0.080, tuple(x[:3]))
        out = []
        for t, z in zip(near, x[3:]):
            sim = sigma_r(trial, t.ks * DZ - (t.z_sub_um + z)) ** 2 + world.extra[S._key(t)]
            weight = len(near) / (len(n_c) * n_c[t.cell_id])
            out.append(math.sqrt(weight) * (t.omega_um2 - sim) / s_of(np.abs(t.ks - t.k_star)))
        return np.concatenate(out)

    ref = least_squares(residuals, np.r_[NEAR_START.theta_um, np.zeros(len(near))], jac="3-point", xtol=1e-12, ftol=1e-12,
                        gtol=1e-12, bounds=(np.r_[[0.081] * 3, [-0.28] * len(near)], np.r_[[2.0] * 3, [0.28] * len(near)]))
    off = np.abs(coarse.x - ref.x[:3]) / coarse.se_cluster
    print("    near fit against scipy on the formula: knots %.1e um, depths %.1e um, cost %.1e relative; with the settings' steps "
          "the knots end %s SE beside the minimum" % (np.max(np.abs(fit.x - ref.x[:3])),
          np.max(np.abs(fit.z_um - [t.z_sub_um for t in near] - ref.x[3:])), abs(fit.cost / ref.cost - 1), off.round(2).tolist()))
    check_close("near_vs_scipy", fit.x, ref.x[:3], rtol=0, atol=1e-6)
    check_close("near_depths_vs_scipy", fit.z_um, np.array([t.z_sub_um for t in near]) + ref.x[3:], rtol=0, atol=1e-6)
    check_close("near_cost", fit.cost, ref.cost, rtol=1e-8)
    assert np.all(off < 0.5), off

    # (c) se_cell is the sandwich that Block 56 makes with its cluster argument: a fit that starts at the solution and may not
    # move (max_nfev 1) evaluates it there. 1e-6 relative: the start differs from the unrounded solution by 1e-9 um
    pool, z_sub = StandIn(twins, world.extra), np.array([t.z_sub_um for t in near])

    def model(shared, local):
        got = pool.evaluate([Item(S._key(t), Trial("near", 0.080, tuple(shared)), z, (True,) * 7)
                             for t, z in zip(near, z_sub + local[:, 0])])
        return np.concatenate([r.omega_um2 for r in got])

    one = np.ones((len(near), 1))
    for name, labels in (("se_cluster", fit.rows.twin), ("se_cell", fit.rows.cell)):
        by = fit_shared_local(model, fit.rows.omega_um2, fit.rows.w, fit.rows.twin, fit.x, (np.full(3, 0.081), np.full(3, 2.0)),
                              (fit.z_um - z_sub)[:, None], (-0.28 * one, 0.28 * one), [1e-4] * 3, [4e-4], 1, cluster=labels)
        check_close("sandwich_" + name, getattr(fit, name), by.se_cluster, rtol=1e-6)
    assert not np.allclose(fit.se_cell, fit.se_cluster, rtol=1e-3), "the two sandwiches should differ here"

    # (d) a held table's depth and SE against a scan of the exact objective at 1e-5 um; the spline is within 1e-4 um
    depths = S.axis_depths(StandIn(twins, world.extra), far, NEAR, true_noise("near"), S2)
    for t in far[:4]:
        use = np.abs(t.ks - t.k_star) <= 3
        s, v = s_of(np.abs(t.ks - t.k_star))[use], np.arange(-0.28, 0.28 + 5e-6, 1e-5)
        sim = (sigma_r(NEAR, (t.ks[use] * DZ - t.z_sub_um)[None, :] - v[:, None]) ** 2 + world.extra[S._key(t)])
        chi2 = np.sum(((t.omega_um2[use] - sim) / s) ** 2, axis=1)
        m, got = int(np.argmin(chi2)), depths[S._key(t)]
        check_close("depth_scan", got.z_um, t.z_sub_um + v[m], rtol=0, atol=1.1e-4)
        check_close("depth_chi2", got.chi2, chi2[m], rtol=1e-3)
        slope = (sim[m + 100] - sim[m - 100]) / 2e-3              # central difference over +-1e-3 um
        check_close("depth_se", got.se_um, 1 / math.sqrt(np.sum((slope / s) ** 2)), rtol=5e-3)
        assert got.n_planes == 7 and not got.at_bound

    # (e) the record of the cells' test: step 1's function on the twins' mean residual widths, by hand
    record = S.cells_that_stand_out(near, fit.rows, fit.omega_sim_um2, CFG, "near")
    r = np.sqrt(fit.rows.omega_um2) - np.sqrt(fit.omega_sim_um2)
    values = [r[fit.rows.twin == i].mean() for i in range(len(near))]
    want = cell_outliers.assess_set([t.cell_id for t in near], values, CFG)
    assert [q["specimen_id"] for q in record["rows"]] == [q["specimen_id"] for q in want["rows"]]
    check_close("cells_z", [q["z"] for q in record["rows"]], [q["z"] for q in want["rows"]], rtol=1e-9)
    assert record["removed"] == [] and not record["applied"] and record["n_cells"] == 5


def test_convergence():
    # A held table's depth from exact data: the only error is the cubic spline's through the grid. Under a table without a dip
    # omega_sim(z) is smooth but where a plane crosses a knot: a jump of its third derivative inside the table (error ~ h^3) and of its
    # second at the last knot, where the tangent begins (error ~ h^2). So the order is 2 or above; and under THETA, kink
    # included, the error at the default spacing stays far under the depth's SE (5e-3 um)
    world = World(make_rng(SEED + 2), 4, {("far", "train"): 4})
    points = np.array([15, 29, 57])
    rms, h = [], 2 * S2.z_ax_bound_um / (points - 1)
    twins = world.twins(truth=SMOOTH)
    for g in points:
        got = S.axis_depths(StandIn(twins, world.extra), twins, SMOOTH[0], true_noise("near"), dataclasses.replace(S2, depth_grid_points=int(g)))
        rms.append(math.sqrt(np.mean([(got[S._key(t)].z_um - world.depth(t)) ** 2 for t in twins])))
    p = observed_order(h, rms)
    twins = world.twins()
    got = S.axis_depths(StandIn(twins, world.extra), twins, NEAR, true_noise("near"), S2)
    worst = max(abs(got[S._key(t)].z_um - world.depth(t)) for t in twins)
    print("    depth error, rms over %d twins: %s um at spacings %s um, order %.2f; with the floor's kink, default grid: at most %.1e um"
          % (len(twins), ["%.1e" % e for e in rms], h.round(4).tolist(), p, worst))
    assert p > 1.9, "observed order %.2f" % p
    assert worst < 1.5e-4, worst


def test_invariants():
    # (a) one noisy data set: every estimate within 4 SE of the truth (the chance of one of 4 + 30 normal deviates beyond 4: 2e-3)
    rng = make_rng(SEED + 3)
    world = World(rng, 10, {("near", "train"): 3, ("far", "train"): 2})
    truth = {S._key(t): world.depth(t) for t in world.twins()}
    twins = world.twins(noise=rng)
    fit = near_fit(twins, world.extra)
    assert np.all(np.abs(fit.x - THETA) < 4 * fit.se_cluster), (fit.x, fit.se_cluster)
    held = {k: S.Depth(z, 0.0, False, 7, 0.0) for k, z in truth.items()}
    far = far_fit(twins, world.extra, held)
    assert abs(far.gamma - GAMMA) < 4 * far.se_cluster, (far.gamma, far.se_cluster)

    # (b) 200 repetitions of the noise. 20 %, the SPEC's: the spread of 200 estimates is known to 1 / sqrt(398) = 5 %, and CR0 is
    # low by about (unknowns) / (2 x twins) = 5 % here, by twin; over 10 cells more, so by cell only its order is looked at
    est, by_twin, slope, slope_se, z_err = [], [], [], [], []
    at = dict(x0=THETA, z0=[truth[S._key(t)] for t in of(twins, "near")])      # from the truth, for speed: the minimum is the same
    for _ in range(200):
        twins = world.twins(noise=rng)
        fit = near_fit(twins, world.extra, **at)
        far = far_fit(twins, world.extra, held, gamma0=GAMMA)
        est.append(fit.x)
        by_twin.append(fit.se_cluster)
        slope.append(far.gamma)
        slope_se.append(far.se_cluster)
        z_err.append(fit.z_um - at["z0"])
    sd = np.std(est, axis=0, ddof=1)
    ratio = np.mean(by_twin, axis=0) / sd
    ratio_g = np.mean(slope_se) / np.std(slope, ddof=1)
    pull = (np.mean(est, axis=0) - THETA) / (sd / math.sqrt(200))
    print("    200 repetitions: SE by twin / spread %s (knots), %.3f (slope, knots and depths held); the knots' mean is off by %s of its SE"
          % (ratio.round(3).tolist(), ratio_g, pull.round(1).tolist()))
    check_close("se_near", ratio, np.ones(3), rtol=0.20)
    check_close("se_far", ratio_g, 1.0, rtol=0.20)
    assert np.all(np.abs(pull) < 4), pull

    # (c) an error shared by the twins of a cell (0.004 um on every width, 5 twins each): the spread of the slope follows the SE by
    # cell; the SE by twin misses the shared part. 24 cells, 60 repetitions: the spread is known to 9 %, CR0 low by 2 to 4 %: 30 %
    world = World(rng, 24, {("far", "train"): 5})
    held = {S._key(t): S.Depth(world.depth(t), 0.0, False, 7, 0.0) for t in world.twins()}
    slope, by_twin, by_cell = [], [], []
    for _ in range(60):
        shift = {(1000 + c, "far"): 0.004 * rng.normal() for c in range(24)}
        far = far_fit(world.twins(noise=rng, shift=shift), world.extra, held, gamma0=GAMMA)
        slope.append(far.gamma)
        by_twin.append(far.se_cluster)
        by_cell.append(far.se_cell)
    spread = np.std(slope, ddof=1)
    print("    with an error shared by each cell: SE by cell / spread %.3f, SE by twin / spread %.3f"
          % (np.mean(by_cell) / spread, np.mean(by_twin) / spread))
    check_close("se_cell_shared", np.mean(by_cell) / spread, 1.0, rtol=0.30)
    assert np.mean(by_twin) < 0.75 * np.mean(by_cell)

    # (d) a held table's depth: its error over its SE has unit rms. 120 twins: known to 1 / sqrt(240) = 6.5 %; 4 of these
    twins = world.twins(noise=rng)
    got = S.axis_depths(StandIn(twins, world.extra), twins, NEAR, true_noise("near"), S2)
    z = np.array([(got[S._key(t)].z_um - world.depth(t)) / got[S._key(t)].se_um for t in twins])
    print("    %d held-table depths: rms of error / SE %.3f" % (z.size, math.sqrt(np.mean(z ** 2))))
    check_close("se_depth", math.sqrt(np.mean(z ** 2)), 1.0, rtol=0.26)


def run(world, twins, pool=None, s2=S2, cfg=CFG, start=START, log=quiet):
    pool = pool or StandIn(twins, world.extra)
    return S.run_step2(pool, twins, start, cfg, s2, log), pool


FULL = {("near", "train"): 2, ("far", "train"): 2, ("near", "validation"): 1, ("far", "validation"): 1}


def test_contract():
    rng = make_rng(1)                  # the test of the cells removes one from 5 % of clean sets, by its level: not from this one
    world = World(rng, 11, FULL)
    twins = world.twins(noise=rng)
    lines = []
    r, pool = run(world, twins, log=lines.append)
    near, far = of(twins, "near"), of(twins, "far")
    out = of(twins, "near", "validation") + of(twins, "far", "validation")
    # fields, shapes, dtypes
    for fit, some, names in ((r.near, near, ("theta1", "theta2", "theta3")),
                             (r.near_sigma0_free, near, ("sigma0", "theta1", "theta2", "theta3"))):
        size, n, q = len(names), len(some), fit.rows.w.size
        assert fit.keys == tuple(S._key(t) for t in some) and fit.names == names and q == 7 * n
        for name, shape in (("x", (size,)), ("se_cluster", (size,)), ("se_cell", (size,)), ("cov_cluster", (size, size)),
                            ("at_bound", (size,)), ("z_um", (n,)), ("z_at_bound", (n,)), ("omega_sim_um2", (q,))):
            assert getattr(fit, name).shape == shape, (name, getattr(fit, name).shape)
        assert fit.at_bound.dtype == bool and fit.z_at_bound.dtype == bool and not fit.at_bound.any()
        check_close("se_is_cov", fit.se_cluster ** 2, np.diag(fit.cov_cluster), rtol=1e-12)
        # the cost and the widths belong to the solution
        check_close("cost", fit.cost, 0.5 * np.sum(fit.rows.w * (fit.rows.omega_um2 - fit.omega_sim_um2) ** 2), rtol=1e-9)
        assert tuple(fit.x[-3:]) == fit.trial.theta_um and fit.trial.stage == "near" and fit.trial.gamma is None
    assert r.near.trial.sigma0_um == 0.080 and r.near_sigma0_free.trial.sigma0_um == r.near_sigma0_free.x[0]
    assert r.near_sigma0_free.cost <= r.near.cost * (1 + 1e-9), "one more unknown cannot raise the cost"
    for name in ("gamma", "se_cluster", "se_cell", "cost"):
        assert type(getattr(r.far, name)) is float, name
    assert type(r.far.at_bound) is bool and r.far.keys == tuple(S._key(t) for t in far)
    assert r.far.trial == Trial("far", 0.080, r.near.trial.theta_um, r.far.gamma)
    for rows in (r.near.rows, r.far.rows):
        assert all(getattr(rows, k).dtype == np.int64 for k in ("twin", "plane", "offset", "cell"))
        assert rows.w.dtype == np.float64 and rows.omega_um2.dtype == np.float64
    assert np.all(r.near.rows.offset <= 3) and np.all((r.far.rows.offset >= 4) & (r.far.rows.offset <= 16))
    assert_array_equal(r.noise["near"].offsets, np.arange(4))
    assert_array_equal(r.noise["far"].offsets, np.arange(4, 17))
    check_close("noise_near", r.noise["near"].s_omega_um2, s_of(np.arange(4)), rtol=1e-12)
    assert set(r.depths) == {S._key(t) for t in far} and set(r.outliers) == {"near", "far"}
    assert all([type(v) for v in dataclasses.astuple(d)] == [float, float, bool, int, float] for d in r.depths.values())
    assert r.near_first is None and r.far_first is None
    # the start: step 1's table read at the knots, with its slope; here its own knots
    assert r.start == Trial("far", 0.080, START["kernel_table_sigma_um"][1:], 0.79), r.start
    between = dict(START, kernel_table_delta_um=(0.0, 0.14, 0.42, 0.70), kernel_table_sigma_um=(0.08, 0.10, 0.20, 0.50))
    got = S._start_table(between, S2)                       # linear between its knots, its slope beyond the last, by hand
    check_close("start_between_knots", got.theta_um, (0.15, 0.35, 0.50 + 0.79 * 0.14), rtol=1e-12)
    # the calibrated kernel: accepted by the configuration, the knots' values, then the slope
    made = dataclasses.replace(CFG, renderer=dataclasses.replace(CFG.renderer, **r.table))
    made.validate()
    check_close("table_knots", kernel.sigma_r(np.r_[0.0, S2.knots_um], made.renderer), np.r_[0.080, r.near.x], rtol=1e-12)
    check_close("table_slope", kernel.sigma_r(3.84, made.renderer) - kernel.sigma_r(0.84, made.renderer), 3 * r.far.gamma, rtol=1e-12)

    # what the pool is asked: Python's own numbers (the store's key is their repr), one bool per plane of the twin, real planes of
    # the stage only
    by_key = {S._key(t): t for t in twins}
    for it in pool.items:
        t = by_key[it.key]
        assert type(it.z_ax_um) is float and all(type(v) is int for v in it.key) and all(type(v) is bool for v in it.planes)
        numbers = (it.trial.sigma0_um,) + it.trial.theta_um + (() if it.trial.gamma is None else (it.trial.gamma,))
        assert all(type(v) is float for v in numbers), it.trial
        j = np.abs(t.ks - t.k_star)[np.array(it.planes)]
        assert len(it.planes) == t.ks.size and j.size and abs(it.z_ax_um - t.z_sub_um) <= S2.z_ax_bound_um + 1e-9
        assert it.trial.stage == "far" or np.all(j <= 3), "planes j >= 4 under a table without a slope"
    # the order of the run: the near start, the near stage, the near stage with sigma0, release; depths (15 per twin), the far start,
    # the far stage, release; then each validation set: three tables' depths, the widths, release
    n, m, v = len(near), len(far), len(out) // 2
    sizes = [e[1] for e in pool.events if e[0] == "evaluate"]
    stages = 1 + r.near.n_evaluations + r.near_sigma0_free.n_evaluations
    expect = [("evaluate", n, True)] * stages + [("release", r.near.keys)] + [("evaluate", 15 * m, True)] + \
        [("evaluate", m, True)] * (1 + r.far.n_evaluations) + [("release", r.far.keys)]
    for which in ("near", "far"):
        some = of(twins, which, "validation")
        expect += [("evaluate", 15 * v, True)] * 3 + [("evaluate", 3 * v, True), ("release", tuple(S._key(t) for t in some))]
    assert pool.events == expect, (len(pool.events), len(expect))
    assert sum(sizes) == len(pool.items)
    first = pool.items[:n]
    assert all(it.trial == NEAR_START and it.z_ax_um == t.z_sub_um for it, t in zip(first, near)), "(1) is at the start table and z_sub"
    a = sum(sizes[:1 + r.near.n_evaluations])
    assert all(it.trial == r.near.trial and it.z_ax_um == z for it, z in zip(pool.items[a:a + n], r.near.z_um)), \
        "(4) starts from the solution of (3)"
    a = sum(sizes[:stages]) + 15 * m
    assert all(it.trial == r.start and it.z_ax_um == r.depths[it.key].z_um for it in pool.items[a:a + m]), "(6) is at the start table"

    # the validation: three tables, each with its own depth, near and far planes but for the table without a slope
    assert [h.key for h in r.held_out] == [S._key(t) for t in out] and [h.set for h in r.held_out] == ["near"] * v + ["far"] * v
    tables = {"fitted": (r.near.trial, r.far.trial), "start": (NEAR_START, r.start),
              "sigma0_free": (r.near_sigma0_free.trial,) * 2}
    for h, t in zip(r.held_out, out):
        j = np.abs(t.ks - t.k_star)
        assert set(h.depth) == set(tables) and set(h.omega_sim_um2) == set(tables)
        assert_array_equal(h.entered, j <= 3 if t.set == "near" else j >= 4)
        for name, (near_table, table) in tables.items():
            d = S.axis_depths(StandIn(twins, world.extra), [t], near_table, r.noise["near"], S2)[h.key]
            assert h.depth[name] == d, (name, h.depth[name], d)
            want = sigma_r(table, t.ks * DZ - d.z_um) ** 2 + world.extra[h.key]
            check_close("held_out_" + name, h.omega_sim_um2[name], np.where((j > 3) & (name == "sigma0_free"), np.nan, want), rtol=1e-12)
    assert lines and all(line.isascii() for line in lines)

    # a stage's count of evaluations is the pool's calls; a depth is never read on a plane j >= 4, and keep is passed on
    pool = StandIn(twins, world.extra)
    fit = near_fit(twins, world.extra, pool=pool)
    assert fit.n_evaluations == len(pool.events)
    pool = StandIn(twins, world.extra)
    S.axis_depths(pool, far, NEAR, r.noise["near"], S2, keep=False)
    assert pool.events == [("evaluate", 15 * m, False)], pool.events
    for it in pool.items:
        t = by_key[it.key]
        assert_array_equal(np.array(it.planes), np.abs(t.ks - t.k_star) <= 3)
    grid = [it.z_ax_um - far[0].z_sub_um for it in pool.items[:15]]
    check_close("grid", grid, np.linspace(-0.28, 0.28, 15), rtol=0, atol=1e-13)     # rounding of z_sub + u


def test_determinism():
    rng = make_rng(SEED + 5)
    world = World(rng, 4, FULL)
    twins = world.twins(noise=rng)
    (a, pool_a), (b, pool_b) = run(world, twins), run(world, twins)
    assert pool_a.items == pool_b.items and pool_a.events == pool_b.events
    for fit in ("near", "near_sigma0_free"):
        for name in ("x", "se_cluster", "se_cell", "z_um", "omega_sim_um2"):
            assert_array_equal(getattr(getattr(a, fit), name), getattr(getattr(b, fit), name), err_msg=name)
    assert (a.far.gamma, a.far.se_cluster, a.far.cost) == (b.far.gamma, b.far.se_cluster, b.far.cost) and a.table == b.table
    assert a.depths == b.depths
    # A run resumed on another processor repeats the solver's arithmetic to its last digits only (another BLAS kernel: 5e-16 relative
    # from the first step on, seen between five kernels). Here the widths are changed by 1 part in 1e15 instead: the pool must still be asked
    # exactly the same, or a resumed run would find none of its evaluations
    moved = [dataclasses.replace(t, omega_um2=t.omega_um2 * (1 + 4e-16 * rng.integers(-2, 3, t.ks.size))) for t in twins]
    assert any(np.any(m.omega_um2 != t.omega_um2) for m, t in zip(moved, twins))
    c, pool_c = run(world, moved)
    assert pool_c.items == pool_a.items, "a change in the last digit changes what the pool is asked"
    assert c.table == a.table


def test_edge_cases():
    # (a) a cell whose widths are displaced by 10 SD of a cell's mean leaves its stage, which is fitted again without it; the other
    # set keeps the cell; a clean set is left whole (all but 5 % of them: the test's level; the seed is not one of those)
    rng = make_rng(2)
    world = World(rng, 12, FULL)
    state = rng.bit_generator.state
    twins = world.twins(noise=rng)
    clean, _ = run(world, twins)
    assert clean.near_first is None and clean.far_first is None
    for which in ("near", "far"):
        assert clean.outliers[which]["applied"] and clean.outliers[which]["removed"] == []
    for which in ("near", "far"):
        sd = clean.outliers[which]["rows"][3]["sd_um"]
        rng.bit_generator.state = state                        # the same noise
        lines = []
        some = world.twins(noise=rng, shift={(1003, which): 10 * sd})
        r, pool = run(world, some, log=lines.append)
        kept, first = (r.near, r.near_first) if which == "near" else (r.far, r.far_first)
        other = r.far_first if which == "near" else r.near_first
        z = next(q["z"] for q in r.outliers[which]["rows"] if q["specimen_id"] == 1003)
        print("    cell 1003 displaced by %.4f um (10 SD) in the %s set: z %.1f, removed %s" % (10 * sd, which, z, r.outliers[which]["removed"]))
        assert r.outliers[which]["removed"] == [1003] and other is None
        assert set(first.keys) - set(kept.keys) == {S._key(t) for t in of(some, which) if t.cell_id == 1003}
        assert 1003 not in kept.rows.cell and set(kept.rows.cell) == {1000 + c for c in range(12)} - {1003}
        # the refit: its own cell weights, the plane weights of before, the same answer as a run that never had the cell
        check_close("refit_weights", kept.rows.w, 1 / r.noise[which].s_omega_um2[kept.rows.offset - r.noise[which].offsets[0]] ** 2, rtol=1e-12)
        without, _ = run(world, [t for t in some if not (t.cell_id == 1003 and t.set == which)])
        if which == "near":
            check_close("refit_is_without", kept.x, without.near.x, rtol=0, atol=1e-5)
            assert r.near_sigma0_free.keys == r.near.keys
            i = pool.events.index(("release", first.keys))      # the removed cell's twins are released with the others
            assert all(e[0] == "evaluate" for e in pool.events[:i])
            # the refit starts from the first solution: its first call asks the twins left at that table and those depths
            at = sum(e[1] for e in pool.events[:1 + first.n_evaluations])
            again = pool.items[at:at + len(kept.keys)]
            assert all(it.trial == first.trial and it.z_ax_um == first.z_um[first.keys.index(it.key)] for it in again)
        else:
            check_close("refit_is_without", kept.gamma, without.far.gamma, rtol=0, atol=1e-5)
        assert any("removed [1003]" in line for line in lines)
        assert sum(h.key[0] == 1003 for h in r.held_out) == 2, "the validation twins of a removed cell are still evaluated"
    # (b) nine cells: the test is reported and removes nothing
    few = World(make_rng(SEED + 7), 9, FULL)
    r, _ = run(few, few.twins(noise=make_rng(8), shift={(1003, "near"): 0.1}))
    assert r.near_first is None and not r.outliers["near"]["applied"] and len(r.outliers["near"]["rows"]) == 9
    # (c) two cells may share node ids (they all do here): each twin is a node of its own in the test
    assert sum(q["n_nodes"] for q in clean.outliers["near"]["rows"]) == 24

    # (d) bounds: a twin 0.5 um off focus ends at its depth's bound, in the near fit and under a held table; a slope beyond gamma_max
    world = World(make_rng(SEED + 9), 3, {("near", "train"): 2, ("far", "train"): 2})
    twins = world.twins()
    lost = make_twin(1000, 1, "near", z_off=0.5, w=world.extra[(1000, 1)])
    i = next(i for i, t in enumerate(twins) if S._key(t) == (1000, 1))
    twins[i] = lost
    fit = near_fit(twins, world.extra)
    assert_array_equal(fit.z_at_bound, [t is lost for t in of(twins, "near")])
    check_close("z_at_bound", fit.z_um[0], lost.z_sub_um + 0.28, rtol=0, atol=1e-7)
    d = S.axis_depths(StandIn(twins, world.extra), of(twins, "near"), NEAR, true_noise("near"), S2)
    assert [d[S._key(t)].at_bound for t in of(twins, "near")] == [t is lost for t in of(twins, "near")]
    assert d[(1000, 1)].z_um == lost.z_sub_um + 0.28
    held = {S._key(t): S.Depth(world.depth(t), 0.0, False, 7, 0.0) for t in of(twins, "far")}
    far = far_fit(twins, world.extra, held, s2=dataclasses.replace(S2, gamma_max=0.5))
    assert far.at_bound and math.isnan(far.se_cluster) and math.isnan(far.se_cell)
    check_close("gamma_at_bound", far.gamma, 0.5, rtol=0, atol=1e-7)
    low = near_fit(twins[2:], world.extra, s2=dataclasses.replace(S2, knot_max_um=0.5))
    assert_array_equal(low.at_bound, [False, False, True])
    assert np.isnan(low.se_cell[2]) and np.isnan(low.se_cluster[2]) and np.all(np.isfinite(low.se_cell[:2]))
    # the lower edges: sigma_r(0) of the start + knot_min_margin_um for a knot, 0.18 um here and above the true theta_1, the same with
    # sigma_r(0) free; sigma0_bounds_um for sigma_r(0)
    for is_free in (False, True):
        fit = near_fit(twins[2:], world.extra, s2=dataclasses.replace(S2, knot_min_margin_um=0.1), free_sigma0=is_free)
        assert fit.at_bound[-3] and not fit.at_bound[-1], fit.at_bound
        check_close("theta_lower_bound", fit.x[-3], 0.18, rtol=0, atol=1e-7)
    fit = near_fit(twins[2:], world.extra, s2=dataclasses.replace(S2, sigma0_bounds_um=(0.09, 0.2)), free_sigma0=True)
    assert fit.at_bound[0] and np.isnan(fit.se_cluster[0])
    check_close("sigma0_lower_bound", fit.x[0], 0.09, rtol=0, atol=1e-7)
    # starts outside the box are moved to its edge, and the answer does not change: step 1's table may lie under sigma_r(0)
    world = World(make_rng(SEED + 9), 3, {("near", "train"): 2, ("far", "train"): 2})
    twins = world.twins()
    near = of(twins, "near")
    rows = S.stage_rows(near, true_noise("near"), S2, CFG, "near")
    fit = S.near_stage(StandIn(twins, world.extra), near, rows, Trial("near", 0.080, (0.070, 0.30, 2.5)), S2)
    check_close("start_outside", fit.x, THETA, rtol=0, atol=1e-6)
    check_close("gamma0_outside", far_fit(twins, world.extra, held, gamma0=9.0).gamma, GAMMA, rtol=0, atol=1e-6)

    # (e) weights "none": the cells' weights alone
    plain = dataclasses.replace(S2, weights="none")
    rows = S.stage_rows(near, true_noise("near"), plain, CFG, "near")
    check_close("weights_none", rows.w, np.ones(rows.w.size), rtol=1e-15)
    check_close("none_theta", near_fit(twins, world.extra, s2=plain).x, THETA, rtol=0, atol=1e-6)
    d = S.axis_depths(StandIn(twins, world.extra), near, NEAR, true_noise("near"), dataclasses.replace(plain, depth_grid_points=225))
    check_close("none_depths", [d[S._key(t)].z_um for t in near], [world.depth(t) for t in near], rtol=0, atol=1e-6)

    # (f) widths lost by the pool. One plane lost at one depth of the grid: left out of that twin's sum, the depth still right. Every
    # plane: no depth, and the run leaves the far twin out of its stage, says so, and goes on
    far = of(twins, "far")
    t = far[0]

    def one_plane(it):
        return (np.asarray(t.ks) == t.k_star + 2) & (it.key == S._key(t)) & (it.z_ax_um > t.z_sub_um + 0.25)

    d = S.axis_depths(StandIn(twins, world.extra, one_plane), far, NEAR, true_noise("near"), S2)
    assert d[S._key(t)].n_planes == 6 and all(d[S._key(q)].n_planes == 7 for q in far[1:])
    check_close("depth_without_a_plane", d[S._key(t)].z_um, world.depth(t), rtol=0, atol=2e-4)

    def all_planes(it):
        return np.full(len(it.planes), it.key == S._key(t) and it.trial.stage == "near")

    d = S.axis_depths(StandIn(twins, world.extra, all_planes), far, NEAR, true_noise("near"), S2)[S._key(t)]
    assert math.isnan(d.z_um) and d.n_planes == 0 and not d.at_bound
    lines = []
    r, _ = run(world, twins, StandIn(twins, world.extra, all_planes), log=lines.append)
    assert r.far.keys == tuple(S._key(q) for q in far[1:]) and any(str(S._key(t)) in line for line in lines), lines
    assert r.depths[S._key(t)].n_planes == 0
    check_close("far_without_a_twin", r.far.gamma, GAMMA, rtol=0, atol=1e-6)
    with_err(lambda: run(world, twins, StandIn(twins, world.extra, lambda it: np.full(len(it.planes), it.key in r.far.keys + (S._key(t),)))),
             "no far training twin")
    # one cell: the SE by cell is not a number, rather than the 0 of a sandwich with one term
    alone = [q for q in twins if q.cell_id == 1000]
    fit = near_fit(alone, world.extra)
    assert np.all(np.isnan(fit.se_cell)) and np.all(np.isfinite(fit.se_cluster))
    # a validation twin without a depth has no widths
    world_v = World(make_rng(SEED + 10), 3, FULL)
    twins_v = world_v.twins()
    u = of(twins_v, "far", "validation")[1]
    r, _ = run(world_v, twins_v, StandIn(twins_v, world_v.extra, lambda it: np.full(len(it.planes), it.key == S._key(u))))
    h = next(h for h in r.held_out if h.key == S._key(u))
    assert all(np.all(np.isnan(a)) and a.shape == u.ks.shape for a in h.omega_sim_um2.values()) and h.depth["fitted"].n_planes == 0

    # (g) a training twin without a usable plane is left out and named; none left: refused before anything is asked
    dead = dataclasses.replace(near[0], status=("at_bound",) * 7)
    lines = []
    r, pool = run(world, [dead if q is near[0] else q for q in twins], log=lines.append)
    assert r.near.keys == tuple(S._key(q) for q in near[1:]) and any(str(S._key(dead)) in line for line in lines)
    assert all(it.key != S._key(dead) for it in pool.items)
    some = [dead] + near[1:]                       # the same when a stage is called with it: its depth stays at the start
    pool = StandIn(twins, world.extra)
    fit = S.near_stage(pool, some, S.stage_rows(some, true_noise("near"), S2, CFG, "near"), NEAR_START, S2)
    check_close("beside_a_dead_twin", fit.x, THETA, rtol=0, atol=1e-6)
    assert fit.z_um[0] == dead.z_sub_um and not fit.z_at_bound[0] and all(it.key != S._key(dead) for it in pool.items)
    pool = StandIn(twins, world.extra)
    with_err(lambda: run(world, far, pool), "near 0")
    with_err(lambda: run(world, near, pool), "far 0")
    assert pool.events == []

    # (h) the refusals of the weights
    nan = np.full(7, np.nan)
    sd = np.array([1.0, 1, np.nan, 1, np.nan, 1, 1])
    with_err(lambda: S.offset_noise([near[0]], [Reading(nan, sd, np.full(7, 4), nan, nan)], S2, "near"), "offset [1]", "near")
    with_err(lambda: S.stage_rows(near, S.OffsetNoise(np.arange(3), np.ones(3), np.ones(3, dtype=int)), S2, CFG, "near"), "offset [3]")
    with_err(lambda: S.stage_rows(near, S.OffsetNoise(np.arange(4), np.array([1.0, 0, 1, 1]), np.ones(4, dtype=int)), S2, CFG, "near"),
             "offset [1]")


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
