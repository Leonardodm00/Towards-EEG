"""Smoke test for a twin's image under a trial kernel table -- Block 54 in specs/SPEC.md (section 5, "Kernel
calibration, step 2"; its amendments 1 to 3 under "Step 2, wave 2", D-292): analysis.step2_render.trial_renderer,
twin_tube, render_box, prepare_twin, PreparedTwin, render_twin and TwinStack.

Checks
    test_known_answer   R2: trial_renderer's fields; kernel.sigma_r at the knots returns (sigma_r(0), theta); "near"
                        gives "tangent", "far" "linear" with gamma. The cut-off frequency. render_box against the pixel
                        centres counted one by one
    test_reference      amendment 1, in place of R1's bit-for-bit comparison, which the prepared twin retires: tau in
                        the box against Block 4's render_transmittance and pixel_integrate on the whole crop, a near and
                        a far twin, flat and tilted, two tables, two depths, the far slopes up to gamma_max [2e-6 at
                        render_tol 1e-6, 5e-6 at the default]; amendment 3: the same around the box, from 6 s_0 = 3 um
                        off the axis on; once also against Block 4's "direct" backend, which uses no transform
    test_windows        amendment 3: windows of 1, 10 and all the slabs give the same image [5e-6]; a far twin at 15 deg
                        keeps less than 300 MB at the configured sizes
    test_convergence    the cut: the error falls with render_tol; the ranges of blurs that share a set of frequencies
                        (blur_sets_um) do not change the image in the box
    test_range          amendment 2: the widest blur a trial of the near fit inside its bounds can ask for, and one of the
                        far fit at any slope up to gamma_max, is a blur the twins are prepared for
    test_invariants     R3: tau in (-0.1, 1 + 5e-6], 1 within 5e-6 far from the tube, the dip deeper at focus than three
                        planes away; R4: theta_3 larger by 0.02 um widens the dip three planes from focus and leaves the
                        focus plane within 1e-3; the depth shifted by one plane spacing and the planes by one: the same
                        image [1e-6]
    test_box            the crop's frame; the light blurred by s_0 = 0.5 um or less is rendered in the box only, tau
                        exactly 1 around it, and the rest on the whole crop; a crop smaller than the box is whole
    test_box_is_wide_enough  the core widths of step2_measure.twin_statistics, noise off and on with the same draws,
                        with the box against the whole crop: near twins, flat and at 10 deg, and a far one at the
                        steepest slope [1 % of the width]
    test_contract       R5: shapes, dtypes, the crop's corner and pitch; PreparedTwin's attributes and nbytes;
                        twin_tube's fields; render_twin is prepare, then render
    test_determinism    R5: two preparations and two trials bit for bit
    test_edge_cases     each refusal of trial_renderer, prepare_twin and PreparedTwin.render; a blur outside the
                        prepared range is BlurOutOfRange, and no other refusal is (wave 2, amendment 1)

Test inputs: Twin objects built here from the contract (Block 53's functions are not called). For time the crops are
small (calibration.patch_half_um 1.5 to 12 um), the tubes thin, the planes few and the hybrid's condenser quadrature
reduced (ray_n_rho 4, ray_n_psi 8): the absorbed light is Block 4's own on both sides, so that its accuracy (Block 21's
check) is not at stake. test_box_is_wide_enough cuts the near crop to +-12 um, takes slabs of 0.05 um, and its far twin
is flat: the check at the configured sizes (crop +-25 um, slabs of 0.02 um, near and far, up to 15 deg) takes too long for
a smoke test; it was run once, and its numbers are in the block's report.

Run (from Passive Features/Diameter Re-measurement/)
    python tests/smoke/test_smoke_step2_render.py
    python -m pytest tests/smoke/test_smoke_step2_render.py -q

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

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from allen_diameter.config import default_config  # noqa: E402
from allen_diameter.model import geometry, kernel, render  # noqa: E402
from allen_diameter.analysis import calibration_scene  # noqa: E402
from allen_diameter.analysis.step2_twins import Twin  # noqa: E402
from allen_diameter.analysis import step2_measure as SM  # noqa: E402
from allen_diameter.analysis import step2_render as SR  # noqa: E402

SEED = 12345  # only reported: nothing here draws from it, the twins' noise has a seed of its own (Step2Config.seed)
REPORT_PACKAGES = ("numpy", "scipy")
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
_SAVED_ARTIFACTS = []  # files written by check_close during this run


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


# ------------------------------------------------------------ fixtures ---

SIGMA0 = 0.080                      # um, the default in-focus width
THETA = (0.1536, 0.3924, 0.5620)    # um, the pilot cell's table (SPEC Block 4, amendment 4)
GAMMA = 0.79                        # um per um
KS = np.arange(-3, 4, dtype=np.int64)


def make_twin(d_um=0.4, mu=1.0, cx=100.03, cy=50.02, theta=0.3, phi=0.1, ks=KS, node_set="near"):
    ks = np.asarray(ks, dtype=np.int64)
    n = ks.size
    arrs = dict(B_gl=np.full(n, 200.0), noise_sd_gl=np.full(n, 3.0), omega_um2=np.full(n, 0.1),
                se_omega_um2=np.full(n, 0.01), area_gl_um=np.full(n, 10.0))
    for a in arrs.values():
        a.setflags(write=False)
    ks.setflags(write=False)
    return Twin(cell_id=7, node_id=11, set=node_set, role="train", d_um=float(d_um), mu_per_um=float(mu),
                k_star=0, z_sub_um=0.0, cx_um=float(cx), cy_um=float(cy), theta_rad=float(theta),
                phi_rad=float(phi), B_pilot_gl=200.0, d_pilot_um=float(d_um), alpha_pilot=float(mu) * float(d_um),
                ks=ks, status=("ok",) * n, **arrs)


def make_cfg(patch_half_um, box_um=None, renderer=None, **step2):
    """default_config with a small crop, the reduced condenser quadrature (module docstring) and, if given, both boxes."""
    cfg = default_config()
    if box_um is not None:
        step2.update(box_half_near_um=box_um, box_half_far_um=box_um)
    return dataclasses.replace(
        cfg, calibration=dataclasses.replace(cfg.calibration, patch_half_um=patch_half_um),
        renderer=dataclasses.replace(cfg.renderer, ray_n_rho=4, ray_n_psi=8, **(renderer or {})),
        step2=dataclasses.replace(cfg.step2, **step2))


def block4(twin, z_ax, rcfg, cfg, ks, backend=None):
    """(n, H, W): Block 4's pixel means of the transmittance on the twin's whole crop, the tube and the crop written out
    from the contract, independently of twin_tube and render_box."""
    p = cfg.acquisition.res0_um
    tube = geometry.Tube(c=(twin.cx_um, twin.cy_um, z_ax), r=twin.d_um / 2, phi=twin.phi_rad, theta=twin.theta_rad,
                         aspect=cfg.renderer.cross_section_aspect, half_length=cfg.step2.tube_half_length_um,
                         end_cut=cfg.renderer.end_cut)
    left, top, w, h = calibration_scene.patch_bounds(twin.cx_um, twin.cy_um, cfg.calibration.patch_half_um, p)
    f = render.fine_factor(twin.d_um, rcfg, p)
    grid, crop = render.block_fine_grid(left, top, w, h, p, f, int(math.ceil(cfg.renderer.pad_um / p)))
    return render.render_transmittance(tube, twin.mu_per_um, np.asarray(ks) * cfg.acquisition.dz_um, grid, rcfg,
                                       cfg.acquisition.light_direction, backend,
                                       reduce=lambda plane: render.pixel_integrate(plane[crop[0], crop[1]], f)).tau


def in_box(tau, box):
    return tau[:, box[0]:box[1], box[2]:box[3]]


def blurs(twin, ready, z_ax, rcfg, cfg, k):
    """(J,) um: the blurs of the prepared slabs in plane k, written out from the contract."""
    return kernel.sigma_r(np.abs(ready.zeta_um + z_ax - k * cfg.acquisition.dz_um), rcfg)


def off_axis(twin, stack):
    """(H, W) um: the distance of the pixel centres of the stack's crop from the tube's axis, in the image."""
    y = (stack.top + np.arange(stack.tau.shape[1])) * stack.res0_um - twin.cy_um
    x = (stack.left + np.arange(stack.tau.shape[2])) * stack.res0_um - twin.cx_um
    return np.abs(y[:, None] * math.cos(twin.theta_rad) - x[None, :] * math.sin(twin.theta_rad))


def near_rcfg(cfg, theta=THETA):
    return SR.trial_renderer(cfg.renderer, SIGMA0, theta, None, cfg.step2, "near")


def cross_profile(tau, stack, twin):
    """(n_planes, H) the mean over columns, and v (H,) um, the rows' offsets from the axis (heading 0)."""
    rows = (stack.top + np.arange(tau.shape[1])) * stack.res0_um - twin.cy_um
    return tau.mean(axis=2), rows


# ---------------------------------------------------------------- checks ---

def test_known_answer():
    """R2: the trial table's fields and its reading."""
    cfg = default_config()
    s2 = cfg.step2
    base = cfg.renderer
    rn = SR.trial_renderer(base, SIGMA0, THETA, None, s2, "near")
    rf = SR.trial_renderer(base, SIGMA0, list(THETA), GAMMA, s2, "far")
    knots = (0.0,) + tuple(s2.knots_um)
    for r in (rn, rf):
        assert r.kernel_family == s2.kernel_family == "gaussian_table_spline", r.kernel_family
        assert r.kernel_table_delta_um == knots, r.kernel_table_delta_um
        assert r.kernel_table_sigma_um == (SIGMA0,) + THETA, r.kernel_table_sigma_um
        assert r.sigma_r0_um == SIGMA0 and r.absorption == s2.absorption == "hybrid"
        for f in dataclasses.fields(base):    # every other field is the given configuration's
            if f.name not in ("kernel_family", "kernel_table_delta_um", "kernel_table_sigma_um", "sigma_r0_um",
                              "absorption", "kernel_continuation", "kernel_continuation_slope"):
                assert getattr(r, f.name) == getattr(base, f.name), f.name
        dataclasses.replace(cfg, renderer=r).validate()
        # the knots read back: sqrt(s0^2 + (theta^2 - s0^2)) is exact to float64 roundoff
        check_close("knot_values_" + r.kernel_continuation, kernel.sigma_r(np.array(knots), r),
                    np.array((SIGMA0,) + THETA), rtol=1e-12)
    assert rn.kernel_continuation == "tangent", rn.kernel_continuation
    assert rn.kernel_continuation_slope == base.kernel_continuation_slope   # gamma ignored
    assert rf.kernel_continuation == "linear" and rf.kernel_continuation_slope == GAMMA
    # beyond the last knot: "linear" is theta_3 + gamma (|delta| - 0.84); "tangent" is D-265's continuation of G
    dd = np.array([0.98, 1.12, 1.28])
    check_close("far_linear", kernel.sigma_r(dd, rf), THETA[-1] + GAMMA * (dd - 0.84), rtol=1e-12)
    sp = kernel.growth_spline(rn)
    g = float(sp(0.84)) + float(sp(0.84, 1)) * (dd - 0.84)
    check_close("near_tangent", kernel.sigma_r(dd, rn), np.sqrt(SIGMA0 ** 2 + g), rtol=1e-12)
    # D-265's numbers on the pilot table (SPEC Block 4, amendment 4: 0.618, 0.669, 0.723 um, log digits)
    check_close("near_tangent_D265", kernel.sigma_r(dd, rn), [0.618, 0.669, 0.723], atol=5e-4)
    # the cut-off frequency: there the Gaussian's transfer exp(-2 pi^2 sigma^2 F^2) is the tolerance, to roundoff
    for sigma, tol in ((0.08, 1e-7), (3.0, 1e-3)):
        check_close("cutoff", math.exp(-2.0 * (math.pi * sigma * SR._cutoff(sigma, tol)) ** 2), tol, rtol=1e-12)
    # render_box: the rows and columns whose pixel centres lie within the box's half-size of the node, counted one by one
    p = cfg.acquisition.res0_um
    for node_set, half in (("near", s2.box_half_near_um), ("far", s2.box_half_far_um)):
        tw = make_twin(cx=61.307, cy=-4.118, node_set=node_set)
        left, top, w, h = calibration_scene.patch_bounds(tw.cx_um, tw.cy_um, cfg.calibration.patch_half_um, p)
        rows = np.flatnonzero(np.abs((top + np.arange(h)) * p - tw.cy_um) <= half)
        cols = np.flatnonzero(np.abs((left + np.arange(w)) * p - tw.cx_um) <= half)
        assert SR.render_box(tw, cfg, s2) == (rows[0], rows[-1] + 1, cols[0], cols[-1] + 1), node_set


def test_reference():
    """Tau against Block 4 on the whole crop, in the box and, around it, from 6 s_0 = 3 um off the axis on, at render_tol
    1e-6 [2e-6: some 20 slabs to a plane, each cut where its Gaussian falls below that] and at the configured 1e-4 [5e-6].
    The crop is +-3.5 um, the box +-1.5 um: the tube goes on beyond the box. The second trial of the far twins has the
    steepest slope, and their last blurs are read from the last set of frequencies."""
    cfg = make_cfg(3.5, box_um=1.5)
    assert cfg.step2.render_tol == 1e-4 and cfg.step2.gamma_max == 1.5
    allowed = {1e-6: 2e-6, cfg.step2.render_tol: 5e-6}
    trials = (((0.1536, 0.3924, 0.5620), 0.79, 0.04), ((0.13, 0.33, 0.60), 1.5, -0.13))    # table, slope, depth (um)
    for node_set, d, mu, tilt, ks in (("near", 0.45, 1.2, 0.0, (-3, 0, 2)), ("near", 0.45, 1.2, 10.0, (-3, 0, 2)),
                                      ("far", 0.7, 0.8, 0.0, (-16, -4, 1)), ("far", 0.7, 0.8, 15.0, (-16, -4, 1))):
        twin = make_twin(d_um=d, mu=mu, theta=0.6, phi=math.radians(tilt), ks=ks, node_set=node_set)
        t0 = time.perf_counter()
        ready = {tol: SR.prepare_twin(twin, cfg, dataclasses.replace(cfg.step2, render_tol=tol), SIGMA0)
                 for tol in allowed}
        t1 = time.perf_counter()
        for theta, gamma, z_ax in trials:
            r = SR.trial_renderer(cfg.renderer, SIGMA0, theta, gamma, cfg.step2, node_set)
            ref = block4(twin, z_ax, r, cfg, ks)
            diff = {}
            for tol, one in ready.items():
                stack = one.render(r, z_ax, ks)
                assert stack.tau.shape == ref.shape and in_box(ref, one.box).min() < 0.9, "the box shows no tube"
                off = off_axis(twin, stack) >= 6.0 * cfg.step2.blur_sets_um[0]
                in_box(off[None], one.box)[...] = False
                assert off.sum() > 300 and (node_set == "near" or ref[:, off].min() < 1.0 - 1e-3), "no light there"
                away = np.abs(stack.tau - ref)
                diff[tol] = float(in_box(away, one.box).max()), float(away[:, off].max())
            widest = max(float(blurs(twin, one, z_ax, r, cfg, k).max()) for k in ks)
            print("    %s %2.0f deg, depth %+.2f um, blurs to %.2f um: largest difference in the box and around it %s "
                  "(prepared twice in %.1f s, %d slabs)"
                  % (node_set, tilt, z_ax, widest, ", ".join("%.1e, %.1e at %g" % (*v, k) for k, v in diff.items()),
                     t1 - t0, one.zeta_um.size))
            assert all(max(diff[tol]) <= allowed[tol] for tol in allowed), (node_set, tilt, z_ax, diff)
    assert widest > cfg.step2.blur_sets_um[-2], "no blur was read from the last set"
    # Block 4's reference backend, a Gaussian filter per slab in the image itself: no transform on that side
    cfg = make_cfg(1.5, box_um=1.0, render_tol=1e-6)
    twin = make_twin(d_um=0.3, theta=0.6, phi=0.1, ks=(-2, 0))
    r = near_rcfg(cfg)
    stack = SR.render_twin(twin, 0.05, r, cfg, cfg.step2)
    box = SR.render_box(twin, cfg, cfg.step2)
    diff = float(np.max(np.abs(in_box(stack.tau, box) - in_box(block4(twin, 0.05, r, cfg, twin.ks, "direct"), box))))
    print("    against the direct backend: largest difference %.1e" % diff)
    assert diff <= 2e-6, diff


def test_windows():
    """Amendment 3: how many slabs share a window changes the memory, not the image; and what a far twin at the set's
    largest tilt keeps at the configured sizes (along the crop's diagonal, where it is most; 2 x 4 directions, which do
    not touch the memory)."""
    cfg = make_cfg(3.5, box_um=1.5)
    for node_set, d, tilt, ks in (("near", 0.45, 0.0, (-3, 0, 2)), ("far", 0.7, 15.0, (-16, -2, 1))):
        twin = make_twin(d_um=d, theta=0.6, phi=math.radians(tilt), ks=ks, node_set=node_set)
        r = SR.trial_renderer(cfg.renderer, SIGMA0, THETA, GAMMA, cfg.step2, node_set)
        tau = {}
        for slabs in (10, 1, 10 ** 6):
            s2 = dataclasses.replace(cfg.step2, window_slabs=slabs)
            ready = SR.prepare_twin(twin, cfg, s2, SIGMA0)
            windows = [part for part in ready.sets if part.level == 0]
            groups = math.ceil(ready.zeta_um.size / slabs)
            assert len(windows) == groups if tilt == 0.0 else 1 <= len(windows) <= groups      # some lie off the box
            tau[slabs] = ready.render(r, 0.04, ks).tau
            diff = float(np.max(np.abs(tau[slabs] - tau[10])))
            print("    %s %2.0f deg, windows of %d slabs: %d, %.1f MB, largest difference %.1e"
                  % (node_set, tilt, slabs, len(windows), ready.nbytes / 2 ** 20, diff))
            assert diff <= 5e-6, (node_set, slabs, diff)
    cfg = default_config()
    cfg = dataclasses.replace(cfg, renderer=dataclasses.replace(cfg.renderer, ray_n_rho=2, ray_n_psi=4))
    twin = make_twin(d_um=0.75, mu=0.8, theta=math.pi / 4, phi=math.radians(cfg.calibration.node_phi_max_deg_far),
                     ks=(0,), node_set="far")
    kept = SR.prepare_twin(twin, cfg, cfg.step2, cfg.step2.sigma0_bounds_um[0]).nbytes / 2 ** 20
    print("    far, 15 deg, at the configured sizes: %.0f MB kept" % kept)
    assert kept < 300.0, kept


def test_convergence():
    """The one numerical approximation of this block, the cut at render_tol: the error falls with it. Which blurs share a
    set of frequencies is none."""
    twin = make_twin(d_um=0.45, mu=1.2, theta=0.6, phi=math.radians(10.0), ks=(-3, 0, 1))
    tau = {}
    for tol in (1e-10, 1e-2, 1e-4, 1e-6):
        cfg = make_cfg(3.0, box_um=1.5, render_tol=tol)
        tau[tol] = SR.render_twin(twin, 0.04, near_rcfg(cfg), cfg, cfg.step2).tau
    err = {tol: float(np.max(np.abs(tau[tol] - tau[1e-10]))) for tol in (1e-2, 1e-4, 1e-6)}
    print("    largest error by render_tol: %s" % ", ".join("%g: %.1e" % e for e in err.items()))
    # a cut a hundred times lower has to bring an error at least ten times smaller; kept in complex64, the transforms do
    # not promise an error below about 1e-7
    assert err[1e-4] <= 0.1 * err[1e-2] and err[1e-6] <= max(0.1 * err[1e-4], 1e-7), err
    # one set for all the wide blurs, or other bounds: in the box, the same image as with the configured ones, to the cut at
    # 1e-6 (around it the first bound decides which light is left out)
    twin = make_twin(d_um=0.7, mu=0.8, theta=0.6, phi=math.radians(15.0), ks=(-16, -9, -2), node_set="far")
    tau = {}
    for sets in (default_config().step2.blur_sets_um, (0.5, 24.0), (0.3, 0.9, 11.0)):
        cfg = make_cfg(3.0, box_um=1.5, render_tol=1e-6, blur_sets_um=sets)
        r = SR.trial_renderer(cfg.renderer, SIGMA0, THETA, 1.5, cfg.step2, "far")
        ready = SR.prepare_twin(twin, cfg, cfg.step2, SIGMA0)
        assert {part.level for part in ready.sets} == set(range(len(sets))) and ready.sigma_max_um == sets[-1]
        tau[sets] = in_box(ready.render(r, 0.04, twin.ks).tau, ready.box)
        print("    blurs to %.2f um from the sets %r: %.0f MB kept, largest difference from the first %.1e" % (
            max(float(blurs(twin, ready, 0.04, r, cfg, k).max()) for k in twin.ks), sets, ready.nbytes / 2 ** 20,
            float(np.max(np.abs(tau[sets] - next(iter(tau.values())))))))
        assert np.max(np.abs(tau[sets] - next(iter(tau.values())))) <= 2e-6, sets


def test_range():
    """Amendment 2: no near trial inside the fit's bounds is refused, and no far trial at a slope up to gamma_max. The
    tube at each set's largest tilt, along the diagonal of the configured crop, seen from the scan's last plane with the
    axis at its bound. The far fit holds the near fit's knots: the start table's here (theta_3 at its own bound, 2 um,
    would ask for 24.1 um at the slope 1.5)."""
    cfg = default_config()
    s2, cal, dz = cfg.step2, cfg.calibration, cfg.acquisition.dz_um
    across = math.sqrt(2.0) * (cal.patch_half_um + cfg.renderer.pad_um + cfg.acquisition.res0_um)
    top = s2.knot_max_um
    for node_set, tilt, planes, d, tables in (
            ("near", cal.node_phi_max_deg, s2.near_planes, cal.node_allen_diameter_max_um,
             (THETA, (top, top, top), (SIGMA0 + 0.001, SIGMA0 + 0.001, top))),
            ("far", cal.node_phi_max_deg_far, s2.far_planes[1], cal.far_field_allen_diameter_um[1], (THETA,))):
        t = math.radians(tilt)
        # the last plane, half a spacing for the plane nearest to the axis, the depth's bound, the tube's fall, its radius
        defocus = (planes + 0.5) * dz + s2.z_ax_bound_um + across * math.tan(t) + 0.5 * d / math.cos(t)
        trials = [SR.trial_renderer(cfg.renderer, SIGMA0, table, s2.gamma_max, s2, node_set) for table in tables]
        widest = [float(kernel.sigma_r(defocus, r)) for r in trials]
        print("    %s, %g deg: %.2f um out of focus at most, blurs up to %s um; prepared for %g" % (
            node_set, tilt, defocus, np.round(widest, 2).tolist(), s2.blur_sets_um[-1]))
        assert max(widest) <= s2.blur_sets_um[-1], (node_set, widest)


def test_invariants():
    """R3 bounds, tau = 1 far away, focus dip; R4 theta_3 widens the dip at 3 planes, focus within 1e-3; the depth and
    the planes shifted together."""
    cfg = make_cfg(6.5)                                         # smaller than the near box: the whole crop is rendered
    twin = make_twin(theta=0.0, phi=0.0, cx=100.0, cy=50.0)     # flat, heading along x: rows are across
    ready = SR.prepare_twin(twin, cfg, cfg.step2, SIGMA0)
    r = near_rcfg(cfg)
    stack = ready.render(r, 0.0, twin.ks)
    tau = stack.tau
    assert tau.min() > -0.1 and tau.max() <= 1.0 + 5e-6, (tau.min(), tau.max())
    prof, v = cross_profile(tau, stack, twin)
    # far from the tube: beyond r + 8 sigma_max, sigma_max the widest kernel any slab meets on these planes. R3's 1e-12
    # was Block 4's own; the prepared twin's transforms are cut at render_tol and kept in complex64: 5e-6, as in the box
    dmax = float(np.max(np.abs(KS))) * cfg.acquisition.dz_um + twin.d_um / 2
    smax = float(kernel.sigma_r(dmax, r))
    far = np.abs(v) >= twin.d_um / 2 + 8.0 * smax
    assert far.sum() >= 4, "no far rows: sigma_max %.3f um" % smax
    dev = float(np.max(np.abs(tau[:, far, :] - 1.0)))
    print("    R3: tau in [%.4f, 1 %+.1e]; %d far rows (|v| >= %.2f um), max |tau - 1| there %.2e"
          % (tau.min(), tau.max() - 1.0, int(far.sum()), twin.d_um / 2 + 8 * smax, dev))
    assert dev <= 5e-6, dev
    i0, i3m, i3p = [int(np.flatnonzero(KS == k)[0]) for k in (0, -3, 3)]
    depth = 1.0 - prof.min(axis=1)
    print("    R3: dip depth by plane %s" % np.array2string(depth, precision=4))
    assert depth[i0] > depth[i3m] and depth[i0] > depth[i3p], depth
    # R4: theta_3 larger by 0.02 um (4 x step2.diff_step_knot_um). The not-a-knot spline is global, so theta_3
    # also moves sigma_r at the focus plane's slabs (|delta| <= r = 0.2 um): measured here (fast quadrature, this
    # tube) max |d tau| at focus 1.9e-4, 7.5e-4, 2.1e-3, 4.8e-3 for +0.005, 0.02, 0.05, 0.1 um; the 1e-3 of the
    # oracle holds for steps up to about 0.025 um on a d = 0.4 um tube, not for large changes of theta_3
    tau2 = ready.render(near_rcfg(cfg, THETA[:2] + (THETA[2] + 0.02,)), 0.0, twin.ks).tau
    prof2, _ = cross_profile(tau2, stack, twin)

    def width(p):
        a = 1.0 - p
        return math.sqrt(float(np.sum(a * v ** 2) / np.sum(a)))

    w1, w2 = width(prof[i3p]), width(prof2[i3p])
    d0 = float(np.max(np.abs(tau2[i0] - tau[i0])))
    print("    R4: rms half-width at k = +3: %.4f -> %.4f um; focus plane max |d tau| %.2e" % (w1, w2, d0))
    assert w2 > w1, (w1, w2)
    assert width(prof2[i3m]) > width(prof[i3m])
    assert d0 <= 1e-3, d0
    # only the defocus counts: the axis one plane spacing deeper, seen from planes one further, is the same image
    shifted = ready.render(r, cfg.acquisition.dz_um, twin.ks + 1)
    check_close("depth_and_planes_shifted", shifted.tau, tau, rtol=0, atol=1e-6)
    alone = ready.render(r, cfg.acquisition.dz_um, twin.ks)
    assert float(np.max(np.abs(alone.tau - tau))) > 1e-2, "the depth has no effect"


def test_box():
    """The crop's frame. Two planes of a flat tube: in the first every blur is below s_0 = 0.5 um, and the box holds all
    that is rendered, tau being exactly 1 around it; in the second every blur is above, and the image is Block 4's on the
    whole crop. A crop smaller than the box is rendered whole."""
    cfg = make_cfg(3.0, box_um=1.2)
    for node_set in ("near", "far"):
        twin = make_twin(d_um=0.3, theta=0.0, phi=0.0, ks=(1, 5), node_set=node_set)
        r = SR.trial_renderer(cfg.renderer, SIGMA0, THETA, GAMMA, cfg.step2, node_set)
        ready = SR.prepare_twin(twin, cfg, cfg.step2, SIGMA0)
        assert blurs(twin, ready, 0.0, r, cfg, 1).max() < 0.5 < blurs(twin, ready, 0.0, r, cfg, 5).min()
        stack = ready.render(r, 0.0, twin.ks)
        left, top, w, h = calibration_scene.patch_bounds(twin.cx_um, twin.cy_um, 3.0, cfg.acquisition.res0_um)
        assert (stack.left, stack.top) == (left, top) and stack.tau.shape == (2, h, w), (stack.tau.shape, (h, w))
        outside = np.ones((h, w), dtype=bool)
        outside[ready.box[0]:ready.box[1], ready.box[2]:ready.box[3]] = False
        assert outside.any() and np.all(stack.tau[0, outside] == 1.0)
        check_close("wide_blurs_on_the_crop", stack.tau[1], block4(twin, 0.0, r, cfg, twin.ks)[1], rtol=0, atol=5e-6)
        # the tube, along x, is as deep in the box's first and last column as in the middle: it goes on beyond the box
        dip = 1.0 - in_box(stack.tau, ready.box)[0].min(axis=0)
        assert dip.min() >= 0.99 * dip.max() > 0.01, (dip.min(), dip.max())
    whole = make_cfg(3.0)                               # the configured boxes, 8 and 14 um, are wider than this crop
    for node_set in ("near", "far"):
        twin = make_twin(node_set=node_set)
        assert SR.render_box(twin, whole, whole.step2) == (0, h, 0, w), node_set


def test_box_is_wide_enough():
    """The core widths a scan reads with the box against the whole crop [1 % of the width], noise off and on with the same
    draws: near twins, flat and at the set's largest tilt (crop +-12 um), and a flat far one at the steepest slope, whose
    light reaches beyond the box across the branch, where the background is fitted (amendment 3; crop +-25 um, as
    configured)."""
    near = make_cfg(12.0, renderer=dict(dzeta_um=0.05), noise_replicates=2)
    far = make_cfg(25.0, renderer=dict(dzeta_um=0.05), noise_replicates=2)
    far_ks = np.arange(-far.calibration.far_offsets_planes, far.calibration.far_offsets_planes + 1)
    tilt = near.calibration.node_phi_max_deg
    every = np.ones(KS.size, dtype=bool)
    for cfg, twin, used in ((near, make_twin(d_um=0.5, mu=1.2, theta=0.6, phi=0.0), every),
                            (near, make_twin(d_um=0.5, mu=1.2, theta=0.6, phi=math.radians(tilt)), every),
                            (far, make_twin(d_um=0.75, mu=0.8, theta=0.0, phi=0.0, ks=far_ks, node_set="far"),
                             np.isin(np.abs(far_ks), (2, 8, 13, 16)))):
        r = SR.trial_renderer(cfg.renderer, SIGMA0, THETA, cfg.step2.gamma_max, cfg.step2, twin.set)
        whole = dataclasses.replace(cfg.step2, box_half_near_um=26.0, box_half_far_um=26.0)
        boxed, full = (SR.prepare_twin(twin, cfg, s2, SIGMA0).render(r, 0.04, twin.ks[used]) for s2 in (cfg.step2, whole))
        assert float(np.max(np.abs(boxed.tau - full.tau))) > 0.01, "nothing is left out around the box"
        for name, sd in (("noise off", np.zeros(twin.ks.size)), ("noise on ", np.full(twin.ks.size, 4.6))):
            a, b = (np.sqrt(SM.twin_statistics(twin, st, cfg, cfg.step2, sd, planes=used)["omega_um2"][used])
                    for st in (boxed, full))
            both = np.isfinite(a) & np.isfinite(b)
            assert both.sum() >= used.sum() - 1 and np.array_equal(np.isfinite(a), np.isfinite(b)), (a, b)
            rel = 100.0 * (a / b - 1.0)
            print("    %s %2.0f deg, %s: widths %s um; box against whole crop %s %%" % (
                twin.set, math.degrees(twin.phi_rad), name, np.round(b, 3).tolist(), np.round(rel, 3).tolist()))
            assert np.nanmax(np.abs(rel)) <= 1.0, rel


def test_contract():
    """R5: shapes, dtypes, the crop; PreparedTwin's attributes; twin_tube's fields; a ks override."""
    cfg = make_cfg(1.5)
    s2 = cfg.step2
    twin = make_twin()
    tube = SR.twin_tube(twin, 0.07, cfg, s2)
    assert isinstance(tube, geometry.Tube)
    assert tube.c == (twin.cx_um, twin.cy_um, 0.07) and tube.r == twin.d_um / 2, (tube.c, tube.r)
    assert (tube.phi, tube.theta, tube.aspect, tube.half_length, tube.end_cut) == (
        twin.phi_rad, twin.theta_rad, cfg.renderer.cross_section_aspect, s2.tube_half_length_um,
        cfg.renderer.end_cut)
    r = near_rcfg(cfg)
    st = SR.render_twin(twin, 0.0, r, cfg, s2)
    left, top, w, h = calibration_scene.patch_bounds(twin.cx_um, twin.cy_um, 1.5, cfg.acquisition.res0_um)
    assert isinstance(st, SR.TwinStack)
    assert st.tau.shape == (KS.size, h, w) and st.tau.dtype == np.float64, (st.tau.shape, st.tau.dtype)
    assert np.all(np.isfinite(st.tau))
    assert st.ks.dtype == np.int64 and st.ks.shape == (KS.size,)
    assert_array_equal(st.ks, twin.ks)
    assert (st.left, st.top) == (left, top) and type(st.left) is int and type(st.top) is int
    assert isinstance(st.res0_um, float) and st.res0_um == cfg.acquisition.res0_um
    st2 = SR.render_twin(twin, 0.0, r, cfg, s2, ks=[0, 2])
    assert st2.tau.shape == (2, h, w) and st2.ks.dtype == np.int64
    assert_array_equal(st2.ks, [0, 2])
    assert_array_equal(st2.tau, st.tau[[3, 5]])
    try:
        st.tau = None
        raise AssertionError("TwinStack is not frozen")
    except dataclasses.FrozenInstanceError:
        pass
    ready = SR.prepare_twin(twin, cfg, s2, SIGMA0)
    assert isinstance(ready, SR.PreparedTwin) and ready.key == (twin.cell_id, twin.node_id)
    assert (ready.left, ready.top, ready.width, ready.height, ready.res0_um) == (left, top, w, h, cfg.acquisition.res0_um)
    assert (ready.sigma_min_um, ready.sigma_max_um) == (SIGMA0, 24.0)
    assert SR.prepare_twin(make_twin(node_set="far"), cfg, s2, 0.1).sigma_max_um == 24.0      # both sets of nodes alike
    windows = math.ceil(ready.zeta_um.size / s2.window_slabs)           # each of them reaches the box of this small crop
    assert [part.level for part in ready.sets] == [0] * windows + [1, 2, 3] and all(part.hat for part in ready.sets)
    kept = [a for part in ready.sets for a in (part.to_rows, part.to_cols, *part.hat.values())]
    assert all(a.dtype == np.complex64 for a in kept)
    assert ready.nbytes == sum(a.nbytes for a in kept) + ready.zeta_um.nbytes + sum(
        part.fy.nbytes + part.fx.nbytes for part in ready.sets)
    assert_array_equal(ready.render(r, 0.0, twin.ks).tau, st.tau)            # render_twin is prepare, then render
    assert ready.render(r, 0.0, []).tau.shape == (0, h, w)                   # no plane asked for
    # the absorption is step2's own setting: under the partition too the image is Block 4's [5e-6, as in test_reference]
    cfg = make_cfg(1.5, absorption="partition_vertical")
    r = near_rcfg(cfg)
    check_close("partition", SR.render_twin(twin, 0.05, r, cfg, cfg.step2, ks=(0, 3)).tau,
                block4(twin, 0.05, r, cfg, (0, 3)), rtol=0, atol=5e-6)


def test_determinism():
    """R5: two preparations and two trials bit for bit; a trial leaves nothing behind for the next."""
    cfg = make_cfg(1.5)
    twin = make_twin()
    r = SR.trial_renderer(cfg.renderer, SIGMA0, THETA, GAMMA, cfg.step2, "near")
    one, two = (SR.prepare_twin(twin, cfg, cfg.step2, SIGMA0) for _ in range(2))
    a = one.render(r, 0.03, twin.ks)
    one.render(near_rcfg(cfg, (0.2, 0.3, 0.7)), -0.1, [5])
    for b in (one.render(r, 0.03, twin.ks), two.render(r, 0.03, twin.ks)):
        assert_array_equal(a.tau, b.tau)
        assert_array_equal(a.ks, b.ks)
        assert (a.left, a.top, a.res0_um) == (b.left, b.top, b.res0_um)


def test_edge_cases():
    """R2: each refusal; a non-finite axis depth."""
    cfg = default_config()
    s2, base = cfg.step2, cfg.renderer
    bad = [
        ("stage", dict(stage="mid")),
        ("theta length", dict(theta_um=THETA[:2])),
        ("theta length", dict(theta_um=THETA + (0.7,))),
        ("theta nan", dict(theta_um=(0.15, float("nan"), 0.56))),
        ("theta inf", dict(theta_um=(0.15, 0.39, float("inf")))),
        ("theta zero", dict(theta_um=(0.0, 0.39, 0.56))),
        ("theta negative", dict(theta_um=(0.15, -0.39, 0.56))),
        ("sigma0 zero", dict(sigma_r0_um=0.0)),
        ("sigma0 nan", dict(sigma_r0_um=float("nan"))),
        ("sigma0 negative", dict(sigma_r0_um=-0.08)),
        ("far gamma None", dict(stage="far", gamma=None)),
        ("far gamma nan", dict(stage="far", gamma=float("nan"))),
        ("far gamma inf", dict(stage="far", gamma=float("inf"))),
        ("far gamma negative", dict(stage="far", gamma=-0.01)),
    ]
    for name, over in bad:
        kw = dict(rcfg=base, sigma_r0_um=SIGMA0, theta_um=THETA, gamma=GAMMA, s2cfg=s2, stage="near")
        kw.update(over)
        try:
            SR.trial_renderer(**kw)
        except ValueError:
            continue
        raise AssertionError("no ValueError for %s" % name)
    # accepted: "near" with gamma None (ignored), "far" with gamma 0
    SR.trial_renderer(base, SIGMA0, THETA, None, s2, "near")
    assert SR.trial_renderer(base, SIGMA0, THETA, 0.0, s2, "far").kernel_continuation_slope == 0.0
    try:
        SR.twin_tube(make_twin(), float("nan"), cfg, s2)
    except ValueError:
        pass
    else:
        raise AssertionError("no ValueError for a non-finite axis depth")

    def refuses(name, call, *words, kind=ValueError):
        try:
            call()
        except ValueError as exc:
            assert type(exc) is kind, (name, type(exc))         # the fit lives with a BlurOutOfRange, with nothing else
            assert all(w in str(exc) for w in words), (name, str(exc))
            return
        raise AssertionError("no ValueError for %s" % name)

    small = make_cfg(1.5, blur_sets_um=(0.5, 2.0, 6.0))
    twin, s2 = make_twin(), small.step2
    for bad_min in (0.0, -0.08, float("nan"), float("inf"), 0.5, 0.02):                  # 0.02 um: below 2 grid steps
        refuses("sigma_min_um %r" % bad_min, lambda: SR.prepare_twin(twin, small, s2, bad_min), "sigma_min_um")
    refuses("an absorption without slabs",
            lambda: SR.prepare_twin(twin, small, dataclasses.replace(s2, absorption="ray_world"), SIGMA0), "ray_world")
    refuses("another set", lambda: SR.render_box(dataclasses.replace(twin, set="middle"), small, s2), "middle")
    ready = SR.prepare_twin(twin, small, s2, 0.1)
    trial = lambda s0, theta=THETA: SR.trial_renderer(small.renderer, s0, theta, None, s2, "near")     # noqa: E731
    ready.render(trial(0.1), 0.0, KS)                                                    # the narrowest blur announced
    refuses("a blur below sigma_min_um", lambda: ready.render(trial(0.099), 0.0, KS), "blurs", "0.099",
            kind=SR.BlurOutOfRange)
    refuses("a blur above sigma_max_um", lambda: ready.render(trial(0.1, (0.15, 0.4, 1.8)), 0.0, [9]), "blurs", "6",
            kind=SR.BlurOutOfRange)
    refuses("an axis depth that is not finite", lambda: ready.render(trial(0.1), float("nan"), KS), "z_ax_um")
    refuses("planes between planes", lambda: ready.render(trial(0.1), 0.0, [0.5]), "ks")
    for name, value in (("absorption", "linear"), ("dzeta_um", 0.04)):
        refuses("another %s" % name, lambda: ready.render(dataclasses.replace(trial(0.1), **{name: value}), 0.0, KS), name)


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
