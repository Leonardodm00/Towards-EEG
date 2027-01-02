"""A twin's measurement: the camera plane by plane with the real plane's background and noise, then the real
scan -- Block 55 in specs/SPEC.md (section 5, "Kernel calibration, step 2"; its amendments 4 and 5 under "Step 2, wave
2"; D-270.1, D-270.2, D-292). No file access.

  noise_to_put_in  the noise SD put into each twin plane so that rounding and JPEG leave the real plane's background
                   SD: the inverse of the camera's response (PROVISIONAL: put in white, which the tissue's noise is not)
  camera_planes    plane q of a TwinStack through Block 4's camera chain with the real plane's background
                   (background_B_gl = (B_gl[q] - black_level_gl) / gain, so that the chain's background grey level
                   black_level_gl + gain * background_B_gl is the real B_gl[q]) and a noise SD
  twin_scene       the node, the straight branch and the scene the scans read
  noise_rngs       the per-plane generators default_rng([seed, cell_id, node_id, replicate, q]) (common random
                   numbers: the same draws for every trial table)
  measure_twin     the PlaneScan of one replicate: calibration.plane_scan (near) or far_field.far_plane_scan (far)
                   under the real scans' configuration without the goodness-of-fit screen (amendment 3), on all the
                   scan's planes or on some of them (amendment 4)
  twin_statistics  the replicates' mean and SD per plane, from the core fits that ended "ok"; the background's support is
                   made once for all of them (amendment 5)

Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

import dataclasses
import math
import types

import numpy as np

from ..model import camera, geometry
from . import camera_fit
from .node_pipeline import Branch
from .plane_iteration import Scene


# [[KC2-NOISESD-02]] noise SD put into a twin plane
# the SDs tried on the camera (gl): 0 to 10 by 0.25, then 11 to 40 by 1
NOISE_GRID_GL = tuple(0.25 * i for i in range(41)) + tuple(float(i) for i in range(11, 41))


def noise_to_put_in(sd_gl, rcfg, seed):
    """(n,) gl: for each real background SD of sd_gl (n,) (gl), the noise SD that leaves it in a flat image after
    rcfg's camera chain (rounding, JPEG): R^-1(sd), R the response read by camera_fit.noise_for_post_chain_sd on
    NOISE_GRID_GL with this seed -- one curve for all, inverted as there: linearly between the strictly increasing
    points of its running maximum. Beyond the curve's largest reading the SD itself; a NaN (a real plane without a
    background) stays NaN. ValueError: an SD below 0."""
    sd = np.asarray(sd_gl, dtype=float).reshape(-1)
    if np.any(sd < 0):
        raise ValueError("noise_to_put_in: an SD below 0 gl: %r" % (sd[sd < 0].tolist(),))
    _sd, grid, curve = camera_fit.noise_for_post_chain_sd(0.0, rcfg, int(seed), grid=NOISE_GRID_GL)
    left = np.maximum.accumulate(np.nan_to_num(curve, nan=0.0))
    rising = np.r_[True, np.diff(left) > 0]
    put_in = np.interp(sd, left[rising], grid[rising])
    return np.where(sd <= left[-1], put_in, sd)                       # a NaN fails the comparison and stays NaN
# [[/KC2-NOISESD]]


# [[KC2-CAMERA-01]] twin planes through the camera
def camera_planes(stack, B_gl, noise_sd_gl, rcfg, rngs):
    """(block uint8 (n, H, W), valid (n,) bool): plane q of stack.tau through camera.camera_chain with
    background_B_gl = (B_gl[q] - rcfg.black_level_gl) / rcfg.gain and noise_sd_gl = noise_sd_gl[q], generator
    rngs[q]; a plane whose B_gl[q] is not finite or whose background_B_gl would be <= 0 is zeros, valid False."""
    tau = np.asarray(stack.tau, dtype=float)
    if tau.ndim != 3:
        raise ValueError("camera_planes: stack.tau must be (n, H, W), got %r" % (tau.shape,))
    n = tau.shape[0]
    B = np.asarray(B_gl, dtype=float).reshape(-1)
    sd = np.asarray(noise_sd_gl, dtype=float).reshape(-1)
    if B.size != n or sd.size != n or len(rngs) != n:
        raise ValueError("camera_planes: B_gl, noise_sd_gl and rngs need one entry per plane (%d)" % n)
    block = None
    valid = np.zeros(n, dtype=bool)
    for q in range(n):
        bq = float(B[q])
        bg = (bq - float(rcfg.black_level_gl)) / float(rcfg.gain) if math.isfinite(bq) else float("nan")
        if not (math.isfinite(bg) and bg > 0):
            continue
        sdq = float(sd[q])
        if not (math.isfinite(sdq) and sdq >= 0):
            raise ValueError("camera_planes: plane %d has a noise SD %r (finite, >= 0 needed)" % (q, sdq))
        rq = dataclasses.replace(rcfg, background_B_gl=bg, noise_sd_gl=sdq)
        img = camera.camera_chain(tau[q], rq, rngs[q])
        if block is None:
            block = np.zeros((n,) + img.shape, dtype=img.dtype)
        block[q] = img
        valid[q] = True
    if block is None:
        block = np.zeros(tau.shape, dtype=np.uint8 if int(rcfg.bit_depth) == 8 else np.uint16)
    return block, valid
# [[/KC2-CAMERA]]


def twin_scene(twin, cfg, s2cfg):
    """(node, branch, scene) for the scans: node carries the real pilot's node_id, k_star, z_sub_um, cx_um, cy_um,
    theta_rad, phi_rad, d_hat_um = twin.d_pilot_um, alpha_hat = twin.alpha_pilot, B_bar = twin.B_pilot_gl and
    mu_hat_per_um = twin.mu_per_um (amendment 1: the stripe support reads the last three); branch a straight Branch
    along the twin's axis through (cx_um, cy_um, z_sub_um), nodes every cfg.phantom.phantom_node_step_um over
    +-s2cfg.tube_half_length_um, radius d_um / 2; scene = Scene.from_branch(branch)."""
    # [[KC2-NODE-01]] node the twin's scan reads
    phi = float(twin.phi_rad)
    d = float(twin.d_um)
    node = types.SimpleNamespace(
        node_id=int(twin.node_id), k_star=int(twin.k_star), z_sub_um=float(twin.z_sub_um), cx_um=float(twin.cx_um),
        cy_um=float(twin.cy_um), theta_rad=float(twin.theta_rad), phi_rad=phi, d_hat_um=float(twin.d_pilot_um),
        alpha_hat=float(twin.alpha_pilot), B_bar=float(twin.B_pilot_gl), mu_hat_per_um=float(twin.mu_per_um))
    # [[/KC2-NODE]]
    # [[KC2-BRANCH-01]] straight trace of a twin
    step = float(cfg.phantom.phantom_node_step_um)
    m = int(math.floor(float(s2cfg.tube_half_length_um) / step + 1e-9))
    s = np.arange(-m, m + 1) * step
    t = geometry.axis_direction(phi, float(twin.theta_rad))
    c = np.array([float(twin.cx_um), float(twin.cy_um), float(twin.z_sub_um)])
    branch = Branch.from_points(c[None, :] + s[:, None] * t[None, :], 0.5 * d)
    return node, branch, Scene.from_branch(branch)
    # [[/KC2-BRANCH]]


# [[KC2-NOISE-01]] noise draws of the twins
def noise_rngs(twin, n_planes, s2cfg, replicate):
    """n_planes generators, plane q from numpy.random.default_rng([s2cfg.seed, cell_id, node_id, replicate, q]):
    the same for every trial table (common random numbers)."""
    return [np.random.default_rng([int(s2cfg.seed), int(twin.cell_id), int(twin.node_id), int(replicate), q])
            for q in range(int(n_planes))]
# [[/KC2-NOISE]]


# [[KC2-MEASURE-02]] a twin measured by the real scan
def _frame(stack):
    """The stack's crop in the full image, as the scans take it."""
    from allen_image_io import CropFrame
    return CropFrame(int(stack.left), int(stack.top), 0, float(stack.res0_um))


def measure_twin(twin, stack, scan_cfg, s2cfg, noise_sd_gl, replicate=0, planes=None, support=None):
    """The PlaneScan of the twin's stack: camera_planes with twin.B_gl and the SDs noise_sd_gl (n,) gl, one per plane of
    the scan (zeros: no noise; else noise_to_put_in's), then calibration.plane_scan (set "near") or
    far_field.far_plane_scan (set "far") under scan_cfg, the real scans' configuration, with its calibration.gof_check set
    to False (amendment 3: Block 10.G's screen is a quality filter of real planes; which planes enter the fit is the real
    scan's status). planes (n,) bool: the planes of the scan that are measured (None: all); stack.ks are exactly these, in
    order, each with the noise draws it has in the full scan; the others reach the scan as invalid planes (status
    "invalid_plane"). support: the background's support on this crop, as calibration.support_masks returns it for the
    scan's planes, twin_scene and scan_cfg (None: the scan makes it). ValueError: twin.ks not the scan's stage_planes,
    stack.ks not the planes asked for, an array not of the scan's length."""
    from . import calibration, far_field

    if twin.set not in ("near", "far"):
        raise ValueError("measure_twin: twin.set must be 'near' or 'far', got %r" % (twin.set,))
    # [[KC2-NOGOF-01]] goodness-of-fit screen off for the twins
    scan_cfg = dataclasses.replace(scan_cfg, calibration=dataclasses.replace(scan_cfg.calibration, gof_check=False))
    # [[/KC2-NOGOF]]
    node, branch, scene = twin_scene(twin, scan_cfg, s2cfg)
    kk = calibration.stage_planes(node, scan_cfg, twin.set)
    n = kk.size
    if not np.array_equal(np.asarray(twin.ks), kk):
        raise ValueError("measure_twin: twin.ks %s are not the %s scan's planes %s" % (np.asarray(twin.ks).tolist(),
                                                                                      twin.set, kk.tolist()))
    use = np.ones(n, dtype=bool) if planes is None else np.asarray(planes)
    if use.dtype != bool or use.shape != (n,):
        raise ValueError("measure_twin: planes must be %d bools, one per plane of the scan, got %r" % (n, planes))
    if not np.array_equal(np.asarray(stack.ks), kk[use]):
        raise ValueError("measure_twin: stack.ks %s are not the planes asked for, %s" % (np.asarray(stack.ks).tolist(),
                                                                                        kk[use].tolist()))
    B = np.asarray(twin.B_gl, dtype=float)
    sd = np.asarray(noise_sd_gl, dtype=float)
    if B.shape != (n,) or sd.shape != (n,):
        raise ValueError("measure_twin: twin.B_gl and noise_sd_gl need one entry per plane of the scan (%d)" % n)
    # a non-finite SD (a real plane without a background) is an invalid plane only through B_gl; here it would
    # make the chain fail, so it is passed as is and camera_planes refuses it where the plane is otherwise valid
    rngs = noise_rngs(twin, n, s2cfg, replicate)
    seen, seen_valid = camera_planes(stack, B[use], sd[use], scan_cfg.renderer, [g for g, u in zip(rngs, use) if u])
    block, valid = np.zeros((n,) + seen.shape[1:], dtype=seen.dtype), np.zeros(n, dtype=bool)
    block[use], valid[use] = seen, seen_valid
    scan = calibration.plane_scan if twin.set == "near" else far_field.far_plane_scan
    return scan((block, kk, valid, _frame(stack)), node, branch, scene, scan_cfg, support=support)
# [[/KC2-MEASURE]]


# [[KC2-STATS-02]] a twin's statistics over its noise replicates
def twin_statistics(twin, stack, scan_cfg, s2cfg, noise_sd_gl, planes=None):
    """dict of (n,) arrays over the scan's planes, from R = s2cfg.noise_replicates replicates of measure_twin with the
    SDs noise_sd_gl (n,) gl (one replicate when they are all zero), a replicate counting in a plane only when its core
    fit there ended "ok" (a fit at a bound or not converged keeps a finite width that is no measurement): "omega_um2" the
    mean core width, NaN where fewer than ceil(R / 2) replicates count; "omega_sd_um2" their sample SD (NaN for fewer
    than two); "area_gl_um", "bg_sd_gl" means over the counting replicates with a finite value (NaN when none); "n_ok"
    (n,) int, the replicates that count. A plane left out by `planes` (None: all measured) has NaN, and n_ok 0. The
    background's support does not depend on the image: more than one replicate share one (amendment 5)."""
    from . import calibration

    R = int(s2cfg.noise_replicates) if np.any(np.asarray(noise_sd_gl, dtype=float) != 0) else 1
    if R < 1:
        raise ValueError("twin_statistics: noise_replicates must be >= 1")
    support = None
    if R > 1:
        support = calibration.support_masks(np.shape(stack.tau)[1:], _frame(stack), np.asarray(twin.ks),
                                            *twin_scene(twin, scan_cfg, s2cfg), scan_cfg)
    scans = [measure_twin(twin, stack, scan_cfg, s2cfg, noise_sd_gl, replicate=r, planes=planes, support=support)
             for r in range(R)]
    ok = np.array([[x == calibration.STATUS_OK for x in s.status] for s in scans])          # (R, n)

    def counted(name):
        """(R, n): an array of the scans where the replicate counts, NaN elsewhere and for a scan without it."""
        none = np.full(ok.shape[1], np.nan)
        values = [none if getattr(s, name) is None else np.asarray(getattr(s, name), dtype=float) for s in scans]
        return np.where(ok, values, np.nan)

    om = counted("omega_um2")
    fin = np.isfinite(om)
    n_ok = fin.sum(axis=0).astype(int)
    with np.errstate(invalid="ignore", divide="ignore"):
        tot = np.where(fin, om, 0.0).sum(axis=0)
        mean = np.where(n_ok > 0, tot / np.maximum(n_ok, 1), np.nan)
        ss = np.where(fin, (om - mean[None, :]) ** 2, 0.0).sum(axis=0)
        sd = np.where(n_ok >= 2, np.sqrt(ss / np.maximum(n_ok - 1, 1)), np.nan)
    mean = np.where(n_ok >= int(math.ceil(R / 2.0)), mean, np.nan)
    return {"omega_um2": mean, "omega_sd_um2": sd, "area_gl_um": _finite_mean(counted("area_gl_um")),
            "bg_sd_gl": _finite_mean(counted("bg_sd_gl")), "n_ok": n_ok}


def _finite_mean(a):
    """Column means of (R, n) over the finite entries; NaN where none is finite."""
    fin = np.isfinite(a)
    cnt = fin.sum(axis=0)
    tot = np.where(fin, a, 0.0).sum(axis=0)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
# [[/KC2-STATS]]
