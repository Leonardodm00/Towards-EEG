"""A twin's image under a trial kernel table -- Block 54 in specs/SPEC.md (section 5, "Kernel calibration, step 2";
its amendments 1 to 3 under "Step 2, wave 2", D-292). The noise-free part of step 2's forward model (D-270.1). No file
access.

From a Twin (Block 53), an axis depth z_ax (um) and a trial table theta = (theta_1, theta_2, theta_3) (um) with
the slope gamma (um per um, far stage only), the pixel means of the transmittance of the twin's planes in its
node's crop, before the camera chain (Block 55 applies it plane by plane). A trial changes only the blur, so a twin is
prepared once:

  trial_renderer   the renderer's configuration that carries a trial table
  twin_tube        the twin's straight tube
  render_box       the part of the crop on which the narrowly blurred light is rendered
  prepare_twin     the light each slab absorbs (Block 4's, by step2.absorption), the axis laid at depth 0, and its
                   Fourier transform on sets of frequencies, by the blurs they are for (step2.blur_sets_um): the
                   narrowest in windows that follow the tube, the wider ones on the whole crop, on few frequencies
  PreparedTwin     .render(rcfg_trial, z_ax_um, ks): the kept transforms weighed by the trial's Gaussians, summed over
                   the slabs and brought back to the pixels
  render_twin      prepare, then render, for one trial

The image is Block 4's of the whole crop (section 2.3, equation 5-6; the tube drawn on the crop's fine grid and
renderer.pad_um around it), to the cut at step2.render_tol, but for the light blurred by blur_sets_um[0] or less outside
the box: that lies along the branch, where no scan reads. Only the renderer's configuration carries the trial table; the
acquisition, the crop and the grid are the real scans' configuration.

Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

import dataclasses
import itertools
import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np

from ..model import geometry, ray_world, render
from ..model.kernel import sigma_r
from . import calibration_scene

STAGES = ("near", "far")
# The renderer's settings that fix the absorbed light and its grid: a trial has to carry the prepared ones.
HELD_FIELDS = ("absorption", "dzeta_um", "h_g_um_thin", "h_g_um_thick", "h_g_switch_d_um", "pad_um", "end_cut",
               "cross_section_aspect", "ray_na", "ray_n_oil", "ray_n_rho", "ray_n_psi")
_BAND_ROWS = 128          # fine rows whose columns are held at once (a memory tile, no effect on the result)


@dataclass(frozen=True)
class TwinStack:
    """tau: (n_planes, H, W) float64, the pixel means of the transmittance (dimensionless), before the camera;
    ks: (n_planes,) int64 plane indices; left, top: the patch's corner (px of the full image); res0_um: the pixel
    pitch (um)."""

    tau: np.ndarray
    ks: np.ndarray
    left: int
    top: int
    res0_um: float


class BlurOutOfRange(ValueError):
    """A trial asks a prepared twin for a blur it was not prepared for (wave 2, amendment 1)."""


def _finite_positive(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v > 0.0


# [[KC2-TRIAL-01]] trial kernel of step 2
def trial_renderer(rcfg, sigma_r0_um, theta_um, gamma, s2cfg, stage):
    """rcfg (a RendererConfig) carrying a trial table: kernel_family = s2cfg.kernel_family, knots (0,) +
    s2cfg.knots_um with the values (sigma_r0_um,) + theta_um (um), sigma_r0_um, absorption = s2cfg.absorption;
    stage "near": kernel_continuation "tangent" (gamma ignored, may be None; D-265); "far": "linear" with slope
    gamma. ValueError: another stage; theta_um not of the knots' length or not finite and > 0; sigma_r0_um not
    finite and > 0; "far" with gamma None, not finite or < 0."""
    if stage not in STAGES:
        raise ValueError("stage must be one of %r, got %r" % (STAGES, stage))
    knots = tuple(float(x) for x in s2cfg.knots_um)
    theta = tuple(np.asarray(theta_um, dtype=float).reshape(-1).tolist())
    if len(theta) != len(knots):
        raise ValueError("theta_um must have %d values (one per knot %r), got %d" % (len(knots), knots, len(theta)))
    if not all(_finite_positive(t) for t in theta):
        raise ValueError("theta_um must be finite and > 0 (um), got %r" % (theta,))
    if not _finite_positive(sigma_r0_um):
        raise ValueError("sigma_r0_um must be finite and > 0 (um), got %r" % (sigma_r0_um,))
    s0 = float(sigma_r0_um)
    fields = dict(kernel_family=s2cfg.kernel_family, kernel_table_delta_um=(0.0,) + knots,
                  kernel_table_sigma_um=(s0,) + theta, sigma_r0_um=s0, absorption=s2cfg.absorption)
    # [[KC2-CONTINUE-01]] trial kernel beyond its last knot, per stage
    if stage == "near":
        fields["kernel_continuation"] = "tangent"
    else:
        if gamma is None:
            raise ValueError("the far stage needs a slope gamma, got None")
        try:
            g = float(gamma)
        except (TypeError, ValueError):
            raise ValueError("gamma must be a finite number >= 0, got %r" % (gamma,))
        if not (math.isfinite(g) and g >= 0.0):
            raise ValueError("gamma must be finite and >= 0 (um per um), got %r" % (gamma,))
        fields["kernel_continuation"] = "linear"
        fields["kernel_continuation_slope"] = g
    # [[/KC2-CONTINUE]]
    return dataclasses.replace(rcfg, **fields)
# [[/KC2-TRIAL]]


# [[KC2-TUBE-01]] geometry of a twin
def twin_tube(twin, z_ax_um, cfg, s2cfg):
    """The twin's geometry.Tube: centre (cx_um, cy_um, z_ax_um), radius d_um / 2, tilt phi_rad, heading
    theta_rad, cfg.renderer.cross_section_aspect, half-length s2cfg.tube_half_length_um, cfg.renderer.end_cut."""
    z = float(z_ax_um)
    if not math.isfinite(z):
        raise ValueError("z_ax_um must be finite (um), got %r" % (z_ax_um,))
    return geometry.Tube(c=(float(twin.cx_um), float(twin.cy_um), z), r=0.5 * float(twin.d_um),
                         phi=float(twin.phi_rad), theta=float(twin.theta_rad),
                         aspect=float(cfg.renderer.cross_section_aspect),
                         half_length=float(s2cfg.tube_half_length_um), end_cut=cfg.renderer.end_cut)
# [[/KC2-TUBE]]


# --------------------------------------------- where the narrow blurs are rendered ---

# [[KC2-BOX-01]] the part of the crop on which the narrowly blurred light is rendered
def render_box(twin, cfg, s2cfg) -> Tuple[int, int, int, int]:
    """(row0, row1, col0, col1), half-open, in the node's crop (calibration_scene.patch_bounds with
    cfg.calibration.patch_half_um): the pixels whose centres lie within +-s2cfg.box_half_near_um (set "near") or
    +-box_half_far_um ("far") of (cx_um, cy_um), cut to the crop. The light blurred by s2cfg.blur_sets_um[0] or less is
    rendered on these pixels only; the rest on the whole crop."""
    if twin.set not in STAGES:
        raise ValueError("twin.set must be one of %r, got %r" % (STAGES, twin.set))
    p = float(cfg.acquisition.res0_um)
    half = float(s2cfg.box_half_near_um if twin.set == "near" else s2cfg.box_half_far_um)
    left, top, width, height = calibration_scene.patch_bounds(twin.cx_um, twin.cy_um,
                                                              cfg.calibration.patch_half_um, p)
    b_left, b_top, b_width, b_height = calibration_scene.patch_bounds(twin.cx_um, twin.cy_um, half, p)
    return (max(b_top - top, 0), min(b_top + b_height - top, height),
            max(b_left - left, 0), min(b_left + b_width - left, width))
# [[/KC2-BOX]]


# ------------------------------------------------- frequencies and pixel means ---

# [[KC2-CUTOFF-01]] frequency beyond which a blur leaves less than render_tol
def _cutoff(sigma_um, tol):
    """F (1/um) with exp(-2 pi^2 sigma^2 F^2) = tol."""
    return math.sqrt(-math.log(tol) / (2.0 * math.pi ** 2)) / float(sigma_um)
# [[/KC2-CUTOFF]]


@dataclass(frozen=True, eq=False)
class _FrequencySet:
    """Some slabs' transforms on the frequencies f_y = m / L_y (|m| <= M_y) and f_x = m / L_x (0 <= m <= M_x), 1/um; those
    at f_x < 0 follow, the absorbed light being real. level: the blurs they are for, those above blur_sets_um[level - 1]
    (all for level 0) and up to blur_sets_um[level]; rows, cols: the crop's pixels they are added to; to_rows
    (n_rows, 2 M_y + 1) and to_cols (M_x + 1, n_cols), complex64: from these frequencies to the pixels' means; hat: slab
    j -> (2 M_y + 1, M_x + 1) complex64."""

    level: int
    rows: slice
    cols: slice
    fy: np.ndarray
    fx: np.ndarray
    to_rows: np.ndarray
    to_cols: np.ndarray
    hat: Dict[int, np.ndarray]

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self.fy, self.fx, self.to_rows, self.to_cols, *self.hat.values()))


# [[KC2-PIXMEAN-01]] from the frequencies back to the pixel means
def _frequency_to_pixel(f, length_um, centres_um, h, factor, one_sided):
    """(n, len(f)) complex128: (h / L) b(f) exp(2 pi i f X) at the pixel centres X (n,) (um from the transform's
    origin), with b(f) = sin(pi f F h) / (F sin(pi f h)) the mean of exp(2 pi i f (x - X)) over the F = factor fine
    samples x of a pixel (Block 4's pixel_integrate). one_sided: a frequency f > 0 stands for -f too and counts
    twice, the image being real."""
    mean = np.sinc(f * factor * h) / np.sinc(f * h)
    twice = np.where(one_sided & (f > 0), 2.0, 1.0)
    return (h / length_um) * (mean * twice)[None, :] * np.exp(2j * math.pi * centres_um[:, None] * f[None, :])


def _pixel_means(fset, total, rows, n_cols):
    """(n_rows, n_cols): the pixel means of `total`, a sum of transforms on fset's rows `rows`, first n_cols columns."""
    return (fset.to_rows[:, rows] @ total @ fset.to_cols[:n_cols]).real
# [[/KC2-PIXMEAN]]


# --------------------------------------------------------- one trial of a twin ---

# [[KC2-BLURSUM-01]] blurred light of a plane: the transforms weighed, cut and summed
def _blurs(zeta_um, z_ax_um, ks, dz_um, rcfg_trial):
    """(J, m) um: the blur of slab j in plane k, sigma_r(zeta_j + z_ax - k dz), the defocus being object minus plane."""
    return sigma_r(zeta_um[:, None] + z_ax_um - ks[None, :] * dz_um, rcfg_trial)


# Custom: no library blurs a stack whose every slab has a width of its own. Checked: scipy.ndimage and scipy.signal (one
# width per call); Block 4's render_transmittance does it, from the slabs themselves at every trial.
def _blurred_light(fset, slabs, sigma_um, tol):
    """The means of sum_j Delta A_j * G(sigma_j) over `slabs` in fset's pixels, from its transforms: each weighed by
    exp(-2 pi^2 sigma_j^2 |f|^2) where |f_y| and |f_x| are at most F(sigma_j) (_cutoff), since the weight is below tol
    beyond, and summed."""
    mid = fset.fy.size // 2
    cuts = [_cutoff(sigma_um[j], tol) for j in slabs]
    spans = [(min(int(c / fset.fy[mid + 1]), mid), min(int(c / fset.fx[1]) + 1, fset.fx.size)) for c in cuts]
    m, n = max(s[0] for s in spans), max(s[1] for s in spans)
    total = np.zeros((2 * m + 1, n), dtype=complex)
    for j, (b, a) in zip(slabs, spans):
        q = -2.0 * math.pi ** 2 * sigma_um[j] ** 2
        rows = slice(mid - b, mid + b + 1)
        weight = np.exp(q * fset.fy[rows] ** 2)[:, None] * np.exp(q * fset.fx[:a] ** 2)[None, :]
        total[m - b:m + b + 1, :a] += fset.hat[j][rows, :a] * weight
    return _pixel_means(fset, total, slice(mid - m, mid + m + 1), n)


def _transmittance(sets, blur_sets_um, sigma_um, tol, shape):
    """(H, W): tau = 1 - sum_j Delta A_j * G(sigma_j) of one plane on the crop; sigma_um (J,) the slabs' blurs there. Each
    slab is read from the sets for its blur: level m, the first with sigma_j <= blur_sets_um[m] (the last for a blur above
    it by a rounding error). A slab that no set of level 0 holds lies too far from the box for its blur to reach it."""
    level = np.minimum(np.searchsorted(blur_sets_um, sigma_um), len(blur_sets_um) - 1)
    tau = np.ones(shape)
    for fset in sets:
        slabs = [j for j in fset.hat if level[j] == fset.level]
        if slabs:
            tau[fset.rows, fset.cols] -= _blurred_light(fset, slabs, sigma_um, tol)
    return tau
# [[/KC2-BLURSUM]]


@dataclass(frozen=True, eq=False)
class PreparedTwin:
    """A twin ready for its trials, made by prepare_twin. key: (cell_id, node_id); left, top, width, height: the node's
    crop (px of the full image); res0_um: the pixel pitch; sigma_min_um, sigma_max_um: the blurs a trial may ask for
    (um); box: render_box, where the blurs up to blur_sets_um[0] are rendered."""

    key: Tuple[int, int]
    left: int
    top: int
    width: int
    height: int
    res0_um: float
    sigma_min_um: float
    sigma_max_um: float
    box: Tuple[int, int, int, int]
    dz_um: float
    tol: float
    zeta_um: np.ndarray                     # (J,) slab centres, from the axis
    held: Tuple                             # the values of HELD_FIELDS
    blur_sets_um: Tuple[float, ...]         # the largest blur read from the sets of each level
    sets: Tuple[_FrequencySet, ...]

    @property
    def nbytes(self):
        """Bytes of the arrays kept."""
        return self.zeta_um.nbytes + sum(s.nbytes for s in self.sets)

    def render(self, rcfg_trial, z_ax_um, ks) -> TwinStack:
        """The planes ks (m,) of the twin with its axis at z_ax_um (um) under rcfg_trial (trial_renderer on the scans'
        own renderer): a TwinStack of the whole crop, without the light blurred by blur_sets_um[0] or less outside the
        box. BlurOutOfRange (a ValueError): a blur outside [sigma_min_um, sigma_max_um]. Any other ValueError is a mistake
        of the caller: a renderer whose HELD_FIELDS are not the prepared ones; an axis depth that is not finite; ks that
        are not whole numbers."""
        planes = np.asarray(ks).reshape(-1)
        if not np.all(np.isfinite(planes)) or np.any(planes != np.rint(planes)):
            raise ValueError("ks must be plane indices (whole numbers), got %r" % (ks,))
        planes = planes.astype(np.int64)
        z = float(z_ax_um)
        if not math.isfinite(z):
            raise ValueError("z_ax_um must be finite (um), got %r" % (z_ax_um,))
        other = [name for name, value in zip(HELD_FIELDS, self.held) if getattr(rcfg_trial, name) != value]
        if other:
            raise ValueError("twin %r was prepared with another %s than the trial's" % (self.key, ", ".join(other)))
        sigma = _blurs(self.zeta_um, z, planes, self.dz_um, rcfg_trial)
        # 1e-9: a width of the table comes back from its square with its last digit changed
        if sigma.size and not (sigma.min() >= self.sigma_min_um * (1.0 - 1e-9)
                               and sigma.max() <= self.sigma_max_um * (1.0 + 1e-9)):
            raise BlurOutOfRange("twin %r: the trial asks for blurs of %.4g to %.4g um; prepared for %.4g to %.4g um"
                                 % (self.key, sigma.min(), sigma.max(), self.sigma_min_um, self.sigma_max_um))
        tau = np.empty((planes.size, self.height, self.width))
        for q in range(planes.size):
            tau[q] = _transmittance(self.sets, self.blur_sets_um, sigma[:, q], self.tol, tau.shape[1:])
        return TwinStack(tau=tau, ks=planes, left=self.left, top=self.top, res0_um=self.res0_um)


# ------------------------------------------------------------- the preparation ---

# [[KC2-WINDOW-01]] where a set of frequencies takes its light, the pixels it is added to, its period
@dataclass(frozen=True)
class _Axis:
    """One axis of a set of frequencies: [first, last), the fine samples whose light it transforms; pixels, those of the
    crop it is added to; f (1/um); waves (len(f), last - first), exp(-2 pi i f x) at these samples, x from the first; back
    (pixels, len(f)) complex64, from the frequencies to the pixels' means."""

    first: int
    last: int
    pixels: slice
    f: np.ndarray
    waves: np.ndarray
    back: np.ndarray


def _axis(first, last, i0, i1, away_um, f_max, fine, one_sided):
    """The _Axis of the light on the fine samples [first, last). It is added to the pixels of [i0, i1) within away_um of
    that light, on a period that keeps the light's periodic images away_um from these pixels. Frequencies up to f_max
    (1/um); one_sided: those >= 0 only. fine: (h, factor, pad_px), the fine grid's step (um), its samples to a pixel and
    the pixels it has before the crop's first."""
    h, factor, pad_px = fine
    away = int(math.ceil(away_um / h))
    i0 = max(i0, (first - away) // factor - pad_px)
    i1 = min(i1, (last - 1 + away) // factor + 1 - pad_px)
    p0, p1 = (i0 + pad_px) * factor, (i1 + pad_px) * factor                  # these pixels' samples, [p0, p1)
    length_um = (max(p1 - first, last - p0) + away) * h
    m = int(f_max * length_um)
    f = np.arange(0 if one_sided else -m, m + 1) / length_um
    centres_um = (np.arange(p0, p1, factor) + 0.5 * (factor - 1) - first) * h
    return _Axis(first=first, last=last, pixels=slice(i0, i1), f=f,
                 waves=np.exp(-2j * math.pi * f[:, None] * (h * np.arange(last - first))[None, :]),
                 back=_frequency_to_pixel(f, length_um, centres_um, h, factor, one_sided).astype(np.complex64))


def _window(light, near):
    """(first row, last row, first column, last column), half-open: the smallest rectangle of fine samples that holds the
    light of some slabs (slab j -> its pieces, as _absorbed_light gives them) inside the rectangle `near`, or None."""
    parts = [(max(r, near[0]), min(r + a.shape[0], near[1]), max(c, near[2]), min(c + a.shape[1], near[3]))
             for pieces in light.values() for r, c, a in pieces]
    parts = [q for q in parts if q[0] < q[1] and q[2] < q[3]]
    return (min(q[0] for q in parts), max(q[1] for q in parts), min(q[2] for q in parts), max(q[3] for q in parts)
            ) if parts else None
# [[/KC2-WINDOW]]


# [[KC2-SLABFT-01]] each slab's absorbed light, transformed on the sets of frequencies
def _absorbed_light(tube, mu, grid, rcfg, light_direction):
    """(zeta (J,) um, a generator of (j, pieces)): the slab centres, and for each slab its absorbed light Delta A_j on
    the grid as pieces (first row, first column, array). Slabs and light are Block 4's own (render._slabs), on the fine
    columns that meet the tube, held _BAND_ROWS rows at a time."""
    bands = []
    for r in range(0, grid.ny, _BAND_ROWS):
        z_lo, z_hi, inside = geometry.column_interval(grid.xs[None, :], grid.ys[r:r + _BAND_ROWS][:, None], tube)
        hit = np.flatnonzero(inside.any(axis=0))
        if hit.size:
            c = slice(int(hit[0]), int(hit[-1]) + 1)
            bands.append((r, c.start, z_lo[:, c].copy(), z_hi[:, c].copy(), inside[:, c].copy()))
    if not bands:
        raise ValueError("the twin's tube does not meet its crop")
    dzeta = float(rcfg.dzeta_um)
    zeta = geometry.slab_centres(min(float(z_lo[i].min()) for _r, _c, z_lo, _z, i in bands),
                                 max(float(z_hi[i].max()) for _r, _c, _z, z_hi, i in bands), dzeta)
    cone = ray_world.directions(rcfg.ray_n_rho, rcfg.ray_n_psi, rcfg.ray_na, rcfg.ray_n_oil)

    def slabs():
        for j in range(zeta.size):
            pieces = []
            for r, c, z_lo, z_hi, inside in bands:
                xs, ys = grid.xs[c:c + z_lo.shape[1]], grid.ys[r:r + z_lo.shape[0]]
                for _j, rs, cs, light in render._slabs(z_lo, z_hi, inside, zeta, dzeta, mu, light_direction,
                                                       rcfg.absorption, subset=(j,), hybrid=(tube, xs, ys) + cone):
                    pieces.append((r + rs.start, c + cs.start, light))
            yield j, pieces
    return zeta, slabs()


# Custom: no library function transforms an object in pieces at chosen frequencies. Checked: scipy.fft (all those of the
# array's own length), scipy.signal.zoom_fft (one axis of a whole array). These are the sums themselves, as two matrix
# products: the samples of a window and the frequencies of a wide set are few.
def _transform(y, x, pieces):
    """(len(y.f), len(x.f)) complex64: the sum of Delta A(x) exp(-2 pi i f . x) over the samples of the pieces that lie on
    the axes y and x, x (um) from the axes' first samples; None when no piece does."""
    total = None
    for r, c, light in pieces:
        r0, r1 = max(r, y.first), min(r + light.shape[0], y.last)
        c0, c1 = max(c, x.first), min(c + light.shape[1], x.last)
        if r0 < r1 and c0 < c1:
            part = y.waves[:, r0 - y.first:r1 - y.first] @ (light[r0 - r:r1 - r, c0 - c:c1 - c]
                                                            @ x.waves[:, c0 - x.first:c1 - x.first].T)
            total = part if total is None else total + part
    return None if total is None else total.astype(np.complex64)


def prepare_twin(twin, cfg, s2cfg, sigma_min_um) -> PreparedTwin:
    """Everything of a twin that no trial changes: Delta A_j, the light slab j absorbs (Block 4's, by s2cfg.absorption)
    on the fine grid on which Block 4 draws the whole crop and renderer.pad_um around it, for the tube of twin_tube with
    its axis at depth 0; and the transforms sum_x Delta A_j(x) exp(-2 pi i f . x), kept on sets of frequencies by the
    blurs they are for, with s_0 < ... < s_M = s2cfg.blur_sets_um:
      sigma_min_um to s_0        in windows, one for s2cfg.window_slabs consecutive slabs: their light within 6 s_0 of
                                 the box (render_box), added to the box's pixels within 6 s_0 of that light; frequencies
                                 up to F(sigma_min_um);
      s_(m-1) to s_m, m >= 1     all the light, added to every pixel of the crop; frequencies up to F(s_(m-1)).
    The period of a set keeps the periodic images of its light 6 s_0 (6 s_m) from the pixels it is added to. (F: _cutoff
    at s2cfg.render_tol. 6: renderer.fft_wrap_sigmas; light that many blurs away adds less than exp(-18) of its peak.)
    s_M is the widest blur a trial may ask for. cfg: the real scans' DiameterConfig; sigma_min_um: the narrowest blur a
    trial will ask for (um). ValueError: sigma_min_um outside (0, s_0) or not resolved by the fine grid (Block 4's rule,
    step <= sigma / 2); an absorption without slabs."""
    acq, rcfg = cfg.acquisition, dataclasses.replace(cfg.renderer, absorption=s2cfg.absorption)
    if rcfg.absorption not in render.ABSORPTIONS_RENDERED:
        raise ValueError("step2.absorption must be one of %r, got %r" % (render.ABSORPTIONS_RENDERED, rcfg.absorption))
    p, tol, wrap = float(acq.res0_um), float(s2cfg.render_tol), float(rcfg.fft_wrap_sigmas)
    s_min, bounds = float(sigma_min_um), tuple(float(s) for s in s2cfg.blur_sets_um)
    if not (math.isfinite(s_min) and 0.0 < s_min < bounds[0]):
        raise ValueError("sigma_min_um must lie in (0, %g) um, below blur_sets_um[0], got %r" % (bounds[0], sigma_min_um))
    tube, box = twin_tube(twin, 0.0, cfg, s2cfg), render_box(twin, cfg, s2cfg)
    left, top, width, height = calibration_scene.patch_bounds(twin.cx_um, twin.cy_um,
                                                              cfg.calibration.patch_half_um, p)
    factor, pad_px = render.fine_factor(tube.d, rcfg, p), int(math.ceil(rcfg.pad_um / p))
    grid, _crop = render.block_fine_grid(left, top, width, height, p, factor, pad_px)
    if s_min < 2.0 * grid.h:
        raise ValueError("the fine grid's step %g um does not resolve sigma_min_um = %g um: step <= sigma / 2 needed"
                         % (grid.h, s_min))

    def empty_set(level, samples, pixels, narrowest_um):
        """(set, y, x): a _FrequencySet that holds no slab yet, and its axes, for the light in the rectangle `samples` of
        the fine grid and the pixels of the rectangle `pixels` near it; narrowest_um: the narrowest blur it is for."""
        common = wrap * bounds[level], _cutoff(narrowest_um, tol), (grid.h, factor, pad_px)
        y = _axis(*samples[:2], *pixels[:2], *common, one_sided=False)
        x = _axis(*samples[2:], *pixels[2:], *common, one_sided=True)
        return _FrequencySet(level, y.pixels, x.pixels, y.f, x.f, y.back, x.back.T, {}), y, x
    wide = [empty_set(m, (0, grid.ny, 0, grid.nx), (0, height, 0, width), bounds[m - 1]) for m in range(1, len(bounds))]
    # the fine samples within 6 s_0 of the box: no other light of the narrowest blurs is seen there
    away = int(math.ceil(wrap * bounds[0] / grid.h))
    near = tuple((edge + pad_px) * factor + side * away for edge, side in zip(box, (-1, 1, -1, 1)))
    sets = []
    zeta, slabs = _absorbed_light(tube, float(twin.mu_per_um), grid, rcfg, acq.light_direction)
    for _group, members in itertools.groupby(slabs, key=lambda slab: slab[0] // int(s2cfg.window_slabs)):
        light = dict(members)                                       # slab j -> its absorbed light, in pieces
        samples = _window(light, near)
        window = [] if samples is None else [empty_set(0, samples, box, s_min)]
        sets += [fset for fset, _y, _x in window]
        for fset, y, x in window + wide:
            for j, pieces in light.items():
                hat = _transform(y, x, pieces)
                if hat is not None:
                    fset.hat[j] = hat
    return PreparedTwin(
        key=(int(twin.cell_id), int(twin.node_id)), left=int(left), top=int(top), width=int(width), height=int(height),
        res0_um=p, sigma_min_um=s_min, sigma_max_um=bounds[-1], box=box, dz_um=float(acq.dz_um), tol=tol, zeta_um=zeta,
        held=tuple(getattr(rcfg, name) for name in HELD_FIELDS), blur_sets_um=bounds,
        sets=tuple(sets + [fset for fset, _y, _x in wide]))
# [[/KC2-SLABFT]]


# [[KC2-RENDER-02]] a twin's transmittance in the scan's crop, for one trial
def render_twin(twin, z_ax_um, rcfg_trial, cfg, s2cfg, ks=None) -> TwinStack:
    """One trial of a twin from scratch: prepare_twin, with the absorption of rcfg_trial and the narrowest width of its
    table, then PreparedTwin.render at z_ax_um (um) in the planes ks (None: twin.ks). cfg: the real scans'
    DiameterConfig."""
    prepared = prepare_twin(twin, cfg, dataclasses.replace(s2cfg, absorption=rcfg_trial.absorption),
                            min(rcfg_trial.kernel_table_sigma_um))
    return prepared.render(rcfg_trial, z_ax_um, twin.ks if ks is None else ks)
# [[/KC2-RENDER]]
