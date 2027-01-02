"""The stages of step 2 -- Block 58 in specs/SPEC.md (section 5, "Step 2, wave 2"; D-292).

Plane weights, the near fit, the cells that stand out, the depths of the twins whose table is held, the far fit, and the
validation, in the order of the contract. Nothing is rendered here: every twin width comes from the pool passed in (Block
57's TwinPool, or a test's own object with evaluate(items, keep=True) and release(keys=None)). No file access.

    offset_noise          the noise SD of a core width at each offset j = |k - k*| of a stage
    stage_rows            a stage's observations and their weights, the cell's times the plane's
    near_stage            the knots (and, for the comparison, sigma_r(0)) with one axis depth per twin
    axis_depths           the axis depth of each twin under a held table
    far_stage             the slope alone, the knots and the depths held
    joint_covariance      the covariance of the knots and the slope, the slope following the knots and the depths
    cells_that_stand_out  step 1's test of the cells on a stage's residuals
    run_step2             all of it in order, with the refits and the validation

A number that comes out of a solver is rounded to _DIGITS decimals (1e-9 um) before the pool is asked for it, and is
reported as asked. The store of Block 57 finds an evaluation by the repr of its numbers, and the iterates of one
least-squares path repeat only to about 1e-15 when the run is resumed on another kind of processor (another BLAS
kernel): unrounded, a resumed run would find nothing of what it had made.

Choices SPEC.md leaves open are marked [implementer].
Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize_scalar

from ..config import RendererConfig
from ..model import kernel
from . import cell_outliers
from .calibration import cell_weights
from .step2_fit import _covariances, fit_shared_local
from .step2_pool import Item, Key, Trial
from .step2_twins import fit_planes


@dataclass(frozen=True)
class OffsetNoise:
    """s_omega_um2 (m,): the noise SD of a core width at offsets (m,) = |k - k*| of a stage; n_planes (m,): the planes read."""
    offsets: np.ndarray
    s_omega_um2: np.ndarray
    n_planes: np.ndarray


@dataclass(frozen=True)
class Rows:
    """The observations of a stage, in the order of the twins, then of their planes: twin (r,) index into the twins given;
    plane (r,) index into that twin's ks; offset (r,) = |k - k*|; omega_um2 (r,) the real widths; w (r,) the weights
    (cell weight x plane weight, 1/um^4); cell (r,) the cell ids."""
    twin: np.ndarray
    plane: np.ndarray
    offset: np.ndarray
    omega_um2: np.ndarray
    w: np.ndarray
    cell: np.ndarray


@dataclass(frozen=True)
class NearFit:
    """keys: the twins fitted. names: ("theta1", "theta2", "theta3"), with "sigma0" first when it is free; x (S,) their values
    (um); se_cluster, se_cell (S,) their SEs, clustered by twin and by cell; cov_cluster (S, S); at_bound (S,) bool; z_um (N,)
    the axis depths, z_at_bound (N,) bool; rows; omega_sim_um2 (r,) the twins' widths at the solution (NaN for a plane that had
    none at the fit's start, which the fit left out); cost; n_evaluations (calls of the pool); success; message; trial: the
    fitted table; influence_um (N, S): each twin's term of the knots' error, psi_i (amendment 1; 0 for an unknown at its bound)."""
    keys: Tuple[Key, ...]
    names: Tuple[str, ...]
    x: np.ndarray
    se_cluster: np.ndarray
    se_cell: np.ndarray
    cov_cluster: np.ndarray
    at_bound: np.ndarray
    z_um: np.ndarray
    z_at_bound: np.ndarray
    rows: Rows
    omega_sim_um2: np.ndarray
    cost: float
    n_evaluations: int
    success: bool
    message: str
    trial: Trial
    influence_um: np.ndarray


@dataclass(frozen=True)
class FarFit:
    """As NearFit for the slope alone: gamma, its two SEs with the knots and the depths held (the slope's whole uncertainty is
    Joint's), at_bound bool; trial: the table with the slope."""
    keys: Tuple[Key, ...]
    gamma: float
    se_cluster: float
    se_cell: float
    at_bound: bool
    rows: Rows
    omega_sim_um2: np.ndarray
    cost: float
    n_evaluations: int
    success: bool
    message: str
    trial: Trial


@dataclass(frozen=True)
class Joint:
    """The joint uncertainty of the knots and the slope (amendment 1). names: ("theta1", "theta2", "theta3", "gamma"); cov_cluster,
    cov_cell (4, 4) (um^2; um x um per um; (um per um)^2), clustered by twin and by cell, NaN rows and columns for an unknown at
    its bound; se_cluster, se_cell (4,) the roots of their diagonals; dgamma_dtheta (3,) (um per um, per um), how the fitted slope
    follows the knots (0 for a knot at its bound); n_twins, n_cells: (near, far), the twins and the cells of the two fits."""
    names: Tuple[str, ...]
    cov_cluster: np.ndarray
    cov_cell: np.ndarray
    se_cluster: np.ndarray
    se_cell: np.ndarray
    dgamma_dtheta: np.ndarray
    n_twins: Tuple[int, int]
    n_cells: Tuple[int, int]


@dataclass(frozen=True)
class Depth:
    """z_um: the axis depth of a twin under a held table; se_um; at_bound; n_planes used; chi2: the weighted sum at z_um."""
    z_um: float
    se_um: float
    at_bound: bool
    n_planes: int
    chi2: float


@dataclass(frozen=True)
class HeldOut:
    """A validation twin: its key, set, depth under each table, and per plane of twin.ks (n,) the twin's width under the fitted
    table, the start table, and (near planes only, else NaN) the table with sigma_r(0) free, continued with the fitted slope;
    entered (n,) bool, the planes that count (fit_planes of its stage)."""
    key: Key
    set: str
    depth: Dict[str, Depth]                       # "fitted", "start", "sigma0_free"
    omega_sim_um2: Dict[str, np.ndarray]          # the same keys
    entered: np.ndarray


@dataclass(frozen=True)
class Step2Result:
    """Everything run_step2 found. near_first, far_first: the fits before a cell was removed (None when none was); outliers:
    {"near": dict, "far": dict}, cell_outliers' records; noise: {"near": OffsetNoise, "far": OffsetNoise}; depths: the far
    training twins' under the near table; held_out: the validation twins; table: the calibrated kernel's fields of
    RendererConfig (kernel_family, kernel_table_delta_um, kernel_table_sigma_um, sigma_r0_um, kernel_continuation,
    kernel_continuation_slope). start: the start table with its slope (stage "far"); joint: the knots' and the slope's joint
    uncertainty."""
    start: Trial
    near: NearFit
    near_first: Optional[NearFit]
    near_sigma0_free: NearFit
    far: FarFit
    far_first: Optional[FarFit]
    depths: Dict[Key, Depth]
    noise: Dict[str, OffsetNoise]
    outliers: Dict[str, dict]
    held_out: Tuple[HeldOut, ...]
    table: dict
    joint: Joint


# ------------------------------------------------------ noise, weights ----

def _key(twin) -> Key:
    return int(twin.cell_id), int(twin.node_id)


def _offsets(twin):
    """(n,) int: |k - k*| of each plane of the twin."""
    return np.abs(np.asarray(twin.ks, dtype=np.int64) - int(twin.k_star))


# [[KC2-OFFNOISE-01]] noise SD of a core width at each offset
def offset_noise(twins: Sequence, readings: Sequence, s2cfg, which: str) -> OffsetNoise:
    """s_omega(j) of stage which ("near" | "far") from the twins' readings at the start table: the root of the mean, over the twins
    and their planes at offset j that enter the stage (step2_twins.fit_planes), of omega_sd_um2^2. An offset without a finite SD:
    ValueError naming it. [implementer] offsets lists the offsets at which some plane enters; a plane without a finite SD is left
    out of the mean and of n_planes."""
    use = [fit_planes(t, s2cfg, which) for t in twins]
    offset = np.concatenate([_offsets(t)[u] for t, u in zip(twins, use, strict=True)])
    var = np.concatenate([np.asarray(r.omega_sd_um2, dtype=np.float64)[u] ** 2 for r, u in zip(readings, use, strict=True)])
    found = np.isfinite(var)
    offsets = np.unique(offset)
    n = np.array([np.count_nonzero(found & (offset == j)) for j in offsets], dtype=np.int64)
    if not np.all(n > 0):
        raise ValueError("offset_noise: no finite SD of the core width at offset %s of the %s stage"
                         % (offsets[n == 0].tolist(), which))
    s = np.array([math.sqrt(np.mean(var[found & (offset == j)])) for j in offsets], dtype=np.float64)
    return OffsetNoise(offsets=offsets, s_omega_um2=s, n_planes=n)
# [[/KC2-OFFNOISE]]


# [[KC2-WEIGHTS-01]] observations of a stage and their weights
def _noise_at(noise, offset):
    """(m,) s_omega (um^2) at the offsets given; ValueError naming those it was not read at."""
    s = dict(zip(noise.offsets.tolist(), noise.s_omega_um2.tolist()))
    missing = sorted(set(offset.tolist()) - set(s))
    if missing:
        raise ValueError("the noise SD of the core width was not read at offset %s" % missing)
    return np.array([s[j] for j in offset.tolist()], dtype=np.float64)


def _plane_weights(noise, offset, s2cfg):
    """(m,) varpi(j) = 1 / s_omega(j)^2 (1/um^4) at the offsets given; 1 under weights "none"."""
    if s2cfg.weights == "none":
        return np.ones(offset.size)
    s = _noise_at(noise, offset)
    if not np.all(s > 0.0):
        raise ValueError("the noise SD of the core width is 0 at offset %s" % sorted(set(offset[~(s > 0.0)].tolist())))
    return 1.0 / s ** 2


def _rows(twins, planes, noise, s2cfg):
    """The observations in these planes, (n,) bool per twin, each with its plane's weight alone."""
    planes = [np.flatnonzero(p) for p in planes]
    twin = np.repeat(np.arange(len(planes), dtype=np.int64), [p.size for p in planes])
    offset = np.concatenate([_offsets(t)[p] for t, p in zip(twins, planes)])
    return Rows(twin=twin, plane=np.concatenate(planes).astype(np.int64), offset=offset,
                omega_um2=np.concatenate([np.asarray(t.omega_um2, dtype=np.float64)[p] for t, p in zip(twins, planes)]),
                w=_plane_weights(noise, offset, s2cfg), cell=np.array([int(t.cell_id) for t in twins], dtype=np.int64)[twin])


def stage_rows(twins: Sequence, noise: OffsetNoise, s2cfg, cfg, which: str) -> Rows:
    """The observations of stage which with their weights N/(C N_c) (calibration.cell_weights) x 1/s_omega(j)^2 (1 under weights
    "none"). [implementer] N and N_c count the twins with a plane in the stage, as step 1 counts the nodes its fit uses."""
    rows = _rows(twins, [fit_planes(t, s2cfg, which) for t in twins], noise, s2cfg)
    fitted = np.unique(rows.twin)
    by_twin = np.zeros(len(twins))
    by_twin[fitted] = cell_weights([int(twins[i].cell_id) for i in fitted], cfg)
    return dataclasses.replace(rows, w=by_twin[rows.twin] * rows.w)
# [[/KC2-WEIGHTS]]


# -------------------------------------------------- what the pool is asked ----

# [[KC2-ASK-01]] the twins' widths at the rows of a stage
_DIGITS = 9                                   # decimals of a solver's number (um; um per um) when it is asked and reported


def _rounded(x):
    """x (a number or an array) at the precision the pool is asked at; the module's docstring says why."""
    return np.round(np.asarray(x, dtype=np.float64), _DIGITS)


def _item(twin, trial, z_um, planes):
    """The evaluation of a twin, in Python's own numbers: the store's key is their repr."""
    return Item(key=_key(twin), trial=trial, z_ax_um=float(z_um), planes=tuple(bool(p) for p in planes))


def _widths_at(pool, twins, rows):
    """widths(trial, z_um (N,)) -> (r,): omega_sim (um^2) at the rows of a stage, from one call of the pool in which each twin
    that has rows is asked for the planes of its rows alone."""
    asked = []
    for i in np.unique(rows.twin):
        mine = np.flatnonzero(rows.twin == i)
        planes = np.zeros(len(twins[i].ks), dtype=bool)
        planes[rows.plane[mine]] = True
        asked.append((i, mine, planes))

    def widths(trial, z_um):
        readings = pool.evaluate([_item(twins[i], trial, z_um[i], planes) for i, _mine, planes in asked])
        out = np.full(rows.twin.size, np.nan)
        for (_i, mine, _planes), r in zip(asked, readings, strict=True):
            out[mine] = np.asarray(r.omega_um2, dtype=np.float64)[rows.plane[mine]]
        return out
    return widths
# [[/KC2-ASK]]


# [[KC2-CELLSE-01]] SEs of a stage clustered by cell
def _se_by_cell(fit, rows):
    """(S,) the SEs of a fit's shared unknowns with Block 56's sandwich, on the same Jacobian and residuals, summed over the
    cells instead of the twins (what fit_shared_local gives with cluster = rows.cell, without a second fit). [implementer] NaN
    with one cell: the scores of a minimum sum to 0, and so would the SE."""
    cell = rows.cell[fit.kept]
    if np.unique(cell).size < 2:
        return np.full(fit.shared.size, np.nan)
    cov, _ = _covariances(fit.jac, fit.residual[fit.kept], cell, fit.free, fit.shared.size)
    return np.sqrt(np.diag(cov))
# [[/KC2-CELLSE]]


# ------------------------------------------------------------ the stages ----

def _message(fit):
    """scipy's message of a fit, and the widths it did without: planes that had none at the start, which the fit leaves out, and
    widths lost on the way, for which Block 56 takes that plane's last one."""
    left_out, lost = int(np.count_nonzero(~fit.kept)), fit.n_nan_filled
    return fit.message + ("; %d planes without a width at the start left out" % left_out if left_out else "") \
        + ("; %d widths lost on the way" % lost if lost else "")


# [[KC2-NEARFIT-01]] near stage: the knots with one axis depth per twin
def _knot_box(sigma0_um, s2cfg):
    """(lo, hi), (M,) um: the bounds of the knots, sigma_r(0) of the start + knot_min_margin_um and knot_max_um."""
    M = len(s2cfg.knots_um)
    return np.full(M, float(sigma0_um) + float(s2cfg.knot_min_margin_um)), np.full(M, float(s2cfg.knot_max_um))


def near_stage(pool, twins: Sequence, rows: Rows, start: Trial, s2cfg, free_sigma0: bool = False,
               x0=None, z0=None) -> NearFit:
    """Block 56's fit_shared_local: shared (theta) or (sigma0, theta), one local depth per twin. Bounds: sigma_r(0) of the start +
    knot_min_margin_um <= theta_m <= knot_max_um; sigma0 in sigma0_bounds_um; |z_i - z_sub,i| <= z_ax_bound_um. Starts: the start table and
    z_sub, or x0 (S,) and z0 (N,). It stops at fit_ftol, fit_xtol. [implementer] A start outside its box is moved to the box's edge; sigma0
    takes the knots' step; the depths are fitted as offsets from z_sub, since scipy stops on a step relative to the norm of the unknowns."""
    M, b = len(s2cfg.knots_um), float(s2cfg.z_ax_bound_um)
    names = tuple("theta%d" % (m + 1) for m in range(M))
    lo, hi = _knot_box(start.sigma0_um, s2cfg)
    first = np.array(start.theta_um, dtype=np.float64)
    if free_sigma0:
        names = ("sigma0",) + names
        lo, hi = np.r_[s2cfg.sigma0_bounds_um[0], lo], np.r_[s2cfg.sigma0_bounds_um[1], hi]
        first = np.r_[start.sigma0_um, first]
    z_sub = np.array([t.z_sub_um for t in twins], dtype=np.float64)
    widths = _widths_at(pool, twins, rows)

    def table(shared):
        s = _rounded(shared).tolist()
        return Trial(stage="near", sigma0_um=s[0] if free_sigma0 else float(start.sigma0_um), theta_um=tuple(s[-M:]))

    def model(shared, local):
        return widths(table(shared), z_sub + _rounded(local[:, 0]))

    x0 = np.clip(first if x0 is None else np.asarray(x0, dtype=np.float64), lo, hi)
    u0 = np.clip(np.zeros(z_sub.size) if z0 is None else np.asarray(z0, dtype=np.float64) - z_sub, -b, b)
    fit = fit_shared_local(model, rows.omega_um2, rows.w, rows.twin, x0, (lo, hi), u0[:, None],
                           (np.full((z_sub.size, 1), -b), np.full((z_sub.size, 1), b)),
                           np.full(lo.size, float(s2cfg.diff_step_knot_um)), [float(s2cfg.diff_step_z_um)], int(s2cfg.max_nfev),
                           ftol=float(s2cfg.fit_ftol), xtol=float(s2cfg.fit_xtol))
    return NearFit(keys=tuple(_key(t) for t in twins), names=names, x=_rounded(fit.shared), se_cluster=fit.se_cluster,
                   se_cell=_se_by_cell(fit, rows), cov_cluster=fit.cov_cluster, at_bound=~fit.free[:lo.size],
                   z_um=z_sub + _rounded(fit.local[:, 0]), z_at_bound=~fit.free[lo.size:], rows=rows,
                   omega_sim_um2=np.where(fit.kept, model(fit.shared, fit.local), np.nan), cost=fit.cost, n_evaluations=fit.n_model_calls + 1,
                   success=fit.success, message=_message(fit), trial=table(fit.shared),
                   influence_um=_influence(fit, rows.twin, z_sub.size))
# [[/KC2-NEARFIT]]


# [[KC2-DEPTHS-01]] axis depth of a twin under a held table
def _grid_widths(pool, twins, trial, s2cfg, keep=True):
    """(u (G,), [(planes (n,) bool, sim (G, p)) per twin]): the depths of the grid, from z_sub (um), and the widths of each twin's
    planes |k - k*| <= near_planes at them (um^2), from one call of the pool."""
    u = float(s2cfg.z_ax_bound_um) * np.linspace(-1.0, 1.0, int(s2cfg.depth_grid_points))
    use = [fit_planes(t, s2cfg, "near") for t in twins]
    items = [_item(t, trial, t.z_sub_um + v, planes) for t, planes in zip(twins, use) if planes.any() for v in u]
    readings = iter(pool.evaluate(items, keep=keep) if items else [])
    return u, [(planes, np.array([np.asarray(next(readings).omega_um2, dtype=np.float64)[planes] for _ in u]) if planes.any()
                else np.empty((u.size, 0))) for planes in use]


def axis_depths(pool, twins: Sequence, trial: Trial, noise: OffsetNoise, s2cfg, keep: bool = True) -> Dict[Key, Depth]:
    """The axis depth of each twin with the table held, on its planes |k - k*| <= near_planes only: depth_grid_points depths evaluated in
    one call of the pool, a not-a-knot cubic spline in z per plane, the weighted sum minimised over z_sub +- z_ax_bound_um. SE: 1 / sqrt(sum of
    (d omega_sim / dz)^2 / s_omega^2). [implementer] The minimum is the lowest of the grid's own values and of one bounded search
    between each two neighbouring depths, sharpened by one Newton step on the sum's derivative: a minimiser sees a minimum to the
    square root of the rounding only (1e-9 um), too little for a resumed run to ask for the same depth again. A plane whose width
    is lost at any depth of the grid is left out; a twin without a plane left has NaN and n_planes 0."""
    u, widths = _grid_widths(pool, twins, trial, s2cfg, keep)
    out = {}
    for t, (planes, sim) in zip(twins, widths):
        whole = np.all(np.isfinite(sim), axis=0)
        if not whole.any():
            out[_key(t)] = Depth(z_um=math.nan, se_um=math.nan, at_bound=False, n_planes=0, chi2=math.nan)
            continue
        offset = _offsets(t)[planes][whole]
        real = np.asarray(t.omega_um2, dtype=np.float64)[planes][whole]
        w = _plane_weights(noise, offset, s2cfg)
        spline = CubicSpline(u, sim[:, whole], bc_type="not-a-knot")

        def chi2(v):
            return float(np.sum(w * (real - spline(v)) ** 2))

        found = [(chi2(v), float(v)) for v in u]
        for a, c in zip(u[:-1], u[1:]):
            r = minimize_scalar(chi2, bounds=(a, c), method="bounded", options=dict(xatol=10.0 ** -_DIGITS))
            found.append((float(r.fun), float(r.x)))
        best = min(found)[1]
        at_bound = bool(abs(best) == u[-1])
        if not at_bound:
            gap, d1, d2 = spline(best) - real, spline(best, 1), spline(best, 2)
            curvature = float(np.sum(w * (d1 ** 2 + gap * d2)))
            best = float(np.clip(best - np.sum(w * gap * d1) / curvature, u[0], u[-1])) if curvature > 0.0 else best
        information = float(np.sum((spline(best, 1) / _noise_at(noise, offset)) ** 2))
        out[_key(t)] = Depth(z_um=float(t.z_sub_um + _rounded(best)), se_um=1.0 / math.sqrt(information) if information > 0.0 else math.inf,
                             at_bound=at_bound, n_planes=int(whole.sum()), chi2=chi2(best))
    return out
# [[/KC2-DEPTHS]]


# [[KC2-FARFIT-01]] far stage: the slope alone
def far_stage(pool, twins: Sequence, rows: Rows, near: Trial, depths: Dict[Key, Depth], gamma0: float, s2cfg) -> FarFit:
    """Block 56's fit_shared_local with the one shared unknown gamma in [0, gamma_max], the knots and the depths held; it stops at
    fit_ftol, fit_xtol. [implementer] A start outside the box is moved to its edge."""
    z = np.array([depths[_key(t)].z_um for t in twins], dtype=np.float64)
    widths = _widths_at(pool, twins, rows)

    def table(shared):
        return dataclasses.replace(near, stage="far", gamma=float(_rounded(shared[0])))

    def model(shared, _local):
        return widths(table(shared), z)

    top = float(s2cfg.gamma_max)
    fit = fit_shared_local(model, rows.omega_um2, rows.w, rows.twin, [min(max(float(gamma0), 0.0), top)], ([0.0], [top]),
                           diff_step_shared=[float(s2cfg.diff_step_gamma)], max_nfev=int(s2cfg.max_nfev),
                           ftol=float(s2cfg.fit_ftol), xtol=float(s2cfg.fit_xtol))
    return FarFit(keys=tuple(_key(t) for t in twins), gamma=table(fit.shared).gamma, se_cluster=float(fit.se_cluster[0]),
                  se_cell=float(_se_by_cell(fit, rows)[0]), at_bound=not bool(fit.free[0]), rows=rows,
                  omega_sim_um2=np.where(fit.kept, model(fit.shared, None), np.nan), cost=fit.cost, n_evaluations=fit.n_model_calls + 1,
                  success=fit.success, message=_message(fit), trial=table(fit.shared))
# [[/KC2-FARFIT]]


# ------------------------------------------- the knots and the slope together ----

# [[KC2-JOINT-01]] joint covariance of the knots and the slope
def _summed(twin, values, n_twins):
    """(n_twins, ...): the values (q, ...) added over the rows of each twin."""
    out = np.zeros((n_twins,) + values.shape[1:])
    np.add.at(out, twin, values)
    return out


def _influence(fit, twin, n_twins):
    """(n_twins, S): each twin's term of the error of a fit's shared unknowns, psi_i = -[(J'J)^-1 J_i' r_i]_shared, J and r the
    Jacobian and the weighted residuals at the solution over the free unknowns, the twins' own included; 0 for an unknown at
    its bound. Its squares summed over the twins are Block 56's cov_cluster."""
    moves = fit.free & np.any(fit.jac != 0.0, axis=0)
    J = fit.jac[:, moves]
    scores = _summed(twin[fit.kept], J * fit.residual[fit.kept][:, None], n_twins)
    psi = np.zeros((n_twins, fit.jac.shape[1]))
    try:
        psi[:, moves] = -np.linalg.solve(J.T @ J, scores.T).T
    except np.linalg.LinAlgError:
        psi[:, moves] = np.nan
    return psi[:, :fit.shared.size]


def _around(pool, twins, rows, table, x, box, steps, z_um, s2cfg):
    """(r (q,), J (q, S), J_z (q,)): the weighted residuals of these rows at the solution (x (S,), z_um (N,)) and their derivatives in
    each x and in the row's own twin's depth. They are those Block 56 makes: its fit, started there and allowed no step, asks
    for the point itself and for its probe points. A row without a width there is 0 in all three."""
    b = float(s2cfg.z_ax_bound_um)
    z_sub = np.array([t.z_sub_um for t in twins], dtype=np.float64)
    widths = _widths_at(pool, twins, rows)
    fit = fit_shared_local(lambda shared, local: widths(table(_rounded(shared).tolist()), z_sub + _rounded(local[:, 0])),
                           rows.omega_um2, rows.w, rows.twin, np.clip(x, *box), box, np.clip(z_um - z_sub, -b, b)[:, None],
                           (np.full((z_sub.size, 1), -b), np.full((z_sub.size, 1), b)), steps, [float(s2cfg.diff_step_z_um)], 1)
    J = np.zeros((rows.w.size, fit.jac.shape[1]))
    J[fit.kept] = fit.jac
    S = fit.shared.size
    return np.where(fit.kept, fit.residual, 0.0), J[:, :S], J[np.arange(rows.w.size), S + rows.twin]


def _depth_response(pool, twins, near, depths, noise, box, steps, s2cfg):
    """(e (N,), A (N, M)): how the depth of each far twin moves, dz_i = -(e_i + A_i dtheta), on the near planes that gave it under the
    near table: e_i = b_i K_i' q_i (0 at a depth that is a minimum), A_i = b_i K_i' K_i^theta, b_i = 1 / (K_i' K_i), 0 for a depth at
    its bound. A plane whose width was lost at some depth of the grid did not give the depth: the grid, which the store holds,
    says which."""
    held = [depths[_key(t)] for t in twins]
    planes = [fit_planes(t, s2cfg, "near") for t in twins]
    short = [i for i, d in enumerate(held) if d.n_planes < np.count_nonzero(planes[i])]
    if short:
        for i, (_use, sim) in zip(short, _grid_widths(pool, [twins[i] for i in short], near.trial, s2cfg)[1]):
            planes[i][np.flatnonzero(planes[i])] = np.all(np.isfinite(sim), axis=0)
    rows = _rows(twins, planes, noise["near"], s2cfg)
    q, K_theta, K = _around(pool, twins, rows, lambda s: Trial("near", near.trial.sigma0_um, tuple(s)), near.x, box, steps,
                            np.array([d.z_um for d in held]), s2cfg)
    information = _summed(rows.twin, K ** 2, len(twins))
    moves = (information > 0.0) & ~np.array([d.at_bound for d in held])
    b = np.where(moves, 1.0 / np.where(moves, information, 1.0), 0.0)
    return b * _summed(rows.twin, K * q, len(twins)), b[:, None] * _summed(rows.twin, K[:, None] * K_theta, len(twins))


def joint_covariance(pool, far_twins: Sequence, near: NearFit, far: FarFit, depths: Dict[Key, Depth], noise: Dict[str, OffsetNoise],
                     s2cfg) -> Joint:
    """The covariance of (theta, gamma) by twin and by cell (SPEC Block 58, amendment 1). far_twins: those of far.keys, in order.

    First order, every error a sum of one term per twin. The knots': psi_i of the near fit (near.influence_um). The slope's:
    sum_i phi_i + D dtheta, from the far planes' residuals r and their derivatives in gamma, theta and the depths, which move
    themselves (_depth_response): D = -b_gamma sum_i J_i^gamma' (J_i^theta - J_i^z A_i), phi_i = -b_gamma J_i^gamma' (r_i - J_i^z e_i),
    b_gamma = 1 / |J^gamma|^2. The terms of a cluster, (psi, phi + D psi), are added, then squared. [implementer] A stage with one
    cell has no SE by cell: NaN for the knots when it is the near one, for the slope when it is either."""
    if tuple(_key(t) for t in far_twins) != far.keys:
        raise ValueError("joint_covariance: far_twins must be the far fit's, in its order")
    N, M, sigma0 = len(far_twins), near.x.size, near.trial.sigma0_um
    (lo, hi), steps = _knot_box(sigma0, s2cfg), np.full(near.x.size, float(s2cfg.diff_step_knot_um))
    e, A = _depth_response(pool, far_twins, near, depths, noise, (lo, hi), steps, s2cfg)

    fitted = np.isfinite(far.omega_sim_um2)                      # the planes the slope was fitted on
    rows = Rows(*(getattr(far.rows, f.name)[fitted] for f in dataclasses.fields(Rows)))
    r, J, J_z = _around(pool, far_twins, rows, lambda s: Trial("far", sigma0, tuple(s[:M]), s[M]), np.r_[near.x, far.gamma],
                        (np.r_[lo, 0.0], np.r_[hi, float(s2cfg.gamma_max)]), np.r_[steps, float(s2cfg.diff_step_gamma)],
                        np.array([depths[key].z_um for key in far.keys]), s2cfg)
    J_theta, J_gamma = J[:, :M], J[:, M]
    total = float(np.sum(J_gamma ** 2))
    b_gamma = 0.0 if far.at_bound or not total > 0.0 else 1.0 / total
    fixed = np.r_[near.at_bound, b_gamma == 0.0]                 # the unknowns that do not move
    D = -b_gamma * (J_gamma @ (J_theta - J_z[:, None] * A[rows.twin]))
    D = np.where(fixed[:M] | fixed[M], 0.0, D)
    phi = -b_gamma * _summed(rows.twin, J_gamma * (r - J_z * e[rows.twin]), N)

    terms = np.r_[np.c_[near.influence_um, near.influence_um @ D], np.c_[np.zeros((N, M)), phi]]
    near_cell, far_cell = (np.array([cell for cell, _node in fit.keys]) for fit in (near, far))
    cell, n_cells = np.r_[near_cell, far_cell], (np.unique(near_cell).size, np.unique(far_cell).size)
    lone = np.r_[np.full(M, n_cells[0] < 2), min(n_cells) < 2]

    def covariance(clusters, unknown):
        cov = clusters.T @ clusters
        cov[unknown], cov[:, unknown] = np.nan, np.nan
        return cov, np.sqrt(np.diag(cov))

    by_twin, se_twin = covariance(terms, fixed)
    by_cell, se_cell = covariance(np.array([terms[cell == c].sum(axis=0) for c in np.unique(cell)]), fixed | lone)
    return Joint(names=near.names + ("gamma",), cov_cluster=by_twin, cov_cell=by_cell, se_cluster=se_twin, se_cell=se_cell,
                 dgamma_dtheta=D, n_twins=(len(near.keys), N), n_cells=n_cells)
# [[/KC2-JOINT]]


# [[KC2-CELLTEST-01]] cells that stand out after a stage
def cells_that_stand_out(twins: Sequence, rows: Rows, omega_sim_um2, cfg, which: str) -> dict:
    """cell_outliers.cell_outliers on the points (set which, node, cell, residual sqrt(omega) - sqrt(omega_sim) in um): the record of that
    set, with "removed". A twin is one node whatever its id: two cells may share a node id."""
    with np.errstate(invalid="ignore"):
        residual = np.sqrt(rows.omega_um2) - np.sqrt(np.asarray(omega_sim_um2, dtype=np.float64))
    points = [dict(set=which, node=_key(twins[i])[1], node_id=int(i), cell=int(c), used=True, residual_um=float(e))
              for i, c, e in zip(rows.twin, rows.cell, residual, strict=True)]
    return cell_outliers.cell_outliers(dict(points=points), cfg)[which]
# [[/KC2-CELLTEST]]


# [[KC2-HELDOUT-01]] validation twins under each table
def _held_out(pool, twins, depth_tables, width_tables, noise, s2cfg):
    """One HeldOut per twin. depth_tables: {name: Trial}; width_tables: {name: (Trial, stages)}. Each table's depth of each twin
    (axis_depths, on the near planes), then the twin's widths under that name's width table at that depth, on the planes of
    those stages."""
    depth = {name: axis_depths(pool, twins, trial, noise, s2cfg) for name, trial in depth_tables.items()}
    asked = []
    for t in twins:
        for name, (trial, stages) in width_tables.items():
            z = depth[name][_key(t)].z_um
            if math.isfinite(z):
                asked.append(((_key(t), name), _item(t, trial, z, np.any([fit_planes(t, s2cfg, s) for s in stages], axis=0))))
    readings = pool.evaluate([item for _, item in asked]) if asked else []
    width = {at: np.array(r.omega_um2, dtype=np.float64) for (at, _), r in zip(asked, readings, strict=True)}
    return [HeldOut(key=_key(t), set=t.set, depth={name: depth[name][_key(t)] for name in depth_tables},
                    omega_sim_um2={name: width.get((_key(t), name), np.full(len(t.ks), np.nan)) for name in width_tables},
                    entered=fit_planes(t, s2cfg, t.set)) for t in twins]
# [[/KC2-HELDOUT]]


# --------------------------------------------------------------- the run ----

def _cells(twins):
    return len({int(t.cell_id) for t in twins})


def _pairs(names, values, errors):
    return ", ".join("%s %.4f +- %.4f" % p for p in zip(names, values, errors))


def _test_words(record, which):
    """The line of a stage's test of the cells, as step 1 logs its own."""
    head = "cells that stand out (D-120.3): %s stage, %d cells" % (which, record["n_cells"])
    if record["applied"]:
        return "%s, p < %.3g / %d: %s" % (head, record["alpha"], record["n_cells"],
                                          "removed %s" % record["removed"] if record["removed"] else "none removed")
    return "%s: not applied (%s)" % (head, "fewer than %d cells" % record["min_cells"]
                                     if record["n_cells"] < record["min_cells"] else "removal switched off")


# [[KC2-STARTTAB-01]] start table at the knots of step 2
def _start_table(start, s2cfg):
    """The start table with its slope: theta_m = sigma_r(knots_um[m]) on step 1's table as step 1 wrote it, linear in |delta|
    between its own knots and continued with its slope."""
    s0, gamma = float(start["sigma_r0_um"]), float(start["gamma"])
    step1 = dataclasses.replace(RendererConfig(), kernel_family="gaussian_table", sigma_r0_um=s0,
                                kernel_table_delta_um=tuple(start["kernel_table_delta_um"]),
                                kernel_table_sigma_um=tuple(start["kernel_table_sigma_um"]),
                                kernel_continuation="linear", kernel_continuation_slope=gamma)
    theta = kernel.sigma_r(np.asarray(s2cfg.knots_um, dtype=np.float64), step1)
    return Trial(stage="far", sigma0_um=s0, theta_um=tuple(theta.tolist()), gamma=gamma)
# [[/KC2-STARTTAB]]


# [[KC2-ORDER-01]] order of step 2
def _with_planes(twins, s2cfg, stages, log):
    """The twins that have a plane to fit in every stage named. [implementer] One without cannot be fitted: it is left out and
    named in the log, as step 1 drops a node with too few planes."""
    kept, lost = [], []
    for t in twins:
        (kept if all(fit_planes(t, s2cfg, which).any() for which in stages) else lost).append(t)
    if lost:
        log("left out, no usable plane for the %s stage: cell, node %s" % (stages[-1], [_key(t) for t in lost]))
    return kept


def _fit_and_test(twins, fit, cfg, which, log):
    """A stage's fit, the test of its cells, and the one refit without those removed, from the first solution: (the twins left,
    the fit that stands, the first fit or None, the test's record). fit(twins, before, kept): before is the first fit and
    kept the positions in it of the twins left, or both None."""
    result = fit(twins, None, None)
    record = cells_that_stand_out(twins, result.rows, result.omega_sim_um2, cfg, which)
    log(_test_words(record, which))
    if not record["removed"]:
        return twins, result, None, record
    kept = [i for i, t in enumerate(twins) if int(t.cell_id) not in record["removed"]]
    left = [twins[i] for i in kept]
    return left, fit(left, result, kept), result, record


def run_step2(pool, twins: Sequence, start: dict, cfg, s2cfg, log: Callable[[str], None] = print) -> Step2Result:
    """The whole of step 2 in the contract's order. twins: Block 53's with their roles set; start: step2_io.load_start's dict; cfg: a
    DiameterConfig, for its calibration section (cell weights, the cells' test). ValueError: a set without a training twin that
    can be fitted."""
    def of(which, role):
        return [t for t in twins if t.set == which and t.role == role]

    first = _start_table(start, s2cfg)
    near_start = dataclasses.replace(first, stage="near", gamma=None)
    near_twins = _with_planes(of("near", "train"), s2cfg, ("near",), log)
    far_twins = _with_planes(of("far", "train"), s2cfg, ("near", "far"), log)   # a far twin's depth is read on its near planes
    if not near_twins or not far_twins:
        raise ValueError("step 2 needs training twins with usable planes in both sets: near %d, far %d"
                         % (len(near_twins), len(far_twins)))
    near_keys, far_keys = [_key(t) for t in near_twins], [_key(t) for t in far_twins]
    noise, outliers = {}, {}

    def words(fit, values, what):
        return "%s, %d twins of %d cells, %d planes: %s (SE by twin; by cell %s); cost %.1f; %d evaluations; %s" % (
            what, len(fit.keys), len({c for c, _ in fit.keys}), fit.rows.w.size, values,
            ", ".join("%.4f" % s for s in np.atleast_1d(fit.se_cell)), fit.cost, fit.n_evaluations, fit.message)

    # (1) plane weights, near; (2) near stage; (3) its cells' test and refit
    log("step 2 starts from sigma_r(0) %.4f um, theta %s um, gamma %.3f" % (first.sigma0_um, np.round(first.theta_um, 4).tolist(), first.gamma))
    readings = pool.evaluate([_item(t, near_start, t.z_sub_um, fit_planes(t, s2cfg, "near")) for t in near_twins])
    noise["near"] = offset_noise(near_twins, readings, s2cfg, "near")

    def fit_near(some, before, kept):
        fit = near_stage(pool, some, stage_rows(some, noise["near"], s2cfg, cfg, "near"), near_start, s2cfg,
                         x0=None if before is None else before.x, z0=None if before is None else before.z_um[kept])
        log(words(fit, _pairs(fit.names, fit.x, fit.se_cluster), "near stage"))
        return fit

    near_twins, near, near_first, outliers["near"] = _fit_and_test(near_twins, fit_near, cfg, "near", log)
    # (4) the same with sigma_r(0) free, from (3)'s solution [implementer], so that its cost cannot be the higher one
    near_free = near_stage(pool, near_twins, near.rows, near_start, s2cfg, free_sigma0=True,
                           x0=np.r_[near.trial.sigma0_um, near.x], z0=near.z_um)
    log(words(near_free, _pairs(near_free.names, near_free.x, near_free.se_cluster), "near stage with sigma_r(0) free"))
    pool.release(near_keys)
    # (5) depths of the far training twins under (3)'s table
    depths = axis_depths(pool, far_twins, near.trial, noise["near"], s2cfg)
    lost = [_key(t) for t in far_twins if not depths[_key(t)].n_planes]
    if lost:
        log("left out of the far stage, no depth under the near table: cell, node %s" % lost)
        far_twins = [t for t in far_twins if _key(t) not in lost]
        if not far_twins:
            raise ValueError("no far training twin has a depth under the near table: the slope cannot be fitted")
    # (6) plane weights, far, at the start table and the depths of (5); (7) far stage; (8) its cells' test and refit
    readings = pool.evaluate([_item(t, first, depths[_key(t)].z_um, fit_planes(t, s2cfg, "far")) for t in far_twins])
    noise["far"] = offset_noise(far_twins, readings, s2cfg, "far")

    def fit_far(some, before, kept):
        fit = far_stage(pool, some, stage_rows(some, noise["far"], s2cfg, cfg, "far"), near.trial, depths,
                        first.gamma if before is None else before.gamma, s2cfg)
        log(words(fit, _pairs(("gamma",), (fit.gamma,), (fit.se_cluster,)), "far stage"))
        return fit

    far_twins, far, far_first, outliers["far"] = _fit_and_test(far_twins, fit_far, cfg, "far", log)
    # (8b) the joint covariance of the knots and the slope, while the far twins are prepared
    joint = joint_covariance(pool, far_twins, near, far, depths, noise, s2cfg)
    log("the knots and the slope together: %s (SE by twin; by cell %s); the slope moves by %s um per um for each um of a knot" % (
        _pairs(joint.names, np.r_[near.x, far.gamma], joint.se_cluster), ", ".join("%.4f" % s for s in joint.se_cell),
        ", ".join("%.3f" % d for d in joint.dgamma_dtheta)))
    pool.release(far_keys)
    # (9) validation, one set at a time, so that the prepared twins of the first are freed before the second's are made. The table with
    # sigma_r(0) free has no slope of its own: on the near planes it goes on with the fitted one, as the final table does
    free_table = dataclasses.replace(near_free.trial, stage="far", gamma=far.gamma)
    held_out = []
    for which in ("near", "far"):
        some = of(which, "validation")
        if some:
            held_out += _held_out(pool, some, {"fitted": near.trial, "start": near_start, "sigma0_free": near_free.trial},
                                  {"fitted": (far.trial, ("near", "far")), "start": (first, ("near", "far")),
                                   "sigma0_free": (free_table, ("near",))}, noise["near"], s2cfg)
            pool.release([_key(t) for t in some])
        log("validation, %s set: %d twins of %d cells" % (which, len(some), _cells(some)))
    table = dict(kernel_family=s2cfg.kernel_family,
                 kernel_table_delta_um=(0.0,) + tuple(float(d) for d in s2cfg.knots_um),
                 kernel_table_sigma_um=(far.trial.sigma0_um,) + far.trial.theta_um, sigma_r0_um=far.trial.sigma0_um,
                 kernel_continuation="linear", kernel_continuation_slope=far.gamma)
    return Step2Result(start=first, near=near, near_first=near_first, near_sigma0_free=near_free, far=far, far_first=far_first,
                       depths=depths, noise=noise, outliers=outliers, held_out=tuple(held_out), table=table, joint=joint)
# [[/KC2-ORDER]]
