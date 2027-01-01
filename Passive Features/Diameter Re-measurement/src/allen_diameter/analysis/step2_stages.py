"""The stages of step 2 -- Block 58 in specs/SPEC.md (section 5, "Step 2, wave 2"; D-292). Stub: the contract.

Plane weights, the near fit, the cells that stand out, the depths of the twins whose table is held, the far fit, and the
validation, in the order of the contract. Nothing is rendered here: every twin width comes from the pool passed in (Block
57's TwinPool, or a test's own object with evaluate(items, keep=True) and release(keys=None)). No file access.

Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np

from .step2_pool import Key, Trial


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
    the axis depths, z_at_bound (N,) bool; rows; omega_sim_um2 (r,) the twins' widths at the solution; cost; n_evaluations
    (calls of the pool); success; message; trial: the fitted table."""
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


@dataclass(frozen=True)
class FarFit:
    """As NearFit for the slope alone: gamma, its two SEs, at_bound bool; trial: the table with the slope."""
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
    table, the start table, and (near planes only, else NaN) the table with sigma_r(0) free; entered (n,) bool, the planes that
    count (fit_planes of its stage)."""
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
    kernel_continuation_slope)."""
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


def offset_noise(twins: Sequence, readings: Sequence, s2cfg, which: str) -> OffsetNoise:
    """s_omega(j) of stage which ("near" | "far") from the twins' readings at the start table: the root of the mean, over the twins
    and their planes at offset j that enter the stage (step2_twins.fit_planes), of omega_sd_um2^2. An offset without a finite SD:
    ValueError naming it."""
    raise NotImplementedError


def stage_rows(twins: Sequence, noise: OffsetNoise, s2cfg, cfg, which: str) -> Rows:
    """The observations of stage which with their weights N/(C N_c) (calibration.cell_weights) x 1/s_omega(j)^2 (1 under weights
    "none")."""
    raise NotImplementedError


def near_stage(pool, twins: Sequence, rows: Rows, start: Trial, s2cfg, free_sigma0: bool = False,
               x0=None, z0=None) -> NearFit:
    """Block 56's fit_shared_local: shared (theta) or (sigma0, theta), one local depth per twin. Bounds: sigma_r(0) of the start +
    knot_min_margin_um <= theta_m <= knot_max_um; sigma0 in sigma0_bounds_um; |z_i - z_sub,i| <= z_ax_bound_um. Starts: the start table and
    z_sub, or x0 (S,) and z0 (N,)."""
    raise NotImplementedError


def axis_depths(pool, twins: Sequence, trial: Trial, noise: OffsetNoise, s2cfg, keep: bool = True) -> Dict[Key, Depth]:
    """The axis depth of each twin with the table held, on its planes |k - k*| <= near_planes only: depth_grid_points depths evaluated in
    one call of the pool, a not-a-knot cubic spline in z per plane, the weighted sum minimised over z_sub +- z_ax_bound_um. SE: 1 / sqrt(sum of
    (d omega_sim / dz)^2 / s_omega^2)."""
    raise NotImplementedError


def far_stage(pool, twins: Sequence, rows: Rows, near: Trial, depths: Dict[Key, Depth], gamma0: float, s2cfg) -> FarFit:
    """Block 56's fit_shared_local with the one shared unknown gamma in [0, gamma_max], the knots and the depths held."""
    raise NotImplementedError


def cells_that_stand_out(twins: Sequence, rows: Rows, omega_sim_um2, cfg, which: str) -> dict:
    """cell_outliers.cell_outliers on the points (set which, node, cell, residual sqrt(omega) - sqrt(omega_sim) in um): the record of that
    set, with "removed"."""
    raise NotImplementedError


def run_step2(pool, twins: Sequence, start: dict, cfg, s2cfg, log: Callable[[str], None] = print) -> Step2Result:
    """The whole of step 2 in the contract's order. twins: Block 53's with their roles set; start: step2_io.load_start's dict; cfg: a
    DiameterConfig, for its calibration section (cell weights, the cells' test)."""
    raise NotImplementedError
