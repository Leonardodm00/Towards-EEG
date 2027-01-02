"""Configuration of the diameter pipeline -- Block 1 in specs/SPEC.md.

Every parameter of the pipeline lives here, in frozen dataclasses, with a
``# source:`` comment naming the decision, document or status behind its
default (decision D-021). Nothing in model/ or analysis/ reads a number that
is not passed in from one of these objects.

Provenance tags used in the ``# source:`` comments:
    D-nnn            a decision in TEEG_decisions_and_ideas_log.md (binding)
    D1..D7           a local decision of docs/handoff_diameter_remeasurement.md
    handoff          docs/handoff_diameter_remeasurement.md (design handoff)
    impl-handoff     docs/TEEG_diameter_implementation_handoff_2026-10-06.md
    procedure s.n    docs/TEEG_diameter_bias_table_procedure_2026-10-04.md
    mathematics s.n  docs/TEEG_diameter_bias_table_mathematics_2026-10-04.md
    notes s.n        docs/TEEG_diameter_optics_notes.md
    PROVISIONAL      the assistant's value, confirmed only as a default
    NOT VERIFIED     a fact nobody has checked yet (impl-handoff, Known gaps)

The configuration C of a bias table (procedure s.3.3) is the pair
(estimator settings, simulator settings). ``estimator_signature()`` is the
part a real-node fit must share with the table it is corrected with; the
correction code refuses a table whose estimator signature differs from the
fit's (procedure s.3.11). ``full_signature()`` adds the simulator settings
and is stored next to the table.

Units: lengths in um, angles in degrees in this file (converted to radians by
the code that uses them), grey levels for intensities, mu in 1/um. The depth
axis z is in stage units (procedure s.1, Conventions).

Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from dataclasses import dataclass, field, fields
from typing import Any, Dict, Optional, Tuple

# ----------------------------------------------------------------- choices --
# Named alternatives. The first entry of each tuple is the deliverable
# default; every other entry is a labelled comparison (project-decision-log
# skill: "a default is a decision").
# [[CFG-CHOICES-01]] names the configuration accepts for each choice of model
MU_MODES = ("per_node", "shared_branch", "shared_cell")        # D-023 / D-019 (a)
BBAR_REGIONS = ("block_masked", "block", "plane_downsampled")  # D-023 / D-018 (a)
FOCUS_BG_RULES = ("profile_ends_median", "same_as_bbar")       # D-023 / D-018 (c)
BACKGROUND_SUPPORTS = ("stripe", "square")                      # D-101.3 (Block 10.S) / D-078.1 (10.P)
CANDIDATE_SOURCES = ("cell", "table")                           # D-109, D-112 (Block 10.C): a set's candidates from the whole cell's trace / the pilot table's rows
FOCUS_RULES = ("gradient_energy", "dip_depth")                 # D-030: gradient energy; dip depth = handoff Eq. 1, comparison
PILOT_DIAMETERS = ("allen", "free")                             # D-178: the first stage's diameter, held at Allen's or fitted
INFERENCE_WEIGHTS = ("allen", "none")                           # D-169.4, D-167.1: the per-node fit's residual weights (Block 39)
INFERENCE_KERNELS = ("gaussian", "sgt")                         # D-221.2, D-222.4: the per-node fit's kernel (Block 49)
SGT_SKEWS = ("off", "fit")                                      # D-222.1: zeta held at 1 or fitted
SGT_STRETCH_ALLOWANCE = 2.1     # = model.line_sgt.STRETCH_ALLOWANCE: the zeta its lattices are sized for (D-232.2);
                                # inference.sgt_ln_zeta_bounds stays within +-ln of it (D-233, the final check's S5)
FOCUS_GRAD_WINDOWS = ("radius_margin", "whole_profile")        # D-030 (provisional default, see MeasureConfig.focus_grad_window)
ABSORPTIONS = ("partition_vertical", "linear", "ray_world", "hybrid")    # D-024 / procedure s.3.6; "hybrid": Block 21 (D-084, D-092)
KERNEL_FAMILIES = ("gaussian_table", "gaussian_table_spline", "empirical")   # procedure s.3.4; "gaussian_table_spline": Block 4 amendment 4 (D-181, D-265, D-272): the table read by the cubic spline of the growth of the variance
KERNEL_CONTINUATIONS = ("linear", "frozen", "proportional", "tangent")    # D-024 / mathematics Eq. 17; "tangent" (D-265): the spline reading only
SOMA_BACKGROUNDS = ("tilted", "constant")                       # D-254.1 (SPEC Block 46, wave 8)
SOMA_SIGMA0_MODES = ("fixed", "fit")                            # D-258 (SPEC Blocks 45-46, wave 8)
RESPONSE_ESTIMATORS = ("local_linear", "tps_spline", "grid_mean")  # D-024, D-063.2, D-067.3 (grid_mean: not built)
PHANTOM_DESIGNS = ("random", "grid")                           # D-024
END_CUTS = ("axial", "vertical")                               # Block 2 (provisional default, see RendererConfig.end_cut)
TABLE_PHI_AXES = ("true", "measured")                          # Block 7 (procedure Eq. 2 / mathematics s.3.7)
FIT_START_RULES = ("profile", "fixed")                         # Block 3 (provisional default, see MeasureConfig.fit_start_rule)
RENDER_BACKENDS = ("fft", "direct")                            # Block 4: fft = impl-handoff FFT form; direct = reference
TABLE_STATISTICS = ("mean", "median")                          # procedure s.3.8
FILL_POLICIES = ("same_branch_then_allen", "allen_only", "none")  # D5 / handoff step 6
CALIBRATION_STATISTICS = ("gaussian_core_width2", "windowed_variance")  # procedure s.3.4 [corrected 2026-10-04]: core width drives
ORIGIN_CONVENTIONS = ("symmetric", "min_origin")               # mathematics s.3.5: the growth is identified up to a common shift
GROWTH_INTERPS = ("cubic", "linear")                           # Block 10 (provisional default, see CalibrationConfig.growth_interp)
GROWTH_JACOBIANS = ("sparse", "dense")                         # Block 10 (D-119: sparse the default)
BOOTSTRAP_UNITS = ("cell", "node")                             # Block 19.6 (D-118.3: cell the default)
POOL_WEIGHTINGS = ("cell", "node")                             # Block 19.7 (D-120.2: cell the default)
# [[/CFG-CHOICES]]
# The flags whose presence fails the selection S (Block 6), for phantoms and real nodes alike; part of the estimator
# signature, so a table and the fits it corrects share one S (D-096). "dark" (D-030) and "faint" (D-096) are labels.
# [[CFG-SELECT-01]] flags that take a node out of the selection S
SELECTION_FLAGS = ("crossing", "stack_edge", "bbar_few", "profile_nan")   # D-030, D-096 [user, 2026-10-28]: no faint
# [[/CFG-SELECT]]


# [[CFG-ACQ-01]] facts of the image stack: pitch, plane spacing, light
@dataclass(frozen=True)
class AcquisitionConfig:
    """Facts about the acquisition, not choices (impl-handoff, Configuration)."""

    specimen_id: int = 529878215      # source: D7, confirmed by D-024 (start with this cell)
    res0_um: float = 0.1144           # source: handoff, Allen API (pixel pitch; not re-queried)
    dz_um: float = 0.28               # source: handoff, NeuronReconstruction.scale_factor_z
    light_direction: int = +1         # source: NOT VERIFIED; +1 = light travels toward increasing plane index (matters only through the partition, dark tubes)
    dendrite_swc_types: Tuple[int, ...] = (3, 4)  # source: handoff step 1 (3 basal, 4 apical)
# [[/CFG-ACQ]]


@dataclass(frozen=True)
class MeasureConfig:
    """Per-node measurement (real path A, shared with synthetic path B).

    Everything here is an ESTIMATOR setting and therefore part of the
    configuration C the bias table is conditional on (procedure s.3.3).
    """

    # -- blocks and planes (handoff step 1; design handoff Next actions 4)
    # [[CFG-BLOCK-01]] block and planes a node is measured on
    node_step: str = "every_node"     # source: handoff Next actions 4 (every SWC node, ~1.18 um)
    block_half_um: float = 5.0        # source: handoff step 1 (~10 x 10 um block)
    planes_half: int = 3              # source: handoff step 1 (+-3 planes around the node)
    planes_widen_for_tilt: bool = True  # source: impl-handoff, PROVISIONAL (widen by ceil((L/2) sin(phi) / dz) for steep pieces)
    # [[/CFG-BLOCK]]
    # -- focus score, D-030 (handoff Eq. 1 = the "dip_depth" comparison) and handoff Eq. 2
    # [[CFG-FOCUS-01]] settings of the focus score and the sub-plane depth
    focus_rule: str = "gradient_energy"  # source: D-030 (user, 2026-10-07): gradient energy of the profile replaces the dip depth of handoff Eq. 1
    focus_grad_window: str = "radius_margin"  # source: PROVISIONAL (D-030, assistant): integrate over |v| <= node radius + focus_grad_margin_um; "whole_profile" = every sample
    focus_grad_margin_um: float = 0.5  # source: PROVISIONAL (D-030): margin beyond the node radius (Allen's on real nodes, the true one on phantoms)
    focus_smooth_px: float = 1.0      # source: handoff Eq. 1 (Gaussian weights, s ~ 1 px)
    focus_bg_rule: str = "profile_ends_median"  # source: D-023 (closes D-018 (c))
    focus_bg_ends_um: float = 1.5     # source: handoff Eq. 1 (|v| > 1.5 um)
    subplane_depth: bool = True       # source: handoff Eq. 2 ("optional"), PROVISIONAL on
    focus_plateau_rel: float = 0.02   # source: PROVISIONAL (Block 5): planes with F >= (1 - this) F_max next to k* form the plateau; 3 or more -> its middle (handoff Eq. 2 note)
    # [[/CFG-FOCUS]]
    # -- path, handoff Eqs. 3-5
    # [[CFG-LINE-01]] the node's direction window and its measuring line
    line_fit_window_um: float = 4.0   # source: handoff Next actions 4 (L = 4 um)
    direction_redraws: int = 1        # source: handoff step 3 (raw SWC direction, then one redraw)
    # -- profile, handoff Eq. 9
    profile_half_um: float = 3.0      # source: handoff Eq. 9 (v in [-3, 3] um)
    profile_step_um: float = 0.1144   # source: handoff Eq. 9 (~ one pixel)
    along_branch_avg_um: float = 0.5  # source: handoff Eq. 9 ("optional"), PROVISIONAL on; the table absorbs it
    # [[/CFG-LINE]]
    # -- background, D-018
    # [[CFG-BBAR-01]] background of a node from its block
    bbar_region: str = "block_masked"  # source: D-023 (closes D-018 (a))
    bbar_mask_margin_um: float = 1.0  # source: D-018 (a) recommendation: Allen radius + 1 um around any SWC segment
    bbar_min_unmasked_frac: float = 0.2  # source: PROVISIONAL (Block 5): fewer unmasked block pixels than this fraction flags 'bbar_few'
    # [[/CFG-BBAR]]
    # -- fit, D-018.2 / D-019.1
    # [[CFG-FIT-01]] settings of the first-stage fit of a profile
    sigma_fit_um: float = 0.099       # source: D-023, deliverable value, PROVISIONAL (notes s.2 heuristic budget); the one value, D-057 (ii) dropped the study
    mu_mode: str = "per_node"         # source: D-023 (closes D-019 (a))
    pilot_diameter: str = "allen"     # source: D-173, D-174, D-178 [user]: the first stage holds d at Allen's (twice the traced radius) and fits (mu, v0); "free" = the labelled alternative, (d, mu, v0) fitted
    fit_params: Tuple[str, ...] = ("d", "mu", "v0")  # source: D-018 (no fitted B) + D-019 (mu, not alpha)
    fit_d_bounds_um: Tuple[float, float] = (0.05, 6.0)     # source: impl-handoff, PROVISIONAL
    fit_mu_bounds_per_um: Tuple[float, float] = (0.0, 20.0)  # source: impl-handoff, PROVISIONAL
    fit_v0_bounds_um: Tuple[float, float] = (-1.0, 1.0)    # source: impl-handoff, PROVISIONAL
    fit_multistart_factors: Tuple[float, ...] = (0.7, 1.0, 1.4)  # source: impl-handoff, PROVISIONAL (d0 x factors)
    fit_start_rule: str = "profile"   # source: PROVISIONAL (Block 3): d0 = half-depth width of the dip with the blur FWHM removed in quadrature; "fixed" = fit_d0_um
    fit_d0_um: float = 1.0            # source: PROVISIONAL: d0 of the "fixed" rule, and the fallback of "profile" when the half-depth width is undefined
    fit_tol: float = 1e-10            # source: PROVISIONAL: ftol = xtol = gtol of scipy.optimize.least_squares (noise-free recovery 1e-13 observed)
    fit_max_nfev: int = 300           # source: scipy default for method trf (100 x 3 parameters)
    fit_at_bound_rel_tol: float = 1e-6  # source: PROVISIONAL: a parameter within this fraction of its bound range of a bound is reported at_bound
    fit_quad_min_nodes: int = 64      # source: PROVISIONAL; Gauss-Legendre nodes of the model quadrature (Block 3), at least this many
    fit_quad_nodes_per_sigma: float = 6.0  # source: PROVISIONAL; and N >= this x d_hi / sigma_fit (error < 1e-13 B at 3.4 per sigma, Block 3 smoke test)
    # [[/CFG-FIT]]
    # -- the fit at a plane, D-052.2 (Block 12): skewed generalized-t kernel, w and (beta, xi, zeta) fitted, IRLS
    # [[CFG-SGTFIT-01]] settings of the seven-parameter fit at a plane
    sgt_w_bounds_um: Tuple[float, float] = (0.1, 2.0)  # source: D-052.2 (the kernel's FWHM w, um; = fit_variants.FITTED_FWHM_BOUNDS_UM of D-046)
    sgt_beta_bounds: Tuple[float, float] = (1.0, 10.0)  # source: D-052.2 (searched in log10 beta)
    sgt_xi_bounds: Tuple[float, float] = (0.0, 2.0)  # source: D-052.2 (xi = 0 is the generalized-normal edge, a member)
    sgt_ln_zeta_bounds: Tuple[float, float] = (-0.7, 0.7)  # source: D-052.2 (zeta in [e^-0.7, e^0.7] = [0.497, 2.014], searched in ln zeta)
    sgt_lambda_um: float = 0.5        # source: D-052 (user, 2026-10-16): centre weights exp(-|v - v0| / lambda), re-centred by IRLS
    sgt_irls_tol_um: float = 1e-4     # source: D-052.2 / D-046: the IRLS stops when d and v0 both move by at most this (um)
    sgt_irls_max_iter: int = 30       # source: D-052.2 / D-046, PROVISIONAL (D-052 (h)): at most this many weighted solves
    sgt_max_nfev: int = 3000          # source: D-054 (iv) (user, 2026-10-18): max_nfev of every least_squares solve of the SGT fit
    sgt_start_shapes: Tuple[Tuple[float, float, float], ...] = ((2.0, 0.0, 1.0), (1.0, 0.0, 1.0), (5.0, 0.0, 1.0), (2.0, 1.0, 1.0))  # source: D-052.2, PROVISIONAL (the sandbox check's): (beta, xi, zeta) started from the Gaussian of fitted width
    sgt_start_w_um: float = 0.7       # source: D-052.2, PROVISIONAL: the width of the start from Block 5's (d, mu, v0)
    sgt_base_start_shape: Tuple[float, float, float] = (2.0, 0.0, 1.0)  # source: D-052.2, PROVISIONAL: the shape of that start (Gaussian)
    # [[/CFG-SGTFIT]]
    # -- the Allen-guided plane iteration, the deliverable's plane (D-042, D-044, D-052.3; Block 13)
    # [[CFG-ITER-01]] settings of the Allen-guided plane iteration
    iter_line_mult: float = 3.0       # source: D-044 (user, 2026-10-12): round i's line is +-iter_line_mult d_(i-1) / 2 (+-1.5 d)
    iter_max_rounds: int = 5          # source: D-042 (user, 2026-10-10), PROVISIONAL reading (D-052 (h)): at most this many rounds
    iter_planes_half: int = 6         # source: D-052.3 / D-042: the planes K = k_SWC +- this
    iter_bg_margin_um: float = 4.0    # source: D-036, PROVISIONAL (D-052 (h)): B_k from pixels farther than Allen's radius + this from every traced segment and the soma
    iter_min_first_samples: int = 3   # source: D-069 (user, 2026-10-21): round 1's line holds at least this many samples (its half-length at least (n - 1) / 2 profile steps)
    # [[/CFG-ITER]]
    # -- selection S and flags (procedure s.3.2; D-024)
    # [[CFG-FLAGS-01]] thresholds of a node's flags
    alpha_dark_flag: float = 1.0      # source: D-024 (impl-handoff Findings (4)); threshold to be set on real alpha_hat
    steep_tan_diagnostic: float = 0.58  # source: handoff, old tool STEEP_TAN; DIAGNOSTIC COLUMN ONLY, never a selection rule (D-024)
    phi_vertical_deg: float = 85.0    # source: PROVISIONAL (D-024): above this the heading is taken from the neighbours and the node is flagged 'vertical'
    second_dip_rel: float = 0.5       # source: PROVISIONAL: a second minimum deeper than this fraction of the main dip flags 'crossing'
    second_dip_min_sep_um: float = 1.0  # source: PROVISIONAL (Block 5): ... at least this far from the main minimum
    edge_margin_planes: int = 1       # source: PROVISIONAL: k* within this many planes of the stack ends flags 'stack_edge'
    faint_min_dip_gl: float = 6.0     # source: PROVISIONAL: dip depth (grey levels) below which the node is flagged 'faint'
    # [[/CFG-FLAGS]]


@dataclass(frozen=True)
class CorrectionConfig:
    """Bias-table estimation, inversion, flags and fill (procedure s.3.8-3.9; D5)."""

    # [[CFG-TABLE-01]] settings of the bias table's estimator
    response_estimator: str = "local_linear"  # source: D-063 (D-063.2), D-067.3: local linear kernel regression on a grid [was "tps_spline", D-024]
    spline_smoothing: str = "cv"             # source: D-024; "cv" = k-fold cross-validation, or a float (tps_spline only)
    spline_cv_folds: int = 5                 # source: PROVISIONAL; the folds are over the draws, draw g in fold (g - 1) mod K (D-062.3)
    spline_smoothing_grid: Tuple[float, ...] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)  # source: PROVISIONAL (Block 6), extended by 1e3, 1e4 (D-062.4): RBFInterpolator smoothing values tried by k-fold CV (tps_spline only)
    tau_kernel_bandwidth: Tuple[float, float, float] = (0.15, 5.0, 0.3)  # source: D-054 (ii), D-063.1, PROVISIONAL: (h1, h2, h3) in ln d, deg, ln(mu_hat d_hat), the kernel of the estimator and of its statistics
    bandwidth_cv_grid: Tuple[float, ...] = (0.5, 0.7071, 1.0, 1.4142, 2.0)  # source: D-071 (D-071.1): the multiplier c of tau_kernel_bandwidth, chosen by k-fold CV with folds by draw; values PROVISIONAL; one value fixes c
    min_neff: float = 10.0                   # source: PROVISIONAL (Block 14.4): the support floor, N_eff of the rows in S below which a grid point holds no estimate
    loo_mass_percentile: float = 5.0         # source: D-063 (D-063.4), PROVISIONAL: off_support below this percentile of the rows' leave-one-out kernel masses
    tps_max_rows: int = 3000                 # source: D-063.2, D-067.3: the dense tps_spline refuses more rows in S (value PROVISIONAL)
    table_statistic: str = "mean"            # source: procedure Eq. 2 (mean); median = labelled comparison
    # [[/CFG-TABLE]]
    # [[CFG-CORRECT-01]] settings of the correction: flags, inversion, fill
    bias_flag_threshold: float = 0.2         # source: D5, confirmed by D-024 (|b_hat - 1| > 0.2)
    max_failure_rate: float = 0.2            # source: impl-handoff, PROVISIONAL (local failure rate above which the region is flagged)
    failure_rate_ignore: Tuple[str, ...] = ()  # source: D-057 (D-057.1): every row enters the failure count; a screen named here still removes the rows it rejected [was ("dark",), PROVISIONAL, gate 2 2026-10-06]
    inversion_method: str = "brentq"         # source: procedure s.3.9
    inversion_grid_points: int = 256         # source: PROVISIONAL (Block 7): log-spaced diameters on which m_hat - d_hat is bracketed
    table_phi_axis: str = "true"             # source: procedure Eq. 2 (true tilt); "measured" = index phantoms by their line-fit tilt (mathematics s.3.7), labelled comparison
    fill_policy: str = "same_branch_then_allen"  # source: D5 / handoff step 6, confirmed by D-024
    median_window_nodes: int = 3             # source: handoff Next actions 4 (spine median window)
    # [[/CFG-CORRECT]]


@dataclass(frozen=True)
class RendererConfig:
    """Synthetic-stack renderer (procedure s.3.6; impl-handoff S1-S6)."""

    # [[CFG-KERNEL-01]] default table of the defocus kernel and its continuation
    kernel_family: str = "gaussian_table"  # source: procedure s.3.4; "empirical" after block 10
    kernel_table_delta_um: Tuple[float, ...] = (0.0, 0.14, 0.28, 0.42, 0.56, 0.84)  # source: mathematics s.3.4 (ideal Debye, 550 nm; NOT calibrated)
    kernel_table_sigma_um: Tuple[float, ...] = (0.080, 0.086, 0.122, 0.262, 0.438, 0.603)  # source: mathematics s.3.4 (ideal Debye, 550 nm; NOT calibrated)
    kernel_continuation: str = "linear"  # source: D-024 ("for now")
    kernel_continuation_slope: float = 0.79  # source: D-024 / mathematics Eq. 17 (Debye cos^4 weighting); 1.21 = uniform disc, 0.72 = proportional
    sigma_r0_um: float = 0.080         # source: procedure s.3.4 (configured; never identified by the stacks)
    # [[/CFG-KERNEL]]
    # [[CFG-ABSORB-01]] default absorption of the stack renderer
    absorption: str = "partition_vertical"  # source: D-024 ("for now"); procedure Eqs. 5-6; "hybrid" (Block 21) is the renderer to use (D-084), the default switched only on the user's word (D-084.2, D-092)
    # [[/CFG-ABSORB]]
    # [[CFG-GRID-01]] fine grid, slabs, tube cut and numerical scheme of the renderer
    h_g_um_thin: float = 0.1144 / 8.0   # source: PROVISIONAL (Block 4, 2026-10-06): d_hat after pixel integration agrees to 1e-5 at p_x/8, /16, /32 (d 0.3-0.5 um, phi 5-20 deg) and to 0.7 % at d 0.3 um, phi 45 deg (b = 1.87, flagged); impl-handoff Findings proposed p_x/16 from fine-grid profiles [corrected 2026-10-06]
    h_g_um_thick: float = 0.1144 / 8.0  # source: impl-handoff Findings: p_x/8 above 0.5 um
    h_g_switch_d_um: float = 0.5       # source: impl-handoff Findings
    dzeta_um: float = 0.02             # source: procedure s.3.6 (<= 0.05 um); impl-handoff; convergence test
    U_um: float = 10.0                 # source: D-024 ("up to 10 half length is ok"); the tube is cut by end_cut, never by the block
    end_cut: str = "axial"             # source: PROVISIONAL (D-024 'half length'): "axial" = caps perpendicular to the axis at |s| <= U_um (bounded depth span for every phi < 90 deg); "vertical" = |u| <= U_um (impl-handoff (S5), its Findings; depth span 2 U tan(phi) diverges as phi -> 90 deg)
    cross_section_aspect: float = 1.0  # source: procedure s.3.5 (round); a value k != 1 squashes a round tube along global z by k (mounting shrinkage); checked at bracketing k
    pad_um: float = 2.0                # source: PROVISIONAL: padding of the fine grid beyond the block, >= 3 sigma_r of the farthest slab
    backend: str = "fft"               # source: PROVISIONAL: "fft" (impl-handoff FFT form) or "direct" (reference, slow)
    fft_wrap_sigmas: float = 6.0       # source: PROVISIONAL (Block 4): zero padding >= this x sigma_max / h, so periodic images sit >= 6 sigma away (wrap error < exp(-18))
    direct_truncate: float = 8.0       # source: PROVISIONAL (Block 4): truncate of scipy.ndimage.gaussian_filter in the reference backend (tail mass < 1e-15)
    fft_split_sigma_um: float = 0.5    # source: PROVISIONAL (Block 4): (slab, plane) pairs with a wider kernel go to the far-field path (coarse output grid, exact object); 0.5 was faster than 1.0 on a steep and a flat case
    far_grid_per_sigma: float = 8.0    # source: PROVISIONAL (Block 4): far-field output spacing <= smallest far sigma / this (cubic interpolation error ~ (1/8)^4 / 384)
    max_fft_accumulator_mb: float = 256.0  # source: PROVISIONAL (Block 4): spectral accumulators per plane chunk; a 2-worker run was OOM-killed at 3.5 GB per worker without it
    # [[/CFG-GRID]]
    # [[CFG-CONE-01]] the condenser's cone and its quadrature
    ray_na: float = 1.4                # source: impl-handoff (S6): condenser NA (evenly filled, sine condition); also the hybrid's condenser (Block 21, PROVISIONAL D-092)
    ray_n_oil: float = 1.515           # source: impl-handoff (S6): immersion index (index-matched); also the hybrid's (Block 21)
    ray_n_rho: int = 16                # source: PROVISIONAL (Block 9): Gauss-Legendre nodes in rho^2 (checks/optics_points_check.py used 48); also the hybrid's quadrature (Block 21, D-092)
    ray_n_psi: int = 32                # source: PROVISIONAL (Block 9): azimuths (the check script used 96); also the hybrid's (Block 21; even: the light/mirror symmetry)
    ray_post_sigma_um: float = 0.08    # source: checks/optics_points_check.py (post blur standing in for diffraction near focus)
    # [[/CFG-CONE]]
    # -- camera chain (procedure s.3.6 step 6)
    # [[CFG-CAMERA-01]] the synthetic camera's background, noise, bits and JPEG
    background_B_gl: float = 210.0     # source: PROVISIONAL (blur_chain_check.py illustrative); NEEDS REAL DATA
    black_level_gl: float = 0.0        # source: NOT VERIFIED (Allen camera chain unknown)
    gain: float = 1.0                  # source: NOT VERIFIED (grey mapping unknown)
    noise_sd_gl: float = 3.0           # source: PROVISIONAL (blur_chain_check.py); matched to the real background SD AFTER the chain
    bit_depth: int = 8                 # source: handoff (8-bit JPEG crops)
    jpeg: bool = True                  # source: procedure s.3.6 step 6
    jpeg_quality: int = 85             # source: PROVISIONAL; replaced by Allen's own tables read from fetched crops (Image.open(f).quantization)
    jpeg_qtables: Tuple[Tuple[int, ...], ...] = ()  # source: Phase II (scripts/camera_calibration.py): Allen's JPEG quantization tables, 64 integers each in natural order (Pillow >= 8.3); () = use jpeg_quality [corrected 2026-10-07: was jpeg_qtables_file, a path nothing read]
    # [[/CFG-CAMERA]]


# [[CFG-PHANTOM-01]] ranges and nuisances the phantoms are drawn from
@dataclass(frozen=True)
class PhantomConfig:
    """Phantom design and nuisance draws (procedure s.3.5; D-024)."""

    design: str = "random"             # source: D-024 (random search over ranges, not a grid)
    n_draws: int = 100000              # source: D-062 (D-062.2): G, "100,000 or more"; a record of the production's size (the run's draw range sets what is rendered) [replaces n_replicates]
    n_realizations: int = 10           # source: D-062 (D-062.2): n_real realizations of every draw (D-059.2)
    radius_noise_sd_um: float = 0.2    # source: D-062 (D-062.1): the branch radius d/2 + eps, eps ~ N(0, sd^2) redrawn until positive, per realization (D-058)
    d_range_um: Tuple[float, float] = (0.2, 4.0)  # source: D-024, TEMPORARY until scripts/allen_radius_distribution.py sets d_max
    d_log_uniform: bool = True         # source: PROVISIONAL (b changes fastest at small d)
    phi_range_deg: Tuple[float, float] = (0.0, 90.0)  # source: D-024 ("all the angles without redundancy"); upper end exclusive
    theta_range_rad: Tuple[float, float] = (0.0, math.pi)  # source: procedure s.3.5 / (S3): theta ~ U[0, pi)
    mu_range_per_um: Tuple[float, float] = (0.3, 3.0)  # source: PROVISIONAL (brackets the D-019 test values 0.6, 3.0); matched to real mu_hat later
    mu_log_uniform: bool = True        # source: PROVISIONAL
    subpixel_offset: bool = True       # source: procedure s.3.5 (uniform within one pixel)
    axis_depth_jitter: bool = True     # source: procedure s.3.5 (uniform on [-dz/2, dz/2])
    jitter_xy_um: float = 0.0          # source: D-024 (0 until cell 13 measures s*)
    jitter_z_um: float = 0.0           # source: D-024 (0 until cell 13 measures dz*)
    nodes_each_way: int = 6            # source: PROVISIONAL: phantom "SWC" nodes on each side of the measured one (covers L/2 + margin at node_step)
    phantom_node_step_um: float = 1.18  # source: handoff morphometrics (total_length / n_nodes)
    seed: int = 20261006               # source: PROVISIONAL (every draw from numpy.random.default_rng(seed))
    # grid design (labelled comparison only)
    grid_d_um: Tuple[float, ...] = (0.2, 0.3, 0.4, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0)  # source: procedure s.3.5 (proposal)
    grid_phi_deg: Tuple[float, ...] = (0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 40.0, 50.0, 60.0)  # source: procedure s.3.5 (proposal)
# [[/CFG-PHANTOM]]


@dataclass(frozen=True)
class CalibrationConfig:
    """Defocus-kernel calibration on thin real nodes (procedure s.3.4, Eq. 4)."""

    # [[CFG-NEARCAL-01]] calibration sets, the core width and the growth fit
    node_allen_diameter_max_um: float = 0.6  # source: D-067 (D-067.4, D-061.4), PROVISIONAL: the near-field (thin) set, Allen's diameter 2 r_A <= this (um), scanned up to offsets_planes
    far_field_allen_diameter_um: Tuple[float, float] = (0.6, 0.8)  # source: D-067 (D-067.4, D-026), PROVISIONAL: the far-field set, lo < 2 r_A <= hi (um), for the offsets beyond offsets_planes (its scan is not built)
    node_phi_max_deg: float = 10.0    # source: D-101.1 [user, 2026-10-28]: flat, the NEAR set, phi <= this (deg); was 5 for both sets (D-081.3), 10 before (procedure s.3.4); exposed
    node_phi_max_deg_far: float = 15.0  # source: D-101.1 [user, 2026-10-28]: flat, the FAR set, phi <= this (deg): "Far <= 15 while keep the near lower than 10"
    offsets_planes: int = 3           # source: procedure s.3.4 (+-3 planes = +-0.84 um)
    trust_planes: int = 2             # source: procedure s.3.4 (trust beyond +-2 only after a residual check)
    statistic: str = "gaussian_core_width2"  # source: procedure s.3.4 [corrected 2026-10-04]; windowed V as cross-check
    origin_convention: str = "symmetric"     # source: mathematics s.3.5 (identified up to a common shift)
    core_fit_fwhm_factor: float = 1.0        # source: procedure s.3.4 (Gaussian fitted within about one FWHM): samples with |v - v_peak| <= this x FWHM
    node_alpha_max: float = 0.5              # source: PROVISIONAL (Block 10): "faint" calibration node, alpha_hat <= this (the dark flag is 1.0) (with node_alpha_check)
    node_alpha_check: bool = False           # source: D-094 [user, 2026-10-28]: "Remove both faint" -- no optical-depth criterion for the calibration nodes; True restores Block 10's criterion (iv), alpha_hat <= node_alpha_max, else not_faint
    node_faint_flag_check: bool = False      # source: D-094 [user]: the flag 'faint' (dip under measure.faint_min_dip_gl) does not fail a calibration node; True restores it among the reasons of S for the calibration (S itself keeps the flag)
    window_half_um: float = 1.5              # source: PROVISIONAL (Block 10): half-window of V_W and A_W about the core centre (the focus score's ends rule)
    min_window_samples: int = 5              # source: PROVISIONAL (Block 10): fewest samples in the core-fit window (3 parameters)
    knot_step_um: float = 0.28               # source: procedure s.3.4 ("tabulated per plane offset"); Block 10: knots finer than dz are not identified (a zig-zag of period 2 x step is absorbed by the c_i)
    z_ax_bound_um: float = 0.28              # source: PROVISIONAL (Block 10): the fitted axis depth stays within this of the node's sub-plane depth
    min_planes_per_node: int = 3             # source: PROVISIONAL (Block 10): a node enters the growth fit with at least this many finite omega
    growth_interp: str = "cubic"             # source: PROVISIONAL (Block 10): between the plane-offset knots; linear made G(1 plane) < 0 on rendered thin phantoms (convex curve)
    growth_jacobian: str = "sparse"          # source: D-119 [user]: the growth fit's Jacobian as a sparse matrix, LSMR in least_squares and lsq_linear; "dense" the exact trust-region steps (the check and a fallback); not in the search's key (10.C.R)
    # [[/CFG-NEARCAL]]
    # 2026-10-23, D-078 to D-081 (Block 10.P, 10.I, 10.A): the patch, its planar background, isolation, straightness,
    # the anchor's SE and the table cut -- both calibration sets. None of these is in a signature.
    # [[CFG-PATCH-01]] the calibration's patch and background; screens of its planes
    patch_half_um: float = 25.0              # source: D-078.1 [user]: the +-25 um square about the pilot's centre, fetched over the stage's planes; the background is fitted on its far pixels
    far_pixel_sigmas: float = 3.0            # source: D-078.1 [user]: a far pixel lies beyond r_q + this x sigma_r(delta_q,k) of every traced segment q and of the soma
    background_min_far_frac: float = 0.05    # source: PROVISIONAL (Block 10.P): fewer far pixels than this fraction of the patch -> plane status bg_few
    background_trim_sigmas: float = 3.0      # source: PROVISIONAL (Block 10.P): the plane is refitted once without the pixels beyond this x 1.4826 MAD of the first fit's residuals (untraced debris)
    gof_check: bool = True                   # source: D-117.3 [user, 2026-10-30: "Add a goodness of fit please", "Residual vs noise"] (Block 10.G): a scanned plane whose core fit's residual RMS exceeds gof_kappa x its background's noise SD on the support is dropped (status poor_fit); False: the rule off, for a comparison
    gof_kappa: float = 1.2                   # source: PROVISIONAL (D-117.3, Block 10.G): kappa_g from rendered phantoms (checks/d115_2026-10-30/gof_kappa_check.py, 2026-10-30): the 99th percentile of RMS / SD_bg over 210 planes of 30 clean thin near phantoms (1.151), rounded up to 0.1; it drops 1 % of those planes and 31 % of the planes of 22 phantoms with an untraced neighbour 0.5-1.5 um away (43 of 105 within 0.8 um), but about half the planes of clean dips 1-2.5 um wide (their median ratio 1.2-1.6)
    isolation_depth_gl: float = 0.3          # source: D-108 [user, 2026-10-29: "As you recommend"]: 0.3 gl, PROVISIONAL (to judge on Cell 7's panel (c)); was 0.03 (D-081.1, D-101.5) -- the rule of 2026-10-26 is background_support "square" with 0.03. D-081.1 [user]: a traced neighbour (not the node's own branch) whose predicted shadow reaches the patch deeper than this (gl) in a scanned plane fails the node (not_isolated); D-101.2 [user]: with the stripe, the per-pixel threshold tau -- a pixel is shaded by a segment (the own branch included) whose predicted shadow at it exceeds this
    # 2026-10-28, D-101 (Block 10.S): the stripe -- the background's support along the measuring line, one per plane
    background_support: str = "stripe"     # source: D-101.3 [user]: "stripe" (10.S) or "square" (10.P's far mask with far_pixel_sigmas and 10.I's node verdict, D-078.1 / D-081.1)
    stripe_half_widths_um: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 12.0)  # source: PROVISIONAL (D-101.3, the assistant's grid): the band's half-width W along the dendrite is the one of these with most clear pixels
    stripe_min_pixels: int = 500             # source: D-101.4 [user, the option accepted]: a plane's stripe needs at least this many clear pixels (about 6.5 um^2)
    stripe_min_side_um: float = 3.0          # source: D-101.4 [user, the option accepted]: and a clear run of at least this (um) on each side of the own cylinder (the profile's half-length)
    node_straight_check: bool = False        # source: D-093 [user, 2026-10-27]: no straightness test -- the calibration evaluates only the measuring line and flatness (node_phi_max_deg) stays strict; True restores 10.I (v) with the two fields below
    node_straight_half_um: float = 10.0      # source: D-081.3 (proposal accepted), PROVISIONAL: the trace within +-this (um) along the branch must stay near the node's straight line (with node_straight_check)
    node_straight_tol_radii: float = 2.0     # source: D-093 [user]: "relax the straightness as 2 or 4 x r_A" (was 1.0, D-081.3): ... within this x (Allen's diameter / 2) of the line, else not_straight (with node_straight_check)
    # [[/CFG-PATCH]]
    # [[CFG-CALPOOL-01]] bootstrap, cell weights and cut of the pooled calibration
    bootstrap_resamples: int = 1000          # source: D-081.7 [user]: node resamples for the SE of the anchor (10.A) and of the far slope (15.5)
    bootstrap_unit: str = "cell"             # source: D-118.3 [user]: the pooled fits' SEs resample cells (each with all its nodes) by Block 19.6's plan; "node" resamples nodes always; one cell is always the node bootstrap; not in the search's key (10.C.R)
    bootstrap_cell_min: int = 10             # source: D-118.3 [user; the value the assistant's, PROVISIONAL]: from this many cells the cell bootstrap; from 2 to this - 1 both, the larger SE reported and flagged few cells; not in the search's key
    pool_weighting: str = "cell"             # source: D-120.2 [user]: the pooled near and far fits weigh every cell the same (a node N / (C N_c), mean 1); "node": every node the same, as before 2026-11-10; one cell or equal cells: identical; not in the search's key
    cell_outlier_removal: bool = True        # source: D-120.3 [user]: a cell whose mean residual is too rare under the between-cell Gaussian leaves its set's pool (Block 19.8; applied from bootstrap_cell_min cells); not in the search's key
    cell_outlier_alpha: float = 0.05          # source: D-120.3 [user's confirmation of the reading]: the family-wise level, p < alpha / C over a set's C cells (Bonferroni); not in the search's key
    table_max_delta_um: float = 0.84         # source: D-080.1 [user]: every table written for rendering ends here, so the renderer's linear continuation starts at the anchor
    # [[/CFG-CALPOOL]]
    # Block 15, the far-field calibration (D-074, D-077, D-078, D-081)
    # [[CFG-FARSCAN-01]] the far scan and the planes its fit takes
    far_offsets_planes: int = 16             # source: D-074.1 [user]: the far scan reads k* +- this (4.48 um on both sides of focus)
    far_profile_half_um: float = 10.0        # source: D-074.2 [user]: half-length of the far line (um); a calibration setting, not MeasureConfig's
    far_min_snr: float = 3.0                 # source: D-074.1 [user]: a plane enters the far fit when its PREDICTED dip A_j / (sqrt(2 pi) sigma_p) >= this x RMS_j (D-078.3)
    far_min_k_offset: int = 4                # source: D-273.2 [user, 2026-11-27: "start at 4 in both cases"] (was 5, PROVISIONAL, D-026 (g)): planes with |k - k*| >= this enter the far fit and step 2's far stage
    far_area_offsets: Tuple[int, int] = (4, 6)  # source: PROVISIONAL (S2b checks): the node's dip area A_j is the median of a s sqrt(2 pi) over the ok planes with |k - k*| in this range
    far_min_planes_per_node: int = 6         # source: PROVISIONAL: a far node enters the fit with at least this many selected planes
    # [[/CFG-FARSCAN]]
    # 2026-10-29, D-109 and D-112 (Block 10.C): where each set's candidates come from
    # [[CFG-SEARCH-01]] where each calibration set's candidates come from
    near_candidates: str = "cell"            # source: D-112 [user, 2026-10-29: "the whole cell's nodes must be evaluated for both near and far field calibration"]: "cell" -- every dendrite node of the cell in the near set, judged from the trace before any fetch (10.C), by Cell 7's real and by S3's calibration step (Block 19.3) alike; "table" -- the pilot table's rows (candidates_from_rows), the rule before
    near_search_spacing_um: float = 5.0      # source: PROVISIONAL (D-112, the assistant's): 10.C's chosen near candidates lie at least this far apart along their stretch (um); 0 keeps every passing node
    far_candidates: str = "cell"             # source: D-109 [user, 2026-10-29: "Just let the colab code for the pilot cell find the nodes for the far field calibration"]: "cell" -- every dendrite node of the cell in the far set, judged from the trace before any fetch (10.C); "table" -- the pilot table's rows (candidates_from_rows), the rule before
    far_search_spacing_um: float = 5.0       # source: PROVISIONAL (D-109, the assistant's): 10.C's chosen far candidates lie at least this far apart along their stretch (um); 0 keeps every passing node
    # [[/CFG-SEARCH]]
    # [[CFG-FARFIT-01]] settings of the far core fit and the far slope's fit
    far_core_max_passes: int = 10            # source: D-078.2 / D-081.4 [user]: N, the cap on the iterative core fit's passes (exposed)
    far_core_stop_tol: float = 1.0           # source: D-078.2 [user]: kappa, the stop |ds| <= kappa SE(s) between passes
    far_core_width_bounds: Tuple[float, float] = (0.25, 4.0)  # source: PROVISIONAL (S2b checks): the core SD bounded to this x sigma_p; a fit at a bound ends the plane
    far_line_end_fwhm_factor: float = 2.0    # source: PROVISIONAL (D-078.1's check): the line-end zone |v - v_c| >= this x FWHM
    far_line_end_min_samples: int = 4        # source: PROVISIONAL: samples per side the line-end zone needs
    far_irls_rounds: int = 3                 # source: D-078.3 [user; the S2b checks' code]: refits with the model weights frozen at the previous round
    far_gamma_max: float = 5.0               # source: PROVISIONAL: upper bound of gamma in the far fit; a fit at it fails
    anchor_sensitivity_step_um: float = 0.01  # source: D-081.7 [user]: half-step of the central difference d gamma_hat / d sigma_0
    # [[/CFG-FARFIT]]
    # Block 19 (D-088.3): the nodes per calibration set ("per type" read as per set, the reading confirmed D-089 [user])
    # [[CFG-SETSIZE-01]] nodes per calibration set and the scan order's seed
    calib_min_nodes_per_set: int = 10        # source: D-088.3 [user]: below this a set is insufficient: its fit a diagnostic, no production kernel
    calib_max_nodes_per_set: int = 30        # source: D-088.3 [user]: a set stops at this many scanned nodes (one cell: Cell 7; pooled: S3c)
    calib_order_seed: int = 20261026         # source: PROVISIONAL: seed of the candidates' scan order (with the specimen id)
    # [[/CFG-SETSIZE]]


NODES_MODES = ("stratified", "all")    # Block 17 (D-085.4)

@dataclass(frozen=True)
class SurveyConfig:
    """S3 across cells (Block 16; D-065, D-085): the cell pool, the acquisition
    check and the stratified selection (16.1); each cell's global alignment
    (16.2). None of these is in a signature."""

    # [[CFG-CELLS-01]] the cell pool and the choice of cells
    species: str = "Homo Sapiens"            # source: D-085.1; the Allen SDK's CellTypesApi.HUMAN, the pool of the passive-fit pipeline
    cells_per_group: int = 5                 # source: D-085.1 [user]: 5 cells per neuron class and layer, all of a smaller group
    class_map: Tuple[Tuple[str, str], ...] = (("spiny", "exc"), ("aspiny", "inh"), ("sparsely spiny", "sparsely_spiny"))  # source: D-085.1 (spiny exc, aspiny inh: PROVISIONAL reading), D-087 [user]: sparsely spiny a third class (its name the assistant's, confirmed D-089 [user]); an unmapped or missing type is left out
    selection_seed: int = 20261026           # source: PROVISIONAL: seed of the per-group permutations (Block 16.1 (d))
    acquisition_rel_tol: float = 1e-3        # source: PROVISIONAL: relative tolerance of a cell's plane spacing and pixel size against acquisition (D-085.3)
    pool_page_rows: int = 10000              # source: PROVISIONAL: rows per page of the ApiCellTypesSpecimenDetail query; large, so the model comes in one page (the SDK asks num_rows 'all'; pages without an order may skip rows)
    # [[/CFG-CELLS]]
    # Block 16.2, each cell's global alignment (D-085.2): coarse on the minimum-intensity projection, then fine
    # [[CFG-ALIGN-01]] a cell's global alignment on its projection
    align_downsample: int = 4                # source: D-085.2 [user]: the projection's downsample level for the coarse alignment (1.83 um/px), as cell 11 did for 529878215
    align_max_shift_um: float = 250.0        # source: PROVISIONAL: half-window of the coarse search (allen_image_align.align_translation's default)
    align_null_n: int = 50                   # source: PROVISIONAL: block-shuffled darkness maps in the null of the score ratio
    align_null_block_um: float = 30.0        # source: PROVISIONAL: side of the shuffled tiles (um; 16 px at level 4)
    align_min_score_ratio: float = 2.0       # source: D-089 [user, the assistant's default confirmed]: a cell whose coarse score is below this multiple of the null's median is set aside (D-085.2)
    align_fine_downsample: int = 1           # source: PROVISIONAL (the assistant's fine stage): the finest level tried for the fine crop (0.23 um/px)
    align_fine_margin_um: float = 20.0       # source: PROVISIONAL: margin of the fine crop around the skeleton's bounding box (um)
    align_fine_max_shift_um: float = 5.0     # source: PROVISIONAL: half-window of the fine direct search (um)
    align_fine_ridge_um: float = 6.0         # source: PROVISIONAL: widest dark feature kept by the fine stage's ridge darkness (um; the soma is removed)
    align_z0_um: float = 0.0                 # source: PROVISIONAL: depth of plane index 0 (um), as 529878215 (plane index = z / dz); checked by S3b's registration offsets
    projection_size_rel_tol: float = 0.02    # source: PROVISIONAL: an xy projection's width and height lie within this of the planes' median
    projection_xy_type: str = "MinimumIntensityProjection - xy"  # source: D-098.2 [user, 2026-10-28]: the xy projection taken is the one of this image_type (case and outer spaces ignored); the darkest only when none is (D-089.2's rule, the fallback)
    # [[/CFG-ALIGN]]
    # (D-089.2's rule, superseded by D-098.2: the darkest of these is the minimum-intensity projection -- on Allen's data
    # the 'MaximumIntensityProjection - xy' is an inverted image and the darkest, Cell 11b, 2026-10-28; Block 16.3)
    # Block 16.3, what Allen's projections are: each xy projection against operators over the planes (D-090.1)
    # [[CFG-PROJCHK-01]] test of what Allen's projections are
    projcheck_half_px: int = 256             # source: PROVISIONAL: half-side of the test window (full-res px; 29 um)
    projcheck_max_shift_px: int = 3          # source: PROVISIONAL: offsets searched between a projection and the planes (full-res px)
    projcheck_min_r: float = 0.9             # source: PROVISIONAL: the best operator's correlation for 'matches'
    projcheck_min_ratio: float = 4.0         # source: PROVISIONAL: for 'matches', the next operator's line leaves at least this many times the best's unexplained variance (2x its residual RMS); 12-31 on JPEG-served synthetic stacks
    # [[/CFG-PROJCHK]]
    # Block 17, S3a: the node sample and the coverage of the phantoms' band (D-065.1, D-085.4, D-085.5)
    # [[CFG-SAMPLE-01]] the survey's node sample and its coverage rule
    nodes_mode: str = "stratified"           # source: D-085.4 [user]: "all" (every dendrite node) or "stratified"; the default D-089 [user]
    nodes_per_bin: int = 20                  # source: D-085.4 [user, the proposal accepted]: nodes per bin of Allen's diameter in the stratified sample
    nodes_allen_bins_um: Tuple[float, ...] = (0.4, 0.6, 0.8, 1.2, 2.0)  # source: D-085.4 [user, the proposal accepted]: inner edges of the bins of Allen's 2r (um), [0, 0.4) ... [2, inf)
    coverage_dhat_bins_um: Tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.2, 2.0, 4.0)  # source: PROVISIONAL: edges of the bins of d_hat (um) for the coverage, plus the open bins below and above
    coverage_pass_share: float = 0.95        # source: D-085.5 [user]: share inside the band each counted bin must reach
    coverage_min_nodes: int = 20             # source: D-085.5 [user]: a bin with fewer nodes is too_few, not failing
    coverage_phantom_quantiles: Tuple[float, float] = (0.005, 0.995)  # source: PROVISIONAL: the phantoms' band per bin from their fitted ln(mu_hat d_hat)
    # [[/CFG-SAMPLE]]
    # Block 18, S3b: the simulator's inputs across cells (D-065.2-3, D-085.8-9, D-086)
    # [[CFG-INPUTS-01]] registration sample per cell and its depth flag
    registration_per_type: int = 3           # source: D-085.8 [user]: list_stretches' suggestion (Cell 3a's rule), stretches per type
    registration_min_nodes: int = 10         # source: D-085.8 [user]: list_stretches' suggestion, nodes a stretch needs
    inputs_z0_flag_um: float = 1.0           # source: D-089 [user, the assistant's default confirmed]: a cell whose median dz* exceeds this (um) is flagged z0
    # [[/CFG-INPUTS]]
    # Block 19, S3c (D-088)
    # [[CFG-SCANS-01]] calibration scans per cell; the screening sheets' crops
    calib_scans_per_cell: int = 30           # source: D-118.1 [user] (was 5, D-089): per cell and set, the scans S3c's step takes, and the most the pool takes from a cell
    screening_near_half_um: float = 4.0     # source: PROVISIONAL (D-278 [orchestrator]): half-width (um) of a near-set node's image crop in the screening export (the near line reaches 3 um)
    screening_far_half_um: float = 11.0     # source: PROVISIONAL (D-278 [orchestrator]): half-width (um) of a far-set node's crop (the far line reaches 10 um)
    screening_dpi: int = 110                # source: PROVISIONAL (D-278 [orchestrator]): resolution of the screening sheets
    screening_mark_length_um: float = 1.0   # source: D-280.2 [orchestrator], PROVISIONAL: length (um) of the two segments that mark Allen's diameter on the plane at focus (D-280.1 [user]: segments parallel to the heading)
    calib_pool_max_per_set: Optional[int] = None  # source: D-118.2 [user]: no cap on the pooled set (every cell's scans); an integer M restores the round-robin's cap of M (D-088.3: 30)
    # [[/CFG-SCANS]]


@dataclass(frozen=True)
class CleaningConfig:
    """Cleaning of a node's patch from its traced neighbours' predicted shadows (SPEC Blocks 23-25, 27-29, 32; D-129, D-130)."""

    # [[CFG-SHADOW-01]] neighbours' shadow model, contamination classes, rounds and tiers
    neighbour_swc_types: Tuple[int, ...] = (2, 3, 4)  # source: D-130.O4 [user]: dendrites, and the axon where it is traced
    patch_half_um: float = 10.0            # source: D-130.O5 [user: "the patch is ok"]: the +-10 um square about the node
    shadow_floor_gl: float = 0.3           # source: D-130.O5 (the assistant's reading, PROVISIONAL): a neighbour counts when its predicted shadow exceeds this somewhere in the patch; the value of calibration.isolation_depth_gl
    shadow_fine_factor: int = 8            # source: PROVISIONAL (Block 25): samples per pixel side of the shadow image's fine grid
    shadow_reach_sigmas: float = 6.0       # source: PROVISIONAL (Block 25): a segment farther than this many kernel SDs from the patch contributes 0
    shadow_bin_sigmas: float = 8.0         # source: PROVISIONAL (D-146.4): a slab blurred at sigma is binned in blocks of at most sigma / this (0: never; the exact path)
    soma_mu_per_um: float = 0.3            # source: PROVISIONAL (Block 25): the soma sphere's coefficient until it is fitted
    soma_z_um: float = 0.0                 # source: PROVISIONAL (Block 25): the soma sphere's depth; set by the script from the soma node's traced z
    close_lateral_um: float = 2.0          # source: PROVISIONAL (Block 27): class close_in_focus, lateral distance from the line's centre
    close_defocus_um: float = 0.84         # source: PROVISIONAL (Block 27): class close_in_focus, defocus from the node's plane (the near table's last knot)
    clean_index_max: float = 0.02          # source: PROVISIONAL (Block 27): contamination index below which a node is clean
    example_counts: Tuple[int, ...] = (4, 6, 6, 2, 2)  # source: D-130.O7 [user: 20 nodes]; the split (clean, diffuse, close_in_focus, overlap, nearest the soma) is the assistant's
    max_rounds: int = 5                    # source: D-130.O6 [user]
    shadow_absorption: str = "hybrid"      # source: D-132.1 [user]: the absorbed light per column of the tier-1 shadow model; "partition_vertical" the labelled alternative
    shadow_ray_n_rho: int = 4              # source: PROVISIONAL (D-146.3; 8 before): the hybrid's directions in the shadow model of the neighbours
    shadow_ray_n_psi: int = 8              # source: PROVISIONAL (D-146.3; 16 before): as shadow_ray_n_rho
    tier_reach_um: float = 3.0             # source: PROVISIONAL (Block 28): an unattached neighbour overlapping the own stretch within this distance of the node is tier 2 (D-132.2)
    over_background_gl: float = 3.0        # source: PROVISIONAL (Block 28): a cleaned pixel above the background by more than this is counted (the configured noise SD)
    # [[/CFG-SHADOW]]
    # [[CFG-REFINE-01]] coarse refinement of a node and the rounds' stop
    refine_d_bounds_um: Tuple[float, float] = (0.1, 6.0)        # source: PROVISIONAL (Block 29)
    refine_mu_bounds_per_um: Tuple[float, float] = (0.01, 10.0)  # source: PROVISIONAL (Block 29)
    refine_shift_bounds_um: Tuple[float, float] = (-1.5, 1.5)    # source: PROVISIONAL (Block 29): lateral shift along the measuring axis
    refine_dz_bounds_um: Tuple[float, float] = (-2.5, 2.5)       # source: PROVISIONAL (Block 29): depth shift
    refine_max_nfev: int = 200             # source: PROVISIONAL (Block 29)
    refine_xtol: float = 1e-3              # source: PROVISIONAL (D-148.1): the coarse fit stops at this relative step (the stop rule asks 1 %; scipy's default 1e-8)
    refine_ftol: float = 1e-3              # source: PROVISIONAL (D-148.1): and at this relative change of the cost
    refine_line_fine_factor: int = 4       # source: PROVISIONAL (D-148.2): the coarse fit's predictor samples p / this (the fine fit keeps inference.line_fine_factor)
    stop_rel_d: float = 0.01               # source: D-130.O6 [user]: every diameter changes by less than 1 %
    plane_half_range: int = 4              # source: PROVISIONAL (Block 36): the planes k* +- this many are fetched, cleaned and offered to the fits (D-130.O5)
    # [[/CFG-REFINE]]
    # [[CFG-WORK-01]] same-node clearance, work list and ranking of examples
    own_band_half_um: float = 0.14         # source: D-156.4 (the assistant's default, not objected to; PROVISIONAL): half-thickness (um) of a plane's band in the same-node clearance (Block 35, amendment 2), acquisition.dz_um / 2
    own_layer_um: float = 0.1              # source: D-151.2 [user: "0.1 um or less"], D-156.4: thickness (um) of the depth layers whose shadows are kept for the example nodes (Block 35, amendment 2)
    work_max_nodes: int = 60               # source: PROVISIONAL (Block 36): at most this many nodes are refined in the pilot run
    work_peak_min_gl: float = 1.0          # source: D-149.3 [orchestrator] (was 3.0, PROVISIONAL, Block 36): a neighbour's nodes join the work list when its predicted peak on an example's measuring line (work_rank "line") or patch ("patch") times B reaches this (gl); 1 gl = about the profile's noise SD on the pilot
    work_rank: str = "line"                # source: D-149.2 [orchestrator] (Block 36, amendment 9): the neighbours' nodes are ranked by their predicted peak on the example's measuring line, "line" (the pixels the line reads), or on its whole patch, "patch" (amendment 1's rule, the labelled alternative)
    shadow_cache_mb: float = 3000.0        # source: D-150.3 [orchestrator] (Block 25, amendment 7): what shadow_image keeps between calls (MB): per patch the neighbours' peaks and footprints and the last sums S; past it the newest patches leave first, never the one in use; 0 = the patch in use only
    rank_bound_gl: float = 0.05            # source: D-150.2 [orchestrator] (Block 27, amendment 2): a neighbour whose dip on the line is provably below this (gl) is not evaluated by tier1_contamination; a sixth of the shadow floor
    rank_max_tier2_gl: float = 1.0        # source: D-150.2 [orchestrator]: an example of the tier-1 ranking may have tier-2 neighbours putting at most this (gl) on its line (about the profile's noise SD on the pilot), so that what is left in by design does not confound the test
    rank_examples: int = 4                 # source: D-150.2 [orchestrator]: example nodes taken from the tier-1 ranking (clean_cell.py rank)
    rank_min_separation_um: float = 10.0   # source: D-150.2 [orchestrator]: two examples of the tier-1 ranking at least this far apart (3-D, um), so that two do not share one crossing (twice the tube's half-length)
    # [[/CFG-WORK]]
    # [[CFG-CLEANBG-01]] how the cleaning estimates each plane's background
    background_support: str = "model"      # source: D-144.1 [user]: the planar background fitted through the predicted shadow of every traced segment; "unshaded" (D-143), "square" (D-141), "stripe" (D-101.3) the labelled alternatives
    background_shadow_max: float = 0.10    # source: PROVISIONAL (Block 36, amendment 4): pixels whose predicted shadow exceeds this fraction are left out of the background's fit
    # [[/CFG-CLEANBG]]


@dataclass(frozen=True)
class InferenceConfig:
    """Per-node inference by fitting the node's own forward model (SPEC Blocks 26, 30, 33; D-129.1, D-130)."""

    # [[CFG-LINEMOD-01]] forward model of the per-node fit
    absorption: str = "hybrid"             # source: D-130.O10 [user]: the hybrid in the line renderer and the per-node fit; RendererConfig.absorption is not switched by this
    line_fine_factor: int = 8              # source: PROVISIONAL (Block 26): samples per pixel side where the line renderer integrates a pixel
    line_reach_sigmas: float = 6.0         # source: PROVISIONAL (Block 26): slabs farther than this many kernel SDs from a needed pixel contribute 0
    ray_n_rho: int = 8                     # source: D-137.2 [user]: the hybrid's radial directions in the fast line renderer (Block 35)
    ray_n_psi: int = 16                    # source: D-137.2 [user]: its azimuths
    extrusion_cap_margin_um: float = 3.0   # source: PROVISIONAL (Block 35, amendment 1, D-140): the line at least this far along the axis from each cap, or the node is flagged (D-138.2)
    tube_half_length_um: float = 5.0       # source: PROVISIONAL (Block 36): the node's straight tube reaches at most this far each way along the stretch (D-137.3)
    # [[/CFG-LINEMOD]]
    # [[CFG-NODEFIT-01]] box, starts and planes of the per-node fit
    d_bounds_um: Tuple[float, float] = (0.1, 6.0)         # source: PROVISIONAL (Block 30)
    mu_bounds_per_um: Tuple[float, float] = (0.01, 10.0)  # source: PROVISIONAL (Block 30)
    v0_bounds_um: Tuple[float, float] = (-1.0, 1.0)       # source: PROVISIONAL (Block 30)
    z_bounds_um: Tuple[float, float] = (-1.0, 1.0)        # source: PROVISIONAL (Block 30): the axis depth about the start
    multistart_factors: Tuple[float, ...] = (0.6, 1.0, 1.6)  # source: PROVISIONAL (Block 30): starts d0 x these
    plane_snr_min: float = 1.0             # source: D-130.O9 [user: as many planes as necessary]; the rule and the value are the assistant's, PROVISIONAL
    max_nfev: int = 200                    # source: PROVISIONAL (Block 30)
    # [[/CFG-NODEFIT]]
    # [[CFG-WEIGHTS-01]] residual weights of the per-node fit and the bump cut
    weights: str = "allen"                 # source: D-169.4 [user] (a parameter, D-167.1): "allen" = residual weights exp(-|v - v_c| / lambda) about the fitted centre, lambda = weight_kappa x allen_fwhm_um (Block 39); "none" = unweighted
    weight_kappa: float = 1.25             # source: D-171.1 [user: slightly larger than the FWHM from Allen's diameter]; the value is the assistant's, PROVISIONAL (D-171.7)
    weight_irls_max_iter: int = 3          # source: PROVISIONAL (D-176.2 [orchestrator]): solves of the re-centred fit at most (D-171.2)
    weight_irls_tol_um: float = 0.01       # source: PROVISIONAL (D-176.2 [orchestrator]): the re-centring stops when the centre moves by at most this
    bump_sd: float = 2.0                   # source: D-171.3 [user]: a near bump = a second dip of prominence >= this many noise SDs; 0 = off
    bump_half_depth: float = 0.5           # source: PROVISIONAL (D-176.1 [orchestrator]): the central dip ends where it falls to this fraction of its depth; bumps are searched beyond
    bump_smooth_samples: float = 1.0       # source: PROVISIONAL (D-176.1 [orchestrator]): the dip the bumps are searched on is the mean over the used planes, smoothed along the line by a Gaussian of this SD in line samples
    # [[/CFG-WEIGHTS]]
    # [[CFG-SGTPSF-01]] kernel of the per-node fit: Gaussian or SGT
    kernel_family: str = "gaussian"        # source: D-221.2, D-222.4 [user]: the per-node fit's kernel -- "gaussian" (Block 4's law, the fit of D-129) or "sgt" (D-052.1's family at the law's FWHM, D-222.2; Block 49), fitted after the Gaussian fit from its estimate (D-224.1)
    sgt_skew: str = "off"                  # source: D-222.1 [user]: "off" = zeta held at 1 (the isotropic PSF, D-066.1); "fit" = zeta fitted per node (the two-piece stretch across the measuring line, D-225.3)
    sgt_log10_beta_bounds: Tuple[float, float] = (0.0, 1.0)  # source: D-052.2 (beta in [1, 10], Block 12's sgt_beta_bounds), searched in log10 beta (D-225.5)
    sgt_xi_bounds: Tuple[float, float] = (0.0, 2.0)          # source: D-052.2 (xi = 0 the generalized-normal edge, a member: a fit ending there is converged, D-225.5)
    sgt_ln_zeta_bounds: Tuple[float, float] = (-0.7, 0.7)    # source: D-052.2 (zeta in [0.497, 2.014], searched in ln zeta)
    sgt_start_shape: Tuple[float, float, float] = (2.0, 0.0, 1.0)  # source: D-222.2, D-224.1: the Gaussian member, the SGT fit's start at the node's Gaussian estimate
    sgt_reach_sigmas: float = 12.0         # source: PROVISIONAL (D-225.4 [orchestrator]): the SGT kernel is truncated at this many law SDs sigma_r(delta) from its centre, its mass beyond dropped (a fixed multiple, so that the model scales with the width and stays smooth in the shape)
    sgt_samples_per_fwhm: int = 16         # source: PROVISIONAL (D-225.2 [orchestrator]): the coarsest lattice a (slab, plane) pair is convolved on keeps at least this many samples per FWHM of its kernel (Block 49)
    # [[/CFG-SGTPSF]]
    # [[CFG-ERRBARS-01]] lattice and steps of the per-node fit's error bars
    cov_fine_factor: int = 32              # source: D-224.2 [user] (the identifiability check: p/32 converged, p/8 not): line_fine_factor of the model whose Jacobian gives the reported error bars; 0 = the fit's own Jacobian (scipy's, on the fit's lattice)
    cov_steps: Tuple[float, ...] = (2e-3, 1e-3, 2e-3, 2e-3, 1e-3, 1e-3, 1e-3)  # source: PROVISIONAL (D-225.6; checks/sgt_identifiability_2026-11-23 default_steps): the error bars' absolute central-difference steps in (d um, mu 1/um, v0 um, z_ax um, log10 beta, xi, ln zeta)
    # [[/CFG-ERRBARS]]


# [[CFG-CLEAR-01]] thresholds of the image-based clearness screen
@dataclass(frozen=True)
class ClearnessConfig:
    """The image-based clearness screen of a prepared node (SPEC Block 40; D-194 [orchestrator], PROVISIONAL): a
    model-free judgement of the recorded dip, used to choose the nodes shown for selection; it enters no fit and
    no signature."""

    focus_half_planes: int = 1             # source: PROVISIONAL (D-194.2): the line is judged on the planes k* - this .. k* + this
    along_half_um: float = 2.0             # source: PROVISIONAL (D-194.3): the parallel lines along the axis reach this far each way from the measuring line (um)
    along_step_um: float = 0.5             # source: PROVISIONAL (D-194.3): their spacing along the axis (um); the read averages +-along_branch_avg_um (0.5 um), so the lines overlap by half and a structure is centred within 0.25 um of one of them
    smooth_samples: float = 1.0            # source: PROVISIONAL (D-194.1): the dip is smoothed along the line by a Gaussian of this SD in line samples (inference.bump_smooth_samples' value)
    window_um: float = 1.0                 # source: PROVISIONAL (D-194.1): the central extreme is the deepest sample within this of the line's centre (um)
    skew_levels: Tuple[float, float] = (0.75, 0.25)   # source: PROVISIONAL (D-194.1): the fractions of the depth whose midpoints are compared with the half-depth midpoint
    outside_fwhm: float = 1.0              # source: PROVISIONAL (D-194.1): "outside the dip" = at least this many half-depth widths from the dip's centre
    outside_max: float = 0.25              # source: PROVISIONAL (D-194.4): the largest |dip| outside, over the central depth, at most this
    skew_max: float = 0.15                 # source: PROVISIONAL (D-194.4): the largest shift of a level's midpoint, over the half-depth width, at most this
    width_range_max: float = 0.25          # source: PROVISIONAL (D-194.4): (max - min) / median of the half-depth width along the axis, at most this
    depth_range_max: float = 0.30          # source: PROVISIONAL (D-194.4): the same for the central depth
    centre_range_max: float = 0.50         # source: PROVISIONAL (D-194.4): (max - min) of the dip's centre along the axis, over the median half-depth width, at most this
    min_depth_sd: float = 10.0             # source: PROVISIONAL (D-194.4): the central depth on the sharpest plane at least this many noise SDs of a line sample
    judge_along: bool = False              # source: D-198 [orchestrator]: the lines along the dendrite are computed and drawn but enter the verdict only when True (on the first real run, 2026-11-20, they rejected all 33 nodes, mostly through the dendrite's tilt)
# [[/CFG-CLEAR]]


# [[CFG-SIGMA-01]] fit of the in-focus width on thick nodes
@dataclass(frozen=True)
class SigmaCalibrationConfig:
    """The in-focus width calibrated on thick nodes (SPEC Blocks 42, 43; D-201): the pipeline's hybrid line renderer
    as it is, the kernel re-anchored by kernel.with_kernel(sigma_r0, growth_scale), a straight background per plane
    solved exactly, one start from the dip's features. Outside every signature."""

    half_planes: int = 2                   # source: D-201 [user]: the planes k* - 2 .. k* + 2
    start_ends_um: float = 3.0             # source: PROVISIONAL (D-203 [orchestrator]): the start's straight background through the line's samples at |v| >= this (um)
    sigma0_start_um: float = 0.15          # source: PROVISIONAL (D-201.5): the start of sigma_r(0) (um), inside the pilot's bracket 0.08..0.25
    growth_scale_start: float = 1.0        # source: D-201.5: the configured table's growth
    width_to_d: float = 0.9                # source: PROVISIONAL (D-201.5): the start d0 = W(k*) / this, W the k* dip's half-depth width
    hybrid_faint_factor: float = 1.447     # source: SPEC Block 21.3 (the faint limit 1.447 a_j): mu0 = -ln(1 - D/B) / (this d0)
    d_bounds_um: Tuple[float, float] = (0.2, 6.0)          # source: PROVISIONAL (D-201.5)
    mu_bounds_per_um: Tuple[float, float] = (0.005, 10.0)  # source: PROVISIONAL (D-201.5)
    v0_bounds_um: Tuple[float, float] = (-1.5, 1.5)        # source: PROVISIONAL (D-201.5): about the start
    z_bounds_um: Tuple[float, float] = (-1.5, 1.5)         # source: PROVISIONAL (D-201.5): the axis depth about the start
    sigma0_bounds_um: Tuple[float, float] = (0.02, 0.6)    # source: PROVISIONAL (D-201.5)
    growth_scale_bounds: Tuple[float, float] = (0.05, 10.0)  # source: PROVISIONAL (D-201.5)
    diff_steps: Tuple[float, ...] = (0.01, 0.005, 0.005, 0.01, 0.005, 0.02)  # source: PROVISIONAL (D-201.5): absolute finite-difference steps of (d um, mu /um, v0 um, z_ax um, sigma0 um, c)
    max_nfev: int = 40                     # source: PROVISIONAL (D-201.5): scipy's nfev cap (trf does not count the Jacobian's evaluations: at most about 7 x this forward calls per node)
    ftol: float = 1e-6                     # source: PROVISIONAL (D-201.5): least_squares ftol (scipy's 1e-8 creeps; 1e-6 of a chi2 near 400 is 4e-4)
    xtol: float = 1e-6                     # source: PROVISIONAL (D-201.5): least_squares xtol
    workers: int = 0                       # source: D-201.4: nodes fitted in parallel; 0 = os.cpu_count()
# [[/CFG-SIGMA]]


# [[CFG-SOMAVIEW-01]] crop, planes and diagnostic of the soma's view
@dataclass(frozen=True)
class SomaViewConfig:
    """The soma's view in the image stack (SPEC Block 44; D-210, D-211, D-213): the crop about the traced soma, the
    planes about its depth, the montage with Allen's trace, and the fine-detail energy drawn as a diagnostic. The soma's plane is chosen by eye
    (D-211.1): nothing here picks it. Outside every signature."""

    half_um: float = 40.0                  # source: PROVISIONAL (D-213 [orchestrator], at the user's request for a larger crop; 20.0 under D-210): the square crop's half-size about the soma's centre (um)
    z_margin_um: float = 6.0               # source: PROVISIONAL (D-211.2 [orchestrator]; 3.0 under D-210.3): the planes within (soma radius + this) of the soma's depth (um)
    focus_margin_um: float = 1.0           # source: PROVISIONAL (D-210): the fine-detail energy's disk, radius = soma radius + this (um)
    focus_sigma_px: float = 1.0            # source: PROVISIONAL (D-210): the Gaussian of the fine-detail energy's Laplacian of Gaussian (px)
    montage_step_planes: int = 2           # source: PROVISIONAL (D-210): every this-many recorded planes in the montage
    montage_cols: int = 6                  # source: PROVISIONAL (D-211.2 [orchestrator]): panels per row of the montage
# [[/CFG-SOMAVIEW]]


@dataclass(frozen=True)
class SomaFitConfig:
    """The soma's forward model and fit (SPEC Blocks 45-46; D-215, D-216, D-218, D-219): an ellipsoid rendered with
    the partition absorption and fitted to the planes about the soma. Outside every signature. The kernel, the FFT
    box's padding (renderer.fft_wrap_sigmas) and the light direction (acquisition.light_direction) are not repeated
    here."""

    # Block 45, the forward model
    # [[CFG-SOMAFIT-01]] settings of the soma's ellipsoid fit
    fine_factor: int = 1                   # source: PROVISIONAL (D-219.1 [orchestrator]): samples per pixel side (1: the pixel grid)
    dzeta_um: float = 0.14                 # source: PROVISIONAL (D-219.1 [orchestrator]): the soma's slab thickness (um); the tubes keep renderer.dzeta_um
    # Block 46, the fit
    plane_step: int = 2                    # source: PROVISIONAL (D-219.4 [orchestrator]): planes whose index differs from k_0 by a multiple of this
    plane_half_um: float = 10.0            # source: PROVISIONAL (D-219.4 [orchestrator]): the planes within this of the start depth (um)
    region_radius_um: Optional[float] = None  # source: D-241, D-255 [user]: the fit's disk about the traced centre: None = region_radius_scale x Allen's traced soma radius; a number (um) overrides
    region_radius_scale: float = 1.2       # source: D-255 [user] (the value the user's example, PROVISIONAL): the disk's radius in traced soma radii when region_radius_um is None
    background: str = "tilted"             # source: D-254.1 [user]: each plane's background b0 + b1 u + b2 v solved inside the fit; "constant" (one scale per plane, D-219.3) only as a labelled comparison
    sigma0: str = "fixed"                  # source: D-258 [user]: the in-focus blur held at the kernel's; "fit" only as a labelled parallel analysis
    sigma0_bounds_um: Tuple[float, float] = (0.02, 0.6)      # source: PROVISIONAL (D-259 [orchestrator]): the fitted in-focus blur's bounds (um)
    sigma0_diff_step_um: float = 0.005     # source: PROVISIONAL (D-259 [orchestrator]): its forward-difference step (um)
    mask_widen_um: float = 0.0             # source: D-241 [user] (was 2.0, D-219.4): only the pixels the traced branches cover are left out (um; read by scripts/fit_soma.py)
    far_slope: str = "fixed"               # source: D-240 [user] (supersedes D-218.1): the kernel's far slope held at slope0; "fit" only as a labelled comparison
    shift_xy_um: float = 4.0               # source: PROVISIONAL (D-219.4 [orchestrator]): the centre's in-plane bound about the traced centre (um)
    shift_z_um: float = 6.0                # source: PROVISIONAL (D-219.4 [orchestrator]): the centre's depth bound about the start depth (um)
    axis_bounds_um: Tuple[float, float] = (1.0, 15.0)        # source: PROVISIONAL (D-219.4 [orchestrator]): a, b, c (um)
    mu_bounds_per_um: Tuple[float, float] = (0.001, 3.0)     # source: PROVISIONAL (D-219.4 [orchestrator]): the absorption (1/um)
    slope_bounds: Tuple[float, float] = (0.2, 3.0)           # source: PROVISIONAL (D-219.4 [orchestrator]): gamma (um of SD per um of defocus)
    max_nfev: int = 80                     # source: PROVISIONAL (D-219.4 [orchestrator]): least_squares' function evaluations
    ftol: float = 1e-6                     # source: PROVISIONAL (D-219.4 [orchestrator])
    xtol: float = 1e-6                     # source: PROVISIONAL (D-219.4 [orchestrator])
    diff_steps: Tuple[float, ...] = (0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.004, 1e-4, 0.005)  # source: PROVISIONAL (D-219.4 [orchestrator]): x0, y0, z0, a, b, c (um), phi (rad), mu (1/um), gamma
    # [[/CFG-SOMAFIT]]
    # Block 46's start (D-219.5; fields since D-220.4)
    # [[CFG-SOMASTART-01]] start values of the soma's fit
    start_far_radii: float = 1.5           # source: PROVISIONAL (D-219.5 [orchestrator]): B_far over rho > this x r_s; the moments over rho <= it
    start_core_radii: float = 0.5          # source: PROVISIONAL (D-219.5 [orchestrator]): the core rho <= this x r_s (mu_0)
    start_core_percentile: float = 5.0     # source: PROVISIONAL (D-219.5 [orchestrator]): the core's percentile (numpy.percentile, linear)
    start_ratio_clip: Tuple[float, float] = (0.05, 0.95)  # source: PROVISIONAL (D-219.5 [orchestrator]): varrho clipped into this
    start_ratio_none: float = 0.5          # source: PROVISIONAL (D-219.5 [orchestrator]): varrho when the core holds no region pixel
    # [[/CFG-SOMASTART]]
    # Block 50, the grid over the held depth semi-axis and the far-background check (wave 8)
    # [[CFG-SOMAGRID-01]] grid of held depth semi-axes, far-background check, crop
    c_grid_um: Tuple[float, ...] = (1.5, 2.5, 3.5, 5.0)    # source: D-256.1 [user]: the held values of c on Colab (um); the cluster passes 1.5 to 5.5 in 0.5
    c_refine: bool = False                 # source: D-252.1, D-256.2 [user]: no refinement on Colab; the cluster refines in the neighbourhood of the best grid value
    bgcheck_near_um: float = 1.2           # source: D-257.1 [user]: the check's planes lie within this of the fitted centre depth (um)
    bgcheck_far_um: float = 12.0           # source: D-257.1 [user]: the far background's pixels lie at least this far from the traced centre (um)
    bgcheck_tol_gl: float = 1.0            # source: PROVISIONAL (D-257.2 [orchestrator]): the flag's threshold on the mean mismatch (gl)
    # the entry point, scripts/fit_soma.py (wave 6; D-222.5)
    crop_margin_um: float = 1.0            # source: PROVISIONAL (D-222.5 [orchestrator]; the recovery check's margin): the crop beyond the fit's disk (um)
    render_half_um: float = 14.0           # source: PROVISIONAL (D-243 [orchestrator]; the crop before D-241, 13 um disc + 1 um): the crop's least half-width (um), the renderer's support -- Block 45 draws the ellipsoid on the crop alone
    figure_planes_um: Tuple[float, ...] = (-8.0, -3.0, 0.0, 3.0, 8.0)  # source: PROVISIONAL (D-222.5 [orchestrator]; the recovery figures' planes): depths from the fitted centre shown (um)
    # [[/CFG-SOMAGRID]]


# [[CFG-STEP2-05]] settings of the kernel calibration's step 2, the twins
@dataclass(frozen=True)
class Step2Config:
    """Step 2 of the kernel calibration: the twins' least squares (SPEC section 5, "Kernel calibration, step 2";
    Blocks 52 to 60; roadmap NS1). Outside every signature."""

    absorption: str = "hybrid"                 # source: D-270.3 [user]: every render of steps 1 and 2 uses the hybrid (named here: D-231's default is not on origin)
    kernel_family: str = "gaussian_table_spline"  # source: D-272 [user], D-265: the twins' table is read by the spline of Block 4's amendment 4
    knots_um: Tuple[float, ...] = (0.28, 0.56, 0.84)  # source: D-228.1 [user]: the defocus of theta_1, theta_2, theta_3 (um)
    knot_min_margin_um: float = 0.001          # source: PROVISIONAL (the T10 study's checks bounded the knots at 0.081 to 0.083 um): theta_m >= sigma_r(0) + this
    knot_max_um: float = 2.0                   # source: D-273.3 [user]: theta_m <= this (um)
    near_planes: int = 3                       # source: D-263.1 [user]: the near stage reads |k - k*| <= 3, the anchor's plane; a decision, not a tunable default
    far_planes: Tuple[int, int] = (4, 16)      # source: D-229.2, D-273.2 [user]: the far stage reads 4 <= |k - k*| <= 16
    z_ax_bound_um: float = 0.28                # source: PROVISIONAL (Block 10's z_ax_bound_um): a twin's fitted axis depth stays within this of the pilot's sub-plane depth
    weights: str = "inverse_variance"          # source: D-273.1 [user]: 1 / s_omega(j)^2 from the twins' noise replicates; "none" the labelled alternative
    noise_replicates: int = 4                  # source: PROVISIONAL (D-270's open point): noise replicates of each twin, sharing one rendered stack
    noise_curve_seed: int = 20270101           # source: the contract of 2027-01-01 (D-292): the camera's response to an SD put in, one curve for the run
    seed: int = 20261127                       # source: the contract of 2026-11-27: the twins' noise (common random numbers)
    validation_fraction: float = 0.25          # source: D-274.4 [user]: the share of the chosen nodes kept for validation
    split_seed: int = 20261127                 # source: D-274.4 [user: a fixed seed]; the value is the contract's
    diff_step_knot_um: float = 0.005           # source: PROVISIONAL: finite-difference step of a knot (um) on the noisy, quantised objective
    diff_step_z_um: float = 0.02               # source: PROVISIONAL: finite-difference step of an axis depth (um)
    diff_step_gamma: float = 0.02              # source: PROVISIONAL: finite-difference step of the slope
    max_nfev: int = 40                         # source: PROVISIONAL: least_squares' cap on its evaluations in one stage
    fit_ftol: float = 1e-4                     # source: PROVISIONAL (wave 2, amendment 3): least_squares' ftol in both stages: a last step that lowers the cost by less than this share of it
    fit_xtol: float = 1e-4                     # source: PROVISIONAL (wave 2, amendment 3): its xtol: a last step below about 1e-4 um; on the rounded images the cost is rough at a finer scale
    sigma0_bounds_um: Tuple[float, float] = (0.065, 0.50)  # source: PROVISIONAL: the box of sigma_r(0) (um) in the labelled comparison that fits it (D-274.3 [user]); upper end 0.20 until 2027-01-02: on 55 of the chosen nodes Allen's diameter needs 0.11 to 0.34 um (5 to 95 %)
    gamma_max: float = 1.5                     # source: PROVISIONAL: the slope's upper bound (um per um); D-273.3 [user] gives the lower, 0
    depth_grid_points: int = 15                # source: PROVISIONAL: the depths at which a held-table twin is evaluated within +-z_ax_bound_um
    tube_half_length_um: float = 40.0          # source: PROVISIONAL: the twin's straight tube crosses the whole +-patch_half_um patch
    box_half_near_um: float = 8.0              # source: PROVISIONAL (checks/step2_cost_2027-01-01; wave 2, amendment 3): the box about a near twin outside which its light blurred by blur_sets_um[0] or less is left out
    box_half_far_um: float = 14.0              # source: PROVISIONAL (as above): the same about a far twin
    window_slabs: int = 10                     # source: PROVISIONAL (wave 2, amendment 3): the slabs whose light shares one window of the first frequency set (0.2 um of depth)
    render_tol: float = 1e-4                   # source: PROVISIONAL (wave 2, amendment 2): a blur's transfer below this is left out of a trial's sum; moves the transmittance by 8e-7 at most, against the camera's step of 1/210
    blur_sets_um: Tuple[float, ...] = (0.5, 2.0, 6.0, 24.0)  # source: PROVISIONAL (wave 2, amendment 2): the largest blur (um) read from each of a prepared twin's frequency sets; the last is the widest a trial may ask for
    max_workers: int = 1                       # source: D-274.5 [user]: at most 100 on davinci; 1 here
# [[/CFG-STEP2]]


STEP2_WEIGHTS = ("inverse_variance", "none")                    # D-273.1


@dataclass(frozen=True)
class DiameterConfig:
    """The whole configuration. Build with ``DiameterConfig()`` for the
    deliverable defaults, or ``dataclasses.replace`` for a labelled variant."""

    acquisition: AcquisitionConfig = field(default_factory=AcquisitionConfig)
    measure: MeasureConfig = field(default_factory=MeasureConfig)
    correction: CorrectionConfig = field(default_factory=CorrectionConfig)
    renderer: RendererConfig = field(default_factory=RendererConfig)
    phantom: PhantomConfig = field(default_factory=PhantomConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    survey: SurveyConfig = field(default_factory=SurveyConfig)
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)  # source: D-129, D-130 (sub-config; outside every signature)
    inference: InferenceConfig = field(default_factory=InferenceConfig)  # source: D-129, D-130 (sub-config; outside every signature)
    clearness: ClearnessConfig = field(default_factory=ClearnessConfig)  # source: D-194 [orchestrator] (sub-config; outside every signature)
    sigma_calibration: SigmaCalibrationConfig = field(default_factory=SigmaCalibrationConfig)  # source: D-201 (sub-config; outside every signature)
    soma_view: SomaViewConfig = field(default_factory=SomaViewConfig)  # source: D-210, D-211 (sub-config; outside every signature)
    soma_fit: SomaFitConfig = field(default_factory=SomaFitConfig)  # source: D-216, D-218, D-219 (sub-config; outside every signature)
    step2: Step2Config = field(default_factory=Step2Config)  # source: D-270 to D-274 (sub-config; outside every signature)

    # ------------------------------------------------------------ checks --
    # [[CFG-RULES-01]] relations between settings that a configuration must satisfy
    def validate(self) -> None:
        """Raise ValueError on a name or range that the code does not accept."""
        m, c, r, p = self.measure, self.correction, self.renderer, self.phantom
        _check_in(m.mu_mode, MU_MODES, "measure.mu_mode")
        _check_in(m.pilot_diameter, PILOT_DIAMETERS, "measure.pilot_diameter")
        _check_in(m.bbar_region, BBAR_REGIONS, "measure.bbar_region")
        _check_in(m.focus_bg_rule, FOCUS_BG_RULES, "measure.focus_bg_rule")
        _check_in(m.focus_rule, FOCUS_RULES, "measure.focus_rule")
        _check_in(m.focus_grad_window, FOCUS_GRAD_WINDOWS, "measure.focus_grad_window")
        if not (m.focus_grad_margin_um >= m.profile_step_um):
            raise ValueError("measure.focus_grad_margin_um must be >= profile_step_um, so that the window holds "
                             "at least three samples")
        _check_in(r.absorption, ABSORPTIONS, "renderer.absorption")
        _check_in(r.kernel_family, KERNEL_FAMILIES, "renderer.kernel_family")
        _check_in(r.kernel_continuation, KERNEL_CONTINUATIONS, "renderer.kernel_continuation")
        if r.kernel_continuation == "tangent" and r.kernel_family != "gaussian_table_spline":
            raise ValueError("renderer.kernel_continuation 'tangent' needs kernel_family 'gaussian_table_spline' (Block 4, amendment 4)")
        if r.kernel_family == "gaussian_table_spline" and len(r.kernel_table_delta_um) < 3:
            raise ValueError("renderer.kernel_family 'gaussian_table_spline' needs at least three knots (Block 4, amendment 4)")
        _check_in(c.response_estimator, RESPONSE_ESTIMATORS, "correction.response_estimator")
        _check_in(c.table_statistic, TABLE_STATISTICS, "correction.table_statistic")
        _check_in(c.fill_policy, FILL_POLICIES, "correction.fill_policy")
        _check_in(c.table_phi_axis, TABLE_PHI_AXES, "correction.table_phi_axis")
        if c.inversion_method != "brentq" or c.inversion_grid_points < 8 or c.median_window_nodes < 1:
            raise ValueError("correction: inversion_method brentq, inversion_grid_points >= 8, median_window_nodes >= 1")
        _check_in(p.design, PHANTOM_DESIGNS, "phantom.design")
        _check_in(r.end_cut, END_CUTS, "renderer.end_cut")
        _check_in(r.backend, RENDER_BACKENDS, "renderer.backend")
        if r.kernel_table_sigma_um[0] != r.sigma_r0_um:
            raise ValueError("renderer.sigma_r0_um must equal kernel_table_sigma_um[0] (one number, two names)")
        if any(not (s > 0) for s in r.kernel_table_sigma_um) or not (r.kernel_continuation_slope >= 0):
            raise ValueError("renderer kernel table: sigma must be > 0 and the continuation slope >= 0")
        if not (r.fft_wrap_sigmas > 0 and r.direct_truncate > 0 and r.fft_split_sigma_um > 0 and r.far_grid_per_sigma >= 2
                and r.max_fft_accumulator_mb > 0 and 0 < r.ray_na < r.ray_n_oil and r.ray_n_rho >= 1
                and r.ray_n_psi >= 1 and r.ray_post_sigma_um >= 0):
            raise ValueError("renderer: fft_wrap_sigmas, direct_truncate, fft_split_sigma_um, max_fft_accumulator_mb must be > 0, "
                             "far_grid_per_sigma >= 2, 0 < ray_na < ray_n_oil, ray_n_rho and ray_n_psi >= 1, ray_post_sigma_um >= 0")
        for name, h in (("renderer.h_g_um_thin", r.h_g_um_thin), ("renderer.h_g_um_thick", r.h_g_um_thick)):
            f = self.acquisition.res0_um / h if h > 0 else 0.0
            if not (h > 0) or round(f) < 1 or abs(f - round(f)) > 1e-9 * f:
                raise ValueError("%s must divide res0_um into a whole number of samples" % name)
        if r.bit_depth not in (8, 16) or (r.jpeg and r.bit_depth != 8):
            raise ValueError("renderer.bit_depth must be 8 or 16, and 8 when jpeg is on")
        if not (0 < r.jpeg_quality <= 100) or r.noise_sd_gl < 0 or not (r.gain > 0) or not (r.background_B_gl > 0):
            raise ValueError("renderer camera settings out of range")
        _check_qtables(r.jpeg_qtables)
        if not (r.cross_section_aspect > 0):
            raise ValueError("renderer.cross_section_aspect must be > 0")
        if m.fit_quad_min_nodes < 8 or not (m.fit_quad_nodes_per_sigma > 0):
            raise ValueError("measure.fit_quad_* out of range")
        _check_in(m.fit_start_rule, FIT_START_RULES, "measure.fit_start_rule")
        if not (0 <= m.focus_plateau_rel < 1 and 0 <= m.bbar_min_unmasked_frac <= 1 and m.second_dip_min_sep_um >= 0
                and 0 < m.second_dip_rel <= 1 and m.planes_half >= 1 and m.direction_redraws >= 0
                and m.line_fit_window_um > 0 and m.profile_step_um > 0 and m.profile_half_um > m.profile_step_um
                and m.along_branch_avg_um >= 0 and m.focus_smooth_px >= 0 and m.block_half_um > 0):
            raise ValueError("measure: per-node chain settings out of range")
        if not (m.fit_d_bounds_um[0] <= m.fit_d0_um <= m.fit_d_bounds_um[1]):
            raise ValueError("measure.fit_d0_um must lie within fit_d_bounds_um")
        if not (0 < m.fit_tol < 1e-3) or m.fit_max_nfev < 1 or not (0 < m.fit_at_bound_rel_tol < 0.5):
            raise ValueError("measure.fit_tol / fit_max_nfev / fit_at_bound_rel_tol out of range")
        if len(m.fit_multistart_factors) < 1 or any(not (f > 0) for f in m.fit_multistart_factors):
            raise ValueError("measure.fit_multistart_factors must be positive and non-empty")
        if m.fit_d_bounds_um[0] <= 0 or m.fit_mu_bounds_per_um[0] < 0:
            raise ValueError("measure fit bounds: d must be > 0 and mu >= 0")
        if m.fit_params != ("d", "mu", "v0"):
            raise ValueError("measure.fit_params must be ('d', 'mu', 'v0'): B is fixed (D-018) "
                             "and the darkness parameter is mu (D-019); got %r" % (m.fit_params,))
        _check_sgt(m)
        _check_iteration(m)
        if len(r.kernel_table_delta_um) != len(r.kernel_table_sigma_um):
            raise ValueError("renderer kernel table: delta and sigma lengths differ")
        if any(b <= a for a, b in zip(r.kernel_table_delta_um[:-1], r.kernel_table_delta_um[1:])):
            raise ValueError("renderer.kernel_table_delta_um must increase strictly")
        if r.kernel_table_delta_um[0] != 0.0:
            raise ValueError("renderer.kernel_table_delta_um must start at 0")
        for name, lo, hi in (("phantom.d_range_um",) + p.d_range_um,
                             ("phantom.phi_range_deg",) + p.phi_range_deg,
                             ("phantom.mu_range_per_um",) + p.mu_range_per_um,
                             ("measure.fit_d_bounds_um",) + m.fit_d_bounds_um,
                             ("measure.fit_mu_bounds_per_um",) + m.fit_mu_bounds_per_um,
                             ("measure.fit_v0_bounds_um",) + m.fit_v0_bounds_um):
            if not (lo < hi):
                raise ValueError("%s: need lo < hi, got (%g, %g)" % (name, lo, hi))
        if not (0.0 <= p.phi_range_deg[0] and p.phi_range_deg[1] <= 90.0):
            raise ValueError("phantom.phi_range_deg must lie within [0, 90]")
        if p.d_range_um[0] <= 0 or p.mu_range_per_um[0] < 0:
            raise ValueError("phantom ranges: d must be > 0 and mu >= 0")
        cal = self.calibration
        _check_in(cal.statistic, CALIBRATION_STATISTICS, "calibration.statistic")
        _check_in(cal.origin_convention, ORIGIN_CONVENTIONS, "calibration.origin_convention")
        _check_in(cal.growth_interp, GROWTH_INTERPS, "calibration.growth_interp")
        _check_in(cal.growth_jacobian, GROWTH_JACOBIANS, "calibration.growth_jacobian")
        _check_in(cal.bootstrap_unit, BOOTSTRAP_UNITS, "calibration.bootstrap_unit")
        _check_in(cal.pool_weighting, POOL_WEIGHTINGS, "calibration.pool_weighting")
        if not isinstance(cal.cell_outlier_removal, bool):
            raise ValueError("calibration.cell_outlier_removal must be true or false")
        if not (isinstance(cal.cell_outlier_alpha, (int, float)) and not isinstance(cal.cell_outlier_alpha, bool)
                and 0.0 < float(cal.cell_outlier_alpha) < 1.0):
            raise ValueError("calibration.cell_outlier_alpha must lie in (0, 1)")
        if not (isinstance(cal.bootstrap_cell_min, int) and not isinstance(cal.bootstrap_cell_min, bool)
                and cal.bootstrap_cell_min >= 2):
            raise ValueError("calibration.bootstrap_cell_min must be an integer >= 2 (Block 19.6, D-118.3)")
        thin, band = cal.node_allen_diameter_max_um, tuple(cal.far_field_allen_diameter_um)
        if not (len(band) == 2 and all(math.isfinite(x) for x in (thin,) + band) and 0 < thin <= band[0] < band[1]):
            raise ValueError("calibration: 0 < node_allen_diameter_max_um <= far_field_allen_diameter_um[0] < "
                             "far_field_allen_diameter_um[1], all finite (D-067.4: two disjoint sets of Allen's "
                             "diameter)")
        _check_in(cal.background_support, BACKGROUND_SUPPORTS, "calibration.background_support")
        for which in ("near", "far"):
            _check_in(getattr(cal, which + "_candidates"), CANDIDATE_SOURCES, "calibration.%s_candidates" % which)
            sp = getattr(cal, which + "_search_spacing_um")
            if not (math.isfinite(sp) and sp >= 0):
                raise ValueError("calibration.%s_search_spacing_um must be finite and >= 0, got %r" % (which, sp))
        if not (0 <= cal.node_phi_max_deg_far <= 90 and cal.stripe_min_pixels >= 6 and cal.stripe_min_side_um >= 0
                and len(cal.stripe_half_widths_um) >= 1 and all(w > 0 for w in cal.stripe_half_widths_um)):
            raise ValueError("calibration: 0 <= node_phi_max_deg_far <= 90, stripe_min_pixels >= 6, stripe_min_side_um >= 0, "
                             "stripe_half_widths_um non-empty and positive")
        if not (0 <= cal.node_phi_max_deg <= 90 and cal.offsets_planes >= 1
                and 0 <= cal.trust_planes <= cal.offsets_planes and cal.core_fit_fwhm_factor > 0
                and cal.node_alpha_max > 0 and isinstance(cal.node_alpha_check, bool)
                and isinstance(cal.node_faint_flag_check, bool) and cal.window_half_um > 0 and cal.min_window_samples >= 4
                and cal.knot_step_um >= self.acquisition.dz_um - 1e-12 and cal.z_ax_bound_um > 0
                and cal.min_planes_per_node >= 3):
            raise ValueError("calibration settings out of range (node_alpha_check and node_faint_flag_check must "
                             "be bool; knot_step_um must be >= dz_um: finer knots are not identified by "
                             "plane scans)")
        wb, ao = tuple(cal.far_core_width_bounds), tuple(cal.far_area_offsets)
        if not (cal.patch_half_um > 0 and cal.far_pixel_sigmas >= 0 and 0 < cal.background_min_far_frac <= 1
                and cal.background_trim_sigmas > 0 and cal.gof_kappa > 0 and cal.isolation_depth_gl >= 0
                and cal.node_straight_half_um > 0 and isinstance(cal.gof_check, bool)
                and cal.node_straight_tol_radii > 0 and isinstance(cal.node_straight_check, bool)
                and cal.bootstrap_resamples >= 2 and cal.table_max_delta_um > 0
                and cal.far_offsets_planes >= cal.offsets_planes and cal.far_profile_half_um > 0
                and cal.far_min_snr >= 0 and 1 <= cal.far_min_k_offset <= cal.far_offsets_planes
                and len(ao) == 2 and 1 <= ao[0] <= ao[1] <= cal.far_offsets_planes and cal.far_min_planes_per_node >= 2
                and cal.far_core_max_passes >= 1 and cal.far_core_stop_tol >= 0
                and len(wb) == 2 and 0 < wb[0] < 1 < wb[1] and cal.far_line_end_fwhm_factor > 0
                and cal.far_line_end_min_samples >= 1 and cal.far_irls_rounds >= 0 and cal.far_gamma_max > 0
                and cal.anchor_sensitivity_step_um > 0):
            raise ValueError("calibration: patch, background, isolation, straightness, bootstrap, table cut or far-field "
                             "settings out of range (Block 10.P/10.I/10.A, Block 15; D-078 to D-081)")
        if abs(cal.table_max_delta_um - round(cal.table_max_delta_um / cal.knot_step_um) * cal.knot_step_um) > 1e-9:
            raise ValueError("calibration.table_max_delta_um must be a multiple of knot_step_um (the table ends on a knot)")
        _check_cleaning_inference(self.cleaning, self.inference)
        _check_clearness(self.clearness)
        _check_sigma_calibration(self.sigma_calibration)
        _check_soma_view(self.soma_view)
        _check_soma_fit(self.soma_fit)
        _check_step2(self.step2)
        sv = self.survey
        types = [str(t).strip().lower() for t, _ in sv.class_map] if all(len(x) == 2 for x in sv.class_map) else None
        if not (isinstance(sv.species, str) and sv.species.strip() and sv.cells_per_group >= 1
                and types is not None and all(types) and len(set(types)) == len(types)
                and all(isinstance(c, str) and c.strip() for _, c in sv.class_map)
                and sv.acquisition_rel_tol >= 0 and math.isfinite(sv.acquisition_rel_tol) and sv.pool_page_rows >= 1):
            raise ValueError("survey: species, cells_per_group >= 1, class_map (unique dendrite types -> non-empty "
                             "classes), acquisition_rel_tol >= 0 or pool_page_rows >= 1 out of range (Block 16.1, D-085)")
        if not (0 <= sv.align_fine_downsample < sv.align_downsample <= 6 and sv.align_max_shift_um > 0
                and sv.align_null_n >= 10 and sv.align_null_block_um > 0
                and sv.align_min_score_ratio > 0 and sv.align_fine_margin_um >= 0 and sv.align_fine_max_shift_um > 0
                and sv.align_fine_ridge_um > 0 and math.isfinite(sv.align_z0_um)
                and 0 < sv.projection_size_rel_tol < 1 and sv.projcheck_half_px >= 8 and sv.projcheck_max_shift_px >= 0
                and -1 <= sv.projcheck_min_r <= 1 and sv.projcheck_min_ratio >= 1
                and isinstance(sv.projection_xy_type, str) and sv.projection_xy_type.strip()):
            raise ValueError("survey: 0 <= align_fine_downsample < align_downsample <= 6, align_max_shift_um > 0, "
                             "align_null_n >= 10, align_null_block_um > 0, align_min_score_ratio > 0, fine "
                             "margin >= 0, fine shift and ridge > 0, align_z0_um finite, 0 < projection_size_rel_tol "
                             "< 1, projection_xy_type a non-empty string (Block 16.2, D-085.2, D-098.2); "
                             "projcheck_half_px >= 8, projcheck_max_shift_px >= 0, -1 <= projcheck_min_r <= 1, "
                             "projcheck_min_ratio >= 1 (Block 16.3, D-090.1)")
        nb, cb, pq = sv.nodes_allen_bins_um, sv.coverage_dhat_bins_um, sv.coverage_phantom_quantiles
        if not (sv.nodes_mode in NODES_MODES and sv.nodes_per_bin >= 1 and len(nb) >= 1 and nb[0] > 0
                and all(b > a for a, b in zip(nb, nb[1:])) and len(cb) >= 2 and cb[0] > 0
                and all(b > a for a, b in zip(cb, cb[1:])) and 0 < sv.coverage_pass_share <= 1
                and sv.coverage_min_nodes >= 1 and len(pq) == 2 and 0 <= pq[0] < pq[1] <= 1):
            raise ValueError("survey: nodes_mode in %s, nodes_per_bin >= 1, increasing positive bin edges, "
                             "0 < coverage_pass_share <= 1, coverage_min_nodes >= 1, 0 <= phantom quantiles "
                             "increasing <= 1 (Block 17, D-085.4-5)" % (NODES_MODES,))
        pm = sv.calib_pool_max_per_set
        if not (1 <= cal.calib_min_nodes_per_set <= cal.calib_max_nodes_per_set and sv.calib_scans_per_cell >= 1
                and (pm is None or (isinstance(pm, int) and not isinstance(pm, bool) and pm >= 1))):
            raise ValueError("calibration: 1 <= calib_min_nodes_per_set <= calib_max_nodes_per_set; survey: "
                             "calib_scans_per_cell >= 1, calib_pool_max_per_set None or an integer >= 1 "
                             "(Block 19, D-088.3, D-118)")
        if not (sv.registration_per_type >= 1 and sv.registration_min_nodes >= 2 and sv.inputs_z0_flag_um > 0):
            raise ValueError("survey: registration_per_type >= 1, registration_min_nodes >= 2, inputs_z0_flag_um > 0 "
                             "(Block 18, D-085.8)")
        for name, v in (("renderer.dzeta_um", r.dzeta_um), ("renderer.U_um", r.U_um),
                        ("renderer.h_g_um_thin", r.h_g_um_thin), ("renderer.h_g_um_thick", r.h_g_um_thick),
                        ("measure.sigma_fit_um", m.sigma_fit_um), ("renderer.sigma_r0_um", r.sigma_r0_um),
                        ("acquisition.res0_um", self.acquisition.res0_um), ("acquisition.dz_um", self.acquisition.dz_um)):
            if not (v > 0):
                raise ValueError("%s must be > 0, got %r" % (name, v))
        if self.acquisition.light_direction not in (+1, -1):
            raise ValueError("acquisition.light_direction must be +1 or -1")
        if c.spline_cv_folds < 2 or len(c.spline_smoothing_grid) < 1 or any(not (x >= 0) for x in c.spline_smoothing_grid):
            raise ValueError("correction: spline CV folds >= 2 and smoothing values >= 0")
        if len(c.tau_kernel_bandwidth) != 3 or not all(math.isfinite(b) and b > 0 for b in c.tau_kernel_bandwidth):
            raise ValueError("correction.tau_kernel_bandwidth needs three positive finite values (ln d, deg, "
                             "ln(mu_hat d_hat); D-063.1), got %r: a configuration written before Block 14.3 has two "
                             "-- make it again" % (c.tau_kernel_bandwidth,))
        if len(c.bandwidth_cv_grid) < 1 or not all(math.isfinite(x) and x > 0 for x in c.bandwidth_cv_grid):
            raise ValueError("correction.bandwidth_cv_grid needs at least one positive finite multiplier")
        if not (math.isfinite(c.min_neff) and c.min_neff >= 2) or not (0 <= c.loo_mass_percentile <= 100) \
                or not (isinstance(c.tps_max_rows, int) and not isinstance(c.tps_max_rows, bool) and c.tps_max_rows >= 1):
            raise ValueError("correction: min_neff finite and >= 2, loo_mass_percentile in [0, 100], tps_max_rows an "
                             "integer >= 1")
        if p.n_draws < 1 or p.n_realizations < 1 or p.nodes_each_way < 1 or not (p.phantom_node_step_um > 0) \
                or p.jitter_xy_um < 0 or p.jitter_z_um < 0 or not (math.isfinite(p.radius_noise_sd_um)
                                                                   and p.radius_noise_sd_um >= 0):
            raise ValueError("phantom: n_draws, n_realizations, nodes_each_way >= 1, node step > 0, jitter >= 0, "
                             "radius_noise_sd_um finite and >= 0")
        if not all(isinstance(x, str) and x for x in c.failure_rate_ignore):
            raise ValueError("correction.failure_rate_ignore must hold non-empty reason names (e.g. 'dark')")
        if not (0 < c.bias_flag_threshold) or not (0 <= c.max_failure_rate <= 1):
            raise ValueError("correction thresholds out of range")
    # [[/CFG-RULES]]

    # -------------------------------------------------------- signatures --
    # [[CFG-HASH-01]] what identifies a configuration, and its hash
    def estimator_signature(self) -> Dict[str, Any]:
        """The estimator part of C (procedure s.3.3, 'shared by real and
        synthetic runs'): a real fit and the table that corrects it must agree
        on every key here -- since D-096 (2026-10-28) also on the flags of the
        selection S ("selection")."""
        return {"acquisition": _asdict(self.acquisition), "measure": _asdict(self.measure),
                "selection": {"flags": list(SELECTION_FLAGS)}}

    def full_signature(self) -> Dict[str, Any]:
        """Estimator + simulator settings; stored with every table."""
        d = self.estimator_signature()
        d["renderer"] = _asdict(self.renderer)
        d["phantom"] = _asdict(self.phantom)
        d["correction"] = _asdict(self.correction)
        return d

    def simulation_signature(self) -> Dict[str, Any]:
        """What a replicate's rendering and measurement depend on: the full
        signature without the correction settings, which only the merge reads.
        Every replicate row carries its hash, and the merge refuses rows
        rendered under another one (2026-10-07)."""
        d = self.full_signature()
        d.pop("correction")
        return d

    def signature_hash(self, which: str = "estimator") -> str:
        """sha256[:16] of the canonical JSON of a signature ("estimator",
        "simulation" or "full"); used in file names and row provenance."""
        sigs = {"estimator": self.estimator_signature, "simulation": self.simulation_signature,
                "full": self.full_signature}
        if which not in sigs:
            raise ValueError("signature %r is not one of %s" % (which, sorted(sigs)))
        return hashlib.sha256(canonical_json(sigs[which]()).encode("ascii")).hexdigest()[:16]

    def to_json(self) -> str:
        return canonical_json(self.full_signature())
    # [[/CFG-HASH]]


# ----------------------------------------------------------------- helpers --
# [[CFG-RANGES-04]] ranges each section's settings must lie in
def _is_count(x, lo: int = 0) -> bool:
    """x is a whole number >= lo: an int, or a float with an integral value; not a bool, NaN or infinite (final check
    of wave 4, F1: int(inf) raised OverflowError, and int(2.5) passed a check written as int(x) >= 1)."""
    if isinstance(x, bool):
        return False
    try:
        f = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(f) and f == math.floor(f) and f >= lo


def _check_in(value: str, allowed: Tuple[str, ...], name: str) -> None:
    if value not in allowed:
        raise ValueError("%s = %r is not one of %r" % (name, value, allowed))


def _check_cleaning_inference(c: "CleaningConfig", i: "InferenceConfig") -> None:
    """The cleaning's and the per-node fit's settings (SPEC Blocks 25-30; final check F3): the two
    absorptions among their choices; positive lengths, counts and factors; a shadow floor >= 0;
    every pair of bounds finite and ordered, the diameter and coefficient bounds positive."""
    _check_in(c.shadow_absorption, ("hybrid", "partition_vertical"), "cleaning.shadow_absorption")
    _check_in(i.absorption, ("hybrid", "partition_vertical", "linear"), "inference.absorption")
    _check_in(i.weights, INFERENCE_WEIGHTS, "inference.weights")
    if not (math.isfinite(i.weight_kappa) and i.weight_kappa > 0):
        raise ValueError("inference.weight_kappa must be finite and > 0")
    if not (_is_count(i.weight_irls_max_iter, 1) and i.weight_irls_tol_um >= 0):
        raise ValueError("inference.weight_irls_max_iter must be >= 1 and weight_irls_tol_um >= 0")
    if not (math.isfinite(i.bump_sd) and i.bump_sd >= 0):
        raise ValueError("inference.bump_sd must be finite and >= 0 (0 = off)")
    if not (0 < i.bump_half_depth < 1):
        raise ValueError("inference.bump_half_depth must be in (0, 1)")
    if not (math.isfinite(i.bump_smooth_samples) and i.bump_smooth_samples >= 0):
        raise ValueError("inference.bump_smooth_samples must be finite and >= 0")
    _check_in(i.kernel_family, INFERENCE_KERNELS, "inference.kernel_family")
    _check_in(i.sgt_skew, SGT_SKEWS, "inference.sgt_skew")
    for name in ("sgt_log10_beta_bounds", "sgt_xi_bounds", "sgt_ln_zeta_bounds"):
        b = tuple(getattr(i, name))
        if not (len(b) == 2 and all(math.isfinite(float(x)) for x in b) and b[0] < b[1]):
            raise ValueError("inference.%s must be two finite numbers in increasing order, got %r" % (name, b))
    if not (i.sgt_xi_bounds[0] >= 0.0):
        raise ValueError("inference.sgt_xi_bounds must lie in xi >= 0 (the family's domain)")
    st = tuple(float(x) for x in i.sgt_start_shape)
    if not (len(st) == 3 and all(math.isfinite(x) for x in st) and st[0] > 0 and st[2] > 0):
        raise ValueError("inference.sgt_start_shape must be (beta, xi, zeta), finite, beta > 0, zeta > 0; got %r" % (st,))
    b_lo, b_hi = i.sgt_log10_beta_bounds
    z_lo, z_hi = i.sgt_ln_zeta_bounds
    if not (b_lo <= math.log10(st[0]) <= b_hi and i.sgt_xi_bounds[0] <= st[1] <= i.sgt_xi_bounds[1]
            and z_lo <= math.log(st[2]) <= z_hi):
        raise ValueError("inference.sgt_start_shape must lie inside the shape's bounds, got %r" % (st,))
    if not max(abs(float(z_lo)), abs(float(z_hi))) <= math.log(SGT_STRETCH_ALLOWANCE):
        raise ValueError("inference.sgt_ln_zeta_bounds must lie within +-ln(%g) = +-%.4f, where Block 49's lattices "
                         "do not change with zeta (D-232.2), got %r" % (SGT_STRETCH_ALLOWANCE,
                                                                        math.log(SGT_STRETCH_ALLOWANCE),
                                                                        (z_lo, z_hi)))
    if not (math.isfinite(i.sgt_reach_sigmas) and i.sgt_reach_sigmas >= i.line_reach_sigmas):
        raise ValueError("inference.sgt_reach_sigmas must be finite and >= line_reach_sigmas")
    if not _is_count(i.sgt_samples_per_fwhm, 2):
        raise ValueError("inference.sgt_samples_per_fwhm must be a whole number >= 2")
    if not (_is_count(i.cov_fine_factor, 0) and (i.cov_fine_factor == 0 or i.cov_fine_factor >= i.line_fine_factor)):
        raise ValueError("inference.cov_fine_factor must be 0 (the fit's own Jacobian) or a whole number >= "
                         "line_fine_factor")
    if not (len(i.cov_steps) == 7 and all(math.isfinite(float(x)) and float(x) > 0 for x in i.cov_steps)):
        raise ValueError("inference.cov_steps must be 7 finite steps > 0 (d, mu, v0, z_ax, log10 beta, xi, ln zeta)")
    _check_in(c.background_support, ("model", "unshaded", "square", "stripe"), "cleaning.background_support")
    _check_in(c.work_rank, ("line", "patch"), "cleaning.work_rank")
    for name in ("rank_bound_gl", "rank_max_tier2_gl", "rank_min_separation_um", "shadow_cache_mb"):
        val = float(getattr(c, name))
        if not (math.isfinite(val) and val >= 0.0):
            raise ValueError("cleaning.%s must be finite and >= 0, got %r" % (name, val))
    if isinstance(c.rank_examples, bool) or not isinstance(c.rank_examples, int) or c.rank_examples < 0:
        raise ValueError("cleaning.rank_examples must be an int >= 0, got %r" % (c.rank_examples,))

    def pair(b, positive):
        return (len(b) == 2 and all(math.isfinite(float(x)) for x in b) and b[0] < b[1]
                and (b[0] > 0 or not positive))

    ok = (c.patch_half_um > 0 and c.shadow_floor_gl >= 0 and math.isfinite(c.shadow_floor_gl)
          and _is_count(c.shadow_fine_factor, 1)
          and c.shadow_reach_sigmas > 0 and c.soma_mu_per_um >= 0 and math.isfinite(c.soma_z_um)
          and c.shadow_bin_sigmas >= 0 and math.isfinite(c.shadow_bin_sigmas)
          and c.close_lateral_um > 0 and c.close_defocus_um > 0 and c.clean_index_max > 0
          and c.tier_reach_um > 0 and c.over_background_gl >= 0
          and c.max_rounds >= 1 and 0 < c.stop_rel_d < 1 and c.refine_max_nfev >= 1
          and c.plane_half_range >= 0 and c.work_max_nodes >= 1 and c.work_peak_min_gl >= 0
          and math.isfinite(c.own_band_half_um) and c.own_band_half_um >= 0
          and math.isfinite(c.own_layer_um) and c.own_layer_um > 0
          and 0 < c.background_shadow_max < 1
          and c.shadow_ray_n_rho >= 1 and c.shadow_ray_n_psi >= 1
          and len(c.example_counts) == 5 and all(_is_count(n, 0) for n in c.example_counts)
          and len(c.neighbour_swc_types) >= 1
          and 0 < c.refine_xtol < 1 and 0 < c.refine_ftol < 1 and _is_count(c.refine_line_fine_factor, 1)
          and pair(c.refine_d_bounds_um, True) and pair(c.refine_mu_bounds_per_um, True)
          and pair(c.refine_shift_bounds_um, False) and pair(c.refine_dz_bounds_um, False))
    if not ok:
        raise ValueError("cleaning: a length, count, floor, stop rule or pair of bounds is out of range (SPEC Blocks 25-29)")
    ok = (_is_count(i.line_fine_factor, 1) and i.line_reach_sigmas > 0
          and pair(i.d_bounds_um, True) and pair(i.mu_bounds_per_um, True) and pair(i.v0_bounds_um, False)
          and pair(i.z_bounds_um, False) and len(i.multistart_factors) >= 1
          and all(math.isfinite(f) and f > 0 for f in i.multistart_factors)
          and i.plane_snr_min >= 0 and math.isfinite(i.plane_snr_min) and i.max_nfev >= 1
          and i.ray_n_rho >= 1 and i.ray_n_psi >= 1 and i.extrusion_cap_margin_um >= 0
          and i.tube_half_length_um > 0)
    if not ok:
        raise ValueError("inference: the fine factor, reach, a pair of bounds, the starts, the plane rule or the "
                         "evaluation budget is out of range (SPEC Blocks 26, 30)")


def _check_sigma_calibration(q: "SigmaCalibrationConfig") -> None:
    """The thick-node calibration's settings (SPEC Block 42): planes >= 1, starts inside their bounds, bounds finite
    and increasing, six steps > 0, max_nfev >= 1, ftol and xtol in (0, 1), workers >= 0."""
    def pair(b):
        return len(tuple(b)) == 2 and all(math.isfinite(float(x)) for x in b) and float(b[0]) < float(b[1])
    ok = (_is_count(q.half_planes, 1)
          and all(pair(b) for b in (q.d_bounds_um, q.mu_bounds_per_um, q.v0_bounds_um, q.z_bounds_um,
                                     q.sigma0_bounds_um, q.growth_scale_bounds))
          and q.sigma0_bounds_um[0] > 0 and q.growth_scale_bounds[0] > 0 and q.d_bounds_um[0] > 0
          and q.mu_bounds_per_um[0] > 0
          and q.sigma0_bounds_um[0] <= q.sigma0_start_um <= q.sigma0_bounds_um[1]
          and q.growth_scale_bounds[0] <= q.growth_scale_start <= q.growth_scale_bounds[1]
          and math.isfinite(q.start_ends_um) and q.start_ends_um > 0
          and math.isfinite(q.width_to_d) and q.width_to_d > 0
          and math.isfinite(q.hybrid_faint_factor) and q.hybrid_faint_factor > 0
          and len(tuple(q.diff_steps)) == 6 and all(math.isfinite(float(x)) and float(x) > 0 for x in q.diff_steps)
          and _is_count(q.max_nfev, 1)
          and all(math.isfinite(float(t)) and 0 < float(t) < 1 for t in (q.ftol, q.xtol))
          and _is_count(q.workers, 0))
    if not ok:
        raise ValueError("sigma_calibration: a plane count, bound, start, step, max_nfev, tolerance or workers is out "
                         "of range "
                         "(SPEC Block 42)")


def _check_step2(q: "Step2Config") -> None:
    """Step2Config (Blocks 52 to 60): the absorption among the rendered ones, a table family with the spline,
    ascending positive knots, ordered plane ranges, positive bounds, steps and counts, a fraction in [0, 1)."""
    _check_in(q.absorption, ABSORPTIONS, "step2.absorption")
    _check_in(q.kernel_family, ("gaussian_table_spline",), "step2.kernel_family")   # the near stage's tangent continuation needs the spline (D-265)
    _check_in(q.weights, STEP2_WEIGHTS, "step2.weights")
    kn, blur = tuple(float(x) for x in q.knots_um), tuple(float(x) for x in q.blur_sets_um)
    fp = tuple(q.far_planes)
    ok = (len(kn) >= 2 and all(math.isfinite(x) and x > 0 for x in kn) and all(b > a for a, b in zip(kn, kn[1:]))
          and math.isfinite(q.knot_min_margin_um) and q.knot_min_margin_um >= 0
          and math.isfinite(q.knot_max_um) and q.knot_max_um > 0
          and _is_count(q.near_planes, 1) and len(fp) == 2 and _is_count(fp[0], 1) and _is_count(fp[1], 1)
          and q.near_planes < fp[0] <= fp[1]
          and math.isfinite(q.z_ax_bound_um) and q.z_ax_bound_um > 0
          and _is_count(q.noise_replicates, 1) and _is_count(q.noise_curve_seed, 0)
          and _is_count(q.seed, 0) and _is_count(q.split_seed, 0)
          and math.isfinite(q.validation_fraction) and 0 <= q.validation_fraction < 1
          and all(math.isfinite(x) and x > 0 for x in (q.diff_step_knot_um, q.diff_step_z_um, q.diff_step_gamma))
          and _is_count(q.max_nfev, 1) and _is_count(q.depth_grid_points, 5) and _is_count(q.window_slabs, 1)
          and all(math.isfinite(float(t)) and 0 < float(t) < 1 for t in (q.fit_ftol, q.fit_xtol))
          and len(tuple(q.sigma0_bounds_um)) == 2 and 0 < q.sigma0_bounds_um[0] < q.sigma0_bounds_um[1]
          and all(math.isfinite(x) and x > 0 for x in (q.sigma0_bounds_um[1], q.gamma_max, q.box_half_near_um,
                                                       q.box_half_far_um))
          and 0 < q.render_tol < 1 and len(blur) >= 2 and all(b > a for a, b in zip(blur, blur[1:]))
          and q.sigma0_bounds_um[0] < blur[0] and math.isfinite(blur[-1])
          and math.isfinite(q.tube_half_length_um) and q.tube_half_length_um > 0 and _is_count(q.max_workers, 1))
    if not ok:
        raise ValueError("step2: knots ascending and > 0 (at least two); knot_min_margin_um >= 0; knot_max_um > 0; "
                         "near_planes >= 1 and < far_planes[0] <= far_planes[1]; z_ax_bound_um > 0; noise_replicates "
                         ">= 1; seeds >= 0; 0 <= validation_fraction < 1; the steps > 0; max_nfev >= 1; "
                         "0 < fit_ftol, fit_xtol < 1; window_slabs >= 1; depth_grid_points >= 5; 0 < sigma0_bounds_um[0] < [1]; gamma_max and the boxes > 0; "
                         "0 < render_tol < 1; blur_sets_um ascending, at least two, the first above sigma0_bounds_um[0]; "
                         "tube_half_length_um > 0; max_workers >= 1")


def _check_soma_view(q: "SomaViewConfig") -> None:
    """The soma view's settings (SPEC Block 44): lengths finite and > 0 (the margins >= 0), counts >= 1."""
    ok = (math.isfinite(q.half_um) and q.half_um > 0 and math.isfinite(q.z_margin_um) and q.z_margin_um >= 0
          and math.isfinite(q.focus_margin_um) and q.focus_margin_um >= 0
          and math.isfinite(q.focus_sigma_px) and q.focus_sigma_px > 0
          and _is_count(q.montage_step_planes, 1)
          and _is_count(q.montage_cols, 1))
    if not ok:
        raise ValueError("soma_view: a length, margin, sigma or montage count is out of range (SPEC Block 44)")


def _check_soma_fit(q: "SomaFitConfig") -> None:
    """The soma's forward model and fit (SPEC Blocks 45-46): counts whole and >= 1, lengths finite and > 0 (the mask's
    widening >= 0), far_slope "fit" or "fixed", bounds finite and increasing, tolerances in (0, 1), nine steps > 0."""
    def pair(b):
        return len(tuple(b)) == 2 and all(math.isfinite(float(x)) for x in b) and float(b[0]) < float(b[1])
    pos = (q.dzeta_um, q.plane_half_um, q.shift_xy_um, q.shift_z_um) + (() if q.region_radius_um is None
                                                                          else (q.region_radius_um,))
    ok = (_is_count(q.fine_factor, 1) and _is_count(q.plane_step, 1) and _is_count(q.max_nfev, 1)
          and all(math.isfinite(float(x)) and float(x) > 0 for x in pos)
          and math.isfinite(q.mask_widen_um) and q.mask_widen_um >= 0 and q.far_slope in ("fit", "fixed")
          and pair(q.axis_bounds_um) and q.axis_bounds_um[0] > 0 and pair(q.mu_bounds_per_um)
          and q.mu_bounds_per_um[0] >= 0 and pair(q.slope_bounds) and q.slope_bounds[0] >= 0
          and all(math.isfinite(float(t)) and 0 < float(t) < 1 for t in (q.ftol, q.xtol))
          and len(tuple(q.diff_steps)) == 9 and all(math.isfinite(float(x)) and float(x) > 0 for x in q.diff_steps)
          and math.isfinite(q.start_core_radii) and math.isfinite(q.start_far_radii)
          and 0 < q.start_core_radii < q.start_far_radii
          and math.isfinite(q.start_core_percentile) and 0 <= q.start_core_percentile <= 100
          and pair(q.start_ratio_clip) and 0 < q.start_ratio_clip[0] and q.start_ratio_clip[1] < 1
          and math.isfinite(q.start_ratio_none) and 0 < q.start_ratio_none < 1
          and math.isfinite(q.crop_margin_um) and q.crop_margin_um >= 0
          and math.isfinite(q.render_half_um) and q.render_half_um > 0
          and math.isfinite(q.region_radius_scale) and q.region_radius_scale > 0
          and q.background in SOMA_BACKGROUNDS and q.sigma0 in SOMA_SIGMA0_MODES
          and pair(q.sigma0_bounds_um) and q.sigma0_bounds_um[0] > 0
          and math.isfinite(q.sigma0_diff_step_um) and q.sigma0_diff_step_um > 0
          and len(tuple(q.c_grid_um)) >= 1 and all(math.isfinite(float(x)) for x in q.c_grid_um)
          and all(float(x) < float(y) for x, y in zip(q.c_grid_um[:-1], q.c_grid_um[1:]))
          and q.axis_bounds_um[0] <= float(q.c_grid_um[0]) and float(q.c_grid_um[-1]) <= q.axis_bounds_um[1]
          and isinstance(q.c_refine, bool) and (not q.c_refine or len(tuple(q.c_grid_um)) >= 2)
          and all(math.isfinite(float(x)) and float(x) >= 0 for x in (q.bgcheck_near_um, q.bgcheck_tol_gl))
          and math.isfinite(q.bgcheck_far_um) and q.bgcheck_far_um > 0
          and len(tuple(q.figure_planes_um)) >= 1 and all(math.isfinite(float(x)) for x in q.figure_planes_um))
    if not ok:
        raise ValueError("soma_fit: a count, length, far_slope, bound, tolerance, step or start setting is out of range "
                         "(SPEC Blocks 45-46)")


def _check_clearness(q: "ClearnessConfig") -> None:
    """The clearness screen's settings (SPEC Block 40): a plane count >= 0, positive lengths and factors, two
    levels in (0, 1) on either side of the half depth, thresholds finite and > 0, a depth floor >= 0."""
    lv = tuple(q.skew_levels)
    ok = (_is_count(q.focus_half_planes, 0)
          and math.isfinite(q.along_half_um) and q.along_half_um >= 0
          and math.isfinite(q.along_step_um) and q.along_step_um > 0
          and math.isfinite(q.smooth_samples) and q.smooth_samples >= 0
          and math.isfinite(q.window_um) and q.window_um > 0
          and len(lv) == 2 and all(math.isfinite(f) for f in lv) and 0.5 < lv[0] < 1 and 0 < lv[1] < 0.5
          and math.isfinite(q.outside_fwhm) and q.outside_fwhm > 0
          and all(math.isfinite(x) and x > 0 for x in (q.outside_max, q.skew_max, q.width_range_max,
                                                       q.depth_range_max, q.centre_range_max))
          and math.isfinite(q.min_depth_sd) and q.min_depth_sd >= 0
          and isinstance(q.judge_along, bool))
    if not ok:
        raise ValueError("clearness: a plane count, length, level, threshold, the depth floor or judge_along (a bool) "
                         "is out of range (SPEC Block 40)")


def _check_sgt(m: "MeasureConfig") -> None:
    """The SGT fit's settings (D-052.2, Block 12): ordered finite bounds with
    0 < w_lo, 0 < beta_lo and 0 <= xi_lo; positive lambda and IRLS tolerance;
    a cap and a budget of at least 1; at least one start shape; every start
    shape (beta, xi, zeta) and the start width inside the box."""
    (w_lo, w_hi), (b_lo, b_hi), (x_lo, x_hi), (z_lo, z_hi) = (m.sgt_w_bounds_um, m.sgt_beta_bounds,
                                                            m.sgt_xi_bounds, m.sgt_ln_zeta_bounds)
    edges = (w_lo, w_hi, b_lo, b_hi, x_lo, x_hi, z_lo, z_hi)
    if not all(math.isfinite(e) for e in edges) or not (0 < w_lo < w_hi and 0 < b_lo < b_hi and 0 <= x_lo < x_hi
                                                         and z_lo < z_hi):
        raise ValueError("measure.sgt_*_bounds: need finite 0 < w_lo < w_hi, 0 < beta_lo < beta_hi, "
                         "0 <= xi_lo < xi_hi and ln_zeta_lo < ln_zeta_hi")
    if not (m.sgt_lambda_um > 0 and m.sgt_irls_tol_um > 0) or m.sgt_irls_max_iter < 1 or m.sgt_max_nfev < 1:
        raise ValueError("measure: sgt_lambda_um and sgt_irls_tol_um must be > 0, sgt_irls_max_iter and "
                         "sgt_max_nfev >= 1")
    shapes = tuple(m.sgt_start_shapes) + (m.sgt_base_start_shape,)
    ok = len(m.sgt_start_shapes) >= 1 and all(len(s) == 3 for s in shapes)
    if ok:
        ok = all(b_lo <= s[0] <= b_hi and x_lo <= s[1] <= x_hi and s[2] > 0 and z_lo <= math.log(s[2]) <= z_hi
                 for s in shapes)
    if not ok:
        raise ValueError("measure.sgt_start_shapes / sgt_base_start_shape: at least one (beta, xi, zeta), each "
                         "inside sgt_beta_bounds, sgt_xi_bounds and exp(sgt_ln_zeta_bounds)")
    if not (w_lo <= m.sgt_start_w_um <= w_hi):
        raise ValueError("measure.sgt_start_w_um must lie within sgt_w_bounds_um")


def _check_iteration(m: "MeasureConfig") -> None:
    """The iteration's settings (D-042, D-044, D-052.3, D-069, Block 13): a
    finite line multiplier > 0; a round limit and a plane half-range that are
    integers >= 1 (5 and 5.0 pass; 5.5, True and "5" do not, as
    plane_iteration.check_iteration); a finite background margin >= 0; the
    first line's sample floor an odd integer >= 3."""
    def whole(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and float(x).is_integer()
    mult = m.iter_line_mult
    if not (isinstance(mult, (int, float)) and not isinstance(mult, bool) and math.isfinite(mult) and mult > 0):
        raise ValueError("measure.iter_line_mult must be finite and > 0, got %r" % (mult,))
    if not (whole(m.iter_max_rounds) and m.iter_max_rounds >= 1 and whole(m.iter_planes_half)
            and m.iter_planes_half >= 1):
        raise ValueError("measure.iter_max_rounds and iter_planes_half must be integers >= 1, got %r and %r"
                         % (m.iter_max_rounds, m.iter_planes_half))
    margin = m.iter_bg_margin_um
    if not (isinstance(margin, (int, float)) and not isinstance(margin, bool) and math.isfinite(margin)
            and margin >= 0):
        raise ValueError("measure.iter_bg_margin_um must be finite and >= 0, got %r" % (margin,))
    n = m.iter_min_first_samples
    if not (whole(n) and n >= 3 and int(n) % 2 == 1):
        raise ValueError("measure.iter_min_first_samples must be an odd integer >= 3, got %r" % (n,))


def _check_qtables(tables: Any) -> None:
    """renderer.jpeg_qtables: () or 1-4 tuples of 64 integers in [1, 65535].
    Tuples, not lists: the configuration is frozen and must stay hashable."""
    if not isinstance(tables, tuple) or len(tables) > 4:
        raise ValueError("renderer.jpeg_qtables must be a tuple of at most 4 tables (got %s); build it with "
                         "tuple(tuple(t) for t in tables)" % type(tables).__name__)
    for t in tables:
        if not (isinstance(t, tuple) and len(t) == 64
                and all(isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= 65535 for x in t)):
            raise ValueError("renderer.jpeg_qtables: every table is a tuple of 64 integers in [1, 65535]")
# [[/CFG-RANGES]]


# [[CFG-JSON-01]] a configuration as canonical JSON, and back
def _asdict(obj: Any) -> Dict[str, Any]:
    return {f.name: getattr(obj, f.name) for f in fields(obj)}


def _tuplify(value: Any) -> Any:
    """JSON lists back to tuples, nested lists included (renderer.jpeg_qtables)."""
    return tuple(_tuplify(v) for v in value) if isinstance(value, list) else value


# keys of older configuration files that no longer exist, with why and what replaced them
_LEGACY_KEYS = {
    ("renderer", "jpeg_qtables_file"): "it never was by the renderer: put the tables themselves in "
                                        "renderer.jpeg_qtables (camera_<specimen>.json, 'renderer')",
    ("phantom", "n_replicates"): "retired by D-062 (Block 14.2): the design is phantom.n_draws draws x "
                                 "phantom.n_realizations realizations; make the configuration again",
}


def canonical_json(obj: Any) -> str:
    """Deterministic JSON: sorted keys, no whitespace, tuples as lists."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def config_from_dict(d: Dict[str, Any]) -> DiameterConfig:
    """Rebuild a DiameterConfig from ``full_signature()`` (tuples restored,
    nested ones included). A legacy key is dropped when it is empty (it had
    no effect) and refused otherwise, with why [2026-10-07: renderer.jpeg_qtables_file
    was a path the renderer never read; 2026-10-21: phantom.n_replicates, Block 14.2]."""
    kwargs = {}
    for f in fields(DiameterConfig):
        sub = dict(d.get(f.name, {}))
        for (section, key), why in _LEGACY_KEYS.items():
            if section == f.name and key in sub:
                if sub.pop(key):
                    raise ValueError("%s.%s is no longer read (%s)" % (section, key, why))
        cls = f.default_factory  # type: ignore[attr-defined]
        tuple_fields = {g.name for g in fields(cls) if str(g.type).startswith("Tuple")}
        kwargs[f.name] = cls(**{k: (_tuplify(v) if k in tuple_fields else v) for k, v in sub.items()})
    cfg = DiameterConfig(**kwargs)
    cfg.validate()
    return cfg
# [[/CFG-JSON]]


def default_config() -> DiameterConfig:
    cfg = DiameterConfig()
    cfg.validate()
    return cfg


def _coerce(annotation: str, value: Any) -> Any:
    """An override in the field's declared form: lists to tuples (nested ones
    included), and an integer given for a float field to a float, so that 0 and
    0.0 give one configuration and one hash."""
    value = _tuplify(list(value)) if isinstance(value, tuple) else _tuplify(value)

    def num(x: Any) -> Any:
        return float(x) if isinstance(x, int) and not isinstance(x, bool) else x
    if annotation == "float":
        return num(value)
    if annotation.startswith("Tuple[float") and isinstance(value, tuple):
        return tuple(num(x) for x in value)
    if annotation.startswith("Tuple[Tuple[float") and isinstance(value, tuple):   # measure.sgt_start_shapes
        return tuple(tuple(num(x) for x in row) if isinstance(row, tuple) else row for row in value)
    return value


def with_overrides(cfg: DiameterConfig, overrides: Dict[str, Any]) -> DiameterConfig:
    """A copy of cfg with dotted fields replaced, for example
    {"phantom.d_range_um": [0.2, 6.0], "renderer.jpeg_qtables": [[...64...]]}:
    values are put in the field's declared form (_coerce), an unknown section or
    field raises ValueError naming it, and the result is validated. Used by the
    Colab notebook to write the production configuration (2026-10-07)."""
    sections = [f.name for f in fields(DiameterConfig)]
    new = cfg
    for key, value in overrides.items():
        section, _, name = str(key).partition(".")
        if section not in sections or not name:
            raise ValueError("override %r: expected 'section.field' with a section in %s" % (key, sections))
        sub = getattr(new, section)
        declared = {f.name: str(f.type) for f in fields(sub)}
        if name not in declared:
            raise ValueError("override %r: %s has no field %r" % (key, type(sub).__name__, name))
        new = dataclasses.replace(new, **{section: dataclasses.replace(sub, **{name: _coerce(declared[name], value)})})
    new.validate()
    return new
