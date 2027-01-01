"""Step 2's report -- Block 59 in specs/SPEC.md (section 5, "Step 2, wave 2"; D-292). Stub: the contract.

The calibrated kernel with its uncertainty, the residuals twin by twin and plane by plane, and the summary that
step2_io.save_step2 writes. No file access.

Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

ROW_FIELDS = ("cell_id", "node_id", "set", "role", "offset", "width_um", "se_width_um", "twin_width_um", "twin_width_start_um",
              "residual_um", "entered", "removed")


def kernel_curve(result, s2cfg, delta_um) -> Dict[str, np.ndarray]:
    """{"delta_um" (m,), "sigma_um" (m,), "se_um" (m,), "sigma_start_um" (m,)}: sigma_r at each defocus (um, >= 0) under the calibrated table
    and under the start table (kernel.sigma_r), and the SE by the delta method from near.cov_cluster and far.se_cluster, the slope taken as
    uncorrelated with the knots; central differences of kernel.sigma_r in each unknown."""
    raise NotImplementedError


def residual_rows(result, twins: Sequence) -> List[dict]:
    """One dict (ROW_FIELDS) per twin and plane with a finite real width: offset = k - k* (signed); widths are square roots of omega (um), se_width_um
    = se_omega / (2 width); twin_width_um under the final table (training twins at their fitted depth; None where not evaluated);
    residual_um = width - twin width; entered: the plane counts in its stage; removed: the twin's cell was left out."""
    raise NotImplementedError


def summary(result, twins: Sequence, cfg, s2cfg) -> dict:
    """JSON-ready: the table and the slope with both SEs, sigma_r(0) held and free, the cells removed, per set and role the median and RMS
    residual by |offset| with the numbers of planes, twins and cells, the same under the start table and with sigma_r(0) free, RMS fitted / RMS start of the
    validation twins per set, depths and unknowns at a bound, the evaluations made."""
    raise NotImplementedError
