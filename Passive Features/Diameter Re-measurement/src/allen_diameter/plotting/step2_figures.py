"""Step 2's figures -- Block 60 in specs/SPEC.md (section 5, "Step 2, wave 2"; D-292). Stub: the contract.

Takes Block 59's outputs and returns matplotlib Figures; computes only the quartiles and the means it draws.

Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

from typing import List, Sequence, Tuple


def figure_kernel(curve, knots_um, summary):
    """sigma_r against defocus: the calibrated kernel with its +-1 SE band, the start table dashed, the knots with their SE bars, the slope's
    value and SE in words."""
    raise NotImplementedError


def figure_residuals(rows, summary):
    """The residual width (um) by |offset|, near and far panels: training and validation twins, medians and quartiles; the start table's medians
    in grey."""
    raise NotImplementedError


def figure_cells(rows, summary):
    """Each cell's mean residual (um) with its SE over the cell's twins, near and far panels; a removed cell marked."""
    raise NotImplementedError


def figure_nodes(rows, keys: Sequence[Tuple[int, int]], title: str):
    """A page of at most 20 twins: the real widths with their SE and the twin's line by plane offset, the start table's dashed."""
    raise NotImplementedError


def write_all(out_dir, rows, curve, knots_um, summary) -> List[str]:
    """Every figure as PNG in out_dir (the twins' pages by set, then cell, then node); the paths written."""
    raise NotImplementedError
