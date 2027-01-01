"""The twins' evaluations -- Block 57 in specs/SPEC.md (section 5, "Step 2, wave 2"; D-292). Stub: the contract.

One evaluation is a twin's squared core widths under a trial table at a trial axis depth. Each twin is prepared once
(Block 54, amendment 1) and kept by one process; a store on disk (loading/step2_store.py) keeps every evaluation, so that
nothing is computed twice. No file access here.

Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

Key = Tuple[int, int]                                     # (cell_id, node_id)


@dataclass(frozen=True)
class Trial:
    """A trial table: stage "near" (tangent beyond the last knot, gamma None) or "far" (linear with slope gamma, um per
    um); sigma0_um = sigma_r(0) (um); theta_um: the widths at step2.knots_um (um)."""
    stage: str
    sigma0_um: float
    theta_um: Tuple[float, ...]
    gamma: Optional[float] = None


@dataclass(frozen=True)
class Item:
    """One evaluation asked for: the twin's key, the trial, the axis depth (um), and planes, n bools over twin.ks."""
    key: Key
    trial: Trial
    z_ax_um: float
    planes: Tuple[bool, ...]


@dataclass(frozen=True)
class Reading:
    """Block 55's twin_statistics for one item: (n,) arrays over twin.ks; NaN (n_ok 0) in a plane not asked for."""
    omega_um2: np.ndarray
    omega_sd_um2: np.ndarray
    n_ok: np.ndarray
    area_gl_um: np.ndarray
    bg_sd_gl: np.ndarray


def item_key(item: Item) -> str:
    """The item as one string, every number by repr: equal strings, equal evaluations (the store's key)."""
    raise NotImplementedError


def evaluate_one(prepared, twin, item: Item, noise_in_gl, scan_cfg, s2cfg) -> Reading:
    """step2_render.trial_renderer(scan_cfg.renderer, ...) for item.trial; prepared.render at item.z_ax_um on the planes asked
    for; step2_measure.twin_statistics under scan_cfg with the SDs noise_in_gl (n,) gl."""
    raise NotImplementedError


class TwinPool:
    """Context manager. twins: Block 53's Twin; scan_cfgs {cell_id: DiameterConfig}, the real scans' own; sigma_min_um
    {"near": um, "far": um}, the narrowest blur a trial will ask of each set; workers 1: in this process; store: a
    step2_store.EvaluationStore or None; log: a function of one string or None."""

    def __init__(self, twins: Sequence, scan_cfgs: Dict[int, object], s2cfg, sigma_min_um: Dict[str, float],
                 workers: int = 1, store=None, log: Optional[Callable[[str], None]] = None):
        raise NotImplementedError

    def evaluate(self, items: Sequence[Item], keep: bool = True) -> List[Reading]:
        """The readings in the order of the items: from the store where they are, else from the workers (then stored).
        keep False: a twin prepared for this call is freed as soon as its items are done."""
        raise NotImplementedError

    def release(self, keys: Optional[Sequence[Key]] = None) -> None:
        """Free these twins' prepared arrays (None: all)."""
        raise NotImplementedError

    def noise_in_gl(self, key: Key) -> np.ndarray:
        """(n,) gl: the noise SD put into each plane of the twin (step2_measure.noise_to_put_in)."""
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
