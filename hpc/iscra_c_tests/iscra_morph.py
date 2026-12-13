"""iscra_morph.py -- the morphology rules shared by T1 and T2 of the ISCRA Class C tests.

Pure NumPy, no file writing, no plotting. Two rules live here so that T1 (the node counts per cell) and T2
(the stratified node sample) cannot drift apart:

1. The path distance from the soma (D-210.1). It is the rule that produced D-210's count on the pilot
   529878215 (5509 of 8496 dendrite nodes within 250 um): the loop of
   `checks/area_vs_axial_2026-11-22/node_spacing.py` on `sci/diameter-pipeline` (2026-11-22), copied here
   unchanged in substance. The soma's centre c is the mean of the type-1 nodes; a soma node has distance 0;
   any other node has its parent's distance plus the length of the segment to it, the segment starting at c
   when the parent is a soma node. A node with no path to a soma node keeps NaN (never "within").

2. The three classes of Allen's diameter d_A = 2 r (T2 of the handoff): thin d_A <= q1, middle
   q1 < d_A <= q2, thick d_A > q2, where (q1, q2) are the terciles (numpy.quantile, linear interpolation)
   of d_A over the pilot's nodes within 250 um. The same two thresholds are applied to every other cell.

Units: SWC coordinates and radii in um; distances in um.
Pure ASCII, LF line endings (hpc-python-compat).
"""
from __future__ import annotations

import numpy as np

DENDRITE_TYPES = (3, 4)     # SWC basal and apical dendrite
SOMA_TYPE = 1
BASAL_TYPE, APICAL_TYPE = 3, 4
CLASS_NAMES = ("thin", "middle", "thick")


def read_swc(path):
    """(ids int64, types int64, xyz float64 (n, 3) um, radius float64 um, parent ids int64) of an SWC file.

    Read with numpy.loadtxt and '#' comments, as node_spacing.py reads it. Raises ValueError on a file with
    fewer than 7 columns or no rows."""
    a = np.loadtxt(path, comments="#", ndmin=2)
    if a.size == 0 or a.shape[1] < 7:
        raise ValueError("%s: expected at least 7 columns, got shape %s" % (path, a.shape))
    return (a[:, 0].astype(np.int64), a[:, 1].astype(np.int64), a[:, 2:5].astype(float),
            a[:, 5].astype(float), a[:, 6].astype(np.int64))


def path_lengths(ids, types, xyz, parents):
    """Path distance (um) of every node from the soma's centre, D-210's rule (module docstring, item 1).

    Returns a float64 array of len(ids); NaN where a node has no path to a soma node. Raises ValueError when
    there is no soma node or a parent id is not a node id."""
    ids = np.asarray(ids)
    types = np.asarray(types)
    xyz = np.asarray(xyz, dtype=float)
    parents = np.asarray(parents)
    idx = {int(n): i for i, n in enumerate(ids)}
    soma = np.flatnonzero(types == SOMA_TYPE)
    if soma.size == 0:
        raise ValueError("no soma node (type %d)" % SOMA_TYPE)
    for p in parents:
        if int(p) != -1 and int(p) not in idx:
            raise ValueError("parent id %d is not a node id" % int(p))
    c = xyz[soma].mean(axis=0)
    pl = np.full(len(ids), np.nan)
    pl[soma] = 0.0
    changed = True
    while changed:                       # node_spacing.py's loop: passes until nothing changes
        changed = False
        for i in range(len(ids)):
            if np.isfinite(pl[i]) or int(parents[i]) == -1:
                continue
            j = idx[int(parents[i])]
            if np.isfinite(pl[j]):
                pl[i] = pl[j] + np.linalg.norm(xyz[i] - (c if types[j] == SOMA_TYPE else xyz[j]))
                changed = True
    return pl


def within_mask(types, pl, radius_um):
    """Dendrite nodes (types 3, 4) with path distance <= radius_um (NaN is never within)."""
    types = np.asarray(types)
    pl = np.asarray(pl, dtype=float)
    with np.errstate(invalid="ignore"):
        return np.isin(types, DENDRITE_TYPES) & (pl <= float(radius_um))


def stem_mask(types, parents, ids):
    """Dendrite nodes whose parent is a soma node (the first node of each stem). node_spacing.py counted
    segments, which leaves these out: its 'segments within 250 um' = N_250 - the stems' first nodes within."""
    types = np.asarray(types)
    idx = {int(n): i for i, n in enumerate(np.asarray(ids))}
    out = np.zeros(len(types), dtype=bool)
    for i, p in enumerate(np.asarray(parents)):
        if int(p) != -1 and types[idx[int(p)]] == SOMA_TYPE and types[i] in DENDRITE_TYPES:
            out[i] = True
    return out


def tercile_thresholds(d_allen_um):
    """(q1, q2): the terciles of d_A (numpy.quantile at 1/3 and 2/3, linear interpolation). Raises ValueError
    on fewer than 3 finite values."""
    d = np.asarray(d_allen_um, dtype=float)
    d = d[np.isfinite(d)]
    if d.size < 3:
        raise ValueError("need at least 3 finite diameters for terciles, got %d" % d.size)
    q1, q2 = np.quantile(d, [1.0 / 3.0, 2.0 / 3.0])
    return float(q1), float(q2)


def diameter_class(d_allen_um, thresholds):
    """Array of class names ('thin', 'middle', 'thick') for d_A against (q1, q2): thin d <= q1,
    middle q1 < d <= q2, thick d > q2. A non-finite d gets ''."""
    q1, q2 = float(thresholds[0]), float(thresholds[1])
    if not q1 <= q2:
        raise ValueError("thresholds must satisfy q1 <= q2, got %r" % (thresholds,))
    d = np.asarray(d_allen_um, dtype=float)
    out = np.full(d.shape, "", dtype=object)
    fin = np.isfinite(d)
    out[fin & (d <= q1)] = CLASS_NAMES[0]
    out[fin & (d > q1) & (d <= q2)] = CLASS_NAMES[1]
    out[fin & (d > q2)] = CLASS_NAMES[2]
    return out


def cell_counts(path, radius_um=250.0, thresholds=None):
    """The per-cell numbers of T1 from one SWC file -> dict (ints, floats; class counts only with thresholds)."""
    ids, types, xyz, radius, parents = read_swc(path)
    pl = path_lengths(ids, types, xyz, parents)
    dend = np.isin(types, DENDRITE_TYPES)
    inside = within_mask(types, pl, radius_um)
    stems = stem_mask(types, parents, ids)
    d_a = 2.0 * radius
    rec = dict(n_nodes=int(len(ids)), n_soma=int(np.sum(types == SOMA_TYPE)), n_dend=int(dend.sum()),
               n_basal=int(np.sum(types == BASAL_TYPE)), n_apical=int(np.sum(types == APICAL_TYPE)),
               n_unreached=int(np.sum(dend & ~np.isfinite(pl))),
               n_250=int(inside.sum()), n_250_basal=int(np.sum(inside & (types == BASAL_TYPE))),
               n_250_apical=int(np.sum(inside & (types == APICAL_TYPE))),
               n_stems=int(stems.sum()), n_250_stems=int(np.sum(inside & stems)),
               max_path_dend_um=float(np.nanmax(np.where(dend, pl, np.nan))) if np.any(dend & np.isfinite(pl))
               else float("nan"),
               median_d_allen_250_um=float(np.median(d_a[inside])) if inside.any() else float("nan"))
    rec["n_250_segments"] = rec["n_250"] - rec["n_250_stems"]      # node_spacing.py's count, for the cross-check
    if thresholds is not None:
        cls = diameter_class(d_a[inside], thresholds)
        for name in CLASS_NAMES:
            rec["n_250_" + name] = int(np.sum(cls == name))
    return rec, dict(ids=ids, types=types, d_allen_um=d_a, path_um=pl, inside=inside)
