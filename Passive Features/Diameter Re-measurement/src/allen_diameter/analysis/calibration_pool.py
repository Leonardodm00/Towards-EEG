"""S3c's pooled calibration set: one defocus kernel calibrated on nodes of
several cells -- Block 19.2 and 19.4 in specs/SPEC.md (D-088). Bookkeeping
on PlaneScan lists; nothing here reads or writes a file.

  QUALIFIER    the factor of a qualified node id, q = specimen_id x QUALIFIER + node_id
  qualify      a cell's scans with their node ids qualified by the specimen
  pool_scans   per set, the cells' scans taken round-robin over the cells: at most
               survey.calib_scans_per_cell from a cell (D-118.1), and every cell's unless
               survey.calib_pool_max_per_set caps the set (D-118.2; D-088.3's 30 when set)
  chosen_scans the cells' scans reduced to the nodes the user chose (Block 65)
  sufficiency  whether a set holds the minimum number of nodes (D-088.3)
  cell_of      the specimen and SWC node of a (qualified) node id (Block 19.5)

Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

import dataclasses

# [[KCA-QUALID-01]] node id qualified by its specimen, and back
QUALIFIER = 10 ** 6


def qualify(scans, specimen_id):
    """The scans with node_id = specimen_id x QUALIFIER + node_id (two cells
    may share a node id; the fits carry one nuisance parameter per node)."""
    out = []
    for sc in scans:
        if not 0 <= int(sc.node_id) < QUALIFIER:
            raise ValueError("qualify: node id %d of specimen %d is outside [0, %d)" % (sc.node_id, specimen_id, QUALIFIER))
        out.append(dataclasses.replace(sc, node_id=int(specimen_id) * QUALIFIER + int(sc.node_id)))
    return out


def cell_of(node_id, id_map=None):
    """Block 19.5: (specimen id or None, SWC node id) of a node of a scans
    file -- the pooled file's map (meta.id_map: str(q) -> [s, n]) when it
    holds q, else (q // QUALIFIER, q % QUALIFIER) for q >= QUALIFIER, else
    (None, q): a node of one cell's file (Cell 7)."""
    q = int(node_id)
    if id_map and str(q) in id_map:
        s, n = id_map[str(q)]
        return int(s), int(n)
    if q >= QUALIFIER:
        return q // QUALIFIER, q % QUALIFIER
    return None, q
# [[/KCA-QUALID]]


# [[KCA-CHOSEN-01]] the chosen nodes' scans only
def chosen_scans(per_cell, chosen):
    """SPEC Block 65 (D-261.2, D-292): per_cell = [(specimen_id, scans)] reduced to the chosen nodes, {specimen_id:
    node ids}; the order of the cells and of each cell's scans is kept, a cell without a chosen node leaves. ValueError
    naming every chosen node that has no scan."""
    want = {int(s): {int(n) for n in ids} for s, ids in dict(chosen).items()}
    have = {int(s): {int(x.node_id) for x in sc} for s, sc in per_cell}
    missing = ["cell %d: %s" % (s, sorted(ids - have.get(s, set()))) for s, ids in sorted(want.items())
               if ids - have.get(s, set())]
    if missing:
        raise ValueError("chosen nodes without a calibration scan: %s" % "; ".join(missing))
    return [(s, [x for x in sc if int(x.node_id) in want[int(s)]]) for s, sc in per_cell if want.get(int(s))]
# [[/KCA-CHOSEN]]


# [[KCA-SUFFICE-01]] fewest nodes of a set
def sufficiency(n_nodes, cfg):
    """D-088.3: {sufficient, n_nodes, min_nodes, max_nodes}."""
    cal = cfg.calibration
    return dict(sufficient=bool(int(n_nodes) >= cal.calib_min_nodes_per_set), n_nodes=int(n_nodes),
                min_nodes=int(cal.calib_min_nodes_per_set), max_nodes=int(cal.calib_max_nodes_per_set))
# [[/KCA-SUFFICE]]


# [[KCA-POOL-01]] round-robin pool of the cells' scans
def pool_scans(per_cell, cfg):
    """Block 19.4: per_cell = [(specimen_id, scans in the cell's scan order)].
    Per set, the cells in increasing specimen id, round-robin -- each cell's
    first scan of the set, then each one's second -- with at most
    survey.calib_scans_per_cell scans from a cell (D-118.1) and, when
    survey.calib_pool_max_per_set is an integer M, at most M in all (D-088.3's
    rule at M = 30); None takes every cell's (D-118.2). Returns (pooled scans
    with qualified ids, meta: per set the counts by cell, the caps, the
    sufficiency, and the id map)."""
    per_cell_cap = int(cfg.survey.calib_scans_per_cell)
    pool_cap = cfg.survey.calib_pool_max_per_set
    cells = sorted((int(s), list(sc)) for s, sc in per_cell)
    pooled, meta = [], dict(sets={}, id_map={})
    for which in ("near", "far"):
        lists = [(s, [x for x in sc if x.set == which]) for s, sc in cells]
        n_avail = sum(len(x) for _, x in lists)
        lists = [(s, xs[:per_cell_cap]) for s, xs in lists]
        n_allowed = sum(len(x) for _, x in lists)
        if pool_cap is not None:
            n_allowed = min(n_allowed, int(pool_cap))
        taken, depth = [], 0
        while len(taken) < n_allowed:
            for s, xs in lists:
                if depth < len(xs) and len(taken) < n_allowed:
                    taken.append((s, xs[depth]))
            depth += 1
        by_cell = {}
        for s, sc in taken:
            q = qualify([sc], s)[0]
            pooled.append(q)
            meta["id_map"][str(q.node_id)] = [s, int(sc.node_id)]
            by_cell[str(s)] = by_cell.get(str(s), 0) + 1
        info = dict(available=n_avail, taken=len(taken), by_cell=by_cell, **sufficiency(len(taken), cfg))
        info.update(max_nodes=None if pool_cap is None else int(pool_cap), max_per_cell=per_cell_cap)
        meta["sets"][which] = info
    return pooled, meta
# [[/KCA-POOL]]
