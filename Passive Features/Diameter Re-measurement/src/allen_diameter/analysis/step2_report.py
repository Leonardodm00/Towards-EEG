"""Step 2's report -- Block 59 in specs/SPEC.md (section 5, "Step 2, wave 2"; D-292).

The calibrated kernel with its uncertainty, the residuals twin by twin and plane by plane, and the summary that
step2_io.save_step2 writes. Reads Block 58's Step2Result and Block 53's twins; fits and renders nothing. No file access.

A width is the square root of a squared core width omega (um); a residual is the real width minus the twin's (um): above 0
the real dip is wider than its twin's.

Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

import dataclasses
import math
from typing import Dict, List, Sequence

import numpy as np

from ..config import RendererConfig
from ..model import kernel
from .step2_render import trial_renderer
from .step2_twins import ROLES, SETS

ROW_FIELDS = ("cell_id", "node_id", "set", "role", "offset", "width_um", "se_width_um", "twin_width_um", "twin_width_start_um",
              "residual_um", "entered", "removed")
# The field of a twin's width under each table, by HeldOut's names; the last one is for the summary only, not in ROW_FIELDS.
WIDTH_UNDER = {"fitted": "twin_width_um", "start": "twin_width_start_um", "sigma0_free": "twin_width_sigma0_free_um"}


def kernel_curve(result, s2cfg, delta_um) -> Dict[str, np.ndarray]:
    """{"delta_um" (m,), "sigma_um" (m,), "se_um" (m,), "sigma_start_um" (m,)}: sigma_r at each defocus (um, >= 0) under the
    calibrated table and under the start table (kernel.sigma_r), and the SE by the delta method from near.cov_cluster and
    far.se_cluster, the slope taken as uncorrelated with the knots; central differences of kernel.sigma_r in each unknown.

    The SE is 0 at delta = 0, where sigma_r(0) is held, and NaN wherever the kernel moves with an unknown that ended at its
    bound (it has no SE). Past the last knot the start goes on as its own trial says: with its slope for the stage "far", along
    its tangent for "near". ValueError: a delta negative or not finite; a calibrated table that is not the two fits'."""
    delta = np.atleast_1d(np.asarray(delta_um, dtype=np.float64))
    if delta.ndim != 1 or not np.all(np.isfinite(delta)) or np.any(delta < 0.0):
        raise ValueError("delta_um must be (m,), finite and >= 0 (um)")
    calibrated = dataclasses.replace(RendererConfig(), **result.table)      # only the kernel's fields are read
    table = np.asarray(calibrated.kernel_table_sigma_um, dtype=np.float64)
    slope = float(calibrated.kernel_continuation_slope)
    cov_knots = np.asarray(result.near.cov_cluster, dtype=np.float64)
    n = table.size - 1
    if cov_knots.shape != (n, n) or not np.allclose(table[1:], result.near.x, rtol=0.0, atol=1e-12) \
            or not abs(slope - result.far.gamma) <= 1e-12:
        raise ValueError("the calibrated table %r with slope %r is not that of the near fit, %r, and the far fit, %r"
                         % (tuple(table), slope, tuple(result.near.x), result.far.gamma))

    # [[KC2-BAND-01]] SE of the calibrated kernel at a defocus, first order
    h = 1e-5      # um (a knot), um per um (the slope): exact to about 1e-8, and too small to step over the floor near focus

    def sigma(step):
        """sigma_r with the unknowns, the knots and then the slope, moved by step (n + 1,)."""
        return kernel.sigma_r(delta, dataclasses.replace(
            calibrated, kernel_table_sigma_um=(table[0],) + tuple(table[1:] + step[:n]),
            kernel_continuation_slope=slope + step[n]))

    grad = np.stack([(sigma(h * e) - sigma(-h * e)) / (2.0 * h) for e in np.eye(n + 1)])          # (n + 1, m)
    cov = np.zeros((n + 1, n + 1))                         # the slope uncorrelated with the knots [PROVISIONAL]
    cov[:n, :n], cov[n, n] = cov_knots, float(result.far.se_cluster) ** 2
    known = np.isfinite(np.diag(cov))                      # False: an unknown that ended at its bound
    var = np.einsum("im,ij,jm->m", grad[known], cov[np.ix_(known, known)], grad[known])
    lost = np.any(np.abs(grad[~known]) > 1e-6, axis=0)     # True where such an unknown moves the kernel
    se = np.where(lost, np.nan, np.sqrt(np.maximum(var, 0.0)))
    # [[/KC2-BAND]]
    start = result.start
    start_kernel = trial_renderer(RendererConfig(), start.sigma0_um, start.theta_um, start.gamma, s2cfg, start.stage)
    return {"delta_um": delta, "sigma_um": np.asarray(sigma(np.zeros(n + 1)), dtype=np.float64), "se_um": se,
            "sigma_start_um": np.asarray(kernel.sigma_r(delta, start_kernel), dtype=np.float64)}


def _num(x):
    """x as a float, None when it is not finite (JSON has no NaN)."""
    return float(x) if math.isfinite(x) else None


def _nums(a):
    return [_num(x) for x in np.asarray(a, dtype=np.float64).reshape(-1)]


# [[KC2-RESROWS-01]] real and twin widths plane by plane, and their residual
def _over_planes(fit, by_key):
    """{key: (omega_sim_um2 (n,), entered (n,) bool)}: a stage's fit laid over all the planes of each of its twins; NaN and
    False in a plane the fit did not read. ValueError when the fit's rows are not these twins' planes."""
    out = {}
    for i, key in enumerate(fit.keys):
        here = np.asarray(fit.rows.twin) == i
        q = np.asarray(fit.rows.plane)[here]
        if key not in by_key or not np.array_equal(by_key[key].omega_um2[q], np.asarray(fit.rows.omega_um2)[here]):
            raise ValueError("the fit's rows for the twin %r do not hold that twin's widths" % (key,))
        sim, entered = np.full(by_key[key].ks.size, np.nan), np.zeros(by_key[key].ks.size, dtype=bool)
        sim[q], entered[q] = np.asarray(fit.omega_sim_um2)[here], True
        out[key] = (sim, entered)
    return out


def _rows(result, twins):
    """residual_rows' dicts with one field more: the twin's width with sigma_r(0) free (um or None)."""
    by_key = {(int(t.cell_id), int(t.node_id)): t for t in twins}
    final = {**_over_planes(result.near, by_key), **_over_planes(result.far, by_key)}
    free = _over_planes(result.near_sigma0_free, by_key)
    first = {}                         # a removed cell's twins stand only in the fit made before it was removed
    for fit in (result.near_first, result.far_first):
        first.update({} if fit is None else _over_planes(fit, by_key))
    held = {tuple(h.key): h for h in result.held_out}
    if len(by_key) != len(twins) or not set(held) <= set(by_key):
        raise ValueError("the twins given must be different, and hold every validation twin of the result")
    removed_cells = {s: {int(c) for c in result.outliers[s]["removed"]} for s in SETS}
    rows = []
    for key, t in by_key.items():
        omega_sim = {name: np.full(t.ks.size, np.nan) for name in WIDTH_UNDER}
        entered = np.zeros(t.ks.size, dtype=bool)
        if key in held:
            omega_sim.update(held[key].omega_sim_um2)
            entered = np.asarray(held[key].entered, dtype=bool)
        elif key in final:
            omega_sim["fitted"], entered = final[key]
            if key in free:
                omega_sim["sigma0_free"] = free[key][0]
        elif key in first:
            entered = first[key][1]
        with np.errstate(invalid="ignore", divide="ignore"):
            width = np.sqrt(t.omega_um2)
            se_width = t.se_omega_um2 / (2.0 * width)
            twin_width = {name: np.sqrt(omega_sim[name]) for name in WIDTH_UNDER}
        residual = width - twin_width["fitted"]
        for q in np.flatnonzero(np.isfinite(width)):
            row = dict(cell_id=key[0], node_id=key[1], set=str(t.set), role=str(t.role), offset=int(t.ks[q]) - int(t.k_star),
                       width_um=float(width[q]), se_width_um=_num(se_width[q]), residual_um=_num(residual[q]),
                       entered=bool(entered[q]), removed=key[0] in removed_cells[t.set])
            row.update({field: _num(twin_width[name][q]) for name, field in WIDTH_UNDER.items()})
            rows.append(row)
    return rows
# [[/KC2-RESROWS]]


def residual_rows(result, twins: Sequence) -> List[dict]:
    """One dict (ROW_FIELDS) per twin and plane with a finite real width: offset = k - k* (signed); widths are square roots of
    omega (um), se_width_um = se_omega / (2 width); twin_width_um under the final table (training twins at their fitted depth;
    None where not evaluated); residual_um = width - twin width; entered: the plane counts in its stage; removed: the twin's
    cell was left out.

    Plain Python values, in the order of the twins, then of their planes. None as well where Step2Result holds no width: a
    training twin's under the start table, and a removed cell's training twins' under the final one (they stand only in the fit
    made before the cell was removed). A near training twin's width is the near fit's, whose table goes on along its tangent past
    the last knot (D-265)."""
    return [{field: row[field] for field in ROW_FIELDS} for row in _rows(result, twins)]


# [[KC2-SUMMARY-01]] median and RMS residual, the validation ratio, a tested cell's SE
def _statistics(rows, field):
    """Median and root mean square (um) of width - twin width, the twin's width in this field; every plane counts once."""
    r = np.array([row["width_um"] - row[field] for row in rows])
    return dict(median_um=float(np.median(r)), rms_um=float(np.sqrt(np.mean(r ** 2))), n_planes=len(rows),
                n_twins=len({(row["cell_id"], row["node_id"]) for row in rows}), n_cells=len({row["cell_id"] for row in rows}))


def _by_offset(rows, field):
    """The statistics over the entered planes with a twin width in this field, all together and per |k - k*|; None without one."""
    rows = [row for row in rows if row["entered"] and row[field] is not None]
    if not rows:
        return None
    return dict(all_offsets=_statistics(rows, field),
                by_offset=[dict(offset=j, **_statistics([row for row in rows if abs(row["offset"]) == j], field))
                           for j in sorted({abs(row["offset"]) for row in rows})])


def _against_start(rows):
    """RMS residual under the fitted and under the start table over the same planes, and their ratio; None without a plane."""
    both = [row for row in rows if row["entered"] and row[WIDTH_UNDER["fitted"]] is not None
            and row[WIDTH_UNDER["start"]] is not None]
    if not both:
        return None
    fitted, start = (_statistics(both, WIDTH_UNDER[name]) for name in ("fitted", "start"))
    return dict(rms_fitted_um=fitted["rms_um"], rms_start_um=start["rms_um"],
                ratio=fitted["rms_um"] / start["rms_um"] if start["rms_um"] > 0.0 else None,
                n_planes=fitted["n_planes"], n_twins=fitted["n_twins"], n_cells=fitted["n_cells"])


def _cell_ses(fit):
    """{cell_id: SE (um) of the mean, over the cell's twins, of a twin's mean residual in this fit; None for one twin}."""
    residual = np.sqrt(fit.rows.omega_um2) - np.sqrt(fit.omega_sim_um2)
    values = {}
    for i, key in enumerate(fit.keys):
        mine = residual[(np.asarray(fit.rows.twin) == i) & np.isfinite(residual)]
        if mine.size:
            values.setdefault(int(key[0]), []).append(float(np.mean(mine)))
    return {c: float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else None for c, v in values.items()}
# [[/KC2-SUMMARY]]


def _cell_record(test, fit):
    """One set's cell test (cell_outliers.assess_set) for JSON, each cell with its SE in fit, the one that was tested."""
    ses = _cell_ses(fit)
    return dict(removed=[int(c) for c in test["removed"]], test_applied=bool(test["applied"]), n_cells=int(test["n_cells"]),
                min_cells=int(test["min_cells"]), alpha=_num(test["alpha"]), p_threshold=_num(test["p_threshold"]),
                tested=[dict(cell_id=int(c["specimen_id"]), n_twins=int(c["n_nodes"]), mean_um=_num(c["mean_um"]),
                             se_um=ses.get(int(c["specimen_id"])), z=_num(c["z"]), p=_num(c["p"]), removed=bool(c["removed"]))
                        for c in test["rows"]])


def _n_cells(keys):
    return len({key[0] for key in keys})


def _fit_record(fit):
    return None if fit is None else dict(
        n_twins=len(fit.keys), n_cells=_n_cells(fit.keys), n_planes=int(np.size(fit.rows.twin)), cost=_num(fit.cost),
        success=bool(fit.success), message=str(fit.message))


def _unknowns(names, values, se_twin, se_cell, at_bound):
    return {str(name): dict(value=_num(x), se_by_twin=_num(a), se_by_cell=_num(b), at_bound=bool(c))
            for name, x, a, b, c in zip(names, values, se_twin, se_cell, at_bound)}


def _keys(keys):
    return [[int(key[0]), int(key[1])] for key in keys]


def _notes(near, far, n_removed_validation):
    return [
        "SEs are first-order (sandwich) and CR0, without a correction for a small number of clusters: with few clusters they can "
        "be too small. se_by_twin takes the twins as the independent samples (near %d, far %d), se_by_cell the cells (near %d, "
        "far %d)." % (len(near.keys), len(far.keys), _n_cells(near.keys), _n_cells(far.keys)),
        "PROVISIONAL: past the last knot the SE of sigma_r takes the slope as uncorrelated with the knots, although the far fit "
        "holds the knots at the near fit's values and the depths fitted under them; the slope's SE leaves out their uncertainty.",
        "A residual is the real width minus the twin's (um), a width the square root of the squared core width. Medians and RMS "
        "take the planes that count in their stage and have a twin width, each once, without weights.",
        "Training twins are those of the last fit; their widths are kept under the final table and with sigma_r(0) free, not "
        "under the start table. With sigma_r(0) free there are near planes only. The near training twins' widths are the near "
        "fit's, whose table goes on along its tangent past the last knot.",
        "Every validation twin is counted, those of a cell removed from the fit included (near %d, far %d); validation_kept_cells "
        "leaves them out." % (n_removed_validation["near"], n_removed_validation["far"]),
        "A tested cell's mean residual and SE are over its training twins, in the fit that was tested (before any was removed)."]


def summary(result, twins: Sequence, cfg, s2cfg) -> dict:
    """JSON-ready: the table and the slope with both SEs, sigma_r(0) held and free, the cells removed, per set and role the median
    and RMS residual by |offset| with the numbers of planes, twins and cells, the same under the start table and with sigma_r(0)
    free, RMS fitted / RMS start of the validation twins per set, depths and unknowns at a bound, the evaluations made.

    Keys (widths in um, the slope gamma in um per um; None: no value):
      kernel       table (the calibrated kernel's fields of RendererConfig), knots_um, sigma0_held_um, start {sigma0_um, theta_um,
                   gamma}
      unknowns     near {theta1, theta2, theta3}, far {gamma}, near_sigma0_free {sigma0, theta1, theta2, theta3}; each {value,
                   se_by_twin, se_by_cell, at_bound}
      cells        per set {removed, test_applied, n_cells, min_cells, alpha, p_threshold, tested}; tested: a list of {cell_id,
                   n_twins, mean_um, se_um, z, p, removed}
      residuals    per set and role {n_planes_entered, fitted, start, sigma0_free}; the last three None or {all_offsets, by_offset},
                   each statistic {median_um, rms_um, n_planes, n_twins, n_cells}, in the list by_offset with its offset |k - k*|
      validation   per set None or {rms_fitted_um, rms_start_um, ratio, n_planes, n_twins, n_cells}, over the planes that have a
                   width under both tables; validation_kept_cells: the same without the cells removed from the set
      depths_at_bound       near and far {train, validation (under the fitted table)}, near_sigma0_free: lists of [cell_id, node_id]
      twins_without_result  the twins given that neither a fit nor the validation holds, [cell_id, node_id]
      fits         per fit None or {n_twins, n_cells, n_planes, cost, success, message}
      evaluations  the calls of the pool in each fit made, each over all its twins, and their total
      planes       spacing_um; near and far: the first and the last |k - k*| of the stage
      notes        what a reader has to know of these numbers, in words"""
    rows = _rows(result, twins)
    near, far, free = result.near, result.far, result.near_sigma0_free
    fits = {"near_first": result.near_first, "near": near, "near_sigma0_free": free, "far_first": result.far_first, "far": far}

    def chosen(s, role, kept_only):
        return [row for row in rows if row["set"] == s and row["role"] == role and not (kept_only and row["removed"])]

    groups = {s: {role: chosen(s, role, kept_only=role == "train") for role in ROLES} for s in SETS}
    evaluations = {name: int(fit.n_evaluations) for name, fit in fits.items() if fit is not None}
    with_result = {tuple(h.key) for h in result.held_out}.union(*(fit.keys for fit in fits.values() if fit is not None))
    at_bound = {s: {"validation": _keys(h.key for h in result.held_out if h.set == s and h.depth["fitted"].at_bound)} for s in SETS}
    at_bound["near"]["train"] = _keys(key for key, hit in zip(near.keys, near.z_at_bound) if hit)
    at_bound["far"]["train"] = _keys(key for key, depth in result.depths.items() if depth.at_bound)
    at_bound["near_sigma0_free"] = _keys(key for key, hit in zip(free.keys, free.z_at_bound) if hit)
    return dict(
        kernel=dict(table={k: v if isinstance(v, str) else _nums(v) if np.ndim(v) else _num(v) for k, v in result.table.items()},
                    knots_um=_nums(s2cfg.knots_um), sigma0_held_um=_num(near.trial.sigma0_um),
                    start=dict(sigma0_um=_num(result.start.sigma0_um), theta_um=_nums(result.start.theta_um),
                               gamma=None if result.start.gamma is None else _num(result.start.gamma))),
        unknowns=dict(near=_unknowns(near.names, near.x, near.se_cluster, near.se_cell, near.at_bound),
                      far=_unknowns(("gamma",), (far.gamma,), (far.se_cluster,), (far.se_cell,), (far.at_bound,)),
                      near_sigma0_free=_unknowns(free.names, free.x, free.se_cluster, free.se_cell, free.at_bound)),
        cells=dict(near=_cell_record(result.outliers["near"], result.near_first or near),
                   far=_cell_record(result.outliers["far"], result.far_first or far)),
        residuals={s: {role: dict(n_planes_entered=sum(row["entered"] for row in group),
                                  **{name: _by_offset(group, field) for name, field in WIDTH_UNDER.items()})
                       for role, group in groups[s].items()} for s in SETS},
        validation={s: _against_start(groups[s]["validation"]) for s in SETS},
        validation_kept_cells={s: _against_start(chosen(s, "validation", kept_only=True)) for s in SETS},
        depths_at_bound=at_bound,
        twins_without_result=_keys((t.cell_id, t.node_id) for t in twins if (t.cell_id, t.node_id) not in with_result),
        fits={name: _fit_record(fit) for name, fit in fits.items()},
        evaluations=dict(evaluations, total=sum(evaluations.values())),
        planes=dict(spacing_um=_num(cfg.acquisition.dz_um), near=[0, int(s2cfg.near_planes)], far=[int(j) for j in s2cfg.far_planes]),
        notes=_notes(near, far, {s: len({(row["cell_id"], row["node_id"]) for row in groups[s]["validation"] if row["removed"]})
                                 for s in SETS}))
