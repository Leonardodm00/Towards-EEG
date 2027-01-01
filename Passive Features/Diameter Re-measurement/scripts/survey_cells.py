#!/usr/bin/env python3
"""S3 across cells -- the resumable per-cell runner and its steps (Block 16.2
(g) in specs/SPEC.md and the blocks that add steps; D-085, D-085.12). Colab:
api.brain-map.org is blocked from the sandbox.

  run     for each cell of selection.csv (Block 16.1) -- or the one cell of
          row --task-index (a PBS array task, D-099) -- and each named step, in
          order: skip a step already done (its marker in <out>/<sid>/done/),
          unless --force names it (which also clears the markers of the
          steps after it); skip every step after `align` of a cell the
          alignment set aside, unless --include-set-aside; a step that raises
          is recorded as failed (errors.log has the traceback), the cell's
          later steps are skipped, and the next cell starts
  status  the table of every cell's steps, rebuilt from the markers

  pool    the pooled analyses over the cells: --what coverage (Block 17.3-17.5),
          --what inputs (Block 18.4-18.5), --what calibration (Block 19.4;
          with --chosen-nodes only the nodes the user chose, Block 65)

Steps (in their order)
  align   the cell's global alignment (Block 16.2): the minimum-intensity
          projection at level 4, align_translation with both flips, the
          null's score ratio, the fine stage at level 1 on the cell's box;
          set aside below the ratio threshold or on a search edge.
          <sid>/align/alignment_<sid>.json and overlay_<sid>.png; a hand-made
          <sid>/align/alignment_manual.json is used as given
  nodes   S3a's node sample and Block 13's measurement of it (Block 17.1-17.2):
          survey.nodes_mode, stratified (20 per bin of Allen's 2r, round-robin
          over the stretches) or all; <sid>/nodes/pilot_<sid>.csv (the per-node
          CSV with the background statistics) and pilot_summary_<sid>.json
  radius        Allen's dendrite diameters of the cell's SWC (Block 18.1): <sid>/radius/
  registration  the registration survey on list_stretches' suggestion (Block 18.2):
                <sid>/registration/ (s*, dz* and the verdict per node)
  camera        the camera inputs from the nodes' background (Block 18.3; after
                nodes): <sid>/camera/camera_<sid>.json
  calibration   the kernel calibration's scans of the cell (Block 19.3; after
                nodes): its candidates found over the whole cell from the
                trace (Block 10.C, D-112; the per-node CSV gives the typical
                background and absorption, and the candidates of a set whose
                calibration.<set>_candidates is "table"), a seeded order, at
                most survey.calib_scans_per_cell per set (D-088; 30, D-118.1):
                <sid>/calibration/scans_<sid>.json, <set>_search_<sid>.csv

Example (Colab, after Cell 11; on davinci scripts/pbs/survey_cells.pbs runs one cell per array task with
--task-index and --cache-per-cell, D-099)
    python scripts/survey_cells.py run --selection .../survey/selection.csv --out-dir .../survey \
        --cache-dir /content/drive/MyDrive/allen_cache --steps align
    python scripts/survey_cells.py status --out-dir .../survey
    python scripts/survey_cells.py run ... --steps align,nodes
    python scripts/survey_cells.py pool --out-dir .../survey --what coverage

Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
for _p in (SRC, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import allen_image_io as aio  # noqa: E402
import allen_image_plot as aip  # noqa: E402
from allen_diameter import codes  # noqa: E402
from allen_diameter.analysis import cell_alignment  # noqa: E402
from allen_diameter.loading import survey_io  # noqa: E402
from build_table import load_config  # noqa: E402


class AllenSource:
    """Allen's server through allen_image_io, the crops cached in cache_dir."""

    def __init__(self, cache_dir):
        self.cache_dir = cache_dir
        self.fetcher = aio.HttpFetcher(cache_dir=cache_dir)

    def swc_path(self, sid):
        return aio.fetch_swc(int(sid), self.cache_dir)

    def images(self, sid):
        return aio.list_images(int(sid))

    def subimage_rows(self, sid):
        """Every SubImage row with every field (Block 16.3)."""
        return aio.subimage_rows(int(sid))

    def planes(self, sid):
        return aio.plane_table(self.images(sid))


class Context:
    """One cell for the steps: its selection record, its folder, the source,
    and its context file (cell.json: the SWC path, the alignment). The steps
    after align read the SWC through swc_path() (D-286)."""

    def __init__(self, record, cell, source, reuse_search=None):
        self.record, self.cell, self.source = record, cell, source
        self.sid = cell.sid
        self.reuse_search = reuse_search or None   # Block 10.C.R (D-117.6): a folder of earlier searches to reuse
        self.data = cell.context()
        self.data.setdefault("selection", {k: record[k] for k in record})

    @property
    def alignment(self):
        return self.data.get("alignment")

    def set_aside(self):
        return bool((self.alignment or {}).get("set_aside"))

    # [[RUN-SWCSAME-01]] the SWC file the steps after align may read
    def swc_path(self):
        """The cell's SWC on this machine (D-286). The path `align` stored in cell.json when the file is there;
        otherwise (a cache on a disk that did not survive, a new Colab runtime: cell.json is on Drive, the cache on
        the runtime's own disk) the source fetches it again into its cache, and the stored path is updated. The
        file fetched again must have the stored file's name (Allen's file name carries the well-known file's id):
        the alignment was computed on that file, so another one fails the step."""
        stored = self.data.get("swc_path")
        if stored and os.path.exists(stored):
            return stored
        path = self.source.swc_path(self.sid)
        if stored and os.path.basename(path) != os.path.basename(stored):
            raise RuntimeError("the SWC of %d fetched again is %s, not %s, the file the alignment was computed on"
                               % (self.sid, os.path.basename(path), os.path.basename(stored)))
        if path != stored:
            self.data["swc_path"] = path
            self.save()
        return path
    # [[/RUN-SWCSAME]]

    def save(self):
        self.cell.save_context(self.data)


# ------------------------------------------------------------------ steps ---

def step_align(ctx, cfg):
    """Block 16.2: the cell's global alignment (D-085.2)."""
    sv, rho0, sid = cfg.survey, float(cfg.acquisition.res0_um), ctx.sid
    swc_path = ctx.source.swc_path(sid)
    ctx.data["swc_path"] = swc_path
    swc = aip.read_swc(swc_path)
    manual = ctx.cell.path_of("align", "alignment_manual.json")
    if os.path.exists(manual):
        # [[RUN-ALMANUAL-01]] a hand-made alignment replaces the automatic one
        m = survey_io.read_json(manual)
        rec = dict(method="manual", shift_x_px=float(m["shift_x_px"]), shift_y_px=float(m["shift_y_px"]),
                   flip_h_px=None if m.get("flip_h_px") is None else float(m["flip_h_px"]),
                   z0_um=float(m.get("z0_um", sv.align_z0_um)), set_aside=False, reasons=[], source=manual)
        # [[/RUN-ALMANUAL]]
    else:
        # [[RUN-ALAUTO-01]] projection, crops and seed of the automatic alignment
        images = ctx.source.images(sid)
        cands = cell_alignment.xy_projections(images, sv.projection_size_rel_tol)
        if cands.empty:
            raise RuntimeError("no xy projection among the SubImages of %d (types: %s)"
                               % (sid, sorted(set(str(t) for t in images["image_type"]))))
        arrays = [aio.fetch_whole(ctx.source.fetcher, row, sv.align_downsample)[0] for _, row in cands.iterrows()]
        k, rule, meds = cell_alignment.choose_projection(list(cands["image_type"]), arrays, sv.projection_xy_type)
        row = cands.iloc[k]

        def get_crop(left, top, width, height, q):
            return aio.fetch_crop(ctx.source.fetcher, int(row["id"]), left, top, width, height, q, rho0)[0]

        rng = np.random.default_rng([int(sv.selection_seed), int(sid)])
        rec, imgs = cell_alignment.align_record(swc, arrays[k], sv.align_downsample,
                                                (int(row["width"]), int(row["height"])), get_crop, rho0, sv, rng)
        # [[/RUN-ALAUTO]]
        rec["projection"] = dict(id=int(row["id"]), image_type=str(row["image_type"]), rule=rule, candidates=[
            dict(id=int(r["id"]), image_type=str(r["image_type"]), width=int(r["width"]), height=int(r["height"]),
                 median_gl=meds[i]) for i, (_, r) in enumerate(cands.iterrows())])
        from allen_diameter.plotting import survey_figures
        import matplotlib.pyplot as plt
        fig = survey_figures.alignment_overlay(swc, imgs, rec, title="specimen %d (%s)" % (sid, ctx.record.get("group")))
        fig.savefig(ctx.cell.path_of("align", "overlay_%d.png" % sid), dpi=110)
        plt.close(fig)
    rec["specimen_id"] = sid
    survey_io.write_json(ctx.cell.path_of("align", "alignment_%d.json" % sid), rec)
    ctx.data["alignment"] = survey_io.clean(rec)
    ctx.save()
    return dict(method=rec["method"], shift_x_px=rec["shift_x_px"], shift_y_px=rec["shift_y_px"],
                flip_h_px=rec["flip_h_px"], score_ratio=rec.get("score_ratio"), set_aside=rec["set_aside"],
                reasons=rec["reasons"])


def step_nodes(ctx, cfg):
    """Block 17.1-17.2: the node sample and its measurement (D-065.1, D-085.4)."""
    import run_cell
    from allen_diameter.analysis import s3_nodes, survey
    from allen_diameter.loading import swc_io, table_io
    sid = ctx.sid
    swc = swc_io.read_swc(ctx.swc_path())
    # [[RUN-NODES-01]] S3a's measurement of a cell's sampled nodes
    transform = cell_alignment.full_transform(ctx.alignment)
    ids, counts = s3_nodes.sample_nodes(swc, cfg, sid)
    if not ids:
        raise RuntimeError("no dendrite node sampled in %d (mode %s)" % (sid, cfg.survey.nodes_mode))
    planes = ctx.source.planes(sid)
    provider = run_cell.real_provider(ctx.source.fetcher, planes, cfg.acquisition.res0_um)
    meas = survey.measure_nodes(swc, provider, cfg, transform, None, ids, None, whole_stretches=False)
    rows = [survey.pilot_row(res, r_allen, cfg) for res, r_allen, _, _ in meas]
    stats = [survey.background_stats(provider, res, br, cfg) for res, _, br, _ in meas]
    for row, st in zip(rows, stats):
        row.update(bg_median_gl=st[0], bg_robust_sd_gl=st[1], bg_clipped_sd_gl=st[2], bg_unmasked_frac=st[3])
    summary = survey.summarize(rows, cfg)
    summary["background"] = survey.background_summary(stats)
    # [[/RUN-NODES]]
    summary.update(specimen=str(sid), mode=cfg.survey.nodes_mode, n_sampled=len(ids), transform=transform,
                   sample_counts={str(b): list(v) for b, v in counts.items()},
                   estimator_hash=cfg.signature_hash("estimator"))
    out_csv = ctx.cell.path_of("nodes", "pilot_%d.csv" % sid)
    table_io.write_rows(rows, out_csv)
    survey_io.write_json(ctx.cell.path_of("nodes", "pilot_summary_%d.json" % sid), summary)
    return dict(mode=cfg.survey.nodes_mode, n_sampled=len(ids), n_measured=len(rows),
                n_in_S=sum(1 for r in rows if r["in_S"]), csv=out_csv)


def _say_nodes(s):
    return "%s: %d sampled, %d measured, %d in S" % (s["mode"], s["n_sampled"], s["n_measured"], s["n_in_S"])


def step_radius(ctx, cfg):
    """Block 18.1: Allen's dendrite diameters of the cell's SWC (D-065.2, D-086)."""
    import allen_radius_distribution as ard
    sid = ctx.sid
    nodes, files = ard.collect([ctx.swc_path()], tuple(cfg.acquisition.dendrite_swc_types))
    for r in nodes + files:
        r["specimen"] = str(sid)
    ard.write_csv(ctx.cell.path_of("radius", "radius_nodes_%d.csv" % sid), nodes)
    ard.write_csv(ctx.cell.path_of("radius", "radius_summary_%d.csv" % sid), files)
    # [[RUN-RADIUS-01]] a cell's largest and 99th-percentile Allen diameter
    D = np.array([r["diameter_um"] for r in nodes], dtype=float)
    ok = np.isfinite(D)
    if not ok.any():
        raise RuntimeError("no dendrite node with a finite radius in %d" % sid)
    k = int(np.argmax(np.where(ok, D, -np.inf)))
    return dict(n=int(ok.sum()), max_um=float(D[k]), max_node_id=int(nodes[k]["node_id"]),
                p99_um=float(np.percentile(D[ok], 99.0)))
    # [[/RUN-RADIUS]]


def step_registration(ctx, cfg):
    """Block 18.2: the registration survey on list_stretches' suggestion (D-085.8)."""
    import list_stretches
    import registration_survey
    from allen_diameter.loading import swc_io
    sid, sv = ctx.sid, cfg.survey
    out_dir = os.path.dirname(ctx.cell.path_of("registration", "x"))
    swc = swc_io.read_swc(ctx.swc_path())
    # [[RUN-REGNODES-01]] the nodes registered in a cell
    _rows, info = list_stretches.run(swc, out_dir, sid, types=tuple(cfg.acquisition.dendrite_swc_types),
                                     per_type=sv.registration_per_type, min_nodes=sv.registration_min_nodes,
                                     log=lambda m: None)
    nodes = [int(n) for n in info["suggested_nodes"]]
    if not nodes:
        raise RuntimeError("no stretch of at least %d nodes to register in %d" % (sv.registration_min_nodes, sid))
    t = cell_alignment.full_transform(ctx.alignment)
    _res, summ = registration_survey.run(aip.read_swc(ctx.swc_path()), ctx.source.fetcher, ctx.source.planes(sid),
                                         nodes, out_dir, sid, cfg.acquisition.res0_um, cfg.acquisition.dz_um,
                                         shift_full_px=t["shift_full_px"], flip_y_full_h=t["flip_y_full_h"],
                                         z0_um=t["z0_um"], log=lambda m: None)
    # [[/RUN-REGNODES]]
    return dict(n_nodes=len(nodes), verdicts=summ.get("verdicts", {}), jitter=summ.get("suggested_jitter_um"))


def step_camera(ctx, cfg):
    """Block 18.3: the camera inputs from the nodes' background statistics (D-085.9)."""
    import camera_calibration
    sid = ctx.sid
    if not ctx.cell.done("nodes"):
        raise RuntimeError("camera needs the step nodes of %d (its background statistics)" % sid)
    out_dir = os.path.dirname(ctx.cell.path_of("camera", "x"))
    out = camera_calibration.run(ctx.source.cache_dir, out_dir, sid,
                                 pilot_summary=ctx.cell.path_of("nodes", "pilot_summary_%d.json" % sid), cfg=cfg)
    r = out.get("renderer", {})
    return dict(background_B_gl=r.get("background_B_gl"), noise_sd_gl=r.get("noise_sd_gl"),
                has_tables="jpeg_qtables" in r, notes=out.get("notes", []))


def step_calibration(ctx, cfg):
    """Block 19.3: the cell's calibration scans for the pooled kernel (D-088). The candidates are Block 10.C's
    (calibrate_kernel.cell_candidates, D-109, D-112): every node of the cell in either set judged from the trace,
    the cell's per-node CSV giving the typical background and absorption -- or that CSV's rows for a set whose
    calibration.<set>_candidates is "table"; the search's records go to <sid>/calibration/<set>_search_<sid>.csv."""
    import dataclasses
    import json
    import calibrate_kernel
    import run_cell
    from allen_diameter.analysis import calibration
    from allen_diameter.loading import calibration_io, swc_io, table_io
    sid = ctx.sid
    if not ctx.cell.done("nodes"):
        raise RuntimeError("calibration needs the step nodes of %d (its per-node CSV)" % sid)
    rows = table_io.read_rows(ctx.cell.path_of("nodes", "pilot_%d.csv" % sid))
    path = ctx.cell.path_of("calibration", "scans_%d.json" % sid)
    swc = transform = None
    if "cell" in calibrate_kernel.candidate_sources(cfg).values():
        swc = swc_io.read_swc(ctx.swc_path())
        transform = cell_alignment.full_transform(ctx.alignment)
    cand = calibrate_kernel.cell_candidates(swc, cfg, transform, rows, os.path.dirname(path), sid,
                                            log=lambda m: print("    %d %s" % (sid, m), flush=True),
                                            reuse_dir=ctx.reuse_search)       # D-117.6: Cell 15 reuses Cell 7's
    # config: the full configuration the scans are made with (D-278: Block 52's reader of step 2 needs it, as
    # calibrate_kernel.py real writes it)
    meta = dict(source="survey", specimen=str(sid), n_candidates=len(cand), codes=codes.digest(),
                calibration=dataclasses.asdict(cfg.calibration),
                max_per_set=int(cfg.survey.calib_scans_per_cell), config=json.loads(cfg.to_json()))
    if not cand:
        calibration_io.save_scans([], path, dict(meta, nodes=[], reasons_count={}))
        return dict(n_candidates=0, n_near=0, n_far=0, reasons={})
    if swc is None:
        swc = swc_io.read_swc(ctx.swc_path())
        transform = cell_alignment.full_transform(ctx.alignment)
    provider = run_cell.real_provider(ctx.source.fetcher, ctx.source.planes(sid), cfg.acquisition.res0_um)
    # [[RUN-CALCELL-01]] scan order and cap of a surveyed cell's calibration nodes
    out = calibration.scan_cell(swc, provider, cfg, transform, None, cand,
                                order_rng=np.random.default_rng([int(cfg.calibration.calib_order_seed), int(sid)]),
                                max_per_set=int(cfg.survey.calib_scans_per_cell))
    # [[/RUN-CALCELL]]
    scans = [sc for _, _, sc, _ in out if sc is not None]
    reasons = {}
    for _, _, _, rs in out:
        for r in rs:
            reasons[r] = reasons.get(r, 0) + 1
    nodes = calibration.node_records(out, swc, cfg)   # with each measured node's pilot values (D-117.5)
    calibration_io.save_scans(scans, path, dict(meta, nodes=nodes, reasons_count=reasons))
    return dict(n_candidates=len(cand), n_near=sum(1 for x in scans if x.set == "near"),
                n_far=sum(1 for x in scans if x.set == "far"), reasons=reasons)


def step_screening(ctx, cfg):
    """The screening export of one cell (SPEC section 5, "The screening export"; D-226, D-227, D-261, D-278): for
    every apt calibration node -- a node with a scan in the cell's scans file -- the crop of the image stack over
    the scan's planes is fetched, the node's view built (Block 61) and its sheet written (Block 62: each plane's
    image beside its profile along the measuring line, Allen's diameter on the plane at focus; a far node's sheet
    opens with that plane zoomed). Writes, under <sid>/screening/: <set>_<node_id>.png per node,
    screening_<sid>.npz (the views), screening_index_<sid>.csv and candidates_<sid>.csv (every apt node in the
    chosen-nodes format of step 2, for the user to cut down)."""
    import run_cell
    from allen_diameter.analysis import screening
    from allen_diameter.loading import calibration_io, screening_io
    from allen_diameter.plotting import screening_figures
    sid = ctx.sid
    if not ctx.cell.done("calibration"):
        raise RuntimeError("screening needs the step calibration of %d (its scans file)" % sid)
    scans, meta = calibration_io.load_scans(ctx.cell.path_of("calibration", "scans_%d.json" % sid))
    # [[RUN-SCREEN-01]] nodes, crops and planes of the screening sheets
    pairs = screening.apt_nodes(scans, meta.get("nodes", []))
    views_path = ctx.cell.path_of("screening", "screening_%d.npz" % sid)
    out_dir = os.path.dirname(views_path)
    views = []
    if pairs:
        provider = run_cell.real_provider(ctx.source.fetcher, ctx.source.planes(sid), cfg.acquisition.res0_um)
    for sc, rec in pairs:
        left, top, width, height = screening.crop_bounds(rec, sc.set, cfg)
        ks = np.asarray(sc.ks, dtype=int)
        patch = provider(left, top, width, height, int(ks[0]), int(ks[-1]))
        view = screening.node_view(sid, sc, rec, patch)
        zoom = float(cfg.survey.screening_near_half_um) if view.set == "far" else None
        screening_figures.write_node_sheet(view, screening.diameter_marks(view, float(cfg.survey.screening_mark_length_um)),
                                           screening.image_extent(view),
                                           float(cfg.acquisition.dz_um),
                                           os.path.join(out_dir, "%s_%d.png" % (view.set, view.node_id)),
                                           int(cfg.survey.screening_dpi), zoom_half_um=zoom)
        views.append(view)
    # [[/RUN-SCREEN]]
    screening_io.save_views(views_path, views)
    screening_io.write_index(os.path.join(out_dir, "screening_index_%d.csv" % sid), [screening.index_row(v) for v in views])
    screening_io.write_candidates(os.path.join(out_dir, "candidates_%d.csv" % sid), views)
    return dict(n_near=sum(1 for v in views if v.set == "near"), n_far=sum(1 for v in views if v.set == "far"),
                n_sheets=len(views))


def _say_calibration(s):
    return "%d candidates: %d near-field, %d far-field scans; reasons %s" % (s["n_candidates"], s["n_near"], s["n_far"],
                                                                          s["reasons"])


def _say_screening(s):
    return "%d sheets: %d near-field, %d far-field nodes" % (s["n_sheets"], s["n_near"], s["n_far"])


def _say_radius(s):
    return "%d nodes, max 2r %.2f um (node %d), p99 %.2f um" % (s["n"], s["max_um"], s["max_node_id"], s["p99_um"])


def _say_registration(s):
    j = s.get("jitter") or {}
    return "%d nodes, verdicts %s, robust SD xy %s, z %s" % (s["n_nodes"], s["verdicts"], j.get("jitter_xy_um"),
                                                              j.get("jitter_z_um"))


def _say_camera(s):
    return "B %s gl, noise SD %s gl, tables %s" % (s["background_B_gl"], s["noise_sd_gl"], "yes" if s["has_tables"] else "no")


def _say_align(s):
    return "shift (%.1f, %.1f) px, %s, ratio %s, %s%s" % (
        s["shift_x_px"], s["shift_y_px"], "flip" if s["flip_h_px"] is not None else "no flip",
        "%.2f" % s["score_ratio"] if s.get("score_ratio") is not None else "n/a", s["method"],
        "; SET ASIDE (%s)" % ",".join(s["reasons"]) if s["set_aside"] else "")


STEPS = {"align": step_align, "nodes": step_nodes, "radius": step_radius, "registration": step_registration,
         "camera": step_camera, "calibration": step_calibration, "screening": step_screening}
# [[RUN-STEPS-01]] order and default set of the survey's steps
ORDER = ("align", "nodes", "radius", "registration", "camera", "calibration", "screening")
DEFAULT_STEPS = ORDER[:-1]      # screening (D-278) runs when it is named: it exports images for the user's choice
# [[/RUN-STEPS]]
SAY = {"align": _say_align, "nodes": _say_nodes, "radius": _say_radius, "registration": _say_registration,
       "camera": _say_camera, "calibration": _say_calibration, "screening": _say_screening}


# ----------------------------------------------------------------- runner ---

def _status_row(cell, record, steps):
    row = dict(specimen_id=cell.sid, group=record.get("group", ""))
    for s in steps:
        row[s] = "done" if cell.done(s) else "pending"
    return row


def run(cfg, selection_path, out_dir, source, steps, cells=None, force=(), include_set_aside=False, log=print,
        task_index=None, source_for=None, reuse_search=None):
    """Block 16.2 (g). Returns the status rows. task_index (D-099.1): the one
    cell of that 0-based row of the selection, a PBS array task's; exclusive
    with cells; beyond the selection: ValueError. source_for (D-099.2): a
    callable sid -> source used in place of `source` for each cell (a crop
    cache per cell). reuse_search (Block 10.C.R, D-117.6): a folder whose
    candidate searches the calibration step reuses when they were made from
    the cell's trace under the same settings (Cell 15: Cell 7's folder)."""
    unknown = [s for s in list(steps) + list(force) if s not in STEPS]
    if unknown:
        raise ValueError("unknown steps %s (known: %s)" % (unknown, list(ORDER)))
    # [[RUN-CELLS-01]] the steps and cells one run takes
    steps = [s for s in ORDER if s in steps]
    sel = survey_io.read_selection(selection_path)
    if task_index is not None:
        if cells:
            raise ValueError("run: --task-index and --cells are exclusive")
        i = int(task_index)
        if i < 0 or i >= len(sel):
            raise ValueError("run: task index %d outside the selection of %d cells (rows 0-%d)"
                             % (i, len(sel), len(sel) - 1))
        sel = [sel[i]]
    if cells:
        sel = [r for r in sel if int(r["specimen_id"]) in set(int(c) for c in cells)]
    # [[/RUN-CELLS]]
    os.makedirs(out_dir, exist_ok=True)
    chash = cfg.signature_hash("full")
    rows = {}
    log("survey: %d cells, steps %s%s -> %s" % (len(sel), ",".join(steps), "; force " + ",".join(force) if force else "",
                                                 out_dir))
    for n, rec in enumerate(sel, start=1):
        cell = survey_io.CellDir(out_dir, rec["specimen_id"])
        # [[RUN-RESUME-01]] which steps of a cell run, or are skipped
        for s in force:                               # a forced step and every step after it run again
            gone = survey_io.clear_markers(cell, ORDER[ORDER.index(s):])
            if gone:
                log("  %d: markers cleared %s" % (cell.sid, ",".join(gone)))
        ctx = Context(rec, cell, source if source_for is None else source_for(cell.sid), reuse_search)
        row = _status_row(cell, rec, steps)
        failed = False
        for s in steps:
            if failed:
                row[s] = "skipped:after_failure"
                continue
            if cell.done(s):
                row[s] = "done"
                continue
            if s != "align" and ctx.alignment is None:
                row[s] = "skipped:no_alignment"
                continue
            if s != "align" and ctx.set_aside() and not include_set_aside:
                row[s] = "skipped:set_aside"
                continue
            t0 = time.perf_counter()
            try:
                summary = STEPS[s](ctx, cfg)
            except Exception as exc:          # noqa: BLE001 -- one cell's failure must not stop the survey (D-085.12)
                failed = True
                row[s], row["error"] = "failed", "%s: %s: %s" % (s, type(exc).__name__, exc)
                cell.log_error(s, traceback.format_exc())
                log("  [%d/%d] %d %s: FAILED %s" % (n, len(sel), cell.sid, s, row["error"]))
                continue
            survey_io.write_marker(cell, s, summary, time.perf_counter() - t0, chash, codes.digest())
            row[s] = "done"
            log("  [%d/%d] %d %s: %s (%.0f s)" % (n, len(sel), cell.sid, s, SAY.get(s, str)(summary),
                                                  time.perf_counter() - t0))
        # [[/RUN-RESUME]]
        rows[cell.sid] = row
        survey_io.write_status(out_dir, [rows[k] for k in rows], steps)
    counts = {}
    for r in rows.values():
        for s in steps:
            counts[(s, r[s].split(":")[0])] = counts.get((s, r[s].split(":")[0]), 0) + 1
    log("survey: %s -> %s" % (", ".join("%s %s %d" % (s, st, c) for (s, st), c in sorted(counts.items())),
                              os.path.join(out_dir, "status.csv")))
    return [rows[k] for k in rows]


def status(out_dir, selection_path="", log=print):
    """The status table from the markers alone (and cell.json's set-aside)."""
    if selection_path:
        sel = survey_io.read_selection(selection_path)
    else:
        sel = [dict(specimen_id=int(d), group="") for d in sorted(os.listdir(out_dir))
               if d.isdigit() and os.path.isdir(os.path.join(out_dir, d))]
    rows = []
    for rec in sel:
        cell = survey_io.CellDir(out_dir, rec["specimen_id"])
        row = _status_row(cell, rec, ORDER)
        al = cell.context().get("alignment") or {}
        if al.get("set_aside"):
            for s in ORDER[1:]:
                if row[s] == "pending":
                    row[s] = "skipped:set_aside"
        rows.append(row)
    path = survey_io.write_status(out_dir, rows, ORDER)
    for r in rows:
        log("  %-10s %-18s %s" % (r["specimen_id"], r["group"], " ".join("%s=%s" % (s, r[s]) for s in ORDER)))
    log("status: %d cells -> %s" % (len(rows), path))
    return rows


# ------------------------------------------------------------ pooled ---

# [[RUN-POOLED-01]] the cells a pooled analysis considers
def _cells(out_dir, selection_path=""):
    """The (cell folder, selection record) of the selection's cells, or of every cell folder in out_dir."""
    if selection_path:
        recs = survey_io.read_selection(selection_path)
    else:
        recs = [dict(specimen_id=int(d)) for d in sorted(os.listdir(out_dir))
                if d.isdigit() and os.path.isdir(os.path.join(out_dir, d))]
    out = []
    for rec in recs:
        cell = survey_io.CellDir(out_dir, rec["specimen_id"])
        sel = cell.context().get("selection") or rec
        out.append((cell, dict(sel, specimen_id=cell.sid)))
    return out
# [[/RUN-POOLED]]


# [[RUN-PHBAND-01]] the phantoms' points of the coverage band
def read_phantom_rows(paths):
    """The phantoms' fitted d_hat and mu_hat d_hat in S (Block 6's replicate CSVs), for Block 17.3's band."""
    from allen_diameter.loading import table_io
    c = table_io.read_columns(list(paths), ("d_hat_um", "mu_hat_per_um", "in_S"))
    d, m = c["d_hat_um"], c["mu_hat_per_um"]
    ok = c["in_S"] & np.isfinite(d) & np.isfinite(m) & (d > 0) & (m > 0)
    return dict(d_hat=d[ok], mud=(m * d)[ok])
# [[/RUN-PHBAND]]


def _flat(row, key, prefix):
    from allen_diameter.analysis.coverage import QUANTILES
    return {"q%02d_%s" % (round(100 * q), prefix): v for q, v in zip(QUANTILES, row.pop(key))}


def pool_coverage(cfg, out_dir, selection_path="", phantom_paths=(), log=print):
    """Block 17.3-17.5 over the cells with a `nodes` marker."""
    from allen_diameter.analysis import coverage
    from allen_diameter.loading import table_io
    from allen_diameter.plotting import survey_figures
    import matplotlib.pyplot as plt
    rows_by_cell, per_cell = [], {}
    # [[RUN-COVER-01]] the rows pooled for the coverage, S recomputed
    for cell, rec in _cells(out_dir, selection_path):
        if not cell.done("nodes"):
            continue
        rows = table_io.read_rows(cell.path_of("nodes", "pilot_%d.csv" % cell.sid))
        rows_by_cell.append((rec, rows))
    if not rows_by_cell:
        raise RuntimeError("pool coverage: no cell under %s has finished the step nodes" % out_dir)
    nodes = coverage.node_table(rows_by_cell)          # S recomputed from the rows' columns (D-098.3)
    for rec, rows in rows_by_cell:
        mine = [n for n in nodes if n["specimen_id"] == int(rec["specimen_id"])]
        per_cell[str(int(rec["specimen_id"]))] = dict(group=rec.get("group"), n=len(rows),
                                                      n_in_S=sum(1 for n in mine if n["in_S"]),
                                                      n_in_S_stored=sum(1 for n in mine if n["in_S_stored"]))
    # [[/RUN-COVER]]
    sel = coverage.selection_summary(nodes)
    log("coverage: S recomputed from the rows' fit_status, reg_verdict and flags (flags of S: %s) for %d of %d rows; "
        "%d now in S and %d now out of S against their stored in_S (CSVs written under another S)%s"
        % (", ".join(sel["flags"]), sel["n_recomputed"], sel["n_rows"], sel["n_now_in_S"], sel["n_now_out_of_S"],
           "; %d rows without those columns keep their stored in_S" % sel["n_stored_used"] if sel["n_stored_used"]
           else ""))
    phantom = read_phantom_rows(phantom_paths) if phantom_paths else None
    bins = coverage.coverage_table(nodes, cfg, phantom)
    ver = coverage.verdict(bins, cfg)
    dia = coverage.diameter_table(nodes)
    s3a = os.path.join(out_dir, "s3a")
    os.makedirs(s3a, exist_ok=True)
    flat = []
    for b in bins:
        b = dict(b)
        b.update(_flat(b, "q_ln_mud", "ln_mud"))
        b.update(_flat(b, "q_ln_alpha", "ln_alpha"))
        flat.append(b)
    table_io.write_rows(flat, os.path.join(s3a, "coverage.csv"))
    dflat = []
    for d in dia:
        d = dict(d)
        d.update(_flat(d, "q_d_hat", "d_hat_um"))
        d.update(_flat(d, "q_D_allen", "D_allen_um"))
        dflat.append(d)
    table_io.write_rows(dflat, os.path.join(s3a, "diameters.csv"))
    survey_io.write_json(os.path.join(s3a, "coverage.json"), dict(
        codes=codes.begin(s3a), bins=bins, verdict=ver, per_cell=per_cell, outside_S=coverage.outside_counts(nodes),
        selection=sel,
        mu_range_per_um=list(cfg.phantom.mu_range_per_um), dhat_bins_um=list(cfg.survey.coverage_dhat_bins_um),
        phantom_rows=list(phantom_paths), n_phantom_rows=None if phantom is None else int(phantom["d_hat"].size)))
    figs = survey_figures.coverage_figures(nodes, bins, cfg, phantom)
    figs["diameters"] = survey_figures.diameter_figure(nodes)
    for name, fig in figs.items():
        fig.savefig(os.path.join(s3a, "%s.png" % name), dpi=110)
        plt.close(fig)
    log("coverage: %d cells, %d nodes, %d in S and usable" % (len(rows_by_cell), len(nodes), ver["n_nodes"]))
    for b in bins:
        log("  d_hat %-8s n %5d (%3d cells)  inside %s  below %s  above %s  %s%s" % (
            b["bin"], b["n"], b["n_cells"], *("%.3f" % v if v == v else "  nan" for v in
                                               (b["share_inside"], b["share_below"], b["share_above"])),
            b["status"], "; phantoms %s" % b["status_phantom"] if b["status_phantom"] else ""))
    log("coverage: %s -- %s%s -> %s" % ("PASS" if ver["passed"] else "FAIL in %s" % ",".join(ver["failing"]),
                                       ver["rule"], "; too few in %s" % ",".join(ver["too_few"]) if ver["too_few"] else "",
                                       s3a))
    return bins, ver


def pool_inputs(cfg, out_dir, selection_path="", log=print):
    """Block 18.4-18.5 over the cells with the markers radius, registration, camera."""
    import matplotlib.pyplot as plt
    from allen_diameter.analysis import s3_inputs
    from allen_diameter.analysis.registration import registration_category
    from allen_diameter.loading import table_io
    from allen_diameter.plotting import survey_figures
    rad, jit, cam = [], [], []
    # [[RUN-INPUTS-01]] what each pooled simulator input is computed from
    for cell, rec in _cells(out_dir, selection_path):
        if cell.done("radius"):
            rows = table_io.read_rows(cell.path_of("radius", "radius_nodes_%d.csv" % cell.sid))
            rad.append(dict(specimen_id=cell.sid, node_ids=[int(r["node_id"]) for r in rows],
                            D_allen=[float(r["diameter_um"]) for r in rows]))
        if cell.done("registration"):
            res = survey_io.read_json(cell.path_of("registration", "registration_%d.json" % cell.sid))
            on = [v for v in res.values() if registration_category(v.get("verdict")) == "ON"]
            num = (lambda v: float("nan") if v is None else float(v))
            jit.append(dict(specimen_id=cell.sid, s_star=[num(v.get("lateral_offset_um")) for v in on],
                            dz_star=[num(v.get("z_offset_um")) for v in on]))
        if cell.done("camera"):
            r = survey_io.read_json(cell.path_of("camera", "camera_%d.json" % cell.sid)).get("renderer", {})
            cam.append(dict(specimen_id=cell.sid, background_B_gl=r.get("background_B_gl"),
                            noise_sd_gl=r.get("noise_sd_gl"), jpeg_qtables=r.get("jpeg_qtables")))
    if not (rad or jit or cam):
        raise RuntimeError("pool inputs: no cell under %s has finished radius, registration or camera" % out_dir)
    sug = dict(d_max=s3_inputs.d_max(rad) if rad else dict(value_um=None, note="no cell has finished radius"),
               jitter=s3_inputs.jitter(jit, cfg.survey.inputs_z0_flag_um) if jit else
               dict(jitter_xy_um=None, jitter_z_um=None, note="no cell has finished registration"),
               camera=s3_inputs.camera(cam) if cam else dict(background_B_gl=None, noise_sd_gl=None,
                                                             note="no cell has finished camera"))
    # [[/RUN-INPUTS]]
    s3b = os.path.join(out_dir, "s3b")
    os.makedirs(s3b, exist_ok=True)
    per = {}
    for r in (sug["d_max"].get("per_cell") or []):
        per.setdefault(r["specimen_id"], {}).update(max_2r_um=r["max_um"], max_node_id=r["node_id"], n_radius=r["n"])
    for r in (sug["jitter"].get("per_cell") or []):
        per.setdefault(r["specimen_id"], {}).update(n_on=r["n_on"], sd_xy_um=r["sd_xy_um"], sd_z_um=r["sd_z_um"],
                                                    median_dz_um=r["median_dz_um"], z0_flag=r["z0_flag"])
    for c in cam:
        per.setdefault(c["specimen_id"], {}).update(background_B_gl=c["background_B_gl"], noise_sd_gl=c["noise_sd_gl"],
                                                    has_tables=c["jpeg_qtables"] is not None)
    table_io.write_rows([dict(specimen_id=k, **v) for k, v in sorted(per.items())], os.path.join(s3b, "inputs_per_cell.csv"))
    survey_io.write_json(os.path.join(s3b, "inputs.json"), dict(
        codes=codes.begin(s3b),
        suggested=dict(phantom_d_max_um=sug["d_max"].get("value_um"), jitter_xy_um=sug["jitter"].get("jitter_xy_um"),
                       jitter_z_um=sug["jitter"].get("jitter_z_um"),
                       background_B_gl=sug["camera"].get("background_B_gl"),
                       noise_sd_gl=sug["camera"].get("noise_sd_gl"), jpeg_qtables=sug["camera"].get("jpeg_qtables")),
        d_max=sug["d_max"], jitter=sug["jitter"], camera=sug["camera"],
        note="suggestions only: Cell 8's DECIDED takes a value when the user writes it (D-065)"))
    fig = survey_figures.inputs_figure(rad, jit, cam, sug)
    fig.savefig(os.path.join(s3b, "inputs.png"), dpi=110)
    plt.close(fig)
    dm, jt, cm = sug["d_max"], sug["jitter"], sug["camera"]
    log("inputs: d_max %s um%s; jitter xy %s um, z %s um%s; background %s gl, noise SD %s gl, %s"
        % (dm.get("value_um"), " (cell %s, node %s; p99 %.2f, p99.5 %.2f um)" % (
            dm["specimen_id"], dm["node_id"], dm["p99_um"], dm["p99_5_um"]) if dm.get("value_um") is not None else "",
           jt.get("jitter_xy_um"), jt.get("jitter_z_um"),
           " (z0 flagged: %s)" % jt["z0_flagged"] if jt.get("z0_flagged") else "",
           cm.get("background_B_gl"), cm.get("noise_sd_gl"),
           "%d table set(s), the most common in %d cells" % (cm.get("n_table_sets", 0), len(cm.get("jpeg_cells", [])))))
    log("inputs: suggestions only (Cell 8 decides) -> %s" % s3b)
    return sug


OUTLIER_COLUMNS = ("set", "specimen_id", "n_nodes", "mean_um", "ref_mean_um", "sigma_b2_um2", "sigma_w2_um2", "sd_um",
                   "z", "p", "removed")


def _sqrt_or_nan(x):
    return math.sqrt(x) if x is not None and math.isfinite(x) and x >= 0 else float("nan")


def pool_calibration(cfg, out_dir, selection_path="", log=print, chosen=None):
    """Block 19.4: the cells' scans pooled round-robin, at most survey.calib_scans_per_cell from a cell and every
    cell's unless survey.calib_pool_max_per_set caps a set (D-118), then pooled_fits: Block 10's fit, Block 15's
    far-fit, Block 19.8's test of the cells and the figures on the pooled scans: one kernel (D-088.1). Results in
    <out_dir>/s3c. chosen ({specimen_id: node ids}; step 2's nodes, Block 65): only those nodes' scans, all of them, and
    the results in <out_dir>/s3c_chosen, so that the pool of every node stays."""
    from allen_diameter.analysis import calibration_pool
    from allen_diameter.loading import calibration_io
    # [[RUN-CALPOOL-02]] the cells and nodes whose scans enter the pooled kernel
    per_cell = []
    for cell, rec in _cells(out_dir, selection_path):
        if cell.done("calibration") and (chosen is None or cell.sid in chosen):
            per_cell.append((cell.sid, calibration_io.load_scans(cell.path_of("calibration", "scans_%d.json" % cell.sid))[0]))
    if not per_cell:
        raise RuntimeError("pool calibration: no cell under %s has finished the step calibration" % out_dir)
    if chosen is not None:
        per_cell = calibration_pool.chosen_scans(per_cell, chosen)
    pooled, meta = calibration_pool.pool_scans(per_cell, cfg)
    if chosen is not None and len(pooled) != sum(len(sc) for _, sc in per_cell):
        raise ValueError("the pool's caps (survey.calib_scans_per_cell %d, calib_pool_max_per_set %s) leave out chosen nodes "
                         "(%d of %d taken): give the survey's own configuration with --config-json"
                         % (cfg.survey.calib_scans_per_cell, cfg.survey.calib_pool_max_per_set, len(pooled),
                            sum(len(sc) for _, sc in per_cell)))
    # [[/RUN-CALPOOL]]
    s3c = os.path.join(out_dir, "s3c" if chosen is None else "s3c_chosen")
    os.makedirs(s3c, exist_ok=True)
    meta = dict(meta, source="pooled" if chosen is None else "pooled, chosen nodes", cells=[s for s, _ in per_cell],
                codes=codes.begin(s3c))
    calibration_io.save_scans(pooled, os.path.join(s3c, "scans_pooled.json"), meta)
    for which in ("near", "far"):
        m = meta["sets"][which]
        cap = "" if m["max_nodes"] is None else ", at most %d in all" % m["max_nodes"]
        log("pooled %s field: %d of %d scans taken (at most %d per cell%s) from %d cells %s -- %s" % (
            which, m["taken"], m["available"], m["max_per_cell"], cap, len(m["by_cell"]), m["by_cell"],
            "sufficient" if m["sufficient"] else "INSUFFICIENT (< %d, D-088.3)" % m["min_nodes"]))
    done, _outliers = pooled_fits(cfg, pooled, meta, s3c, log)
    log("pool calibration -> %s" % s3c)
    return meta, done


def pooled_fits(cfg, pooled, meta, s3c, log=print, figures=True):
    """Blocks 19.4-19.8 on the pooled scans already in s3c/scans_pooled.json (meta: its meta, with id_map):
    Block 10's fit and Block 15's far-fit; then Block 19.8 (D-120.3) tests every cell of each set on the fits'
    residuals (s3c/cell_outliers.json, .csv; also when calibration.cell_outlier_removal is false, which only stops
    the removal) and, when it removes a cell, keeps the first pass as
    calibration_pooled_all.json and far_fit_pooled_all.json (its two by-cell figures in s3c/figures_all), writes
    the scans without the removed cells' nodes of that set to s3c/scans_pooled_kept.json and runs both fits again
    on them; then the figures and kernel_law_by_cell.csv of the final pass. Returns (done, outliers): done
    {"fit", "far_fit"} of the final pass, outliers cell_outliers.cell_outliers's record (None when the near fit
    did not run)."""
    import argparse as _ap
    import calibrate_kernel
    from allen_diameter.analysis import calibration_pool
    from allen_diameter.analysis import calibration_report as CR
    from allen_diameter.analysis import cell_outliers as CO
    from allen_diameter.loading import calibration_io, cell_pool, survey_io
    sp, cp, fp = (os.path.join(s3c, x) for x in ("scans_pooled.json", "calibration_pooled.json", "far_fit_pooled.json"))
    cp_all, fp_all, kp = (os.path.join(s3c, x) for x in ("calibration_pooled_all.json", "far_fit_pooled_all.json",
                                                         "scans_pooled_kept.json"))
    for stale in (cp_all, fp_all, kp, os.path.join(s3c, "cell_outliers.json"), os.path.join(s3c, "cell_outliers.csv")):
        if os.path.exists(stale):                     # a previous run's conditional outputs never outlive it
            os.remove(stale)
    id_map = meta.get("id_map")

    # [[RUN-POOLFIT-01]] pooled near and far fits, outlying cells removed once
    def run_fits(scans_path):
        done = dict(fit=False, far_fit=False)
        for name, call in (("fit", lambda: calibrate_kernel.run_fit(cfg, scans_path, cp)),
                           ("far_fit", lambda: calibrate_kernel.run_far_fit(cfg, scans_path, cp, fp))):
            if name == "far_fit" and not done["fit"]:
                log("pooled far-fit not run: the near-field fit did not run")
                continue
            try:
                call()
                done[name] = True
            except SystemExit as exc:                 # run_fit and run_far_fit exit on a fit they cannot do
                log("pooled %s: %s" % (name, exc))
        return done

    def by_cell(scans, done, removed):
        return CR.kernel_law_by_cell(scans, cfg, calibration_io.load_calibration(cp),
                                     calibration_io.load_calibration(fp) if done["far_fit"] else None, id_map, removed)

    done = run_fits(sp)
    outliers, removed, scans_path, final = None, {}, sp, pooled
    if done["fit"]:                                   # the test always runs; cell_outlier_removal gates the removal
        kc = by_cell(pooled, done, None)
        outliers = CO.cell_outliers(kc, cfg)
        survey_io.write_json(os.path.join(s3c, "cell_outliers.json"), outliers)
        cell_pool.write_table(os.path.join(s3c, "cell_outliers.csv"),
                              [dict(r, set=w) for w in ("near", "far") for r in outliers[w]["rows"]], OUTLIER_COLUMNS)
        for which in ("near", "far"):
            rec = outliers[which]
            head = "cells that stand out (D-120.3): %s field, %d %s" % (which, rec["n_cells"],
                                                                        "cell" if rec["n_cells"] == 1 else "cells")
            if not rec["n_cells"]:
                continue
            if rec["n_cells"] < 3:                    # a cell's yardstick needs two other cells
                log("%s: no z (fewer than 3 cells)" % head)
                continue
            a = rec["anova"]
            head += " (between-cell SD %.4f um, within %.4f um)" % (_sqrt_or_nan(a["sigma_b2"]), _sqrt_or_nan(a["sigma_w2"]))
            if rec["applied"]:
                log("%s, p < %.3g / %d = %.2e: %s" % (head, rec["alpha"], rec["n_cells"], rec["p_threshold"],
                                                      "removed %s" % rec["removed"] if rec["removed"] else "none removed"))
            else:
                why = ("removal switched off (calibration.cell_outlier_removal false)"
                       if not cfg.calibration.cell_outlier_removal else "fewer than %d cells" % rec["min_cells"])
                log("%s: not applied (%s); the z are in cell_outliers.csv" % (head, why))
        removed = {w: list(outliers[w]["removed"]) for w in ("near", "far") if outliers[w]["removed"]}
        if removed:
            for path, keep in ((cp, cp_all), (fp, fp_all)):
                if os.path.exists(path):
                    os.replace(path, keep)
            if figures:
                from allen_diameter.plotting import calibration_figures as CF
                kc["removed"] = removed
                CF.write_by_cell(kc, os.path.join(s3c, "figures_all"))
            final = [sc for sc in pooled if calibration_pool.cell_of(sc.node_id, id_map)[0] not in removed.get(sc.set, ())]
            calibration_io.save_scans(final, kp, dict(meta, source="pooled, cells removed (D-120.3)", removed=removed))
            scans_path = kp
            log("pooled fits again without the removed cells (D-120.3) -> %s" % kp)
            done = run_fits(kp)
    # [[/RUN-POOLFIT]]
    if done["fit"] and figures:
        calibrate_kernel.run_figures(cfg, _ap.Namespace(scans=[scans_path], calibration=cp,
                                                        far_fit=fp if done["far_fit"] else "", patches=[],
                                                        out_dir=os.path.join(s3c, "figures"), no_node_figures=False,
                                                        removed=removed or None))
    if done["fit"]:
        kc = by_cell(final, done, removed)            # Block 19.5 (D-090.2): the residuals from the pooled law
        if kc is not None:
            cell_pool.write_table(os.path.join(s3c, "kernel_law_by_cell.csv"), kc["summary"], CR.BY_CELL_COLUMNS)
            for r in kc["summary"]:
                log("by cell: %s %s field: %d nodes, %d planes used; median residual %+.4f um (IQR %+.4f to %+.4f)" % (
                    "specimen %d" % r["specimen_id"] if r["specimen_id"] is not None else "cell", r["set"],
                    r["n_nodes"], r["n_points_used"], r["median_residual_um"], r["q25_residual_um"],
                    r["q75_residual_um"]))
    return done, outliers


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--selection", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--cache-dir", default="allen_cache")
    r.add_argument("--steps", default=",".join(DEFAULT_STEPS), help="comma-separated, from: %s (default: all but screening)" % ",".join(ORDER))
    r.add_argument("--cells", default="", help="comma-separated specimen ids (default: every selected cell)")
    r.add_argument("--task-index", type=int, default=None,
                   help="run the one cell of this 0-based row of the selection (a PBS array task; exclusive with --cells)")
    r.add_argument("--cache-per-cell", action="store_true",
                   help="cache each cell's crops and SWC under <cache-dir>/<specimen_id>/ (davinci: many small files)")
    r.add_argument("--force", default="", help="steps to run again (with every step after each)")
    r.add_argument("--include-set-aside", action="store_true")
    r.add_argument("--config-json", default="")
    r.add_argument("--reuse-search", default="",
                   help="a folder of earlier candidate searches (<set>_search_<id>.csv and .json) the calibration step "
                        "reuses when made from the same trace under the same settings (Cell 15: Cell 7's calibration/)")
    s = sub.add_parser("status")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--selection", default="")
    q = sub.add_parser("pool")
    q.add_argument("--out-dir", required=True)
    q.add_argument("--what", required=True, choices=("coverage", "inputs", "calibration"))
    q.add_argument("--selection", default="")
    q.add_argument("--chosen-nodes", default="",
                   help="with --what calibration: a CSV specimen_id,node_id (Block 52); only these nodes, results in s3c_chosen/")
    q.add_argument("--phantom-rows", nargs="*", default=[], help="Block 6 replicate CSVs: the phantoms' band")
    q.add_argument("--config-json", default="")
    a = ap.parse_args(argv)
    if a.cmd == "status":
        status(a.out_dir, a.selection)
        return 0
    codes.require()
    if a.cmd == "pool" and a.chosen_nodes and a.what != "calibration":
        ap.error("--chosen-nodes goes with --what calibration")
    if a.cmd == "pool" and a.what == "coverage":
        pool_coverage(load_config(a.config_json), a.out_dir, a.selection, a.phantom_rows)
        return 0
    if a.cmd == "pool" and a.what == "inputs":
        pool_inputs(load_config(a.config_json), a.out_dir, a.selection)
        return 0
    if a.cmd == "pool":
        from allen_diameter.loading import step2_io
        pool_calibration(load_config(a.config_json), a.out_dir, a.selection,
                         chosen=step2_io.read_chosen_nodes(a.chosen_nodes) if a.chosen_nodes else None)
        return 0
    cfg = load_config(a.config_json)
    split = (lambda text: [x.strip() for x in text.split(",") if x.strip()])
    source_for = (lambda sid: AllenSource(os.path.join(a.cache_dir, str(int(sid))))) if a.cache_per_cell else None
    codes.begin(a.out_dir)
    run(cfg, a.selection, a.out_dir, AllenSource(a.cache_dir), split(a.steps), [int(c) for c in split(a.cells)],
        split(a.force), a.include_set_aside, task_index=a.task_index, source_for=source_for,
        reuse_search=a.reuse_search or None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
