#!/usr/bin/env python3
"""Step 2 of the defocus kernel's calibration (Block 65 in specs/SPEC.md; section 5, "Step 2, wave 2"; D-292).

The kernel sigma_r(defocus) is fitted so that synthetic twins of the chosen nodes -- rendered through it, photographed by
the same camera, read by the same scan -- show the core widths of the real nodes, plane by plane. Near nodes give the table
(the widths at 0.28, 0.56 and 0.84 um), far nodes the slope beyond it; a quarter of the nodes is kept out of both fits and
checks them.

    python3 scripts/calibrate_step2.py run --survey-dir SURVEY --chosen-nodes CSV --calibration JSON --far-fit JSON
                                           --out DIR [--workers W] [--config-json J]

  --survey-dir     the survey's folder: <id>/calibration/scans_<id>.json for every cell of the list
  --chosen-nodes   the nodes, a CSV specimen_id,node_id (Block 52)
  --calibration, --far-fit   step 1's fits on the same nodes: s3c_chosen/calibration_pooled.json and far_fit_pooled.json of
                   "survey_cells.py pool --what calibration --chosen-nodes CSV"
  --out            a folder of its own for this run. Every evaluation of a twin is kept in <out>/evaluations, so the same
                   command run again goes on from where it stopped; a run with other nodes, settings or code is refused there
  --workers        processes; each twin stays in one of them, so the memory does not grow with their number

Writes step2.json (the kernel, both standard errors, the validation), residuals.csv (every twin and plane), kernel.csv (the
width at each defocus with its error), figures/*.png, codes_<digest>.json and sessions.jsonl (each session's machine and
library versions).

Memory: 25 to 140 MB a near twin and 60 to 240 MB a far one, the more the more it is tilted; all near twins of the fit are kept at
once, then all far ones: for the 219 nodes about 8 GB, and 0.3 GB more for each process.

Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")          # before numpy: one thread a process, the processes are the parallelism (Block 57)

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
for _p in (SRC, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from allen_diameter import codes  # noqa: E402
from allen_diameter.analysis import step2_pool, step2_report, step2_stages, step2_twins  # noqa: E402
from allen_diameter.loading import step2_io, step2_store  # noqa: E402
from build_table import load_config  # noqa: E402

# [[RUN-S2DEPENDS-01]] what a stored evaluation depends on besides its key
EVALUATED_BY = ("allen_diameter.analysis.step2_pool", "allen_diameter.analysis.step2_render",
                "allen_diameter.analysis.step2_measure")
EVALUATION_SETTINGS = ("absorption", "kernel_family", "knots_um", "noise_replicates", "noise_curve_seed", "seed",
                       "tube_half_length_um", "box_half_near_um", "box_half_far_um", "window_slabs", "render_tol", "blur_sets_um")
SCAN_SECTIONS = ("acquisition", "measure", "renderer", "phantom", "calibration")


def _sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode("ascii")).hexdigest()[:16]


def evaluation_identity(twins, scan_cfgs, s2cfg, sigma_min_um):
    """The store's identity (Block 57): step 2's settings that an evaluation reads, the narrowest blurs the twins are
    prepared for, each cell's scan configuration, each twin's held settings and real planes (not its role), and the
    source the evaluation runs through. The fits' own settings are not in it: changing them leaves the evaluations valid."""
    def twin_state(t):
        d = {k: v for k, v in dataclasses.asdict(t).items() if k != "role"}
        return {k: ([repr(float(x)) for x in v] if isinstance(v, np.ndarray) else v) for k, v in d.items()}
    return dict(
        settings={k: getattr(s2cfg, k) for k in EVALUATION_SETTINGS}, sigma_min_um=dict(sigma_min_um),
        cells={str(s): _sha({k: dataclasses.asdict(getattr(c, k)) for k in SCAN_SECTIONS}) for s, c in sorted(scan_cfgs.items())},
        twins={"%d_%d" % (t.cell_id, t.node_id): _sha(twin_state(t)) for t in twins},
        source=codes.source_digest(EVALUATED_BY))
# [[/RUN-S2DEPENDS]]


# [[RUN-S2TWINS-01]] the twins of step 2 and which are kept for validation
def load_twins(survey_dir, chosen, s2cfg, log=print):
    """(twins with their roles, {cell: the configuration its real scans were made with}) for chosen {cell: node ids}:
    Block 52's reader and Block 53's twins and split."""
    twins, scan_cfgs = [], {}
    for sid, ids in sorted(chosen.items()):
        cell = step2_io.load_cell(sid, os.path.join(survey_dir, str(sid), "calibration", "scans_%d.json" % sid))
        twins += step2_twins.build_twins(sid, cell.scans, cell.nodes, ids)
        scan_cfgs[sid] = cell.config
    twins = step2_twins.split_twins(twins, s2cfg.validation_fraction, s2cfg.split_seed)
    for which in step2_twins.SETS:
        mine = [t for t in twins if t.set == which]
        n_val = sum(t.role == "validation" for t in mine)
        log("%s twins: %d of %d cells; %d in the fit, %d kept for validation"
            % (which, len(mine), len({t.cell_id for t in mine}), len(mine) - n_val, n_val))
    return twins, scan_cfgs
# [[/RUN-S2TWINS]]


# [[RUN-S2NARROW-01]] the narrowest blur a trial can ask of a twin
def narrowest_blur(start, s2cfg):
    """{"near", "far"} um: sigma_r is never below sigma_r(0), which is the start table's, or the free one of the labelled
    comparison (its lower bound); the comparison is also read on the near planes of the far validation twins."""
    lowest = min(float(start["sigma_r0_um"]), float(s2cfg.sigma0_bounds_um[0]))
    return dict(near=lowest, far=lowest)
# [[/RUN-S2NARROW]]


def session_record(out_dir, workers, digest, log):
    """One line a session in <out_dir>/sessions.jsonl: when, on what, with which versions. Says when the libraries are not
    those of the session before (the stored evaluations stay: nothing of theirs is known to depend on the version)."""
    path = os.path.join(out_dir, "sessions.jsonl")
    now = dict(python=platform.python_version(), **{p: importlib.metadata.version(p) for p in ("numpy", "scipy", "pillow")})
    if os.path.exists(path):
        with open(path, encoding="ascii") as f:
            last = [json.loads(x) for x in f if x.strip()][-1]
        changed = ["%s %s -> %s" % (k, last["versions"].get(k), v) for k, v in now.items() if last["versions"].get(k) != v]
        if changed:
            log("libraries changed since the last session in this folder: %s" % ", ".join(changed))
    with open(path, "a", encoding="ascii") as f:
        f.write(json.dumps(dict(utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), versions=now, codes=digest,
                                workers=int(workers), cpus=os.cpu_count())) + "\n")


class Told:
    """The pool as the stages use it, with a line in the log at least every `every_s` seconds of work: a stage is one long
    silence otherwise."""

    def __init__(self, pool, store, log, every_s=120.0):
        self._pool, self._store, self._log, self._every_s = pool, store, log, every_s
        self._calls, self._last = 0, time.time()

    def evaluate(self, items, keep=True):
        start, before = time.time(), len(self._store)
        readings = self._pool.evaluate(items, keep=keep)
        self._calls += 1
        if time.time() - self._last >= self._every_s:
            self._last = time.time()
            self._log("    at work: request %d of this session, %d twins measured in %.0f s, %d measurements stored"
                      % (self._calls, len(self._store) - before, time.time() - start, len(self._store)))
        return readings

    def release(self, keys=None):
        self._pool.release(keys)


def _write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="ascii") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else r[k]) for k in fields})


def run(survey_dir, chosen_path, calibration_path, far_fit_path, out_dir, workers=1, config_json="", log=None,
        pool_class=step2_pool.TwinPool, figures=True):
    """The whole run; returns (result, summary). pool_class: the tests' stand-in."""
    t0 = time.time()
    if log is None:
        def log(m):
            print("[step2 %6.1f min] %s" % ((time.time() - t0) / 60.0, m), flush=True)
    cfg = load_config(config_json)
    s2 = cfg.step2
    chosen = step2_io.read_chosen_nodes(chosen_path)
    twins, scan_cfgs = load_twins(survey_dir, chosen, s2, log)
    start = step2_io.load_start(calibration_path, far_fit_path)
    sigma_min = narrowest_blur(start, s2)
    digest = codes.begin(out_dir)
    session_record(out_dir, workers, digest, log)
    store = step2_store.EvaluationStore(os.path.join(out_dir, "evaluations"),
                                        evaluation_identity(twins, scan_cfgs, s2, sigma_min), log)
    log("%d evaluations of an earlier session found" % len(store) if len(store) else "no evaluation stored yet")
    with pool_class(twins, scan_cfgs, s2, sigma_min, workers=workers, store=store, log=log) as pool:
        result = step2_stages.run_step2(Told(pool, store, log), twins, start, cfg, s2, log)
    # [[RUN-S2GRID-01]] the defocus at which the calibrated kernel is written
    dz = {c.acquisition.dz_um for c in scan_cfgs.values()}
    if len(dz) != 1:
        raise ValueError("cells with different plane spacings (um): %s" % sorted(dz))
    delta = np.arange(0.0, s2.far_planes[1] * dz.pop() + 0.011, 0.02)
    # [[/RUN-S2GRID]]
    curve = step2_report.kernel_curve(result, cfg, s2, delta)
    rows = step2_report.residual_rows(result, twins)
    summ = step2_report.summary(result, twins, cfg, s2)
    # [[RUN-S2KERNEL-01]] the kernel step 2 hands on
    kernel = dataclasses.replace(cfg.renderer, **result.table)
    # [[/RUN-S2KERNEL]]
    meta = dict(codes=digest, survey_dir=str(survey_dir), calibration=str(calibration_path), far_fit=str(far_fit_path),
                chosen_nodes={str(k): list(v) for k, v in sorted(chosen.items())}, step2_config=dataclasses.asdict(s2),
                validation=[[t.cell_id, t.node_id] for t in twins if t.role == "validation"],
                minutes_this_session=(time.time() - t0) / 60.0)
    step2_io.save_step2(os.path.join(out_dir, "step2.json"), kernel, summ, meta)
    _write_csv(os.path.join(out_dir, "residuals.csv"), step2_report.ROW_FIELDS, rows)
    fields = ("delta_um", "sigma_um", "se_um", "se_twin_um", "se_cell_um", "sigma_start_um")
    _write_csv(os.path.join(out_dir, "kernel.csv"), fields,
               [{k: "%.6g" % curve[k][i] for k in fields} for i in range(len(delta))])
    if figures:
        from allen_diameter.plotting import step2_figures
        paths = step2_figures.write_all(os.path.join(out_dir, "figures"), rows, curve, s2.knots_um, summ)
        log("%d figures -> %s" % (len(paths), os.path.join(out_dir, "figures")))
    def words(u, digits):
        return "%.*f +- %s" % (digits, u["value"], "(at its bound)" if u["se"] is None else "%.*f" % (digits, u["se"]))
    near, slope = summ["unknowns"]["near"], summ["unknowns"]["far"]["gamma"]
    log("the kernel's widths: " + ", ".join("%s um at %.2f um" % (words(near[n], 4), k) for n, k in zip(result.near.names, s2.knots_um))
        + "; the slope beyond: %s um per um (standard errors by %s)" % (words(slope, 3), {"larger": "twin or cell, the larger"}.get(
            summ["se_unit"], summ["se_unit"])))
    log("done -> %s" % os.path.join(out_dir, "step2.json"))
    return result, summ


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    for name in ("--survey-dir", "--chosen-nodes", "--calibration", "--far-fit", "--out"):
        r.add_argument(name, required=True)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--config-json", default="")
    a = ap.parse_args(argv)
    codes.require()
    run(a.survey_dir, a.chosen_nodes, a.calibration, a.far_fit, a.out, a.workers, a.config_json)
    return 0


if __name__ == "__main__":
    sys.exit(main())
