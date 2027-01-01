#!/usr/bin/env python3
"""End-to-end check of the correction (procedure s.3.10, last row; gate 2).

  phantoms  render and measure test phantoms at fixed diameters, with the
            other draws of the design (tilt, heading, mu, offsets) from a seed
            independent of the table's; rows to --out (CSV)
  evaluate  invert every retained test phantom with a bias table (its
            line-fit tilt and its fitted mu_hat d_hat, as at a real node;
            Block 14.5) and report d_tilde / d per diameter; the gate passes
            when every mean is within --tol of 1

The test phantoms come from the same renderer as the table unless another
generator is chosen (the ray world, Block 9); with the same generator the
check tests the Monte Carlo, the estimator and the inversion, not the
simulator (procedure s.3.10).

Examples (gate 2 since Block 14.6: draws x realizations, and no --alpha-range,
since a dark node is inverted like any other, D-030)
    python scripts/build_table.py run --draw-start 1 --draw-stop 49 --workers 2 --out-dir T --config-json configs/gate2_reduced.json
    python scripts/build_table.py merge --out-dir T --config-json configs/gate2_reduced.json
    python scripts/end_to_end.py phantoms --d 0.5,1,2,3 --reps 8 --seed 777 --out T/test.csv --config-json configs/gate2_reduced.json
    python scripts/end_to_end.py evaluate --table T/bias_table_<hash> --rows T/test.csv --config-json configs/gate2_reduced.json

--alpha-range lo,hi (draw mu on [lo/d, hi/d]) stays for a labelled comparison.

Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

import argparse
import dataclasses
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from allen_diameter import codes  # noqa: E402
from allen_diameter.analysis import invert, phantoms  # noqa: E402
from allen_diameter.loading import table_io  # noqa: E402
from build_table import load_config  # noqa: E402


# [[RUN-GATEPHAN-01]] the test phantoms of gate 2
def _one(args):
    cfg, seed, g, d = args
    row = phantoms.run_replicate(cfg, seed, g, 1, d_override_um=d)    # one realization per test phantom (Block 14.2)
    row["d_target_um"] = d
    return row


def phantom_config(cfg, d, alpha_range=None):
    """cfg, or, with alpha_range = (lo, hi), cfg with mu drawn on [lo / d, hi / d]: test phantoms of diameter
    d whose mu d stays in alpha_range (below the dark flag, as the nodes the table corrects)."""
    if alpha_range is None:
        return cfg
    lo, hi = alpha_range
    return dataclasses.replace(cfg, phantom=dataclasses.replace(cfg.phantom, mu_range_per_um=(lo / d, hi / d)))


def run_phantoms(cfg, diameters, reps, seed, out, workers=1, alpha_range=None):
    jobs = [(phantom_config(cfg, d, alpha_range), seed, k * reps + r + 1, d) for k, d in enumerate(diameters)
            for r in range(reps)]                       # draws from 1 (D-062's keys)
    if workers > 1:
        import multiprocessing
        with multiprocessing.Pool(workers) as pool:
            rows = pool.map(_one, jobs, chunksize=1)
    else:
        rows = [_one(j) for j in jobs]
    codes.beside(out)
    table_io.write_rows(rows, out)
    print("%d test phantoms -> %s" % (len(rows), out))
# [[/RUN-GATEPHAN]]


# [[RUN-GATE2-01]] gate 2: corrected over true diameter, per diameter
def evaluate(cfg, table_stem, rows_path, tol):
    table = table_io.load_table(table_stem)
    table.check_estimator(cfg)
    rows = table_io.read_rows(rows_path)
    ok_all = True
    print("d_um   n  in_S  inverted  mean(d_tilde/d)  sd     mean(d_hat/d)  verdict")
    for d in sorted({float(r["d_target_um"]) for r in rows}):
        sub = [r for r in rows if float(r["d_target_um"]) == d]
        kept = [r for r in sub if r["in_S"]]
        inv = [invert.invert_node(r["d_hat_um"], r["meas_phi_rad"], r["mu_hat_per_um"], table, cfg)
               for r in kept]                   # the node's own (d_hat, phi_hat, mu_hat), Block 14.5
        ratios = np.array([x.d_tilde_um / d for x in inv if math.isfinite(x.d_tilde_um)])
        raw = np.array([r["d_hat_um"] / d for r in kept])
        mean = float(ratios.mean()) if ratios.size else float("nan")
        good = ratios.size > 0 and abs(mean - 1) <= tol
        ok_all &= good
        print("%-5.2f %3d %5d %9d %16.4f %6.4f %14.4f  %s" % (d, len(sub), len(kept), ratios.size, mean,
              float(ratios.std()) if ratios.size else float("nan"), float(raw.mean()) if raw.size else float("nan"),
              "PASS" if good else "FAIL"))
    print("gate 2: %s (tolerance %g)" % ("PASS" if ok_all else "FAIL", tol))
    return ok_all
# [[/RUN-GATE2]]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("phantoms")
    p.add_argument("--d", required=True, help="comma-separated diameters (um)")
    p.add_argument("--reps", type=int, default=8)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--alpha-range", default="", help="lo,hi: draw mu on [lo/d, hi/d] for each diameter d")
    e = sub.add_parser("evaluate")
    e.add_argument("--table", required=True, help="table stem (without .npz/.json)")
    e.add_argument("--rows", required=True)
    # [[RUN-GATETOL-01]] the tolerance of gate 2
    e.add_argument("--tol", type=float, default=0.10)
    # [[/RUN-GATETOL]]
    for q in (p, e):
        q.add_argument("--config-json", default="")
    a = ap.parse_args(argv)
    codes.require()
    cfg = load_config(a.config_json)
    if a.cmd == "phantoms":
        ar = tuple(float(x) for x in a.alpha_range.split(",")) if a.alpha_range else None
        run_phantoms(cfg, [float(x) for x in a.d.split(",")], a.reps, a.seed, a.out, a.workers, ar)
        return 0
    return 0 if evaluate(cfg, a.table, a.rows, a.tol) else 1


if __name__ == "__main__":
    sys.exit(main())
