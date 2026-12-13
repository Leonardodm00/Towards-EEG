#!/usr/bin/env python3
"""T2, step 1: the stratified random sample of the pilot's nodes within 250 um, as an examples file.

The nodes: the pilot's dendrite nodes (types 3, 4) at path distance <= 250 um from the soma (D-210.1, D-210's
rule, iscra_morph.path_lengths), in three classes of Allen's diameter d_A = 2 r (thin, middle, thick: the
terciles of d_A over those nodes, iscra_morph). From each class --n-per-class nodes are drawn without
replacement by numpy.random.default_rng(--seed).choice; the seed is recorded.

The output is an examples file that `scripts/clean_cell.py clean --examples` reads (sci/diameter-pipeline):
example_ids, classes (node id -> class name, carried by clean into cleaning_<S>.json and by infer_nodes.py
into the `class` column of inference_<S>.csv), plus a "t2" record (seed, thresholds, the class sizes
N_250,k, the SWC's path and sha256).

GATE: the SWC must give the pilot's D-210 counts (N_dend 8496, N_250 5509, basal 3141, apical 2368), else
exit 3 ("T2 SAMPLE GATE FAIL"), unless --no-gate.

    python3 t2_sample_nodes.py --swc <the pilot's SWC> --specimen 529878215 --out t2_examples_529878215.json

Pure ASCII, LF line endings (hpc-python-compat).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import iscra_morph as M  # noqa: E402
from t1_node_counts import gate  # noqa: E402

DEFAULT_N = "33,33,34"     # thin, middle, thick: about 100 nodes, the extra one where the times spread most
DEFAULT_SEED = 20261213


def sample(ids_by_class, n_by_class, seed):
    """{class: sorted list of drawn ids}: numpy.random.default_rng(seed).choice per class, in CLASS_NAMES order,
    without replacement. Raises ValueError when a class holds fewer nodes than asked."""
    rng = np.random.default_rng(int(seed))
    out = {}
    for name in M.CLASS_NAMES:
        pool = np.asarray(ids_by_class[name], dtype=np.int64)
        k = int(n_by_class[name])
        if k > pool.size:
            raise ValueError("class %s holds %d nodes, %d asked" % (name, pool.size, k))
        out[name] = sorted(int(i) for i in rng.choice(pool, size=k, replace=False))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--swc", required=True, help="the pilot's SWC (the file the diameter pipeline reads)")
    ap.add_argument("--specimen", type=int, default=529878215)
    ap.add_argument("--out", required=True, help="the examples file to write (JSON)")
    ap.add_argument("--radius-um", type=float, default=250.0)
    ap.add_argument("--n-per-class", default=DEFAULT_N, help="'thin,middle,thick' counts (default %s)" % DEFAULT_N)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--no-gate", action="store_true", help="sample even if the D-210 counts are not reproduced")
    a = ap.parse_args(argv)

    n = [int(x) for x in a.n_per_class.split(",")]
    if len(n) != 3 or min(n) < 0:
        ap.error("--n-per-class needs three non-negative counts")
    rec, arr = M.cell_counts(a.swc, a.radius_um)
    ok, txt = gate(rec)
    line = "T2 SAMPLE GATE %s: %s %s" % ("PASS" if ok else "FAIL", a.specimen, txt)
    print("[t2-sample] " + line, flush=True)
    if not ok and not a.no_gate:
        print("[t2-sample] STOP: the SWC does not give D-210's counts (exit 3); --no-gate samples anyway",
              file=sys.stderr)
        return 3
    inside = arr["inside"]
    d_in = arr["d_allen_um"][inside]
    ids_in = arr["ids"][inside]
    thr = M.tercile_thresholds(d_in)
    cls = M.diameter_class(d_in, thr)
    ids_by_class = {name: ids_in[cls == name] for name in M.CLASS_NAMES}
    sizes = {name: int(ids_by_class[name].size) for name in M.CLASS_NAMES}
    drawn = sample(ids_by_class, dict(zip(M.CLASS_NAMES, n)), a.seed)
    example_ids = [i for name in M.CLASS_NAMES for i in drawn[name]]
    classes = {str(i): name for name in M.CLASS_NAMES for i in drawn[name]}
    with open(a.swc, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    out = dict(specimen=str(a.specimen), example_ids=example_ids, classes=classes,
               t2=dict(seed=int(a.seed), radius_um=float(a.radius_um), n_per_class=dict(zip(M.CLASS_NAMES, n)),
                       thresholds_um=[thr[0], thr[1]], class_sizes_250=sizes, n_250=int(rec["n_250"]),
                       n_dend=int(rec["n_dend"]), gate=line, swc=os.path.abspath(a.swc), swc_sha256=sha,
                       rule="D-210.1 path distance (iscra_morph.path_lengths); classes by the terciles of "
                            "d_A = 2 r over the nodes within the radius (iscra_morph.diameter_class)"))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    os.replace(tmp, a.out)
    print("[t2-sample] thresholds: thin d_A <= %.4f um < middle <= %.4f um < thick; class sizes within %.0f um: %s"
          % (thr[0], thr[1], a.radius_um, sizes), flush=True)
    print("[t2-sample] drawn (seed %d): %s -> %s" % (a.seed, {k: len(v) for k, v in drawn.items()}, a.out),
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
