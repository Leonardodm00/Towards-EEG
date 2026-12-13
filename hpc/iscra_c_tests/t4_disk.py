#!/usr/bin/env python3
"""T4 of the ISCRA Class C tests: disk per cell, from what is on davinci after T1 to T3 (and T2's Colab part).

Sizes are summed file by file (os.walk, symbolic links not followed: what `du -sb` reports), and printed with
their paths:
  archive   every cell's archive folder <ARCHIVE>/<group>/specimen_<id> -- the I_h fit's inputs (T1's cells)
  t3 fit    <OUT>/t3/runs/<label>/fit -- the outputs of one ih5 fit
  t2 prep   <OUT>/t2/prep -- the prepared inputs of T2's nodes (from Colab), per prepared node
  t2 fit    <OUT>/t2/fit -- the per-node fits' outputs (figures included), per node
  images    t2_machine.json (Colab): the crop cache the preparation of T2's nodes downloaded, per node
Per cell, a per-node size is multiplied by N_250 (T1's median and maximum over the liable cells; the pilot's
5509 without T1). The image figure is an upper bound: neighbouring nodes share crops.

    python3 t4_disk.py --archive "/davinci-1/home/ldellamea/Human Neurons Fitting" \\
        --out-root /davinci-1/home/ldellamea/iscra_c_tests

Writes <out-root>/t4/t4_disk.md and prints it. Standard library only.
Pure ASCII, LF line endings (hpc-python-compat).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import statistics
import sys

N250_PILOT = 5509     # D-210


def tree_bytes(path):
    """(files, bytes) under path, links not followed (du -sb's sum)."""
    n, b = 0, 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            p = os.path.join(root, name)
            if not os.path.islink(p):
                n += 1
                b += os.path.getsize(p)
    return n, b


def human(b):
    for unit, f in (("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if abs(b) >= f:
            return "%.2f %s" % (b / f, unit)
    return "%d B" % b


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--archive", required=True)
    ap.add_argument("--out-root", required=True, help="ISCRA_OUT: holds t1/, t2/, t3/")
    a = ap.parse_args(argv)
    L = ["# T4: disk per cell (davinci)", ""]

    # N_250 per cell from T1, when present
    t1_path = os.path.join(a.out_root, "t1", "t1_node_counts.csv")
    n250 = []
    cells = []
    if os.path.isfile(t1_path):
        with open(t1_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if str(r.get("liable", "")).lower() in ("true", "1"):
                    n250.append(int(float(r["n_250"])))
                    cells.append((r["specimen_id"], r["group"]))
    n_med = statistics.median(n250) if n250 else N250_PILOT
    n_max = max(n250) if n250 else N250_PILOT
    L.append("N_250 per cell: %s" % ("median %.0f, max %d over %d liable cells (T1)" % (n_med, n_max, len(n250))
                                     if n250 else "the pilot's 5509 (no T1 table found)"))
    L.append("")

    # archive per cell
    if not cells:
        for sdir in sorted(glob.glob(os.path.join(a.archive, "L?_*", "specimen_*"))):
            cells.append((os.path.basename(sdir).split("_", 1)[1], os.path.basename(os.path.dirname(sdir))))
    sizes = []
    for sid, grp in cells:
        p = os.path.join(a.archive, grp, "specimen_%s" % sid)
        if os.path.isdir(p):
            sizes.append((tree_bytes(p)[1], p))
    if sizes:
        b = [s for s, _p in sizes]
        L += ["archive (the ih5 fit's inputs), %d cells: median %s, max %s (%s), sum %s"
              % (len(b), human(statistics.median(b)), human(max(b)), max(sizes)[1], human(sum(b))), ""]

    # T3: one ih5 fit's outputs
    for run in sorted(glob.glob(os.path.join(a.out_root, "t3", "runs", "*", "fit"))):
        n, b = tree_bytes(run)
        L.append("t3 fit outputs: %s -- %d files, %s" % (run, n, human(b)))
    L.append("")

    # T2: prepared inputs and fit outputs, per node
    prep = os.path.join(a.out_root, "t2", "prep")
    fit = os.path.join(a.out_root, "t2", "fit")
    n_nodes_prep = len(glob.glob(os.path.join(prep, "cleaning_*_node*.npz")))
    n_nodes_fit = len(glob.glob(os.path.join(fit, "node_*")))
    if n_nodes_prep:
        n, b = tree_bytes(prep)
        L.append("t2 prepared inputs: %s -- %d files, %s for %d nodes = %s per node; x N_250 median %s, max %s"
                 % (prep, n, human(b), n_nodes_prep, human(b / n_nodes_prep), human(b / n_nodes_prep * n_med),
                    human(b / n_nodes_prep * n_max)))
    if n_nodes_fit:
        n, b = tree_bytes(fit)
        L.append("t2 fit outputs: %s -- %d files, %s for %d nodes = %s per node; x N_250 median %s, max %s"
                 % (fit, n, human(b), n_nodes_fit, human(b / n_nodes_fit), human(b / n_nodes_fit * n_med),
                    human(b / n_nodes_fit * n_max)))
    mj = os.path.join(prep, "t2_machine.json")
    if os.path.isfile(mj):
        with open(mj, encoding="utf-8") as f:
            m = json.load(f)
        per = m.get("image_bytes_per_node")
        if per:
            L.append("image data the preparation read (Colab cache, %d crops): %s per node; x N_250 median %s, max %s"
                     " (upper bound: neighbours share crops)"
                     % (m.get("crops_downloaded", 0), human(per), human(per * n_med), human(per * n_max)))
    if not (n_nodes_prep or n_nodes_fit):
        L.append("t2: nothing under %s yet" % os.path.join(a.out_root, "t2"))
    text = "\n".join(L) + "\n"
    os.makedirs(os.path.join(a.out_root, "t4"), exist_ok=True)
    with open(os.path.join(a.out_root, "t4", "t4_disk.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
