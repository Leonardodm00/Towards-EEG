#!/usr/bin/env python3
"""T1 of the ISCRA Class C tests: the dendrite nodes within 250 um of path from the soma, for every cell.

For every cell of the archive -- each specimen_<id> directly under a group directory L<n>_exc or L<n>_inh
(D-281.1) -- its reconstruction.swc gives (iscra_morph.cell_counts):
  N_dend   the dendrite nodes (SWC types 3 and 4), basal and apical
  N_250    those whose path distance x from the soma satisfies x <= 250 um (D-210.1), basal and apical,
           and by class of Allen's diameter (thin / middle / thick, the pilot's terciles: T2's classes)
The path distance is D-210's rule (iscra_morph.path_lengths, copied from node_spacing.py).

GATE (the handoff's "check first"): on the pilot 529878215 the run must return N_dend = 8496 and
N_250 = 5509 (3141 basal, 2368 apical), D-210 [log]. If it does not, nothing is written and the exit
status is 3 ("T1 GATE FAIL ..."), unless --no-gate.

The liable set: every cell found, minus the four cells D-286 lists as set aside at the alignment
(low_score_ratio; --set-aside), minus the cells of --exclude-csv (columns specimen_id, reason: the user's own
reasons, e.g. "no usable planes"), minus cells whose SWC is missing or unreadable (reason given).
For Q4 every cell's row also lists which of the I_h fit's inputs its folder lacks (metadata.json,
reconstruction.swc, ss_pulses.npz, ls_sweeps.npz: what passive_fitting_hpc_fixed.load_cells_from_archive reads).

Outputs in --out: t1_node_counts.csv (one row per cell found), t1_summary.txt (the gate, the thresholds, the
liable set, the sum, median and maximum of N_250 over it). Nothing is simulated; seconds per cell, no
cluster time (run on the login node with t1_run.sh, or directly).

    python3 t1_node_counts.py --archive "/davinci-1/home/ldellamea/Human Neurons Fitting" --out OUT/t1
    python3 t1_node_counts.py --swc reconstruction.swc --specimen 529878215 --out OUT/t1   # one file

Exit status: 0 ok; 2 usage (no cell found, the pilot missing without --thresholds-um); 3 the gate failed.
Pure ASCII, LF line endings (hpc-python-compat).
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import iscra_morph as M  # noqa: E402

PILOT = 529878215
PILOT_EXPECT = dict(n_dend=8496, n_250=5509, n_250_basal=3141, n_250_apical=2368)     # D-210 [log]
SET_ASIDE_D286 = (571464200, 526785799, 569844159, 576084692)    # D-286: set aside at the alignment
GROUP_RE = re.compile(r"^L(\d)_(exc|inh)$")
COLUMNS = ("specimen_id", "group", "layer", "class", "liable", "reason", "n_nodes", "n_soma", "n_dend", "n_basal",
           "n_apical", "n_unreached", "n_250", "n_250_basal", "n_250_apical", "n_250_thin", "n_250_middle",
           "n_250_thick", "n_stems", "n_250_stems", "n_250_segments", "max_path_dend_um", "median_d_allen_250_um",
           "ih_inputs_missing", "swc_path")
IH_INPUTS = ("metadata.json", "reconstruction.swc", "ss_pulses.npz", "ls_sweeps.npz")   # the I_h fit's loader (Q4)


def find_cells(archive):
    """[(specimen_id, group, swc_path)] for every specimen_<id> directly under L<n>_exc / L<n>_inh, ids ascending."""
    out = []
    for gdir in sorted(glob.glob(os.path.join(archive, "L?_*"))):
        group = os.path.basename(gdir)
        if not (os.path.isdir(gdir) and GROUP_RE.match(group)):
            continue
        for sdir in sorted(glob.glob(os.path.join(gdir, "specimen_*"))):
            m = re.match(r"^specimen_(\d+)$", os.path.basename(sdir))
            if m and os.path.isdir(sdir):
                out.append((int(m.group(1)), group, os.path.join(sdir, "reconstruction.swc")))
    out.sort(key=lambda r: r[0])
    return out


def read_exclusions(path):
    """{specimen_id: reason} from a CSV with columns specimen_id, reason."""
    if not path:
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if rows and not {"specimen_id", "reason"} <= set(rows[0]):
        raise ValueError("%s: needs the columns specimen_id, reason" % path)
    return {int(r["specimen_id"]): str(r["reason"]).strip() or "excluded" for r in rows}


def gate(rec):
    """(passed, text) of the pilot check against PILOT_EXPECT."""
    bad = ["%s %d (expected %d)" % (k, rec.get(k, -1), v) for k, v in PILOT_EXPECT.items() if rec.get(k) != v]
    txt = ("N_dend %d, N_250 %d (basal %d, apical %d)"
           % (rec.get("n_dend", -1), rec.get("n_250", -1), rec.get("n_250_basal", -1), rec.get("n_250_apical", -1)))
    return (not bad), txt + ("" if not bad else "; differs: " + ", ".join(bad))


def fmt(x):
    if isinstance(x, float):
        return "" if not np.isfinite(x) else "%.4f" % x
    return x


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--archive", help="archive root holding L<n>_exc / L<n>_inh / specimen_<id>/reconstruction.swc")
    src.add_argument("--swc", help="one SWC file (with --specimen); no liable set")
    ap.add_argument("--specimen", type=int, default=None, help="the specimen id of --swc")
    ap.add_argument("--out", required=True, help="output folder")
    ap.add_argument("--radius-um", type=float, default=250.0, help="path-distance cut, um (D-210.1: 250)")
    ap.add_argument("--pilot", type=int, default=PILOT, help="the pilot specimen (gate and thresholds)")
    ap.add_argument("--thresholds-um", default="", help="'q1,q2': the diameter classes' thresholds (um); default: "
                    "the terciles of the pilot's Allen diameters within --radius-um")
    ap.add_argument("--set-aside", default=",".join(str(s) for s in SET_ASIDE_D286),
                    help="ids set aside at the alignment (default: D-286's four); '' for none")
    ap.add_argument("--exclude-csv", default="", help="CSV specimen_id,reason of further exclusions (the user's)")
    ap.add_argument("--no-gate", action="store_true", help="write the table even if the pilot check fails")
    a = ap.parse_args(argv)

    t0 = time.time()
    if a.swc:
        if a.specimen is None:
            ap.error("--swc needs --specimen")
        cells = [(int(a.specimen), "", a.swc)]
    else:
        cells = find_cells(a.archive)
        if not cells:
            print("[t1] FATAL: no specimen_<id> under %s/L?_exc or L?_inh" % a.archive, file=sys.stderr)
            return 2
    print("[t1] %d cell(s) found%s" % (len(cells), "" if a.swc else " under %s" % a.archive), flush=True)

    # The thresholds: given, or the pilot's terciles (D-210's nodes within the radius).
    by_id = {sid: (grp, path) for sid, grp, path in cells}
    pilot_rec = None
    if a.thresholds_um:
        q = [float(x) for x in a.thresholds_um.split(",")]
        if len(q) != 2:
            ap.error("--thresholds-um needs two values q1,q2")
        thresholds, thr_src = (q[0], q[1]), "--thresholds-um"
    elif a.pilot in by_id and os.path.isfile(by_id[a.pilot][1]):
        pilot_rec, arr = M.cell_counts(by_id[a.pilot][1], a.radius_um)
        thresholds = M.tercile_thresholds(arr["d_allen_um"][arr["inside"]])
        thr_src = "terciles of the pilot %d's Allen diameters within %.0f um" % (a.pilot, a.radius_um)
    else:
        print("[t1] FATAL: the pilot %d is not among the cells found (or has no reconstruction.swc); pass "
              "--thresholds-um q1,q2" % a.pilot, file=sys.stderr)
        return 2
    print("[t1] diameter classes: thin d_A <= %.4f um < middle <= %.4f um < thick (%s)"
          % (thresholds[0], thresholds[1], thr_src), flush=True)

    set_aside = {int(s) for s in a.set_aside.split(",") if s.strip()}
    excl = read_exclusions(a.exclude_csv)
    rows = []
    for sid, grp, path in cells:
        m = GROUP_RE.match(grp) if grp else None
        row = dict(specimen_id=sid, group=grp, layer=int(m.group(1)) if m else "",
                   **{"class": ("excitatory" if m.group(2) == "exc" else "inhibitory") if m else ""},
                   swc_path=path, liable=False, reason="",
                   ih_inputs_missing=" ".join(f for f in IH_INPUTS
                                              if not os.path.isfile(os.path.join(os.path.dirname(path), f))))
        if not os.path.isfile(path):
            row["reason"] = "no reconstruction.swc"
        else:
            try:
                rec, _arr = M.cell_counts(path, a.radius_um, thresholds)
                row.update(rec)
            except Exception as exc:                     # one bad file never stops the table
                row["reason"] = "unreadable SWC (%s: %s)" % (type(exc).__name__, exc)
        if not row["reason"]:
            if sid in set_aside:
                row["reason"] = "set aside at the alignment (D-286, low_score_ratio)"
            elif sid in excl:
                row["reason"] = excl[sid]
            elif row.get("n_dend", 0) == 0:
                row["reason"] = "no dendrite node"
            else:
                row["liable"] = not a.swc
        rows.append(row)
        print("[t1] %s %-7s N_dend %5s N_250 %5s %s" % (sid, grp, row.get("n_dend", "-"), row.get("n_250", "-"),
                                                         row["reason"] or "liable"), flush=True)

    # The gate on the pilot.
    prow = next((r for r in rows if r["specimen_id"] == a.pilot and "n_dend" in r), None)
    if prow is None:
        gate_ok, gate_txt = False, "pilot %d not measured" % a.pilot
    else:
        gate_ok, gate_txt = gate(prow)
    gate_line = "T1 GATE %s: pilot %d %s" % ("PASS" if gate_ok else "FAIL", a.pilot, gate_txt)
    print("[t1] " + gate_line, flush=True)
    if prow is not None:
        print("[t1] cross-check with node_spacing.py's segment count (5502 on the pilot, area_vs_axial README): "
              "N_250 - stems' first nodes = %d" % prow["n_250_segments"], flush=True)
    if not gate_ok and not a.no_gate:
        print("[t1] STOP: the rule does not reproduce D-210 on the pilot; nothing written (exit 3). Send this "
              "output back; --no-gate writes the table anyway.", file=sys.stderr)
        return 3

    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "t1_node_counts.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(r.get(k, "")) for k in COLUMNS})

    liable = [r for r in rows if r["liable"]]
    n250 = np.array([r["n_250"] for r in liable], dtype=float)
    lines = [gate_line,
             "radius %.1f um; diameter classes: thin <= %.4f um < middle <= %.4f um < thick (%s)"
             % (a.radius_um, thresholds[0], thresholds[1], thr_src),
             "cells found: %d; liable: %d; out: %d" % (len(rows), len(liable), len(rows) - len(liable))]
    for r in rows:
        if not r["liable"] and not a.swc:
            lines.append("  out: %s (%s): %s" % (r["specimen_id"], r["group"], r["reason"]))
    if liable:
        lines.append("N_250 over the liable set: sum %d, median %.1f, max %d (specimen %s), min %d"
                     % (int(n250.sum()), float(np.median(n250)), int(n250.max()),
                        liable[int(np.argmax(n250))]["specimen_id"], int(n250.min())))
        for name in M.CLASS_NAMES:
            lines.append("  %-6s nodes within %.0f um, summed: %d"
                         % (name, a.radius_um, int(sum(r["n_250_" + name] for r in liable))))
        by_group = {}
        for r in liable:
            by_group.setdefault(r["group"], []).append(r["n_250"])
        for g in sorted(by_group):
            lines.append("  %-7s %2d cells, N_250 sum %6d, median %7.1f"
                         % (g, len(by_group[g]), sum(by_group[g]), float(np.median(by_group[g]))))
    if not a.swc:
        complete = [r for r in rows if not r["ih_inputs_missing"]]
        lines.append("I_h fit inputs (%s): complete in %d of %d cells%s"
                     % (", ".join(IH_INPUTS), len(complete), len(rows),
                        "" if len(complete) == len(rows) else "; missing: " + "; ".join(
                            "%s %s" % (r["specimen_id"], r["ih_inputs_missing"]) for r in rows if r["ih_inputs_missing"])))
    lines.append("table: %s; %.1f s" % (csv_path, time.time() - t0))
    with open(os.path.join(a.out, "t1_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join("[t1] " + s for s in lines), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
