#!/usr/bin/env python3
"""T2, step 4: per-node times -> per-class statistics -> the cost of a cell's correction.

Reads, under --root (t2_submit.sh's folder):
  prep/t2_prep_times.csv     step 2 (Colab): node_id, class, t_prep_cold_s, t_prep_warm_s, prep_status, reason
  prep/t2_examples_<S>.json  step 1: the classes' thresholds and sizes N_250,k on the pilot
  fit/node_<id>/t2_node_<id>.json   step 3 (davinci): seconds (fit + error bars), t_cov_s, outcome, ...
and optionally --t1 (T1's t1_node_counts.csv: every liable cell's N_250 by class).

Per node i:  t_i = t_prep_i + t_fit_i + t_cov_i  (s; the handoff's T2), with t_prep_i the WARM preparation
(crops already cached: the compute of the preparation, no download) and t_fit_i + t_cov_i the pipeline's own
`seconds` of the node. A node dropped at the preparation counts its t_prep_i and is a failure; a node whose
fit JSON is missing (killed, still running) is listed and left out of the statistics.

Per class k (thin, middle, thick) and overall: n, failures, the mean, SD, median, 95th percentile and maximum
of t_i. The cost of a cell c with N_250,k(c) nodes in class k (the classes' thresholds are the pilot's):
  T_cell(c) = sum_k N_250,k(c) * tbar_k                      [core-s; / 3600 core-h]
  SE(c)     = sqrt( sum_k N_250,k(c)^2 * s_k^2 / n_k )        (the class means' sampling error)
On the pilot, the nodes were drawn from its own N_250,k, so its SE carries the finite-population factor
(1 - n_k / N_250,k). Over a set of cells the class means are shared, so the errors add linearly per class:
  SE(sum_c T_cell(c)) = sqrt( sum_k (sum_c N_250,k(c))^2 * s_k^2 / n_k ).
The bound replaces tbar_k by the class's 95th percentile.

Writes --root/t2_nodes.csv and --root/t2_summary.md; prints the summary.

    python3 t2_aggregate.py --root /davinci-1/home/ldellamea/iscra_c_tests/t2 \\
        --t1 /davinci-1/home/ldellamea/iscra_c_tests/t1/t1_node_counts.csv

Pure ASCII, LF line endings (hpc-python-compat).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys

import numpy as np

CLASSES = ("thin", "middle", "thick")


def fnum(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def stats(t):
    """n, mean, sd (ddof 1), median, p95, max of a 1-D array of seconds (NaN when empty)."""
    t = np.asarray(t, dtype=float)
    t = t[np.isfinite(t)]
    n = int(t.size)
    if n == 0:
        return dict(n=0, mean=math.nan, sd=math.nan, median=math.nan, p95=math.nan, max=math.nan)
    return dict(n=n, mean=float(t.mean()), sd=float(t.std(ddof=1)) if n > 1 else math.nan,
                median=float(np.median(t)), p95=float(np.percentile(t, 95)), max=float(t.max()))


def cell_cost(counts, cls_stats, fpc=False):
    """(T_cell s, SE s, T_bound s) for {class: N_k}; fpc: the finite-population factor (sample from this cell)."""
    tot, var, bound = 0.0, 0.0, 0.0
    for k in CLASSES:
        nk_pop = float(counts.get(k, 0))
        st = cls_stats[k]
        if nk_pop == 0:
            continue
        tot += nk_pop * st["mean"]
        bound += nk_pop * st["p95"]
        if st["n"] > 1 and math.isfinite(st["sd"]):
            f = (1.0 - st["n"] / nk_pop) if fpc else 1.0
            var += nk_pop ** 2 * max(f, 0.0) * st["sd"] ** 2 / st["n"]
        else:
            var = math.nan
    return tot, math.sqrt(var) if math.isfinite(var) else math.nan, bound


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, help="t2_submit.sh's folder ($ISCRA_OUT/<T2_TAG>)")
    ap.add_argument("--specimen", default="529878215")
    ap.add_argument("--t1", default="", help="T1's t1_node_counts.csv (optional): every liable cell's cost")
    a = ap.parse_args(argv)

    prep_dir = os.path.join(a.root, "prep")
    ex_path = os.path.join(prep_dir, "t2_examples_%s.json" % a.specimen)
    with open(ex_path, encoding="utf-8") as f:
        ex = json.load(f)
    t2 = ex["t2"]
    sizes = {k: int(t2["class_sizes_250"][k]) for k in CLASSES}
    classes = {int(k): v for k, v in ex["classes"].items()}
    prep_rows = {int(r["node_id"]): r for r in read_csv(os.path.join(prep_dir, "t2_prep_times.csv"))}

    fits = {}
    for path in glob.glob(os.path.join(a.root, "fit", "node_*", "t2_node_*.json")):
        with open(path, encoding="utf-8") as f:
            rec = json.load(f)
        fits[int(rec["node_id"])] = rec

    rows = []
    for nid in sorted(set(classes) | set(prep_rows)):
        pr = prep_rows.get(nid, {})
        fr = fits.get(nid)
        t_prep = fnum(pr.get("t_prep_warm_s"))
        if not math.isfinite(t_prep):
            t_prep = fnum(pr.get("t_prep_cold_s"))       # no warm pass: the cold time, download included
        row = dict(node_id=nid, cls=classes.get(nid, pr.get("class", "")), t_prep_s=t_prep,
                   t_prep_cold_s=fnum(pr.get("t_prep_cold_s")), prep_status=pr.get("prep_status", "missing"))
        if row["prep_status"] != "prepared":
            row.update(outcome="dropped_at_prep", t_i_s=t_prep, reason=pr.get("reason", ""))
        elif fr is None:
            row.update(outcome="missing", t_i_s=math.nan, reason="no t2_node_<id>.json (killed, running or not run)")
        else:
            sec = fnum(fr.get("seconds"))
            row.update(outcome=fr.get("outcome", ""), seconds=sec, t_cov_s=fnum(fr.get("t_cov_s")),
                       t_fit_s=fnum(fr.get("t_fit_s")), t_post_s=fnum(fr.get("t_post_s")),
                       wall_s=fnum(fr.get("wall_s")), cpu_s=fnum(fr.get("cpu_s")),
                       peak_rss_mb=fnum(fr.get("peak_rss_mb")), nfev=fr.get("nfev"),
                       d_allen_um=fnum(fr.get("d_allen_um")), d_hat_um=fnum(fr.get("d_hat_um")),
                       host=fr.get("host", ""), cpu_model=fr.get("cpu_model", ""),
                       t_i_s=(t_prep + sec) if math.isfinite(sec) else math.nan, reason=fr.get("flags", ""))
        rows.append(row)

    cols = ("node_id", "cls", "outcome", "t_i_s", "t_prep_s", "t_prep_cold_s", "seconds", "t_fit_s", "t_cov_s",
            "t_post_s", "wall_s", "cpu_s", "peak_rss_mb", "nfev", "d_allen_um", "d_hat_um", "prep_status", "host",
            "cpu_model", "reason")
    with open(os.path.join(a.root, "t2_nodes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(r.get(k), float) and not math.isfinite(r.get(k)) else r.get(k, ""))
                        for k in cols})

    counted = [r for r in rows if r["outcome"] != "missing"]
    cls_stats = {k: stats([r["t_i_s"] for r in counted if r["cls"] == k]) for k in CLASSES}
    all_stats = stats([r["t_i_s"] for r in counted])
    fails = {k: sum(1 for r in counted if r["cls"] == k and r["outcome"] in ("failed", "dropped_at_prep"))
             for k in CLASSES}
    bounds = {k: sum(1 for r in counted if r["cls"] == k and r["outcome"] == "at_bound") for k in CLASSES}
    missing = [r["node_id"] for r in rows if r["outcome"] == "missing"]
    machines = sorted({"%s (%s)" % (r.get("cpu_model", ""), r.get("host", "")) for r in rows if r.get("host")})
    other = {k: stats([r.get(k, math.nan) for r in counted if r.get("seconds") is not None])
             for k in ("t_prep_s", "t_fit_s", "t_cov_s", "t_post_s", "peak_rss_mb")}

    L = ["# T2 summary: the per-node fit on the pilot %s, timed" % a.specimen, "",
         "Nodes: %d drawn (seed %s), %d with a result, %d missing%s."
         % (len(rows), t2.get("seed"), len(counted), len(missing), (" (%s)" % ", ".join(map(str, missing)))
            if missing else ""),
         "Classes of Allen's diameter (pilot's terciles within %.0f um): thin <= %.4f um < middle <= %.4f um < thick;"
         " N_250,k = %s." % (t2["radius_um"], t2["thresholds_um"][0], t2["thresholds_um"][1], sizes),
         "Machine(s): %s." % ("; ".join(machines) or "not recorded"), "",
         "t_i = t_prep (warm) + t_fit + t_cov, seconds; failures = fit failed or dropped at the preparation.", "",
         "| class | n | failures | at a bound | mean (min) | SD (min) | median (min) | p95 (min) | max (min) |",
         "|---|---|---|---|---|---|---|---|---|"]
    for k in CLASSES + ("all",):
        st = all_stats if k == "all" else cls_stats[k]
        nf = sum(fails.values()) if k == "all" else fails[k]
        nb = sum(bounds.values()) if k == "all" else bounds[k]
        L.append("| %s | %d | %d (%.0f %%) | %d | %.2f | %.2f | %.2f | %.2f | %.2f |"
                 % (k, st["n"], nf, 100.0 * nf / st["n"] if st["n"] else math.nan, nb, st["mean"] / 60,
                    st["sd"] / 60, st["median"] / 60, st["p95"] / 60, st["max"] / 60))
    L += ["", "Components (s, nodes with a fit): " + "; ".join(
        "%s mean %.1f, p95 %.1f" % (k, other[k]["mean"], other[k]["p95"]) for k in ("t_prep_s", "t_fit_s", "t_cov_s",
                                                                                     "t_post_s")),
          "Peak memory per process: mean %.0f MB, max %.0f MB." % (other["peak_rss_mb"]["mean"],
                                                                   other["peak_rss_mb"]["max"]), ""]
    t_p, se_p, b_p = cell_cost(sizes, cls_stats, fpc=True)
    L.append("**Pilot %s**: T_cell = %.0f +- %.0f core-h (SE, finite-population factor), bound (p95) %.0f core-h,"
             " over N_250 = %d nodes." % (a.specimen, t_p / 3600, se_p / 3600, b_p / 3600, sum(sizes.values())))

    if a.t1:
        t1 = [r for r in read_csv(a.t1) if str(r.get("liable", "")).strip().lower() in ("true", "1")]
        L += ["", "Every liable cell of T1 (%d), with the pilot's class means:" % len(t1), "",
              "| specimen | group | N_250 | thin | middle | thick | T_cell (core-h) | SE | bound p95 |",
              "|---|---|---|---|---|---|---|---|---|"]
        tot, bnd, sum_k = 0.0, 0.0, {k: 0 for k in CLASSES}
        for r in t1:
            counts = {k: int(float(r["n_250_" + k])) for k in CLASSES}
            t_c, se_c, b_c = cell_cost(counts, cls_stats, fpc=False)
            tot += t_c
            bnd += b_c
            for k in CLASSES:
                sum_k[k] += counts[k]
            L.append("| %s | %s | %s | %d | %d | %d | %.0f | %.0f | %.0f |"
                     % (r["specimen_id"], r["group"], r["n_250"], counts["thin"], counts["middle"], counts["thick"],
                        t_c / 3600, se_c / 3600, b_c / 3600))
        var = sum(sum_k[k] ** 2 * cls_stats[k]["sd"] ** 2 / cls_stats[k]["n"] for k in CLASSES
                  if cls_stats[k]["n"] > 1)
        L += ["", "**All %d liable cells**: %.0f +- %.0f core-h (SE; the class means are shared, so the errors add "
              "per class), bound (p95) %.0f core-h; nodes %s." % (len(t1), tot / 3600, math.sqrt(var) / 3600,
                                                                   bnd / 3600, sum_k)]
    text = "\n".join(L) + "\n"
    with open(os.path.join(a.root, "t2_summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
