#!/usr/bin/env python3
"""T3, step 3: the report of the timed fits -- PBS's accounting, the fit's own stamps and counts.

For every line "<job id> <label> ..." of --root/jobs.txt (t3_submit.sh), from `qstat -fx <job id>` (the
finished job's record; else runs/<label>/qstat_end.txt, the job's own qstat -f at its end):
  T_wall  resources_used.walltime (s)     T_cpu  resources_used.cput (s)     mem  resources_used.mem
  n_cores Resource_List.ncpus             u = T_cpu / (n_cores * T_wall)      Exit_status, exec_host
from runs/<label>/fit.log, the [t3-timing] stamps of t3_run_timed.py:
  t_fit (fit_one_cell, first call), t_refine (refine_trf), t_search = refine start - fit start, t_phase3
from runs/<label>/fit/phase2_results.csv: n_calls (global search), refine_n_evals, refine_n_starts,
  refine_n_converged, n_workers, wall_time_s (the fit's own), validation_status, the five estimates.

qstat -f wraps long values over lines that begin with a TAB; they are joined before parsing.
Writes --root/t3_summary.csv and --root/t3_summary.md; prints the table. Standard library only.

    python3 t3_report.py --root /davinci-1/home/ldellamea/iscra_c_tests/t3

Pure ASCII, LF line endings (hpc-python-compat).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
import subprocess
import sys

STAMP = re.compile(r"^\[t3-timing\] (\S+) (start|end) epoch=([0-9.]+)")


def hms(s):
    """'HH:MM:SS' (hours may exceed 24) -> seconds; '' or malformed -> NaN."""
    m = re.match(r"^\s*(\d+):(\d{2}):(\d{2})\s*$", str(s or ""))
    if not m:
        return math.nan
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))


def parse_qstat(text):
    """{key: value} of one `qstat -f` record, continuation lines (leading TAB) joined first."""
    joined = re.sub(r"\n\t", "", text)
    out = {}
    for line in joined.splitlines():
        if " = " in line:
            k, v = line.split(" = ", 1)
            out[k.strip()] = v.strip()
    return out


def qstat_record(jobid, fallback_path):
    """(record, source): qstat -fx first, the job's own end-of-run dump otherwise."""
    try:
        p = subprocess.run(["qstat", "-fx", jobid], capture_output=True, text=True, timeout=60)
        if p.returncode == 0 and "resources_used" in p.stdout:
            return parse_qstat(p.stdout), "qstat -fx"
    except (OSError, subprocess.TimeoutExpired):
        pass
    if os.path.isfile(fallback_path):
        with open(fallback_path, encoding="utf-8", errors="replace") as f:
            rec = parse_qstat(f.read())
        if rec:
            return rec, "qstat_end.txt (the job's own, before its end)"
    return {}, "none"


def stamps(log_path):
    """{what: [(start epoch, end epoch), ...]} in order, from the [t3-timing] lines."""
    out, open_ = {}, {}
    if not os.path.isfile(log_path):
        return out
    with open(log_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = STAMP.match(line)
            if not m:
                continue
            what, phase, t = m.group(1), m.group(2), float(m.group(3))
            if phase == "start":
                open_.setdefault(what, []).append(t)
            elif open_.get(what):
                out.setdefault(what, []).append((open_[what].pop(), t))
    for what in out:
        out[what].sort()
    return out


def first_span(st, what):
    spans = st.get(what) or []
    return spans[0] if spans else (math.nan, math.nan)


def phase2_row(path):
    if not os.path.isfile(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rows[0] if rows else {}


def fmt_h(s):
    return "" if not math.isfinite(s) else "%.2f" % (s / 3600.0)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, help="t3_submit.sh's folder ($ISCRA_OUT/t3)")
    a = ap.parse_args(argv)
    jobs_path = os.path.join(a.root, "jobs.txt")
    if not os.path.isfile(jobs_path):
        print("[t3-report] FATAL: no %s: nothing was submitted" % jobs_path, file=sys.stderr)
        return 2
    rows = []
    with open(jobs_path, encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) < 2:
                continue
            jobid, label = parts[0], parts[1]
            run = os.path.join(a.root, "runs", label)
            rec, src = qstat_record(jobid, os.path.join(run, "qstat_end.txt"))
            t_wall = hms(rec.get("resources_used.walltime"))
            t_cpu = hms(rec.get("resources_used.cput"))
            try:
                ncores = int(rec.get("Resource_List.ncpus", ""))
            except ValueError:
                ncores = 0
            u = t_cpu / (ncores * t_wall) if (ncores and t_wall and math.isfinite(t_wall) and t_wall > 0) else math.nan
            st = stamps(os.path.join(run, "fit.log"))
            f0, f1 = first_span(st, "fit_one_cell")
            r0, r1 = first_span(st, "refine_trf")
            p0, p1 = first_span(st, "phase3")
            p2 = phase2_row(os.path.join(run, "fit", "phase2_results.csv"))
            sid = label.split("_")[0]
            rows.append(dict(
                label=label, specimen_id=sid, job=jobid, source=src, exit_status=rec.get("Exit_status", ""),
                exec_host=rec.get("exec_host", ""), n_cores=ncores, T_wall_s=t_wall, T_cpu_s=t_cpu,
                mem=rec.get("resources_used.mem", ""), u=u,
                t_fit_s=f1 - f0, t_search_s=r0 - f0, t_refine_s=r1 - r0, t_phase3_s=p1 - p0,
                n_calls=p2.get("n_calls", "") or "300", refine_n_evals=p2.get("refine_n_evals", ""),
                refine_n_starts=p2.get("refine_n_starts", ""), refine_n_converged=p2.get("refine_n_converged", ""),
                n_workers=p2.get("n_workers", ""), validation_status=p2.get("validation_status", ""),
                fit_wall_time_s=p2.get("wall_time_s", ""),
                Cm=p2.get("Cm", ""), Rm=p2.get("Rm", ""), Ra=p2.get("Ra", ""), gbar=p2.get("gbar", ""),
                kappa_tau=p2.get("kappa_tau", "")))
    cols = list(rows[0].keys()) if rows else []
    with open(os.path.join(a.root, "t3_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(v, float) and not math.isfinite(v) else v) for k, v in r.items()})
    L = ["# T3 summary: real-cell ih5 fits with D-267's budget", "",
         "| run | job | exit | cores | T_wall (h) | T_cpu (h) | u | mem | search (h) | refine (h) | fit (h) |"
         " phase 3 (h) | evaluations (search + refine) | starts conv. | validation |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s + %s | %s/%s | %s |"
                 % (r["label"], r["job"], r["exit_status"], r["n_cores"], fmt_h(r["T_wall_s"]), fmt_h(r["T_cpu_s"]),
                    "" if not math.isfinite(r["u"]) else "%.3f" % r["u"], r["mem"], fmt_h(r["t_search_s"]),
                    fmt_h(r["t_refine_s"]), fmt_h(r["t_fit_s"]), fmt_h(r["t_phase3_s"]), r["n_calls"],
                    r["refine_n_evals"], r["refine_n_converged"], r["refine_n_starts"], r["validation_status"]))
    L += ["", "u = T_cpu / (n_cores x T_wall). Sources: %s." % ", ".join(sorted({r["source"] for r in rows}))]
    text = "\n".join(L) + "\n"
    with open(os.path.join(a.root, "t3_summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
