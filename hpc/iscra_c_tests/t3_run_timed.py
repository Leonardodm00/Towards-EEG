#!/usr/bin/env python3
"""T3, step 2: one real cell's five-parameter I_h fit with D-267's budget, timed.

run_ih_fit.main (sci/twins, "Ih Fit"), unchanged, on the command line of t3_common.fit_argv. Three of its
functions are wrapped, in this process only, to stamp their start and end (wall clock, and the CPU time of this
process and of its reaped children) as lines "[t3-timing] <what> start|end ...":
  passive_fitting_hpc_fixed.fit_one_cell   the whole Phase-2 fit: global search, then the refinement
  local_refine.refine_trf                  the least-squares refinement (5 starts of at most 60 iterations)
  run_ih_fit._run_phase3_subset            Phase 3, only with --phase3-b > 0 (a probe of B replicates)
so that the global search's wall time = refine_trf start - fit_one_cell start. The totals (walltime, cput,
mem) come from PBS (t3_report.py reads qstat -fx).

The process runs in --code-dir: NEURON loads the compiled mechanisms from ./x86_64 of the working directory
(submit_ih_fit.sh), so a fit started elsewhere would silently lack I_h. The job checks the mechanisms first.

    python3 t3_run_timed.py --code-dir "<...>/Ih Fit" --archive-dir RUN/archive/L3_exc_<id> \\
        --output-dir RUN/fit --n-workers 24 [--phase3-b 2]

Exit status: run_ih_fit's (0 ok; its own SystemExit codes), 2 usage.
Pure ASCII, LF line endings (hpc-python-compat).
"""
from __future__ import annotations

import argparse
import functools
import os
import resource
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import t3_common  # noqa: E402


def cpu_now():
    """(self, children) CPU seconds, user + system (children: reaped worker processes only)."""
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime, c.ru_utime + c.ru_stime


def stamp(what, phase, t0=None):
    cs, cc = cpu_now()
    t = time.time()
    extra = "" if t0 is None else " wall_s=%.1f" % (t - t0)
    print("[t3-timing] %s %s epoch=%.3f cpu_self_s=%.1f cpu_children_s=%.1f%s"
          % (what, phase, t, cs, cc, extra), flush=True)
    return t


def timed(what, fn):
    """fn, its start and end stamped (the end also when it raises)."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        t0 = stamp(what, "start")
        try:
            return fn(*a, **k)
        finally:
            stamp(what, "end", t0)
    return wrapper


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--archive-dir", required=True, help="a group-like folder holding one specimen_<id>")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--n-workers", type=int, required=True, help="= the job's cores")
    ap.add_argument("--phase3-b", type=int, default=0, help="Phase 3 probe: bootstrap replicates (0 = off)")
    ap.add_argument("--budget", default="", help="SMOKE TESTS ONLY: 'n_calls,n_initial,starts,max_nfev' "
                    "replacing D-267's budget; the job script never passes it")
    a = ap.parse_args(argv)
    budget = tuple(int(x) for x in a.budget.split(",")) if a.budget else None
    if budget is not None and len(budget) != 4:
        ap.error("--budget needs four integers")

    code = os.path.abspath(a.code_dir)
    os.chdir(code)                                     # NEURON reads ./x86_64 from the working directory
    sys.path.insert(0, code)
    import local_refine                                # noqa: E402 -- the fit's own modules, unchanged
    import passive_fitting_hpc_fixed as mono           # noqa: E402
    import run_ih_fit as R                             # noqa: E402
    local_refine.refine_trf = timed("refine_trf", local_refine.refine_trf)
    mono.fit_one_cell = timed("fit_one_cell", mono.fit_one_cell)
    R._run_phase3_subset = timed("phase3", R._run_phase3_subset)

    fit_argv = t3_common.fit_argv(os.path.abspath(a.archive_dir), os.path.abspath(a.output_dir), code,
                                  a.n_workers, a.phase3_b, budget)
    if budget is not None:
        print("[t3-timing] WARNING: --budget %s replaces D-267's budget (smoke test, not a T3 measurement)"
              % a.budget, flush=True)
    print("[t3-timing] argv: %s" % " ".join(fit_argv), flush=True)
    print("[t3-timing] host %s, pid %d, PBS_JOBID %s, NCPUS %s" % (os.uname()[1], os.getpid(),
          os.environ.get("PBS_JOBID", ""), os.environ.get("NCPUS", "")), flush=True)
    t0 = stamp("run_ih_fit", "start")
    rc = 0
    try:
        R.main(fit_argv)
    except SystemExit as exc:                          # run_ih_fit's own exits (abort, no cell, ...)
        rc = exc.code if isinstance(exc.code, int) else 1
    finally:
        stamp("run_ih_fit", "end", t0)
    print("[t3-timing] exit %d" % rc, flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
