"""t3_common.py -- the command line of T3's real-cell fit, in one place (the picker and the job both use it).

The arguments of run_ih_fit.py (sci/twins, "Ih Fit") for one real L3_exc cell:
  * the fit options the twins' runs pass (run_twin_recovery.fit_argv with run_ih_recovery's defaults:
    F 1.9 for L2/L3 (D-007 C4), fit target hyp, the SS window and its exponential weight, Ih_human uniform
    on soma, dend, apic, dt 0.1 ms (D-006 C3), the gbar box 1e-5..1e-3 S/cm^2 (SPEC 2.9 (a)), tau_h_pk in
    50..1000 ms (D-209)); everything else is the arm's own (the loss and roles of D-207, D-245);
  * the arm ih5 -- five parameters, Delta v_h = 0 (D-282);
  * D-267's budget for the real cells: --n-calls 300 --n-initial 200 --refine trf --refine-starts 5
    --refine-max-nfev 60;
  * --n-workers = the cores of the job (SPEC 2.9 (c): processes computing the sweeps of one evaluation);
  * Phase 3 off (--phase3-subset none): T3 times the fit. --phase3-b B > 0 runs Phase 3 on the cell with B
    bootstrap replicates (D-007 C5's 100/30 per replicate) to time a replicate -- a probe, not production.

Pure ASCII, LF line endings (hpc-python-compat).
"""
from __future__ import annotations

# D-267 (user, 2026-11-27): the real cells' budget
N_CALLS, N_INITIAL, REFINE_STARTS, REFINE_MAX_NFEV = 300, 200, 5, 60
ARM = "ih5"                                   # D-282


def fit_argv(archive_dir, output_dir, code_dir, n_workers, phase3_b=0, budget=None):
    """The argv of run_ih_fit.main for T3 (module docstring).

    budget: None = D-267's (300, 200, 5, 60). A tuple (n_calls, n_initial, refine_starts, refine_max_nfev)
    replaces it -- for the smoke tests only; no job script passes it."""
    n_workers = int(n_workers)
    phase3_b = int(phase3_b)
    if n_workers < 1:
        raise ValueError("n_workers must be >= 1, got %d" % n_workers)
    if phase3_b < 0:
        raise ValueError("phase3_b must be >= 0, got %d" % phase3_b)
    n_calls, n_initial, refine_starts, refine_max_nfev = (
        (N_CALLS, N_INITIAL, REFINE_STARTS, REFINE_MAX_NFEV) if budget is None else tuple(int(x) for x in budget))
    if n_initial > n_calls:
        raise ValueError("n_initial %d > n_calls %d: gp_minimize refuses it" % (n_initial, n_calls))
    argv = ["--archive-dir", str(archive_dir), "--output-dir", str(output_dir), "--code-dir", str(code_dir),
            "--arm", ARM,
            "--F", "1.9", "--fit-target", "hyp",
            "--ss-time-weight", "exp", "--ss-tau-w-ms", "5.0", "--ss-window-ms", "0.5,100.0",
            "--n-calls", str(n_calls), "--n-initial", str(n_initial),
            "--ih-mechanism", "Ih_human", "--ih-distribution", "uniform", "--ih-regions", "soma,dend,apic",
            "--vshift-base=0.0", "--dt-brief-ms", "0.1", "--dt-long-ms", "0.1",
            "--phase3-subset", "all" if phase3_b > 0 else "none",
            "--gbar-bounds=1e-5,1e-3", "--dvh-bounds=-10.0,10.0", "--tau-h-pk-bounds-ms=50,1000",
            "--refine", "trf", "--refine-starts", str(refine_starts), "--refine-maxfev", "100",
            "--refine-max-nfev", str(refine_max_nfev),
            "--n-workers", str(n_workers)]
    if phase3_b > 0:
        argv += ["--bootstrap-B", str(phase3_b)]
    return argv
