#!/usr/bin/env python3
"""T2, step 3: one node's production fit, timed -- `infer_nodes.py real` run in-process on that node alone.

One process, one core, one node: the per-node fit exactly as the pipeline runs it (sci/diameter-pipeline,
scripts/infer_nodes.py: Block 30's fit of node_inputs.forward_factory, the Gaussian kernel only, D-242;
the error bars on the lattice --cov-fine-factor, D-224.2; then the same-node clearance product and the
fit's figure), on the node's prepared inputs from `clean_cell.py clean --no-clean` (T2 step 2, in Colab).
Nothing in the pipeline is changed: two of its factories are wrapped, in this process only, to count and
time the calls of what they return:
  node_inputs.forward_factory      -> the fit's forward model (n_fwd, t_fwd_s)
  node_inputs.forward_cov_factory  -> the error bars' fine-lattice model (n_cov, t_cov_s)

Written to --out/t2_node_<id>.json:
  node_id, class, d_allen_um, d_hat_um, se_d_um, status, at_bound, flags, cov_source, nfev (the fit's own count),
  seconds            the pipeline's own time of the node's fit, error bars included (inference_<S>.csv)
  t_cov_s            time inside the error bars' model calls; t_fit_s = seconds - t_cov_s
  t_post_s           process wall time after the fit (the clearance product, figures, files) and imports
  wall_s, cpu_s      the whole process (resource.getrusage, user + system), peak_rss_mb (ru_maxrss)
  outcome            converged | at_bound | failed (failed: no estimate, a fit_error flag or status 'failed')
  argv, the workstream's commit, the host, the CPU model

    python3 t2_time_node.py --ws "<...>/Diameter Re-measurement" --prep-dir PREP --specimen 529878215 \\
        --node 1234 --out OUT/fit/node_1234 -- --weights allen --bump-sd 2.0 --weight-kappa 1.25 \\
        --starts 1.0,1.6 --cov-fine-factor 32

Everything after "--" goes to infer_nodes.py real unchanged. Exit status: infer_nodes' own (0 ok), or 2.
Pure ASCII, LF line endings (hpc-python-compat).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import resource
import socket
import subprocess
import sys
import time

T_START = time.time()


def cpu_model():
    """The CPU model name from /proc/cpuinfo, else platform.processor()."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def git_commit(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "--short=12", "HEAD"], capture_output=True,
                              text=True, timeout=20).stdout.strip() or "unknown"
    except Exception:                                          # noqa: BLE001 -- a record, never fatal
        return "unknown"


class CallTimer(object):
    """Counts and times the calls of the callables a factory returns.

    A factory that returns None or a non-callable (forward_cov_factory with --cov-fine-factor 0) is passed
    through unchanged, so the pipeline's own `forward_cov is not None` test still sees None. `outer`: a
    timer whose calls are already counted -- a call made while the outer timer is inside one of its calls is
    not counted again (node_inputs.forward_cov_factory builds its model through forward_factory)."""

    def __init__(self, outer=None):
        self.n = 0
        self.seconds = 0.0
        self.active = 0
        self.outer = outer

    def wrap_factory(self, factory):
        timer = self

        def factory_timed(*args, **kwargs):
            fn = factory(*args, **kwargs)
            if fn is None or not callable(fn):
                return fn

            def fn_timed(*a, **k):
                if timer.outer is not None and timer.outer.active:
                    return fn(*a, **k)
                timer.active += 1
                t = time.perf_counter()
                try:
                    return fn(*a, **k)
                finally:
                    timer.active -= 1
                    timer.n += 1
                    timer.seconds += time.perf_counter() - t
            return fn_timed
        factory_timed.__wrapped__ = factory
        return factory_timed


def num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return float("nan")
    return v


def read_row(out_dir, specimen, node):
    """The node's row of inference_<S>.csv, or {}."""
    path = os.path.join(out_dir, "inference_%s.csv" % specimen)
    if not os.path.isfile(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if str(r.get("node_id", "")).strip() == str(node):
                return r
    return {}


def read_nfev(out_dir, specimen, node):
    path = os.path.join(out_dir, "inference_%s.json" % specimen)
    try:
        with open(path, encoding="utf-8") as f:
            rec = json.load(f)
        return rec["nodes"][str(node)].get("nfev")
    except (OSError, KeyError, ValueError, TypeError):
        return None


def strict(x):
    """numpy-free JSON cleaning: non-finite floats -> None, tuples -> lists (strict JSON)."""
    if isinstance(x, dict):
        return {str(k): strict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [strict(v) for v in x]
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def outcome_of(row):
    flags = str(row.get("flags", "") or "")
    status = str(row.get("status", "") or "")
    if not row or status == "failed" or "fit_error" in flags.split(";") or not math.isfinite(num(row.get("d_hat_um"))):
        return "failed"
    if str(row.get("at_bound", "") or "").strip():
        return "at_bound"
    return "converged"


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    passthrough = []
    if "--" in argv:
        k = argv.index("--")
        argv, passthrough = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ws", required=True, help="the diameter workstream folder (sci/diameter-pipeline)")
    ap.add_argument("--prep-dir", required=True, help="the --out folder of clean_cell.py clean --no-clean")
    ap.add_argument("--specimen", required=True)
    ap.add_argument("--node", type=int, required=True)
    ap.add_argument("--out", required=True, help="this node's output folder")
    a = ap.parse_args(argv)
    for bad in ("--nodes", "--out", "--cleaning-dir", "--specimen"):
        if bad in passthrough:
            ap.error("%s is set by this script; leave it out of the arguments after --" % bad)

    ws = os.path.abspath(a.ws)
    for p in (os.path.join(ws, "src"), os.path.join(ws, "scripts")):
        if not os.path.isdir(p):
            print("[t2-node] FATAL: %s missing: --ws is not the diameter workstream" % p, file=sys.stderr)
            return 2
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("MPLBACKEND", "Agg")
    import infer_nodes                                           # noqa: E402 -- the pipeline, unchanged
    from allen_diameter.analysis import node_inputs              # noqa: E402

    cov = CallTimer()
    fwd = CallTimer(outer=cov)
    node_inputs.forward_factory = fwd.wrap_factory(node_inputs.forward_factory)
    node_inputs.forward_cov_factory = cov.wrap_factory(node_inputs.forward_cov_factory)

    os.makedirs(a.out, exist_ok=True)
    inner = ["real", "--specimen", str(a.specimen), "--cleaning-dir", a.prep_dir, "--out", a.out,
             "--nodes", str(a.node)] + passthrough
    print("[t2-node] node %d: infer_nodes.py %s" % (a.node, " ".join(inner)), flush=True)
    t_fit0 = time.time()
    try:
        rc = int(infer_nodes.main(inner) or 0)
    except SystemExit as exc:                                    # argparse inside infer_nodes
        rc = int(exc.code) if isinstance(exc.code, int) else 2
    except Exception as exc:                                     # noqa: BLE001 -- recorded, then re-raised
        rc = 1
        print("[t2-node] node %d: infer_nodes raised %s: %s" % (a.node, type(exc).__name__, exc), flush=True)
    t_end = time.time()
    ru = resource.getrusage(resource.RUSAGE_SELF)
    row = read_row(a.out, a.specimen, a.node)
    seconds = num(row.get("seconds"))
    rec = dict(node_id=int(a.node), specimen=str(a.specimen), rc=rc,
               **{"class": row.get("class", "")},
               d_allen_um=num(row.get("d_allen_um")), d_hat_um=num(row.get("d_hat_um")), se_d_um=num(row.get("se_d_um")),
               status=row.get("status", ""), at_bound=row.get("at_bound", ""), flags=row.get("flags", ""),
               cov_source=row.get("cov_source", ""), nfev=read_nfev(a.out, a.specimen, a.node),
               outcome=outcome_of(row), seconds=seconds,
               t_cov_s=cov.seconds, n_cov=cov.n, t_fwd_s=fwd.seconds, n_fwd=fwd.n,
               t_fit_s=(seconds - cov.seconds) if math.isfinite(seconds) else float("nan"),
               t_imports_s=t_fit0 - T_START,
               t_post_s=((t_end - t_fit0) - seconds) if math.isfinite(seconds) else float("nan"),
               wall_s=t_end - T_START, cpu_s=ru.ru_utime + ru.ru_stime, peak_rss_mb=ru.ru_maxrss / 1024.0,
               argv=inner, ws=ws, ws_commit=git_commit(ws), host=socket.gethostname(), cpu_model=cpu_model(),
               python=sys.version.split()[0], pbs_jobid=os.environ.get("PBS_JOBID", ""),
               omp_num_threads=os.environ.get("OMP_NUM_THREADS", ""))
    path = os.path.join(a.out, "t2_node_%d.json" % a.node)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(strict(rec), f, indent=1, default=str, allow_nan=False)
    os.replace(tmp, path)
    print("[t2-node] T2 NODE %d %s: seconds %.1f (cov %.1f), wall %.1f, cpu %.1f, peak %.0f MB, nfev %s -> %s"
          % (a.node, rec["outcome"], seconds, cov.seconds, rec["wall_s"], rec["cpu_s"], rec["peak_rss_mb"],
             rec["nfev"], path), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
