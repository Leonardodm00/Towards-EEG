#!/usr/bin/env python3
"""T3, step 1: the three L3_exc cells of the timing test -- the fewest, a middle and the most trained sweeps.

The cells are loaded and split exactly as the fit will load and split them: run_ih_fit's own argument parser
on T3's command line (t3_common.fit_argv), its arm configuration, its loader (run_ih_fit.load_group_cells ->
passive_fitting_hpc_fixed.load_cells_from_archive) and the I_h arms' split
(passive_long_step_training.split_train_validation_ih, the function the fit's patched
prepare_optimiser_inputs calls, with the arm's role rule). Nothing is simulated or fitted.

Per cell: n_train (the trained bundles), n_train_ss and n_train_ls (brief pulses and long steps,
passive_long_step_training._is_brief), ls_sim_s (the simulated seconds of the trained long steps per loss
evaluation: each is replayed from 0 to its last recorded sample, _simulate_long), n_validation.
The cells are ranked by (n_train, ls_sim_s, specimen id); the picks are the first ("fewest"), the one at
position (n - 1) // 2 ("middle") and the last ("most").

    python3 t3_pick_cells.py --code-dir "<...>/Ih Fit" --archive-dir "<archive>/L3_exc" --out t3_cells.csv

Writes --out (every cell, a `pick` column) and prints one line per pick: "T3 PICK fewest|middle|most <id> ...".
Pure ASCII, LF line endings (hpc-python-compat).
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import t3_common  # noqa: E402


def rank(rows):
    """rows sorted by (n_train, ls_sim_s, specimen_id) and the picks {label: specimen_id}."""
    order = sorted(rows, key=lambda r: (int(r["n_train"]), float(r["ls_sim_s"]), int(r["specimen_id"])))
    if not order:
        return order, {}
    picks = {"fewest": int(order[0]["specimen_id"]), "middle": int(order[(len(order) - 1) // 2]["specimen_id"]),
             "most": int(order[-1]["specimen_id"])}
    return order, picks


def count_cell(cd, args, cfg, plst, parse_optional_float):
    """The training-set numbers of one loaded cell (module docstring)."""
    train, validation, report, _roles = plst.split_train_validation_ih(
        cd, fit_target=args.fit_target, n_drop_weakest=args.n_drop_weakest,
        n_drop_strongest=args.n_drop_strongest,
        dep_n_validation=(None if args.dep_n_validation < 0 else int(args.dep_n_validation)),
        v_trough_min_mV=parse_optional_float(args.v_trough_min), train_all_hyp=bool(args.train_all_hyp),
        verbose=False, role_rule=cfg.role_rule)
    ls = [b for b in train if not plst._is_brief(b)]
    return dict(specimen_id=int(cd.specimen_id), n_train=len(train), n_train_ss=len(train) - len(ls),
                n_train_ls=len(ls), ls_sim_s=round(sum(float(b.t[-1]) for b in ls), 4),
                n_validation=len(validation), n_report=len(report))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--code-dir", required=True, help='the "Ih Fit" folder of a checkout of sci/twins')
    ap.add_argument("--archive-dir", required=True, help="the group's archive, e.g. <ARCHIVE>/L3_exc")
    ap.add_argument("--out", required=True, help="CSV to write")
    a = ap.parse_args(argv)

    code = os.path.abspath(a.code_dir)
    sys.path.insert(0, code)
    import run_ih_fit as R                                   # noqa: E402 -- the fit's own code, unchanged
    with tempfile.TemporaryDirectory(prefix="t3_pick_") as tmp:
        args = R._parse_args(t3_common.fit_argv(a.archive_dir, tmp, code, n_workers=1))
    cfg = R.resolve_arm_config(args)
    import passive_fitting_hpc_fixed as mono                 # noqa: E402
    import passive_long_step_training as plst                # noqa: E402
    print("[t3-pick] arm %s, role rule %s, fit target %s; loading %s ..."
          % (cfg.name, cfg.role_rule, args.fit_target, a.archive_dir), flush=True)
    cells = R.load_group_cells(mono, args, cfg, verbose=False)
    rows = [count_cell(cd, args, cfg, plst, R.parse_optional_float) for cd in cells]
    order, picks = rank(rows)
    if not order:
        print("[t3-pick] FATAL: no cell loaded from %s" % a.archive_dir, file=sys.stderr)
        return 2
    label_of = {v: k for k, v in picks.items()}
    cols = ("specimen_id", "pick", "n_train", "n_train_ss", "n_train_ls", "ls_sim_s", "n_validation", "n_report")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in order:
            w.writerow(dict(r, pick=label_of.get(int(r["specimen_id"]), "")))
    for r in order:
        print("[t3-pick] %d: %d trained (%d SS, %d LS, LS %.2f s simulated per evaluation), %d validation%s"
              % (r["specimen_id"], r["n_train"], r["n_train_ss"], r["n_train_ls"], r["ls_sim_s"],
                 r["n_validation"], ("  <- " + label_of[r["specimen_id"]]) if r["specimen_id"] in label_of else ""))
    for k in ("fewest", "middle", "most"):
        r = next(x for x in order if int(x["specimen_id"]) == picks[k])
        print("[t3-pick] T3 PICK %s %d (n_train %d, LS %.2f s)" % (k, picks[k], r["n_train"], r["ls_sim_s"]))
    print("[t3-pick] %d cell(s) -> %s" % (len(order), a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
