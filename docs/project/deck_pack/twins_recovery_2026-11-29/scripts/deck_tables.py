"""Build the tidy tables of the twins' deck from the runs' result folders.

Loading only: reads the tables each run wrote (manifest.csv, report/recovery_per_cell.csv,
recovery_extras.csv, twins_status.csv, fits/twin_<id>/refine_starts.csv) and the sensitivity
run's identifiability.csv, and writes one tidy CSV per topic into the pack's data/ folder.
Nothing is plotted here (deck_figures.py reads these CSVs).

Usage (paths are the unpacked result archives of each run, at their L3_exc level):

    python deck_tables.py --tw5 <dir> --tw5-sens <dir> --tw6 <dir> --tw7 <dir> --tw8 <dir> --out ../data

Runs (all ten noisy twins of the L3 excitatory group, the same ten real cells):
    tw5       five parameters, twins built with dv_h = 0          (the reference)
    tw5-sens  the sensitivity (identifiability) run on tw5's twins (no fitting)
    tw6       six parameters (dv_h fitted), twins with dv_h in [-5, 5] mV
    tw7       five parameters, twins simulated on diameters x 1.5 (first 300 um), fitted on the original
    tw8       five parameters, the twins of tw6 (dv_h in [-5, 5] mV), dv_h fixed at 0 in the fit
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

# The I_h activation curve of the model (Ih_human.mod: Rich et al. 2021 kinetics as the code holds them)
V_HALF_MV = -90.87
SLOPE_K_MV = 8.05
TWIN_ID_BASE = 900000000
N_TWINS = 10
LOG_PARAMS = ("Cm", "Rm", "Ra", "gbar", "kappa_tau")


def m_inf(v_mV, dvh_mV=0.0):
    """Steady-state open fraction of the h-channels at membrane potential v (mV), shift dvh (mV)."""
    return 1.0 / (1.0 + np.exp((np.asarray(v_mV, float) - V_HALF_MV - dvh_mV) / SLOPE_K_MV))


def twin_label(twin_id):
    return "%02d" % (int(twin_id) - TWIN_ID_BASE)


def read_run(run_dir):
    """The four tables of one run, restricted to the ten noisy twins."""
    d = Path(run_dir)
    keep = lambda df, col: df[(df[col] >= TWIN_ID_BASE) & (df[col] < TWIN_ID_BASE + N_TWINS)].copy()
    return dict(
        manifest=keep(pd.read_csv(d / "manifest.csv"), "specimen_id"),
        per_cell=keep(pd.read_csv(d / "report" / "recovery_per_cell.csv"), "specimen_id"),
        extras=keep(pd.read_csv(d / "recovery_extras.csv"), "twin_id"),
        status=keep(pd.read_csv(d / "twins_status.csv"), "twin_id"),
        config=json.loads((d / "run_config.json").read_text()),
        dir=d,
    )


def recovery_table(runs):
    """One row per (campaign, twin, parameter): truth, estimate, estimate/truth and ln error."""
    rows = []
    for camp, r in runs.items():
        for _, x in r["per_cell"].iterrows():
            p = str(x["parameter"])
            row = dict(campaign=camp, twin=twin_label(x["specimen_id"]), twin_id=int(x["specimen_id"]), parameter=p,
                       truth=float(x["truth"]), estimate=float(x["estimate"]), err_kind=str(x["err_kind"]),
                       on_rail=bool(x["rail"]), rail_side=str(x["rail_side"]) if isinstance(x["rail_side"], str) else "")
            if p in LOG_PARAMS:
                row["ln_error"] = float(np.log(row["estimate"] / row["truth"]))
                row["ratio"] = float(row["estimate"] / row["truth"])
                assert abs(row["ln_error"] - float(x["err"])) < 1e-9, (camp, p, x["specimen_id"])
            else:   # dv_h: an absolute difference in mV
                row["error_mV"] = float(row["estimate"] - row["truth"])
                assert abs(row["error_mV"] - float(x["err"])) < 1e-9, (camp, p, x["specimen_id"])
            rows.append(row)
    return pd.DataFrame(rows)


def fit_quality_table(runs):
    """One row per (campaign, twin): fit quality at the truth and at the estimate, convergence, cost,
    the deepest training voltage and the h-conductance there."""
    rows = []
    for camp, r in runs.items():
        man = r["manifest"].set_index("specimen_id")
        st = r["status"].set_index("twin_id")
        for _, x in r["extras"].iterrows():
            tid = int(x["twin_id"])
            rows.append(dict(
                campaign=camp, twin=twin_label(tid), twin_id=tid, real_cell=int(x["twin_of_specimen_id"]),
                misfit_at_truth=float(x["sqrt_l2_at_truth"]), misfit_at_estimate=float(x["sqrt_l2_at_estimate"]),
                loss_at_truth=float(x["loss_at_truth"]), loss_at_estimate=float(x["loss_at_estimate"]),
                verdict=str(x["loss_verdict"]), verdict_on=str(x["loss_verdict_on"]),
                starts_converged=int(x["refine_n_converged"]), starts_failed=int(x["refine_n_failed"]),
                fit_hours=float(st.loc[tid, "fit_seconds"]) / 3600.0, status=str(st.loc[tid, "status"]),
                code_commit=str(st.loc[tid, "code_commit"])[:7],
                v_deepest_train_mV=float(x["v_deepest_train_mV"]),
                gh_deep_true=float(x["gh_deep_true_S_cm2"]), gh_deep_est=float(x["gh_deep_est_S_cm2"]),
                ln_gh_deep_error=float(np.log(x["gh_deep_est_S_cm2"] / x["gh_deep_true_S_cm2"])),
                dvh_true_mV=float(man.loc[tid, "ih_dvh_mV"]),
            ))
    return pd.DataFrame(rows)


def truths_table(runs):
    """One row per (campaign, twin): the parameters the twin was built with."""
    rows = []
    for camp, r in runs.items():
        for _, x in r["manifest"].iterrows():
            rows.append(dict(campaign=camp, twin=twin_label(x["specimen_id"]), real_cell=int(x["twin_of_specimen_id"]),
                             v_rest_mV=float(x["v_rest_mV"]), Cm=float(x["cm_true"]), Rm=float(x["rm_true"]),
                             Ra=float(x["ra_true"]), tau_m_ms=float(x["tau_m_true_ms"]), gbar=float(x["ih_gihbar_S_cm2"]),
                             kappa_tau=float(x["ih_kappa_tau"]), dv_h_mV=float(x["ih_dvh_mV"]), F=float(x["F"])))
    return pd.DataFrame(rows)


def identifiability_table(sens_dir, rec, truths):
    """tw5's sensitivity run: predicted SD of each ln parameter per twin (weighting W0, the fit's own),
    joined with tw5's realised errors and the h-to-leak conductance ratio at the deepest training voltage."""
    s = pd.read_csv(Path(sens_dir) / "identifiability.csv")
    s = s[(s.weighting == "W0") & (s.twin_id >= TWIN_ID_BASE) & (s.twin_id < TWIN_ID_BASE + N_TWINS)].copy()
    tr = truths[truths.campaign == "tw5"].set_index("twin")
    out = []
    for _, x in s.iterrows():
        t = twin_label(x["twin_id"])
        row = dict(twin=t, v_deepest_train_mV=float(x["v_deepest_train_mV"]),
                   m_inf_at_v_deepest=float(x["m_inf_at_v_deepest"]), n_noise=int(x["n_noise"]))
        gh_open = tr.loc[t, "gbar"] * float(x["m_inf_at_v_deepest"])
        row["gh_open_over_gleak"] = float(gh_open * tr.loc[t, "Rm"])    # (S/cm2) / (S/cm2): g_h m_inf / (1/R_m)
        for p in LOG_PARAMS:
            row["predicted_sd_" + p] = float(x["sd_lin_" + p])
            e = rec[(rec.campaign == "tw5") & (rec.twin == t) & (rec.parameter == p)]["ln_error"]
            row["realised_ln_error_" + p] = float(e.iloc[0])
        out.append(row)
    return pd.DataFrame(out)


def refine_starts_table(run_dir, camp):
    """One row per (twin, start) of the local refinement: misfit before and after, convergence."""
    rows = []
    for k in range(N_TWINS):
        f = Path(run_dir) / "fits" / ("twin_%d" % (TWIN_ID_BASE + k)) / "refine_starts.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        for _, x in d.iterrows():
            rows.append(dict(campaign=camp, twin="%02d" % k, start=int(x["start"]), l2_start=float(x["l2_0"]),
                             l2_end=float(x["l2"]), n_evaluations=int(x["nfev"]), converged=bool(x["converged"]),
                             **{"end_" + p: float(x["x_" + p]) for p in LOG_PARAMS}))
    return pd.DataFrame(rows)


def gate_table(runs):
    """Median absolute error per (campaign, parameter), as the runs' gate reports it."""
    rows = []
    for camp, r in runs.items():
        g = pd.read_csv(r["dir"] / "report" / "gate_verdict.csv")
        for _, x in g.iterrows():
            rows.append(dict(campaign=camp, parameter=str(x["parameter"]), n=int(x["n"]),
                             median_abs_error=float(x["median_abs_err"]),
                             tolerance=float(x["tolerance"]) if pd.notna(x["tolerance"]) else np.nan,
                             verdict=str(x["verdict"])))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("tw5", "tw5-sens", "tw6", "tw7", "tw8"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = {c: read_run(getattr(a, c)) for c in ("tw5", "tw6", "tw7", "tw8")}
    # the same ten real cells, in the same order, in every run
    cells = [tuple(r["manifest"].sort_values("specimen_id")["twin_of_specimen_id"]) for r in runs.values()]
    assert all(c == cells[0] for c in cells), "the runs do not share their real cells"
    rec = recovery_table(runs)
    fq = fit_quality_table(runs)
    tr = truths_table(runs)
    ident = identifiability_table(getattr(a, "tw5_sens"), rec, tr)
    starts = refine_starts_table(a.tw5, "tw5")
    gate = gate_table(runs)
    for name, df in (("recovery", rec), ("fit_quality", fq), ("truths", tr), ("identifiability_tw5", ident),
                     ("refine_starts_tw5", starts), ("gate", gate)):
        df.to_csv(out / (name + ".csv"), index=False, float_format="%.10g")
        print("wrote", out / (name + ".csv"), df.shape)


if __name__ == "__main__":
    main()
