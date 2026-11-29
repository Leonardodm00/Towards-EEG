"""Every number the deck's brief quotes, computed from the tidy tables (data/*.csv) and written to
data/key_numbers.json. The brief's numbers are copied from this file; check_brief.py compares them.

Usage:  python deck_numbers.py --data ../data
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import linregress, spearmanr

K_MV = 8.05
P = ["Cm", "Rm", "Ra", "gbar", "kappa_tau"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args(argv)
    d = Path(a.data)
    rd = lambda n: pd.read_csv(d / (n + ".csv"), dtype={"twin": str})
    rec, fq, idt, st, gate, deg = rd("recovery"), rd("fit_quality"), rd("identifiability_tw5"), \
        rd("refine_starts_tw5"), rd("gate"), pd.read_csv(d / "illustration_degeneracy.csv")
    summ = pd.read_csv(d / "illustration_summary.csv")
    N = {}

    def piv(camp, col="ln_error"):
        r = rec[(rec.campaign == camp) & rec.parameter.isin(P)]
        return r.pivot(index="twin", columns="parameter", values=col)[P]

    for camp in ("tw5", "tw6", "tw7", "tw8"):
        e = piv(camp)
        f = piv(camp, "ratio")
        q = fq[fq.campaign == camp]
        g = gate[gate.campaign == camp].set_index("parameter")
        N[camp] = dict(
            n_twins=int(len(e)), fits_ok=int((q.status == "ok").sum()),
            median_abs_ln_error={p: round(float(e[p].abs().median()), 3) for p in P},
            typical_error_pct={p: int(round(100 * (np.exp(e[p].abs().median()) - 1))) for p in P},
            median_ln_error={p: round(float(e[p].median()), 3) for p in P},
            median_factor={p: round(float(np.exp(e[p].median())), 2) for p in P},
            ratio_min={p: round(float(f[p].min()), 3) for p in P}, ratio_max={p: round(float(f[p].max()), 3) for p in P},
            max_abs_pct={p: int(np.ceil(100 * float(np.max(np.abs(f[p] - 1))))) for p in P},
            n_within_25pct={p: int(((f[p] >= 0.8) & (f[p] <= 1.25)).sum()) for p in P},
            gate={p: g.loc[p, "verdict"] for p in g.index},
            verdicts=q.verdict.value_counts().to_dict(),
            starts_converged=int(q.starts_converged.sum()), starts_total=int(3 * len(q)),
            fit_hours_min=round(float(q.fit_hours.min()), 1), fit_hours_max=round(float(q.fit_hours.max()), 1),
            fit_hours_total=round(float(q.fit_hours.sum()), 1),
            misfit_at_estimate_pct=[round(100 * float(q.misfit_at_estimate.min()), 1),
                                    round(100 * float(q.misfit_at_estimate.max()), 1)],
            misfit_at_truth_pct=[round(100 * float(q.misfit_at_truth.min()), 1),
                                 round(100 * float(q.misfit_at_truth.max()), 1)],
            median_misfit_at_estimate_pct=round(100 * float(q.misfit_at_estimate.median()), 2),
            loss_at_estimate=[round(float(q.loss_at_estimate.min()), 4), round(float(q.loss_at_estimate.max()), 4)],
            loss_at_truth=[round(float(q.loss_at_truth.min()), 4), round(float(q.loss_at_truth.max()), 4)],
            median_abs_ln_gh_deep=round(float(q.ln_gh_deep_error.abs().median()), 3),
            typical_error_pct_gh_deep=int(round(100 * (np.exp(float(q.ln_gh_deep_error.abs().median())) - 1))),
            code_commits=sorted(q.code_commit.unique().tolist()),
        )
        N[camp]["gate_passed"] = all(v == "pass" for k, v in N[camp]["gate"].items() if v != "not gated")
    # tw5 optimiser details
    sp = st.groupby("twin").apply(lambda g_: max(float(np.ptp(np.log(g_["end_" + p]))) for p in P))
    N["tw5"]["max_spread_of_end_points_pct"] = round(100 * float(sp.max()), 2)
    N["tw5"]["steps_per_start"] = [int(st.n_evaluations.min()), int(st.n_evaluations.max())]
    # sensitivity (tw5's twins)
    x, y = idt["predicted_sd_gbar"], idt["realised_ln_error_gbar"].abs()
    N["sens"] = dict(
        predicted_sd_gbar_range=[round(float(x.min()), 3), round(float(x.max()), 1)],
        twin_of_min=idt.loc[x.idxmin(), "twin"], twin_of_max=idt.loc[x.idxmax(), "twin"],
        spearman_pred_vs_actual_gbar=round(float(spearmanr(x, y).statistic), 2),
        spearman_pred_vs_actual_gbar_p=round(float(spearmanr(x, y).pvalue), 4),
        spearman_pred_vs_actual_kappa=round(float(spearmanr(idt["predicted_sd_kappa_tau"],
                                                            idt["realised_ln_error_kappa_tau"].abs()).statistic), 2),
        n_within_2x_predicted=int((y <= 2 * x).sum()),
        outliers_above_2x=idt.loc[y > 2 * x, "twin"].tolist(),
        v_deepest_range_mV=[round(float(idt.v_deepest_train_mV.min()), 1), round(float(idt.v_deepest_train_mV.max()), 1)],
        spearman_pred_vs_v_deepest=round(float(spearmanr(x, idt.v_deepest_train_mV).statistic), 2),
        spearman_actual_vs_v_deepest=round(float(spearmanr(y, idt.v_deepest_train_mV).statistic), 2),
        visibility_range=[round(float(idt.gh_open_over_gleak.min()), 4), round(float(idt.gh_open_over_gleak.max()), 1)],
        spearman_visibility_vs_actual=round(float(spearmanr(idt.gh_open_over_gleak, y).statistic), 2),
        spearman_visibility_vs_actual_p=float("%.2g" % spearmanr(idt.gh_open_over_gleak, y).pvalue),
        spearman_visibility_vs_predicted=round(float(spearmanr(idt.gh_open_over_gleak, x).statistic), 2),
        visible_ge_0p15_max_pct=int(round(100 * (np.exp(float(y[idt.gh_open_over_gleak >= 0.15].max())) - 1))),
        visible_lt_0p02_min_factor=round(float(np.exp(y[idt.gh_open_over_gleak < 0.02].min())), 2),
    )
    # tw6
    dv = rec[(rec.campaign == "tw6") & (rec.parameter == "dv_h")]
    e6 = piv("tw6")
    tr6 = fq[fq.campaign == "tw6"].set_index("twin")
    dvh6 = dv.set_index("twin")
    prod = e6["gbar"] + dvh6.loc[e6.index, "estimate"] / K_MV - dvh6.loc[e6.index, "truth"] / K_MV
    N["tw6"].update(n_dvh_on_bound=int((dv.estimate.abs() >= 9.8).sum()), n_dvh_within_3mV=int((dv.error_mV.abs() <= 3).sum()),
                    median_abs_dvh_error_mV=round(float(dv.error_mV.abs().median()), 1),
                    median_abs_ln_product_error=round(float(prod.abs().median()), 2),
                    typical_error_pct_product=int(round(100 * (np.exp(float(prod.abs().median())) - 1))))
    # tw7: paired shifts against tw5
    sh = piv("tw7") - piv("tw5")
    N["tw7"].update(paired_shift_median={p: round(float(sh[p].median()), 3) for p in P},
                    paired_shift_min={p: round(float(sh[p].min()), 3) for p in P},
                    paired_shift_max={p: round(float(sh[p].max()), 3) for p in P},
                    twins_zero_converged=fq[(fq.campaign == "tw7") & (fq.starts_converged == 0)].twin.tolist())
    # tw8
    e8, e5 = piv("tw8"), piv("tw5")
    q8 = fq[fq.campaign == "tw8"].set_index("twin")
    dvk = q8.loc[e8.index, "dvh_true_mV"] / K_MV
    N["tw8"].update(n_positive_shift=int((q8.dvh_true_mV > 0).sum()),
                    median_dvh_over_k=round(float(dvk.median()), 2),
                    pearson_gbar_err_vs_dvh_over_k=round(float(linregress(dvk, e8["gbar"]).rvalue), 2),
                    kappa_on_upper_bound=sorted(rec[(rec.campaign == "tw8") & (rec.parameter == "kappa_tau")
                                                    & rec.on_rail].twin.tolist()),
                    n_gbar_better_than_tw6=int((e8["gbar"].abs() < e6["gbar"].abs()).sum()),
                    n_kappa_better_than_tw6=int((e8["kappa_tau"].abs() < e6["kappa_tau"].abs()).sum()))
    # illustration
    N["illustration"] = dict(sag_mV=[round(float(v), 1) for v in summ.sag_mV],
                             amps_pA=[int(v) for v in summ.amp_pA],
                             v_min_mV=[round(float(v), 1) for v in summ.v_min],
                             cosine_min=round(float(deg.cosine.min()), 4),
                             size_ratio_range=[round(float(deg.size_ratio_k_dvh_over_gbar.min()), 2),
                                               round(float(deg.size_ratio_k_dvh_over_gbar.max()), 2)])
    (d / "key_numbers.json").write_text(json.dumps(N, indent=1, default=str), encoding="utf-8")
    print(json.dumps(N, indent=1, default=str))


if __name__ == "__main__":
    main()
