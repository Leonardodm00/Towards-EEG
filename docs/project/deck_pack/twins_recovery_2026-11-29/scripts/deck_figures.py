"""Data figures of the twins' deck (plotting only: reads the tidy CSVs written by deck_tables.py and
deck_illustration.py; computes nothing that is reported as a result except medians and counts).

Usage:  python deck_figures.py --data ../data --out ../figures [--only fig06,fig08]
Each figure is written as PNG (about 3200 px wide for a full-width chart) and SVG (text kept as text,
font Inter).
"""
import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

import deck_style as S

C = S.PALETTE
K_MV = 8.05                 # slope of the h-current's activation curve (Ih_human)
V_HALF = -90.87             # its half-activation voltage
TAU_H_BASE_PK_MS = 342.57   # its slowest time constant at kappa_tau = 1 (run_config.json: tau_h_pk.base_ms)
GATE = {"Cm": 1.25, "gbar": 1.25, "kappa_tau": 1.5}     # the gate's tolerance on the median factor
TWINS = ["%02d" % k for k in range(10)]
# fixed horizontal offset of each twin's dot inside a column (the same in every column, so paired lines meet)
OFFSET = {t: ((7 * k) % 10 - 4.5) / 4.5 * 0.075 for k, t in enumerate(TWINS)}


# ----------------------------------------------------------------------------------------- loading
def load(data):
    d = Path(data)
    rd = lambda n: pd.read_csv(d / (n + ".csv"), dtype={"twin": str})
    return dict(rec=rd("recovery"), fq=rd("fit_quality"), tr=rd("truths"), ident=rd("identifiability_tw5"),
                starts=rd("refine_starts_tw5"), gate=rd("gate"),
                traces=pd.read_csv(d / "illustration_traces.csv"),
                fp=pd.read_csv(d / "illustration_fingerprints.csv"),
                deg=pd.read_csv(d / "illustration_degeneracy.csv"))


def ratios(rec, camp):
    r = rec[(rec.campaign == camp) & rec.parameter.isin(S.LOG_PARAMS)]
    return r.pivot(index="twin", columns="parameter", values="ratio")[list(S.LOG_PARAMS)]


def typical_pct(series):
    """'typical error' of a set of factors: the median of |ln(factor)|, as a percentage."""
    return 100.0 * (np.exp(np.median(np.abs(np.log(series)))) - 1.0)


# ----------------------------------------------------------------------------------------- helpers
def xlabels(ax, params, positions, fontsize=13):
    ax.set_xticks(positions)
    ax.set_xticklabels(["%s\n%s" % (S.PARAM_LABEL[p], S.PARAM_PLAIN[p]) for p in params], fontsize=fontsize)
    ax.tick_params(axis="x", length=0, pad=8)


def gate_bands(ax, params, positions, half=0.42):
    for p, x in zip(params, positions):
        if p in GATE:
            t = GATE[p]
            ax.add_patch(Rectangle((x - half, 1 / t), 2 * half, t - 1 / t, facecolor=C["band"], edgecolor="none",
                                   zorder=0))


def box(ax, x, series, col, light, width=0.32, label_if=None, point_size=34, scale=1.0):
    """One box (full range whiskers) with the ten twins as dots at their fixed offsets.
    series: pandas Series indexed by twin. label_if(value) -> True labels that dot with its twin id."""
    v = series.values.astype(float)
    ax.boxplot([v], positions=[x], widths=width, whis=(0, 100), patch_artist=True, showfliers=False,
               boxprops=dict(facecolor=light, edgecolor=col, linewidth=1.6),
               medianprops=dict(color=col, linewidth=2.8), whiskerprops=dict(color=col, linewidth=1.6),
               capprops=dict(color=col, linewidth=1.6), zorder=2)
    xs = np.array([x + scale * OFFSET[t] for t in series.index])
    ax.scatter(xs, v, s=point_size, color=col, edgecolor="white", linewidth=0.9, zorder=3)
    if label_if is not None:
        chosen = sorted([i for i in range(v.size) if label_if(v[i])], key=lambda i: v[i])
        last, side = None, 1
        for i in chosen:
            side = -side if (last is not None and abs(np.log10(v[i] / last)) < 0.07) else 1
            ax.annotate(series.index[i], (xs[i], v[i]), xytext=(7 * side, 0), textcoords="offset points",
                        fontsize=10.5, color=C["ink2"], va="center", ha="left" if side > 0 else "right", zorder=4)
            last = v[i]
    return xs


def unity(ax):
    ax.axhline(1.0, color=C["ink2"], linewidth=1.2, zorder=1)


def outside(f, lim=1.5):
    return f > lim or f < 1 / lim


def campaign_pair(ax, rec, test, ylim, params=S.LOG_PARAMS, expect=None, label_test=False):
    """Reference (tw5, blue) against one test run, factor axis, gate bands."""
    ref, tst = ratios(rec, "tw5"), ratios(rec, test)
    pos = np.arange(len(params), dtype=float)
    gate_bands(ax, params, pos)
    unity(ax)
    for p, x in zip(params, pos):
        box(ax, x - 0.2, ref[p], C["tw5"], C["tw5_light"])
        box(ax, x + 0.2, tst[p], C[test], C[test + "_light"], label_if=outside if label_test else None)
        if expect is not None and p in expect:
            ax.hlines(expect[p], x + 0.0, x + 0.4, color=C["ink"], linestyle=(0, (2, 2)), linewidth=2.2, zorder=5)
    S.factor_axis(ax, *ylim)
    S.grid_y(ax)
    xlabels(ax, params, pos)
    ax.set_xlim(-0.6, len(params) - 0.4)


def legend_campaigns(fig, items, ncol=3, y=0.0, extra=()):
    h = [Patch(facecolor=C[c + "_light"], edgecolor=C[c], linewidth=1.6, label=lab) for c, lab in items]
    fig.legend(handles=h + list(extra), loc="lower center", ncol=ncol, frameon=False, fontsize=12,
               bbox_to_anchor=(0.5, y))


# ----------------------------------------------------------------------------------------- figures
def fig03_traces(D, out):
    """What the fit sees: long current steps and the voltage responses, with the sag; noise in a zoom."""
    tr = D["traces"]
    amps = sorted({int(c.split("_")[-1]) for c in tr.columns if c.startswith("V_clean_")}, reverse=True)  # -30 .. -150
    t = tr["t_ms"].values
    fig = plt.figure(figsize=S.FIG_WIDE)
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 3.2], width_ratios=[3.1, 1.25], hspace=0.12, wspace=0.2,
                          left=0.08, right=0.98, top=0.93, bottom=0.12)
    ai = fig.add_subplot(gs[0, 0])
    av = fig.add_subplot(gs[1, 0], sharex=ai)
    az = fig.add_subplot(gs[:, 1])
    shades = [C["seq"][2], C["seq"][3], C["seq"][5], C["seq"][6]]        # weak step light, strong step dark
    thin = slice(None, None, 3)                                          # every 3rd sample for the noisy lines
    for amp, col in zip(amps, shades):
        ai.plot(t, tr["I_pA_%d" % amp], color=col, linewidth=1.8)
        av.plot(t[thin], tr["V_noisy_%d" % amp].values[thin], color=col, linewidth=0.6, alpha=0.5)
        av.plot(t, tr["V_clean_%d" % amp], color=col, linewidth=2.0)
        y = tr["V_clean_%d" % amp].values[(t > 1050) & (t < 1060)].mean()
        av.text(1050, y + 0.5, "\u2212%d pA" % abs(amp), fontsize=11.5, color=col, va="bottom", ha="center")
    ai.set_ylabel("current\n(pA)")
    ai.tick_params(labelbottom=False)
    ai.set_yticks([0, -150])
    av.set_ylabel("membrane potential (mV)")
    av.set_xlabel("time (ms)")
    av.set_xlim(0, t[-1])
    a = min(amps)
    v = tr["V_clean_%d" % a].values
    on = (t >= 200) & (t < 1200)
    i_min = np.argmin(np.where(on, v, np.inf))
    v_end = v[(t > 1150) & (t < 1200)].mean()
    xa = t[i_min] + 45
    av.annotate("", xy=(xa, v[i_min]), xytext=(xa, v_end), arrowprops=dict(arrowstyle="<->", color=C["ink"],
                                                                           linewidth=1.4))
    av.text(xa + 20, v[i_min] + 0.2, "sag: the h-current turns on\nand pulls the voltage back", fontsize=12,
            va="center", color=C["ink"])
    noise = tr["V_noisy_%d" % a].values - v
    starts = np.arange(600.0, 1100.0, 5.0)
    z0 = float(starts[np.argmin([abs(noise[(t >= s0) & (t <= s0 + 60)].mean()) for s0 in starts])])
    z1 = z0 + 60.0
    m = (t >= z0) & (t <= z1)
    av.add_patch(Rectangle((z0, v[m].min() - 0.7), z1 - z0, 1.4 + v[m].max() - v[m].min(), fill=False,
                           edgecolor=C["ink"], linewidth=1.0, zorder=5))
    av.text((z0 + z1) / 2, v[m].max() + 0.9, "zoom", fontsize=11, color=C["ink"], ha="center")
    az.plot(t[m], tr["V_noisy_%d" % a].values[m], color=shades[-1], linewidth=0.9, alpha=0.85,
            label="noisy trace (as recorded)")
    az.plot(t[m], v[m], color=C["ink"], linewidth=2.2, label="noise-free response")
    az.set_title("zoom: 60 ms of the strongest step", fontsize=12, color=C["ink2"], loc="left")
    az.set_xlabel("time (ms)")
    az.set_ylabel("mV")
    az.legend(frameon=False, fontsize=11, loc="upper left")
    for ax in (ai, av, az):
        S.grid_y(ax)
    return S.save(fig, out, "fig03_what_the_fit_sees")


def fig04_fingerprints(D, out):
    """The change of the voltage trace when each parameter is 10% larger (one step, -110 pA)."""
    fp = D["fp"]
    t = fp["t_ms"].values
    fig, axes = plt.subplots(1, 5, figsize=S.FIG_WIDE, sharex=True)
    fig.subplots_adjust(left=0.085, right=0.99, top=0.76, bottom=0.17, wspace=0.45)
    for ax, p in zip(axes, S.LOG_PARAMS):
        dv = fp["dV_" + p].values * np.log(1.1)
        ax.axvspan(200, 1200, color=C["band"], zorder=0)
        ax.axhline(0, color=C["axis"], linewidth=1.0)
        ax.plot(t, dv, color=C["tw5"], linewidth=2.2)
        lim = 1.2 * np.abs(dv).max()
        ax.set_ylim(-lim, lim)
        ax.set_title("%s\n%s" % (S.PARAM_LABEL[p], S.PARAM_PLAIN[p].replace("\n", " ")), fontsize=13.5, pad=26)
        ax.text(0.5, 1.02, "largest change %.2f mV" % np.abs(dv).max(), transform=ax.transAxes, ha="center",
                va="bottom", fontsize=11, color=C["ink2"])
        ax.set_xticks([0, 500, 1000, 1500])
        ax.set_xlim(0, t[-1])
        S.grid_y(ax)
    axes[0].set_ylabel("change of the voltage (mV)\nwhen the setting is 10 % larger")
    fig.supxlabel("time (ms); grey: the 1-s step of −110 pA; each panel has its own scale", fontsize=13,
                  color=C["ink"], y=0.03)
    return S.save(fig, out, "fig04_fingerprints")


def fig06_recovery_tw5(D, out):
    """The reference test: estimate / truth for the five parameters, ten twins."""
    r = ratios(D["rec"], "tw5")
    params = list(S.LOG_PARAMS)
    pos = np.array([0, 1, 2, 3.5, 4.5])
    fig, ax = plt.subplots(figsize=S.FIG_WIDE)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.88, bottom=0.17)
    gate_bands(ax, params, pos, half=0.36)
    unity(ax)
    for p, x in zip(params, pos):
        box(ax, x, r[p], C["tw5"], C["tw5_light"], width=0.4, label_if=outside if p in ("gbar", "kappa_tau") else None)
        ax.text(x, 27.0, "typical error\n%d %%" % round(typical_pct(r[p].values)), ha="center", va="center",
                fontsize=12.5, color=C["ink"])
    S.factor_axis(ax, 0.25, 40)
    S.grid_y(ax)
    xlabels(ax, params, pos)
    ax.set_xlim(-0.6, 5.1)
    ax.set_ylabel("estimate ÷ true value")
    ax.text(1.0, 0.28, "passive membrane", ha="center", fontsize=12, color=C["ink2"])
    ax.text(4.0, 0.28, "h-current", ha="center", fontsize=12, color=C["ink2"])
    ax.axvline(2.75, color=C["grid"], linewidth=1.5)
    h = [Patch(facecolor=C["band"], edgecolor="none", label="pass band of the test (the median must fall inside)"),
         Line2D([], [], color=C["tw5"], linewidth=2.8, label="median of the ten twins")]
    ax.legend(handles=h, loc="upper left", frameon=False, fontsize=11.5, bbox_to_anchor=(0.0, 1.13), ncol=2)
    return S.save(fig, out, "fig06_recovery_reference")


def fig07_twin_matrix(D, out):
    """Per twin and parameter: estimate / truth, rows ordered by how visible the h-current is."""
    r = ratios(D["rec"], "tw5")
    idt = D["ident"].set_index("twin")
    order = idt["gh_open_over_gleak"].sort_values(ascending=False).index.tolist()
    r = r.loc[order]
    params = list(S.LOG_PARAMS)
    fig = plt.figure(figsize=S.FIG_WIDE)
    gs = fig.add_gridspec(1, 2, width_ratios=[3.3, 1.4], wspace=0.06, left=0.1, right=0.97, top=0.84, bottom=0.17)
    ax = fig.add_subplot(gs[0])
    bx = fig.add_subplot(gs[1], sharey=ax)
    bins = [0, np.log(1.1), np.log(1.25), 0.5, 1.0, np.inf]
    cols = ["#ffffff", C["seq"][0], C["seq"][2], C["seq"][4], C["seq"][6]]
    names = ["under 10 %", "10-25 %", "25-65 %", "×1.65 to ×2.7", "over ×2.7"]
    for i, tw in enumerate(order):
        for j, p in enumerate(params):
            f = r.loc[tw, p]
            k = np.searchsorted(bins, abs(np.log(f)), side="right") - 1
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=cols[k], edgecolor="white", linewidth=2))
            ax.text(j + 0.5, i + 0.5, ("×%.2f" % f) if f < 9.995 else ("×%.1f" % f), ha="center",
                    va="center", fontsize=12.5, color="white" if k >= 3 else C["ink"])
    ax.set_xlim(0, 5)
    ax.set_ylim(len(order), 0)
    ax.set_xticks(np.arange(5) + 0.5)
    ax.set_xticklabels(["%s\n%s" % (S.PARAM_LABEL[p], S.PARAM_PLAIN[p]) for p in params], fontsize=12)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(order)) + 0.5)
    ax.set_yticklabels(["twin %s" % t for t in order], fontsize=12.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    vis = idt.loc[order, "gh_open_over_gleak"].values
    bx.barh(np.arange(len(order)) + 0.5, vis, height=0.55, color=C["ink2"])
    bx.set_xscale("log")
    bx.set_xlim(1e-3, 10)
    for i, v in enumerate(vis):
        bx.text(v * 1.25, i + 0.5, "%.2g" % v, va="center", fontsize=11, color=C["ink"])
    bx.set_title("how visible the h-current is\n(open h- ÷ leak conductance\nat the deepest step)",
                 fontsize=11.5, color=C["ink"], loc="left")
    bx.tick_params(labelleft=False, length=0)
    bx.spines["left"].set_visible(False)
    S.plain_log_ticks(bx.xaxis, [1e-3, 1e-2, 1e-1, 1, 10])
    bx.tick_params(axis="x", labelsize=11)
    bx.grid(axis="x", color=C["grid"], linewidth=1.0)
    bx.set_axisbelow(True)
    h = [Patch(facecolor=c, edgecolor=C["axis"], linewidth=0.6, label=l) for c, l in zip(cols, names)]
    fig.legend(handles=h, loc="lower left", ncol=5, frameon=False, fontsize=11, bbox_to_anchor=(0.1, 0.0),
               title="size of the error (either direction):", title_fontsize=11, alignment="left")
    return S.save(fig, out, "fig07_twin_by_twin")


def fig08_optimiser(D, out):
    """The optimiser is not the bottleneck: misfit at the true values and at the estimate, per twin."""
    fq = D["fq"][D["fq"].campaign == "tw5"].set_index("twin")
    fig, ax = plt.subplots(figsize=S.FIG_HALF)
    fig.subplots_adjust(left=0.2, right=0.86, top=0.93, bottom=0.12)
    a, b = 100 * fq["misfit_at_truth"].values, 100 * fq["misfit_at_estimate"].values
    for ai, bi in zip(a, b):
        ax.plot([0, 1], [ai, bi], color=C["tw5"], linewidth=1.8, marker="o", markersize=7, markeredgecolor="white")
    lab_y = S.spread(b, 0.035)
    for tw, yi in zip(fq.index, lab_y):
        ax.text(1.08, yi, tw, fontsize=10.5, color=C["ink2"], va="center")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["at the true\nvalues", "at the fit's\nestimate"], fontsize=13)
    ax.set_xlim(-0.25, 1.25)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 3])
    ax.set_yticklabels(["0.5 %", "1 %", "2 %", "3 %"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylabel("mismatch between model and twin\n(% of the response size)")
    S.grid_y(ax)
    return S.save(fig, out, "fig08_optimiser_check")


def _scatter_twins(ax, x, y, idx, col):
    ax.scatter(x, y, s=70, color=col, edgecolor="white", linewidth=1, zorder=3)
    for tw, xi, yi in zip(idx, x, y):
        ax.annotate(tw, (xi, yi), xytext=(7, -2), textcoords="offset points", fontsize=11, color=C["ink2"])


def fig09_predicted(D, out):
    """Predicted spread (sensitivity analysis, before fitting) against the realised error, h-channel density."""
    d = D["ident"].set_index("twin")
    x, y = d["predicted_sd_gbar"].values, np.abs(d["realised_ln_error_gbar"].values)
    fig, ax = plt.subplots(figsize=S.FIG_HALF)
    fig.subplots_adjust(left=0.17, right=0.96, top=0.93, bottom=0.16)
    lo, hi = 0.006, 40
    xx = np.array([lo, hi])
    ax.fill_between(xx, 2 * xx, 100, color=C["band"], zorder=0)
    ax.plot(xx, xx, color=C["ink2"], linestyle=(0, (2, 2)), linewidth=1.5)
    ax.text(0.5, 0.33, "error = predicted spread", rotation=38, fontsize=10.5, color=C["ink2"])
    ax.axhline(np.log(1.25), color=C["ink2"], linewidth=1.2)
    ax.text(lo * 1.15, np.log(1.25) * 1.12, "25 % error", fontsize=11, color=C["ink2"])
    ax.text(0.009, 2.4, "more than twice\nthe predicted spread", fontsize=11, color=C["ink2"])
    _scatter_twins(ax, x, y, d.index, C["tw5"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(0.003, 6)
    S.plain_log_ticks(ax.xaxis, [0.01, 0.1, 1, 10])
    S.plain_log_ticks(ax.yaxis, [0.01, 0.1, 1])
    ax.set_xlabel("spread predicted before fitting\n(SD of ln estimate over 200 noise draws)")
    ax.set_ylabel("actual error of the fit, |ln (estimate ÷ truth)|")
    S.grid_xy(ax)
    return S.save(fig, out, "fig09_predicted_vs_actual")


def fig10_visibility(D, out):
    """The error of the h-channel density against how visible the h-current is at the deepest step."""
    d = D["ident"].set_index("twin")
    x, y = d["gh_open_over_gleak"].values, np.abs(d["realised_ln_error_gbar"].values)
    fig, ax = plt.subplots(figsize=S.FIG_HALF)
    fig.subplots_adjust(left=0.17, right=0.96, top=0.93, bottom=0.16)
    ax.axhline(np.log(1.25), color=C["ink2"], linewidth=1.2)
    ax.text(2.2, np.log(1.25) * 1.12, "25 % error", fontsize=11, color=C["ink2"])
    _scatter_twins(ax, x, y, d.index, C["tw5"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1e-3, 10)
    ax.set_ylim(0.003, 6)
    S.plain_log_ticks(ax.xaxis, [0.001, 0.01, 0.1, 1, 10])
    S.plain_log_ticks(ax.yaxis, [0.01, 0.1, 1])
    ax.set_xlabel("how visible the h-current is: open h- ÷ leak\nconductance at the deepest training step")
    ax.set_ylabel("actual error of the fit, |ln (estimate ÷ truth)|")
    S.grid_xy(ax)
    return S.save(fig, out, "fig10_visible_h_current")


def fig11_six_parameters(D, out):
    rec = D["rec"]
    fig = plt.figure(figsize=S.FIG_WIDE)
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1], wspace=0.28, left=0.08, right=0.98, top=0.93, bottom=0.2)
    ax = fig.add_subplot(gs[0])
    campaign_pair(ax, rec, "tw6", (0.25, 22))
    ax.set_ylabel("estimate ÷ true value")
    bx = fig.add_subplot(gs[1])
    dv = rec[(rec.campaign == "tw6") & (rec.parameter == "dv_h")]
    for b in (-10, 10):
        bx.axhline(b, color=C["ink2"], linestyle=(0, (4, 3)), linewidth=1.3)
    bx.plot([-10, 10], [-10, 10], color=C["axis"], linewidth=1.4)
    bx.scatter(dv.truth, dv.estimate, s=70, color=C["tw6"], edgecolor="white", linewidth=1, zorder=3)
    bx.text(-9.4, 10.7, "edge of the search box, +10 mV", fontsize=11, color=C["ink2"])
    bx.text(-9.4, -11.9, "edge of the search box, −10 mV", fontsize=11, color=C["ink2"])
    bx.text(-7.5, -4.0, "perfect\nrecovery", fontsize=11, color=C["ink2"])
    bx.set_xlim(-10, 10)
    bx.set_ylim(-13, 13)
    bx.set_xlabel("true shift of the h-curve, Δv$_h$ (mV)")
    bx.set_ylabel("fitted shift (mV)")
    S.grid_xy(bx)
    legend_campaigns(fig, [("tw5", "reference: five parameters"), ("tw6", "six parameters (shift fitted too)")],
                     ncol=2, y=0.0)
    return S.save(fig, out, "fig11_six_parameters")


def fig12_degeneracy(D, out):
    """Why the shift cannot be fitted: the open h-conductance curves and the two fingerprints."""
    fig = plt.figure(figsize=S.FIG_WIDE)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1], wspace=0.25, left=0.08, right=0.98, top=0.9, bottom=0.15)
    ax = fig.add_subplot(gs[0])
    v = np.linspace(-115, -50, 400)
    minf = lambda v, d: 1 / (1 + np.exp((v - V_HALF - d) / K_MV))
    vd = D["ident"]["v_deepest_train_mV"].values
    for d, col, ls in ((-5, C["ink2"], (0, (1.5, 2))), (0, C["ink"], "-"), (+5, C["ink2"], (0, (6, 3)))):
        f = np.exp(-d / K_MV)
        lab = ("published curve" if d == 0 else
               "curve shifted %s%d mV, \u00d7%.2f channels" % ("\u2212" if d < 0 else "+", abs(d), f))
        ax.plot(v, f * minf(v, d), color=col, linewidth=2.4, linestyle=ls, label=lab)
    ax.vlines(vd, 0.006, 0.009, color=C["tw5"], linewidth=2.2)
    ax.text(-114, 0.0107, "deepest voltage reached by each twin's steps (ten ticks)", fontsize=11, color=C["tw5_dark"])
    ax.set_yscale("log")
    ax.set_ylim(0.006, 3)
    ax.set_xlim(-115, -50)
    S.plain_log_ticks(ax.yaxis, [0.01, 0.03, 0.1, 0.3, 1, 2])
    ax.set_xlabel("membrane potential (mV)")
    ax.set_ylabel("open h-conductance (relative to\nall published channels open)")
    ax.legend(frameon=False, fontsize=11, loc="upper right")
    S.grid_y(ax)
    bx = fig.add_subplot(gs[1])
    fp = D["fp"]
    t = fp["t_ms"].values
    ratio = float(D["deg"].set_index("amp_pA").loc[-110.0, "size_ratio_k_dvh_over_gbar"])
    shift = np.log(1.1) * K_MV / ratio
    bx.axvspan(200, 1200, color=C["band"], zorder=0)
    bx.axhline(0, color=C["axis"], linewidth=1.0)
    bx.plot(t, fp["dV_gbar"].values * np.log(1.1), color=C["ink"], linewidth=3.4, label="10 % more h-channels")
    bx.plot(t, fp["dV_dv_h_per_mV"].values * shift, color=C["tw6"], linewidth=2.0, linestyle=(0, (5, 3)),
            label="activation curve shifted by +%.1f mV" % shift)
    bx.set_xlabel("time (ms); grey: the −110 pA step")
    bx.set_ylabel("change of the voltage (mV)")
    bx.legend(frameon=False, fontsize=11.5, loc="upper left")
    bx.set_xlim(0, t[-1])
    S.grid_y(bx)
    return S.save(fig, out, "fig12_why_the_shift_hides")


def fig13_hidden_shift(D, out):
    rec = D["rec"]
    fig = plt.figure(figsize=S.FIG_WIDE)
    gs = fig.add_gridspec(1, 2, width_ratios=[2.2, 1], wspace=0.28, left=0.08, right=0.98, top=0.93, bottom=0.2)
    ax = fig.add_subplot(gs[0])
    campaign_pair(ax, rec, "tw8", (0.25, 22))
    ax.set_ylabel("estimate ÷ true value")
    bx = fig.add_subplot(gs[1])
    g = rec[(rec.campaign == "tw8") & (rec.parameter == "gbar")].set_index("twin")
    fq = D["fq"][D["fq"].campaign == "tw8"].set_index("twin")
    x = fq.loc[g.index, "dvh_true_mV"].values
    xs = np.linspace(-5.5, 5.5, 50)
    bx.plot(xs, np.exp(xs / K_MV), color=C["ink"], linestyle=(0, (2, 2)), linewidth=2, label="expected from the curve")
    bx.axhline(1, color=C["ink2"], linewidth=1.2)
    bx.scatter(x, g["ratio"].values, s=70, color=C["tw8"], edgecolor="white", linewidth=1, zorder=3)
    for tw, xi, yi in zip(g.index, x, g["ratio"].values):
        if tw in ("03", "06"):
            bx.annotate(tw, (xi, yi), xytext=(7, -2), textcoords="offset points", fontsize=11, color=C["ink2"])
    S.factor_axis(bx, 0.25, 22)
    bx.set_xlim(-5.5, 5.5)
    bx.set_xlabel("hidden shift of the h-curve (mV)")
    bx.set_ylabel("h-channel density: estimate ÷ true")
    bx.legend(frameon=False, fontsize=11, loc="upper left")
    S.grid_xy(bx)
    legend_campaigns(fig, [("tw5", "reference: no shift in the twins"),
                           ("tw8", "twins with a hidden shift (−5 to +5 mV), five-parameter fit")], ncol=2, y=0.0)
    return S.save(fig, out, "fig13_hidden_shift")


def fig14_gh_deep(D, out):
    """The h-conductance at the deepest step is recovered even when the density is not."""
    rec, fq = D["rec"], D["fq"]
    fig, ax = plt.subplots(figsize=S.FIG_WIDE)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.9, bottom=0.2)
    xpos = 0.0
    ticks, labs = [], []
    for camp in ("tw5", "tw6", "tw8"):
        g = rec[(rec.campaign == camp) & (rec.parameter == "gbar")].set_index("twin")["ratio"]
        q = fq[fq.campaign == camp].set_index("twin")
        h = np.exp(q.loc[g.index, "ln_gh_deep_error"])
        xa = box(ax, xpos, g, C[camp], C[camp + "_light"], width=0.36)
        xb = box(ax, xpos + 1, h, C[camp], C[camp + "_light"], width=0.36)
        for i in range(g.size):
            ax.plot([xa[i], xb[i]], [g.values[i], h.values[i]], color=C["axis"], linewidth=1.0, zorder=1)
        ticks += [xpos, xpos + 1]
        labs += ["h-channel\ndensity $\\bar g_h$", "h-conductance at\nthe deepest step"]
        ax.text(xpos + 0.5, 48, S.CAMPAIGN_SHORT[camp], ha="center", fontsize=13.5, color=C[camp + "_dark"],
                fontweight="bold")
        xpos += 2.8
    unity(ax)
    S.factor_axis(ax, 0.25, 64)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labs, fontsize=12)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.set_ylabel("estimate ÷ true value")
    S.grid_y(ax)
    return S.save(fig, out, "fig14_conductance_at_deepest_step")


def fig16_wrong_thickness(D, out):
    rec = D["rec"]
    exp_ = {"Cm": 1.5, "Rm": 1 / 1.5, "Ra": 1 / 2.25, "gbar": 1.5, "kappa_tau": 1.0}
    fig = plt.figure(figsize=S.FIG_WIDE)
    gs = fig.add_gridspec(1, 2, width_ratios=[3, 2], wspace=0.22, left=0.08, right=0.98, top=0.9, bottom=0.27)
    ax = fig.add_subplot(gs[0])
    campaign_pair(ax, rec, "tw7", (0.3, 2.2), params=("Cm", "Rm", "Ra"), expect=exp_)
    S.factor_axis(ax, 0.3, 2.2, ticks=(0.25, 0.33, 0.5, 0.67, 1, 1.5, 2))
    ax.set_yticks([1 / 3, 0.5, 2 / 3, 1, 1.5, 2])
    ax.set_yticklabels(["÷3", "÷2", "÷1.5", "×1", "×1.5", "×2"])
    ax.set_ylabel("estimate ÷ true value")
    ax.set_title("passive membrane", fontsize=13, color=C["ink2"], loc="left")
    bx = fig.add_subplot(gs[1])
    campaign_pair(bx, rec, "tw7", (0.25, 64), params=("gbar", "kappa_tau"), expect=exp_)
    bx.set_title("h-current (wider scale)", fontsize=13, color=C["ink2"], loc="left")
    h = [Patch(facecolor=C["tw5_light"], edgecolor=C["tw5"], linewidth=1.6, label="reference: right thickness"),
         Patch(facecolor=C["tw7_light"], edgecolor=C["tw7"], linewidth=1.6,
               label="twins 1.5× thicker near the soma, fitted on the original shape"),
         Line2D([], [], color=C["ink"], linestyle=(0, (2, 2)), linewidth=2.2,
                label="expected if the whole tree were 1.5× thicker")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 0.0))
    return S.save(fig, out, "fig16_wrong_thickness")


def fig17_wrong_thickness_misfit(D, out):
    fq = D["fq"]
    a = fq[fq.campaign == "tw5"].set_index("twin")
    b = fq[fq.campaign == "tw7"].set_index("twin")
    cols = [("reference fit\n(right thickness)", 100 * a["misfit_at_estimate"], C["tw5"]),
            ("fit on the wrong\nthickness", 100 * b["misfit_at_estimate"], C["tw7_dark"]),
            ("true values on the\nwrong thickness", 100 * b["misfit_at_truth"], C["ink2"])]
    fig, ax = plt.subplots(figsize=S.FIG_HALF)
    fig.subplots_adjust(left=0.2, right=0.97, top=0.93, bottom=0.17)
    xs = {}
    for i, (lab, v, col) in enumerate(cols):
        xs[i] = np.array([i + 1.2 * OFFSET[t] for t in v.index])
        ax.scatter(xs[i], v.values, s=60, color=col, edgecolor="white", linewidth=1, zorder=3)
        ax.hlines(np.median(v.values), i - 0.22, i + 0.22, color=col, linewidth=3, zorder=4)
    for k in range(len(b)):
        ax.plot([xs[1][k], xs[2][k]], [cols[1][1].values[k], cols[2][1].values[k]], color=C["axis"], linewidth=1.0,
                zorder=1)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels([c[0] for c in cols], fontsize=12)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
    ax.set_yticklabels(["0.5 %", "1 %", "2 %", "5 %", "10 %", "20 %", "50 %"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_ylim(0.4, 80)
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("mismatch between model and twin\n(% of the response size)")
    S.grid_y(ax)
    return S.save(fig, out, "fig17_wrong_thickness_fits_well")


def fig18_summary(D, out):
    """All four tests at a glance: median factor and the range over the ten twins, per parameter."""
    rec = D["rec"]
    camps = ["tw5", "tw6", "tw8", "tw7"]
    titles = {"tw5": "1  Reference: right model,\n    right shape", "tw6": "2  Six parameters:\n    shift fitted too",
              "tw8": "3  Hidden shift of\n    the h-curve", "tw7": "4  Dendrites 1.5× too\n    thick near the soma"}
    fig, axes = plt.subplots(1, 4, figsize=S.FIG_WIDE, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.83, bottom=0.17, wspace=0.08)
    params = list(S.LOG_PARAMS)
    pos = np.arange(5)
    for ax, camp in zip(axes, camps):
        r = ratios(rec, camp)
        gate_bands(ax, params, pos, half=0.38)
        unity(ax)
        for p, x in zip(params, pos):
            v = r[p].values
            q1, q3 = np.percentile(v, [25, 75])
            ax.vlines(x, v.min(), v.max(), color=C[camp], linewidth=1.3, zorder=2)
            ax.vlines(x, q1, q3, color=C[camp], linewidth=7, zorder=3, alpha=0.55)
            ax.scatter([x], [np.median(v)], s=80, color=C[camp + "_dark"], edgecolor="white", linewidth=1.2,
                       zorder=4)
        ax.set_xticks(pos)
        ax.set_xticklabels([S.PARAM_LABEL[p] for p in params], fontsize=14)
        ax.tick_params(axis="x", length=0)
        ax.set_title(titles[camp], fontsize=13, loc="left", color=C[camp + "_dark"], fontweight="bold")
        ax.set_xlim(-0.6, 4.6)
        S.grid_y(ax)
    S.factor_axis(axes[0], 0.25, 64)
    axes[0].set_ylabel("estimate ÷ true value")
    h = [Line2D([], [], marker="o", color="w", markerfacecolor=C["ink2"], markersize=9, label="median of ten twins"),
         Line2D([], [], color=C["ink2"], linewidth=7, alpha=0.55, label="middle half"),
         Line2D([], [], color=C["ink2"], linewidth=1.3, label="full range"),
         Patch(facecolor=C["band"], label="pass band")]
    fig.legend(handles=h, loc="lower center", ncol=4, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 0.0))
    return S.save(fig, out, "fig18_all_tests_at_a_glance")


def fig19_truths(D, out):
    """The ten twins: their true settings inside the ranges they were drawn from."""
    t5 = D["tr"][D["tr"].campaign == "tw5"]
    t6 = D["tr"][D["tr"].campaign == "tw6"]
    blue, grey = C["tw5"], C["ink2"]
    rows = [("membrane capacitance (µF/cm²)", t5["Cm"], (0.4, 1.5), False, blue, ("0.4", "1.5")),
            ("membrane time constant (ms)", t5["tau_m_ms"], (3, 40), True, blue, ("3", "40")),
            ("axial resistance (Ω cm): one value for all", t5["Ra"], (100, 500), True, blue, ("100", "500")),
            ("h-channel density (S/cm²)", t5["gbar"], (2e-5, 3e-4), True, blue,
             ("2×10⁻⁵", "3×10⁻⁴")),
            ("slowest h-current time constant (ms): tests 1, 4", t5["kappa_tau"] * TAU_H_BASE_PK_MS, (150, 700), True,
             blue, ("150", "700")),
            ("slowest h-current time constant (ms): tests 2, 3", t6["kappa_tau"] * TAU_H_BASE_PK_MS, (150, 700), True,
             grey, ("150", "700")),
            ("h-curve shift (mV): tests 2, 3 (tests 1, 4: zero)", t6["dv_h_mV"], (-5, 5), False, grey, ("−5", "+5"))]
    fig, axes = plt.subplots(len(rows), 1, figsize=S.FIG_WIDE)
    fig.subplots_adjust(left=0.4, right=0.96, top=0.97, bottom=0.06, hspace=1.25)
    for ax, (lab, vals, (lo, hi), logx, col, ticklab) in zip(axes, rows):
        ax.plot([lo, hi], [0, 0], color=C["axis"], linewidth=6, solid_capstyle="round", zorder=1)
        ax.scatter(vals, np.zeros(len(vals)), s=80, color=col, edgecolor="white", linewidth=1.2, zorder=3)
        if logx:
            ax.set_xscale("log")
        ax.set_xlim(lo / 1.25 if logx else lo - 0.06 * (hi - lo), hi * 1.25 if logx else hi + 0.06 * (hi - lo))
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.text(-0.02, 0.5, lab, transform=ax.transAxes, ha="right", va="center", fontsize=12.5)
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks([lo, hi])
        ax.set_xticklabels(ticklab)
        ax.tick_params(axis="x", labelsize=11.5)
    return S.save(fig, out, "fig19_the_ten_twins")


def fig05_search_cartoon(D, out):
    """How the fit searches, drawn on a made-up two-setting problem (the real search has five settings)."""
    from scipy.optimize import least_squares
    rng = np.random.default_rng(3)
    curve = lambda u1: 0.42 + 0.55 * (u1 - 0.55) + 0.9 * (u1 - 0.55) ** 2
    resid = lambda u: np.array([(u[1] - curve(u[0])) / 0.05, (u[0] - 0.63) / 0.3])
    f = lambda u1, u2: ((u2 - curve(u1)) / 0.05) ** 2 + ((u1 - 0.63) / 0.3) ** 2
    g = np.linspace(0, 1, 300)
    U1, U2 = np.meshgrid(g, g)
    F = f(U1, U2)
    fig, ax = plt.subplots(figsize=S.FIG_WIDE)
    fig.subplots_adjust(left=0.05, right=0.62, top=0.95, bottom=0.1)
    ax.contour(U1, U2, np.log10(F + 1e-3), levels=np.linspace(-1, 3, 13), colors=C["axis"], linewidths=1.0, linestyles="solid")
    rnd = rng.uniform(0, 1, (100, 2))
    cand = rng.uniform(0, 1, (6000, 2))
    keep = cand[rng.uniform(0, 1, 6000) < np.exp(-f(cand[:, 0], cand[:, 1]) / 6.0)][:100]
    ax.scatter(rnd[:, 0], rnd[:, 1], s=22, color=C["axis"], zorder=2)
    ax.scatter(keep[:, 0], keep[:, 1], s=22, color=C["tw5"], alpha=0.75, zorder=3)
    allp = np.vstack([rnd, keep])
    order = np.argsort(f(allp[:, 0], allp[:, 1]))
    starts = []
    for i in order:          # the real rule: best points, each at least 0.1 apart (max-norm) from those chosen
        if all(np.max(np.abs(allp[i] - s)) >= 0.1 for s in starts):
            starts.append(allp[i])
        if len(starts) == 3:
            break
    for s0 in starts:
        path = [s0] + [least_squares(resid, s0, method="trf", bounds=(0, 1), max_nfev=k).x for k in range(1, 12)]
        path = np.array(path)
        ax.plot(path[:, 0], path[:, 1], color=C["ink"], linewidth=2.2, zorder=4)
        ax.scatter([s0[0]], [s0[1]], s=230, marker="*", color="white", edgecolor=C["ink"], linewidth=1.6, zorder=5)
    est = least_squares(resid, starts[0], method="trf", bounds=(0, 1)).x
    truth = np.array([0.66, curve(0.66) - 0.045])
    ax.scatter([est[0]], [est[1]], s=150, color=C["ink"], edgecolor="white", linewidth=1.5, zorder=6)
    ax.scatter([truth[0]], [truth[1]], s=170, marker="X", color=C["tw7_dark"], edgecolor="white", linewidth=1.2,
               zorder=6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("setting 1 (scaled to its search range)")
    ax.set_ylabel("setting 2 (scaled)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    steps = [("Global search", "200 model runs: 100 at random (grey),\n100 where a statistical model of the\n"
                               "mismatch expects good values (blue)"),
             ("Three starts", "the best runs that are far apart\n(white stars)"),
             ("Local refinement", "from each start, a least-squares descent\n(trust-region reflective, up to 30 steps;\n"
                                  "black lines)"),
             ("Estimate", "the best point found anywhere (black dot);\nthe truth (cross) is never shown to the fit")]
    y = 0.93
    for k, (h, t) in enumerate(steps, start=1):
        fig.text(0.66, y, "%d  %s" % (k, h), fontsize=15, fontweight="bold", color=C["ink"], va="top")
        fig.text(0.685, y - 0.055, t, fontsize=12.5, color=C["ink2"], va="top", linespacing=1.35)
        y -= 0.215
    fig.text(0.05, 0.02, "Cartoon: a made-up problem with two settings; the real fit searches five.", fontsize=11,
             color=C["ink2"])
    return S.save(fig, out, "fig05_how_the_fit_searches")


FIGURES = dict(fig03=fig03_traces, fig04=fig04_fingerprints, fig05=fig05_search_cartoon, fig06=fig06_recovery_tw5, fig07=fig07_twin_matrix,
               fig08=fig08_optimiser, fig09=fig09_predicted, fig10=fig10_visibility, fig11=fig11_six_parameters,
               fig12=fig12_degeneracy, fig13=fig13_hidden_shift, fig14=fig14_gh_deep, fig16=fig16_wrong_thickness,
               fig17=fig17_wrong_thickness_misfit, fig18=fig18_summary, fig19=fig19_truths)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    S.setup()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    D = load(a.data)
    names = [n.strip() for n in a.only.split(",") if n.strip()] or list(FIGURES)
    for n in names:
        print("wrote", FIGURES[n](D, out))


if __name__ == "__main__":
    main()
