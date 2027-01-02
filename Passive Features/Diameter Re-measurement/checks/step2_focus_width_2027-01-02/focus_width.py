"""Is one width in focus enough for the chosen nodes? Evidence for the question put to the user on 2027-01-02: step 2 takes Allen's
diameter as the true one (D-261.5) and one width in focus sigma_r(0) for all nodes, held at 0.080 um or fitted (D-274.3).

    depth       the real widths near the plane of focus of every node of the list whose scans file is in SURVEY, against what its Allen diameter gives
                at 0.080 um; the excess against the node's depth in its stack, over all nodes and inside the cells
    fits        rendered twins of real near nodes, Blocks 53 to 57 as the run uses them; the near fit three ways:
                  agreed   three knots, one axis depth a twin, sigma_r(0) = 0.080 um
                  free     the same with sigma_r(0) fitted, one value for all
                  own      every twin its own width in focus s_i (um): its table is the common one with every squared width raised by
                           s_i^2 - 0.080^2, so the common table holds the growth with defocus alone
                each with the run's plane weights (1 / noise variance), "own" also with equal weights
    simulated   a known kernel, nodes that differ in focus, a formula in place of the rendering: what the three fits give back

    python3 checks/step2_focus_width_2027-01-02/focus_width.py depth SURVEY CHOSEN.csv OUT.csv
    python3 checks/step2_focus_width_2027-01-02/focus_width.py fits SURVEY CHOSEN.csv OUT.json [--nodes 16] [--workers 2]
    python3 checks/step2_focus_width_2027-01-02/focus_width.py simulated

Standalone check, not pipeline code. Pure ASCII.
"""
import argparse, dataclasses, json, os, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WS, "src"))
import numpy as np
from allen_diameter.analysis import step2_pool as P, step2_render, step2_stages as ST, step2_twins as T
from allen_diameter.analysis.step2_fit import fit_shared_local
from allen_diameter.config import default_config
from allen_diameter.loading import step2_io
from allen_diameter.model import kernel

START = (0.080, 0.1536, 0.3924, 0.5620)                    # um: the pilot's table, at 0, 0.28, 0.56, 0.84 um from focus
OWN_BOX, OWN_START = (0.065, 0.50), 0.20                   # um: a node's own width in focus
TWIN_PER_D = 0.362                                         # a twin's width in focus over its diameter at START: median of the 16 rendered twins of "fits"


def depth(a):
    import scipy.stats as st
    chosen, rows = step2_io.read_chosen_nodes(a.csv), []
    for sid, ids in sorted(chosen.items()):
        path = os.path.join(a.survey, str(sid), "calibration", "scans_%d.json" % sid)
        if not os.path.exists(path):
            continue
        cell = step2_io.load_cell(sid, path)
        for t in T.build_twins(sid, cell.scans, cell.nodes, ids):
            near = np.abs(t.ks - t.k_star) <= 1
            om = np.asarray(t.omega_um2, float)[near]
            if np.isfinite(om).any():                      # the sharpest of the three planes about k*
                rows.append((sid, t.node_id, t.set, t.d_um, t.z_sub_um, float(np.sqrt(np.nanmin(om)))))
    cell, d, z, w = (np.array([r[i] for r in rows]) for i in (0, 3, 4, 5))
    near = np.array([r[2] == "near" for r in rows])
    excess = w ** 2 - (TWIN_PER_D * d) ** 2                # um2: what an extra blur would have to add
    with open(a.out, "w") as f:
        f.write("cell_id,node_id,set,allen_diameter_um,depth_um,width_um,excess_um2\n" + "".join("%d,%d,%s,%.4f,%.3f,%.4f,%.5f\n" % (r + (e,)) for r, e in zip(rows, excess)))

    def blur(x):                                           # the width in focus that makes Allen's diameter right
        return np.sqrt(np.maximum(x + START[0] ** 2, 0.0))
    for name, m in (("near", near), ("far", ~near)):
        print("%-4s %d nodes of %d cells: real width %.3f um, twin's %.3f (medians), ratio %.2f; width in focus needed, 5/25/50/75/95 %%: %s um" % (
            name, m.sum(), len(set(cell[m])), np.median(w[m]), np.median(TWIN_PER_D * d[m]), np.median(w[m] / (TWIN_PER_D * d[m])), np.round(blur(np.percentile(excess[m], [5, 25, 50, 75, 95])), 3)))

    def inside(m):
        """Correlation of the ranks of depth and excess after each cell's mean is taken out, and its p by shuffling inside the cells."""
        keep = m & np.array([(cell[m] == c).sum() >= 3 for c in cell])
        c = cell[keep]
        x, y = (v - np.array([v[c == k].mean() for k in c]) for v in (st.rankdata(z[keep]), st.rankdata(excess[keep])))
        r = (x @ y) / np.sqrt((x @ x) * (y @ y))
        rng, hits, groups = np.random.default_rng(1), 0, [np.flatnonzero(c == k) for k in set(c)]
        for _ in range(20000):
            s = y.copy()
            for g in groups:
                s[g] = y[rng.permutation(g)]
            hits += abs(x @ s) >= abs(x @ y)
        return r, (hits + 1) / 20001, keep.sum(), len(set(c))
    for name, m in (("near", near), ("near and far", near | True)):
        r = st.spearmanr(z[m], excess[m])
        print("excess against depth, %s: Spearman %.2f (p %.1e, %d nodes); inside the cells r %.2f (p %.4f, %d nodes of %d cells)" % ((name, r[0], r[1], m.sum()) + inside(m)))
    line = st.theilslopes(excess, z)
    print("excess = %.4f + %.5f x depth um2 [95 %% of the slope: %.5f, %.5f]; width in focus at 20, 40, 60 um: %s um" % (
        line[1], line[0], line[2], line[3], np.round(blur(line[1] + line[0] * np.array([20, 40, 60])), 3)))
    on_d = st.theilslopes(w ** 2, d ** 2)
    print("width^2 on diameter^2: slope %.3f [%.3f, %.3f], a twin's is %.3f; intercept %.4f um2" % (on_d[0], on_d[2], on_d[3], TWIN_PER_D ** 2, on_d[1]))


def pick(survey, chosen, n):
    """n near nodes of the list with a width in all seven planes: one a cell first, then more, spread over the depths of the cells."""
    by_cell, cfgs = {}, {}
    for sid, ids in sorted(chosen.items()):
        cell = step2_io.load_cell(sid, os.path.join(survey, str(sid), "calibration", "scans_%d.json" % sid))
        cfgs[sid] = cell.config
        tw = [t for t in T.build_twins(sid, cell.scans, cell.nodes, ids) if t.set == "near" and T.fit_planes(t, cell.config.step2, "near").sum() == 7]
        tw.sort(key=lambda t: t.z_sub_um)
        if tw:                                             # the middle one, then the two ends, then the rest
            order = [len(tw) // 2, 0, len(tw) - 1] + list(range(len(tw)))
            by_cell[sid] = [tw[i] for i in dict.fromkeys(order)]
    out, turn = [], 0
    while len(out) < n and any(len(v) > turn for v in by_cell.values()):
        out += [v[turn] for _, v in sorted(by_cell.items()) if len(v) > turn][:n - len(out)]
        turn += 1
    return [dataclasses.replace(t, role="train") for t in out], {t.cell_id: cfgs[t.cell_id] for t in out}


def own_fit(pool, twins, rows, s2, widths_of=None):
    """The near fit with (z_i, s_i) for every twin. Returns (theta, SE by twin, z_i - z_sub, s_i, simulated squared widths, cost)."""
    M, N, s0 = len(s2.knots_um), len(twins), START[0]
    zs = np.array([t.z_sub_um for t in twins])

    def model(shared, local):
        out = np.full(rows.twin.size, np.nan)
        asked = []
        for i, t in enumerate(twins):
            rise = float(np.round(local[i, 1], 9)) ** 2 - s0 ** 2
            th = np.sqrt(np.maximum(np.round(shared, 9) ** 2 + rise, 1e-6))
            asked.append(P.Item((t.cell_id, t.node_id), P.Trial("near", float(np.round(local[i, 1], 9)), tuple(float(np.round(x, 9)) for x in th), None),
                                float(zs[i] + np.round(local[i, 0], 9)), (True,) * len(t.ks)))
        for i, r in enumerate(pool.evaluate(asked)):
            here = rows.twin == i
            out[here] = np.asarray(r.omega_um2, float)[rows.plane[here]]
        return out

    u0 = np.c_[np.zeros(N), np.full(N, OWN_START)]
    box = (np.c_[np.full(N, -s2.z_ax_bound_um), np.full(N, OWN_BOX[0])], np.c_[np.full(N, s2.z_ax_bound_um), np.full(N, OWN_BOX[1])])
    f = fit_shared_local(model, rows.omega_um2, rows.w, rows.twin, np.array(START[1:]), (np.full(M, s0 + 0.002), np.full(M, s2.knot_max_um)),
                         u0, box, np.full(M, s2.diff_step_knot_um), [s2.diff_step_z_um, s2.diff_step_knot_um], 40, ftol=1e-4, xtol=1e-4)
    return f.shared, f.se_cluster, f.local[:, 0], f.local[:, 1], model(f.shared, f.local), f.cost


def by_offset(rows, sim):
    r = np.sqrt(rows.omega_um2) - np.sqrt(sim)
    return [float(np.sqrt(np.nanmean(r[rows.offset == j] ** 2))) for j in range(4)], float(np.sqrt(np.nanmean(r ** 2)))


def fits(a):
    from allen_diameter.loading.step2_store import EvaluationStore
    t0, chosen = time.time(), step2_io.read_chosen_nodes(a.csv)
    have = {s: ids for s, ids in chosen.items() if os.path.exists(os.path.join(a.survey, str(s), "calibration", "scans_%d.json" % s))}
    twins, cfgs = pick(a.survey, have, a.nodes)
    cfg = next(iter(cfgs.values()))
    s2, lines = cfg.step2, []

    def say(m):
        print("[%5.1f min] %s" % ((time.time() - t0) / 60, m), flush=True)
    say("%d near nodes of %d cells: %s" % (len(twins), len(cfgs), [(t.cell_id, t.node_id) for t in twins]))
    start = P.Trial("near", START[0], START[1:], None)
    store = EvaluationStore(a.out + ".evaluations", dict(check="focus_width", nodes=[[t.cell_id, t.node_id] for t in twins]), lambda m: None)
    with P.TwinPool(twins, cfgs, s2, dict(near=0.060, far=0.060), workers=a.workers, store=store, log=lambda m: None) as pool:
        rd = pool.evaluate([ST._item(t, start, t.z_sub_um, T.fit_planes(t, s2, "near")) for t in twins])
        noise = ST.offset_noise(twins, rd, s2, "near")
        say("noise SD of the squared width at offsets 0 to 3: %s um2" % np.round(noise.s_omega_um2, 4))
        mid = [(float(np.sqrt(t.omega_um2[list(t.ks).index(t.k_star)])), float(np.sqrt(r.omega_um2[list(t.ks).index(t.k_star)])), t.d_um, t.z_sub_um) for t, r in zip(twins, rd)]
        say("width in the plane of focus, real / twin at the starting kernel: median %.3f / %.3f um; twin / Allen's diameter %.3f" % (
            np.median([m[0] for m in mid]), np.median([m[1] for m in mid]), np.median([m[1] / m[2] for m in mid])))
        for name, weights in (("agreed", "inverse_variance"), ("free", "inverse_variance"), ("own", "inverse_variance"), ("own", "none")):
            q = dataclasses.replace(s2, weights=weights)
            rows = ST.stage_rows(twins, noise, q, cfg, "near")
            rec = dict(fit=name, weights=weights)
            if name == "own":
                th, se, dz, own, sim, cost = own_fit(pool, twins, rows, q)
                rec.update(own_um=own.tolist(), sigma0_um=START[0])
            else:
                f = ST.near_stage(pool, twins, rows, start, q, free_sigma0=name == "free")
                th, se, dz, sim, cost = f.x[-3:], f.se_cluster[-3:], f.z_um - [t.z_sub_um for t in twins], f.omega_sim_um2, f.cost
                rec.update(sigma0_um=float(f.trial.sigma0_um))
            rms, total = by_offset(rows, sim)
            rec.update(twin_width_um=[np.sqrt(sim[rows.twin == i]).tolist() for i in range(len(twins))], theta_um=np.asarray(th).tolist(), se_um=np.asarray(se).tolist(), dz_um=np.asarray(dz).tolist(), cost=float(cost), rms_by_offset_um=rms, rms_um=total)
            lines.append(rec)
            say("%-6s %-16s sigma_r(0) %s, knots %s +- %s um; RMS residual by offset %s, all %.3f um; cost %.1f" % (
                name, weights, "own, median %.3f" % np.median(rec["own_um"]) if name == "own" else "%.3f" % rec["sigma0_um"], np.round(th, 3), np.round(se, 3), np.round(rms, 3), total, cost))
            with open(a.out, "w") as g:
                json.dump(dict(nodes=[[t.cell_id, t.node_id, t.d_um, t.z_sub_um] for t in twins], in_focus=mid,
                               real_width_um=[np.sqrt(t.omega_um2).tolist() for t in twins], start_width_um=[np.sqrt(r.omega_um2).tolist() for r in rd], fits=lines), g, indent=1)


def simulated(a):
    """114 near nodes, Allen's diameters as in the list (0.41 to 0.59 um), axes within half a plane spacing of the plane of focus, widths by the formula
    (c d)^2 + the blur's mean square over the tube's depth, c = 0.219 (read on rendered twins; the formula is within 0.023 um of them). The fits
    of "fits", and "own" with three plane weights: the camera's noise alone, equal, and noise with the scatter of the planes."""
    cfg = default_config()
    s2, dz, grid, N, c2 = cfg.step2, cfg.acquisition.dz_um, np.arange(0, 2.2, 0.002), 114, 0.219 ** 2
    noise = np.array([0.001, 0.0026, 0.0117, 0.0232])           # um2: the noise SD of a squared width at offsets 0 to 3, from "fits"
    off, node, j = np.arange(-3, 4), np.repeat(np.arange(N), 7), np.tile(np.abs(np.arange(-3, 4)), N)
    u = np.linspace(-0.5, 0.5, 21)[1:-1]
    wu = np.sqrt(1 - (2 * u) ** 2) / np.sqrt(1 - (2 * u) ** 2).sum()

    def widths(table, z, d, rise):
        sq = kernel.sigma_r(grid, step2_render.trial_renderer(cfg.renderer, float(table[0]), tuple(float(x) for x in table[1:]), None, s2, "near")) ** 2
        dd = np.abs((off[None, :] * dz - z[:, None])[:, :, None] - u[None, None, :] * d[:, None, None])
        return c2 * (d ** 2)[:, None] + (np.interp(dd, grid, sq) * wu).sum(axis=2) + rise[:, None]

    def solve(om, d, which, sd):
        """The same least squares by Block 56's fit: the knots shared, and sigma_r(0) for "free"; (z_i) of each node, and (rise_i) for "own"."""
        own, k = which == "own", int(which == "free")
        L = 2 if own else 1
        lo, hi = (np.tile(x[:L], (N, 1)) for x in (np.array([-0.28, -0.02]), np.array([0.28, 0.30])))
        f = fit_shared_local(lambda shared, local: widths(shared if k else np.r_[START[0], shared], local[:, 0], d, local[:, 1] if own else np.zeros(N)).ravel(),
                             om.ravel(), 1 / sd[j] ** 2, node, np.array(START[1 - k:]), (np.r_[[0.065] * k, np.full(3, 0.082)], np.r_[[0.50] * k, np.full(3, 1.2)]),
                             np.tile(np.array([0.0, 0.03])[:L], (N, 1)), (lo, hi), np.full(3 + k, 0.002), [0.002, 0.002][:L], 60)
        return f.shared[k:]
    sets, both = 12, np.sqrt(noise ** 2 + 0.03 ** 2)
    print("true knots %s um; %d sets of %d nodes" % (list(START[1:]), sets, N))
    for spread, scatter, words in ((False, 0.0, "every node at 0.080 um in focus"), (True, 0.0, "nodes that differ in focus as the real ones do"),
                                   (True, 0.03, "the same, and every plane's squared width scattered by 0.03 um2 as the real ones are")):
        rng, got = np.random.default_rng(20270102), {}
        for _ in range(sets):
            d, z = rng.uniform(0.41, 0.59, N), rng.uniform(-0.14, 0.14, N)
            rise = np.clip(rng.normal(0.046, 0.026, N), 0, None) if spread else np.zeros(N)      # um2: the median and the spread of the real nodes' excess
            om = np.maximum(widths(START, z, d, rise) + rng.normal(0, 1, (N, 7)) * np.hypot(noise[np.abs(off)], scatter), 0.005)
            for name, sd in (("agreed", noise), ("free", noise), ("own", noise), ("own, equal weights", np.full(4, 0.02)), ("own, noise and scatter", both)):
                got.setdefault(name, []).append(solve(om, d, name.split(",")[0], sd))
        print(words)
        for name, x in got.items():
            print("    %-24s mean error %s, spread %s um" % (name, np.round(np.mean(x, axis=0) - START[1:], 3), np.round(np.std(x, axis=0, ddof=1), 3)), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fits")
    for x in ("survey", "csv", "out"):
        f.add_argument(x)
    f.add_argument("--nodes", type=int, default=16)
    f.add_argument("--workers", type=int, default=2)
    g = sub.add_parser("depth")
    for x in ("survey", "csv", "out"):
        g.add_argument(x)
    sub.add_parser("simulated")
    args = ap.parse_args()
    dict(depth=depth, fits=fits, simulated=simulated)[args.cmd](args)
