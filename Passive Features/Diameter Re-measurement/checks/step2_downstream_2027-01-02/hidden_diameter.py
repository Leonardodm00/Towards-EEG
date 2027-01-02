"""If every calibration node gets its own blur in focus, what does a node of UNKNOWN diameter get? (the user's question, 2027-01-02, 12:52)

A calibration node has a known diameter (Allen's), so its blur in focus can be read from its images. Here the known diameter is hidden and the re-measurement is
run on the same nodes, as it will be run on all the others: the per-node fit of Block 30 -- unknowns (d, mu, v0, z), the kernel given -- on the recorded profiles of
the planes k* - 3 .. k* + 3, residual weights exp(-|v - v_c| / 0.6 um) (the pipeline's for a 0.5 um node, D-171; one value for all, so that no diameter is used).
The forward model is fast_tube.Tube1D (the pipeline's to 0.3 % of the background; python3 fast_tube.py).

    curves SURVEY NODES.csv OUT.json        every candidate with seven whole planes, fitted at a series of blurs in focus s: d(s), mu(s), misfit(s), light removed(s);
                                            then once with the blur free
    node OUT.json CELL NODE                 one near node of the sheet followed through the six rules of the figure's panel b: what each rule supplies, the diameter
                                            that comes out, its ratio to Allen's
    rules OUT.json                          what a rule learned on OTHER nodes gives each node, against Allen's diameter; one blur shared by all without any known
                                            diameter; the light removed against Allen's diameter; whether one absorption serves a whole cell
    sizes                                   simulated, no noise: what an error of the blur, or of the absorption, costs, by size
    separate SURVEY NODES.csv OUT.json MU   simulated, real residuals as noise: from which size on a fit with the blur free gives the diameter (absorption MU 1/um)
    recover SURVEY NODES.csv OUT.json - N S simulated copies of the sheet's near nodes, true diameter S x Allen's, N sets: what one blur shared by thin nodes gives back
Standalone check, not pipeline code. Pure ASCII.
"""
import dataclasses, json, math, multiprocessing as mp, os, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))
sys.path.insert(0, HERE)
import numpy as np
from scipy.optimize import least_squares
import fast_tube as F
from allen_diameter.analysis import calibration as CAL, profiles, step2_twins as T
from allen_diameter.config import default_config
from allen_diameter.loading import step2_io
from allen_diameter.model import geometry, line_fast

BLURS = np.round(np.arange(0.04, 0.421, 0.02), 3)           # um
KNOTS, GROWTH = (0.0, 0.28, 0.56, 0.84), (0.0195, 0.0854, 0.1970)   # um, um2: growth of the kernel's variance, read off the planes of the near candidates
LAMBDA, DZ = 0.6, 0.28                                      # um
LO, HI = np.log([0.05, 0.03]), np.log([4.0, 60.0])          # the box of (d um, mu 1/um); v0 and z within 0.6 um of their start
STEP = np.array([0.01, 0.01, 0.004, 0.01, 0.004])           # of (ln d, ln mu, v0, z, s)
MODEL = None


def fit(data, x0, s, free=False, dips=None, growth=GROWTH):
    """Weighted least squares of (ln d, ln mu, v0, z[, s]); returns (x, misfit in gl, light removed in um)."""
    v, zk, W, B, sw, cphi, vc, zc = data
    lo, hi = np.r_[LO, vc - 0.6, zc - 0.6, [0.03] * free], np.r_[HI, vc + 0.6, zc + 0.6, [0.50] * free]
    dips = dips or (lambda x, s: MODEL.dips(math.exp(x[0]), math.exp(x[1]), x[2], x[3], v, zk, F.growth_variance(KNOTS, growth, s), cphi))

    def res(x):
        return (sw * (W - B[:, None] * dips(x, x[4] if free else s))).ravel()

    def jac(x):
        r0, J = res(x), np.empty((W.size, x.size))
        for i in range(x.size):
            h = STEP[i] if x[i] + STEP[i] <= hi[i] else -STEP[i]
            y = x.copy()
            y[i] += h
            J[:, i] = (res(y) - r0) / h
        return J
    f = least_squares(res, np.clip(x0, lo + 1e-6, hi - 1e-6), jac=jac, bounds=(lo, hi), x_scale="jac", ftol=1e-7, xtol=1e-6, max_nfev=60)
    d = dips(f.x, f.x[4] if free else s)
    return f.x, float(np.sqrt(np.sum(f.fun ** 2) / np.sum(sw ** 2) / len(W))), float(np.median(d.sum(axis=1)) * (v[1] - v[0]))


def curve(job):
    rec, data = job
    zc, vc, out = data[7], data[6], []
    x = np.array([math.log(rec["allen_um"] * 1.5), math.log(0.5), vc, zc])
    for s in BLURS:
        a = fit(data, x, s)
        b = fit(data, np.array([math.log(0.3), math.log(3.0), vc, zc]), s)          # a second start: thin and dark
        x, e, light = a if a[1] <= b[1] + 1e-9 else b
        out.append((math.exp(x[0]), math.exp(x[1]), e, light, x[3] - zc))
    best = None
    for s in (0.10, 0.22, 0.32):
        i = int(np.argmin(abs(BLURS - s)))
        f = fit(data, np.array([math.log(out[i][0]), math.log(out[i][1]), vc, zc + out[i][4], s]), None, free=True)
        best = f if best is None or f[1] < best[1] else best
    return dict(rec, d=[o[0] for o in out], mu=[o[1] for o in out], misfit=[o[2] for o in out], light=[o[3] for o in out],
                free=dict(d=math.exp(best[0][0]), mu=math.exp(best[0][1]), s=float(best[0][4]), misfit=best[1]))


def numbers(q):
    if isinstance(q, dict):
        return np.array([np.nan if x is None else x for x in q["data"]], float).reshape(q["shape"])
    return np.array([np.nan if x is None else x for x in q], float)


def read(survey, listed):
    """(record, data) of every near and far candidate whose planes k* - 3 .. k* + 3 are whole; the list's nodes first."""
    jobs = []
    for s in sorted(os.listdir(survey)):
        path = os.path.join(survey, s, "calibration", "scans_%s.json" % s)
        with open(path) as f:
            raw = {int(c["node_id"]): c for c in json.load(f)["scans"]}
        cell = step2_io.load_cell(int(s), path)
        for t in T.build_twins(int(s), cell.scans, cell.nodes, sorted(raw)):
            c, off = raw[t.node_id], t.ks - t.k_star
            m, v = np.abs(off) <= 3, numbers(c["v_um"])
            W, B, dark, om = numbers(c["w_gl"])[m], numbers(c["B_bar"])[m], numbers(c["depth_gl"])[m], np.asarray(t.omega_um2, float)[m]
            keep = np.abs(v) <= 3.0
            if m.sum() != 7 or not (np.isfinite(W[:, keep]).all() and np.isfinite(B).all()):
                continue
            vc = numbers(c["v_c_um"])[off == 0][0]
            vc = float(vc) if np.isfinite(vc) else 0.0
            sharp = bool(np.isfinite(om[2:5]).all() and np.nanargmin(om) == 3 and np.nanargmax(dark) == 3)
            rec = dict(cell=int(s), node=int(t.node_id), set=t.set, allen_um=float(t.d_um), depth_um=float(t.z_sub_um), listed=t.node_id in listed.get(int(s), ()), sharp=sharp,
                       pilot_mu=float(t.mu_per_um))
            sw = np.sqrt(np.exp(-np.abs(v[keep] - vc) / LAMBDA))
            jobs.append((rec, (v[keep], t.ks[m] * DZ, W[:, keep], B, sw, math.cos(t.phi_rad), vc, float(t.z_sub_um)), (cell.config, t)))
    return sorted(jobs, key=lambda j: not j[0]["listed"])


def curves(survey, csv, out, workers=2):
    global MODEL
    t0, jobs = time.time(), read(survey, step2_io.read_chosen_nodes(csv))
    MODEL = F.Tube1D(jobs[0][2][0])
    print("%d nodes (%d of the list); the model's tables ready after %.0f s" % (len(jobs), sum(j[0]["listed"] for j in jobs), time.time() - t0), flush=True)
    done = []
    with mp.get_context("fork").Pool(workers) as pool:
        for n, r in enumerate(pool.imap(curve, [j[:2] for j in jobs], chunksize=4), 1):
            done.append(r)
            if n % 50 == 0 or n == len(jobs):
                with open(out, "w") as f:
                    json.dump(dict(blurs=BLURS.tolist(), growth=GROWTH, nodes=done), f)
                print("[%5.1f min] %d" % ((time.time() - t0) / 60, n), flush=True)


def own_blur(r, x):
    """The blur at which the re-measurement gives back Allen's diameter, and the absorption there; NaN when no blur of the series does."""
    d = np.array(r["d"])
    under = np.flatnonzero(d < r["allen_um"])
    if under.size == 0 or under[0] == 0:
        return np.nan, np.nan
    i = under[0]
    f = (d[i - 1] - r["allen_um"]) / (d[i - 1] - d[i])
    return x[i - 1] + f * (x[i] - x[i - 1]), math.exp((1 - f) * math.log(r["mu"][i - 1]) + f * math.log(r["mu"][i]))


def spread(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def depth_size_law(z, d, s2):
    """Blur squared as a0 + b z + c d^2 (z the depth, d the diameter): robust least squares (scipy least_squares, soft_l1 loss at the spread of the residuals about
    the Theil-Sen line in depth, from which it starts). Returns the law (z, d) -> blur squared, and c. If the width in focus did not vary with the diameter, the blur
    that gives back a node's diameter would fall with it, c about -0.096 (README section 1)."""
    import scipy.stats as st
    b, a0 = st.theilslopes(s2, z)[:2]
    zc, qc = float(np.mean(z)), float(np.mean(d * d))
    A = np.column_stack([np.ones(len(z)), z - zc, d * d - qc])
    p = least_squares(lambda p: A @ p - s2, [a0 + b * zc, b, 0.0], loss="soft_l1", f_scale=max(spread(s2 - a0 - b * z), 1e-6), x_scale="jac").x
    return (lambda zz, dd: p[0] + p[1] * (zz - zc) + p[2] * (dd * dd - qc)), float(p[2])


def rules(path):
    import scipy.stats as st
    with open(path) as f:
        q = json.load(f)
    x, every = np.array(q["blurs"]), q["nodes"]
    fine = np.linspace(x[0], x[-1], 400)

    def table(name, nodes):
        own = np.array([own_blur(r, x) for r in nodes])
        allen, z, cell = (np.array([r[k] for r in nodes]) for k in ("allen_um", "depth_um", "cell"))
        ok = np.isfinite(own[:, 0])
        s2, lm = own[:, 0] ** 2, np.log(own[:, 1])
        D = np.array([np.interp(fine, x, r["d"]) for r in nodes])
        M = np.array([np.interp(fine, x, np.log(r["mu"])) for r in nodes])
        at8 = D[:, np.argmin(abs(fine - 0.08))]
        print("\n== %s: %d nodes of %d cells; Allen's diameter %.2f to %.2f um (5 to 95 %%), median %.3f" % (name, len(nodes), len(set(cell)), *np.percentile(allen, [5, 95]), np.median(allen)))
        print("   own blur in focus: median %.3f um, 5 to 95 %% %.3f to %.3f; not reached by any blur in %d nodes (too narrow even at %.2f um: %d)" % (
            np.median(own[ok, 0]), *np.percentile(own[ok, 0], [5, 95]), (~ok).sum(), x[0], sum(r["d"][0] < r["allen_um"] for r in nodes)))
        print("   own absorption: median %.2f /um, 16 to 84 %% %.2f to %.2f" % (np.exp(np.median(lm[ok])), *np.exp(np.percentile(lm[ok], [16, 84]))))
        g = [r["free"] for r in nodes]
        flat = [np.ptp(np.array(r["d"])[np.array(r["misfit"]) <= min(r["misfit"]) * 1.02]) / r["allen_um"] for r in nodes]
        print("   blur fitted together with the diameter: d / Allen's median %.2f, 16 to 84 %% %.2f to %.2f; its blur against the own one: Spearman %.2f; diameters whose misfit is within 2 %% of the least span %.0f %% of Allen's (median)" % (
            np.median([a["d"] / b for a, b in zip(g, allen)]), *np.percentile([a["d"] / b for a, b in zip(g, allen)], [16, 84]), st.spearmanr([a["s"] for a, k in zip(g, ok) if k], own[ok, 0])[0], 100 * np.median(flat)))
        out = {k: np.full(len(nodes), np.nan) for k in ("today: 0.080 um", "one blur for all", "blur from the depth", "blur from the depth and the cell", "blur from the depth and the true diameter", "absorption of the cell", "absorption of the other cells", "cell's blur and absorption", "no image: others' median diameter")}
        laws = {}                                            # the law in depth and size learned without a cell's nodes, by cell
        for i in range(len(nodes)):
            away, mates = ok & (cell != cell[i]), ok & (cell == cell[i]) & (np.arange(len(nodes)) != i)
            if cell[i] not in laws:
                laws[cell[i]] = depth_size_law(z[away], allen[away], s2[away])
            # this rule is GIVEN the node's true diameter (here Allen's, the one hidden from the others): what a blur known by depth and size would be worth
            out["blur from the depth and the true diameter"][i] = np.interp(math.sqrt(max(laws[cell[i]][0](z[i], allen[i]), 0.0)), fine, D[i])
            out["today: 0.080 um"][i] = at8[i]
            out["one blur for all"][i] = np.interp(np.median(own[away, 0]), fine, D[i])
            b, a0 = st.theilslopes(s2[away], z[away])[:2]
            law = lambda zz: a0 + b * zz
            out["blur from the depth"][i] = np.interp(math.sqrt(max(law(z[i]), 0.0)), fine, D[i])
            out["absorption of the other cells"][i] = np.interp(np.median(lm[away]), np.maximum.accumulate(M[i]), D[i])
            out["no image: others' median diameter"][i] = np.median(allen[cell != cell[i]])
            if mates.sum() >= 3:
                s2c = law(z[i]) + np.median(s2[mates] - law(z[mates]))
                out["blur from the depth and the cell"][i] = np.interp(math.sqrt(max(s2c, 0.0)), fine, D[i])
                lmc = np.median(lm[mates])
                out["absorption of the cell"][i] = np.interp(lmc, np.maximum.accumulate(M[i]), D[i])
                groups = [(ok & (cell == c)) for c in set(cell[ok]) if (ok & (cell == c)).sum() >= 4]
                ts = spread(np.concatenate([s2[m] - law(z[m]) - np.median(s2[m] - law(z[m])) for m in groups]))
                tm = spread(np.concatenate([lm[m] - np.median(lm[m]) for m in groups]))
                out["cell's blur and absorption"][i] = D[i][np.argmin((fine ** 2 - s2c) ** 2 / ts ** 2 + (M[i] - lmc) ** 2 / tm ** 2)]
        if ok.sum() > 8:
            rz = st.spearmanr(z[ok], s2[ok])
            groups = [(ok & (cell == c)) for c in set(cell[ok]) if (ok & (cell == c)).sum() >= 4]
            b, a0 = st.theilslopes(s2[ok], z[ok])[:2]
            e = s2[ok] - a0 - b * z[ok]
            print("   own blur squared against depth: Spearman %.2f (p %.0e); left over after the depth's line: SD %.4f um2 of %.4f; inside the cells %.4f; absorption: spread of its logarithm %.2f, inside the cells %.2f" % (
                rz[0], rz[1], spread(e), spread(s2[ok]), spread(np.concatenate([s2[m] - a0 - b * z[m] - np.median(s2[m] - a0 - b * z[m]) for m in groups])) if groups else np.nan, spread(lm[ok]),
                spread(np.concatenate([lm[m] - np.median(lm[m]) for m in groups])) if groups else np.nan))
            law, c_all = depth_size_law(z[ok], allen[ok], s2[ok])
            ids, rng = sorted(set(cell[ok])), np.random.default_rng(1)
            boot = []
            for _ in range(400):                            # cells drawn with replacement, each with all its nodes
                pick = np.concatenate([np.flatnonzero(ok & (cell == c)) for c in rng.choice(ids, len(ids))])
                boot.append(depth_size_law(z[pick], allen[pick], s2[pick])[1])
            print("   own blur squared against depth and Allen's diameter squared: coefficient of d^2 %+.3f (cells resampled, 5 to 95 %%: %+.3f to %+.3f; learned without one cell: %+.3f to %+.3f); about -0.096 if the width in focus"
                  " did not vary with Allen's diameter, 0 if the blur did not; left over SD %.4f um2 (depth alone %.4f); Allen's diameter %.2f to %.2f um; Spearman of depth and diameter %.2f" % (
                c_all, *np.percentile(boot, [5, 95]), min(v[1] for v in laws.values()), max(v[1] for v in laws.values()), spread(s2[ok] - law(z[ok], allen[ok])), spread(e), allen[ok].min(), allen[ok].max(),
                st.spearmanr(z[ok], allen[ok])[0]))
        for k, v in out.items():
            m = np.isfinite(v)
            if m.sum() > 5:
                t = v[m] / allen[m]
                print("   %-34s %3d nodes: d / Allen's median %.2f, 16 to 84 %% %.2f to %.2f; within 20 %%: %2.0f %%; Spearman with Allen's %.2f" % (k, m.sum(), np.median(t), *np.percentile(t, [16, 84]), 100 * np.mean(abs(t - 1) <= 0.2), st.spearmanr(v[m], allen[m])[0]))
        return out
    def shared(name, nodes):
        """One blur for all the nodes, every diameter free, no known diameter used: the blur of least misfit (each node's squared misfit over its own least one)."""
        E = np.array([r["misfit"] for r in nodes]) ** 2
        E = E / E.min(axis=1, keepdims=True)
        i, rng = int(np.argmin(E.mean(axis=0))), np.random.default_rng(0)
        b = [x[np.argmin(E[rng.integers(0, len(E), len(E))].mean(axis=0))] for _ in range(2000)]
        t = np.array([r["d"][i] / r["allen_um"] for r in nodes])
        cells = [np.median(t[[r["cell"] == c for r in nodes]]) for c in sorted({r["cell"] for r in nodes}) if sum(r["cell"] == c for r in nodes) >= 5]
        print("   %-52s %3d nodes: %.2f um (bootstrap 5 to 95 %%: %.2f to %.2f); mean squared misfit there %.2f of the nodes' least ones, %.2f at 0.08 um; d / Allen's there: median %.2f, medians of the cells %s" % (
            name, len(nodes), x[i], *np.percentile(b, [5, 95]), E.mean(axis=0)[i], E.mean(axis=0)[np.argmin(abs(x - 0.08))], np.median(t), np.round(cells, 2)))

    def light(name, nodes):
        """Light removed against Allen's diameter inside the cells: the exponent p of light ~ diameter^p; a uniform stain gives 1.7 to 1.9 at these sizes."""
        i, c = int(np.argmin(abs(x - 0.20))), np.array([r["cell"] for r in nodes])
        keep = np.array([(c == k).sum() >= 6 for k in c])
        a, D = (np.log([v for v, k in zip(q, keep) if k]) for q in ([r["light"][i] for r in nodes], [r["allen_um"] for r in nodes]))
        a, D = (q - np.array([np.median(q[c[keep] == k]) for k in c[keep]]) for q in (a, D))
        ts = st.theilslopes(a, D)
        print("   %-52s %3d nodes of %d cells: p = %.2f [%.2f, %.2f], Spearman %.2f" % (name, keep.sum(), len(set(c[keep])), ts[0], ts[2], ts[3], st.spearmanr(a, D)[0]))

    def crossed(nodes):
        """The absorption learned on a cell's thinner nodes (near set) given to its thicker ones (far set), and the reverse."""
        own = {id(r): own_blur(r, x) for r in nodes}
        for src, dst in (("near", "far"), ("far", "near")):
            t, ratio = [], []
            for c in {r["cell"] for r in nodes}:
                g = [math.log(own[id(r)][1]) for r in nodes if r["cell"] == c and r["set"] == src and np.isfinite(own[id(r)][0])]
                h = [r for r in nodes if r["cell"] == c and r["set"] == dst]
                if len(g) >= 3 and h:
                    t += [np.interp(np.median(g), np.maximum.accumulate(np.log(r["mu"])), r["d"]) / r["allen_um"] for r in h]
                    o = [math.log(own[id(r)][1]) for r in h if np.isfinite(own[id(r)][0])]
                    ratio += [math.exp(np.median(o) - np.median(g))] if len(o) >= 3 else []
            if t:
                print("   absorption of the cell's %s nodes given to its %s nodes: %d nodes, d / Allen's median %.2f, 16 to 84 %% %.2f to %.2f; absorption of the %s over the %s nodes, medians of %d cells: %s" % (
                    src, dst, len(t), np.median(t), *np.percentile(t, [16, 84]), dst, src, len(ratio), np.round(sorted(ratio), 2)))
    sets = (("near, working sheet", lambda r: r["listed"] and r["set"] == "near"), ("far, working sheet", lambda r: r["listed"] and r["set"] == "far"),
            ("near candidates, sharpest = narrowest = darkest", lambda r: r["sharp"] and r["set"] == "near"), ("near candidates", lambda r: r["set"] == "near"), ("far candidates", lambda r: r["set"] == "far"))
    print("== one blur for all, no known diameter used")
    for n, f in sets:
        shared(n, [r for r in every if f(r)])
    print("== light removed against Allen's diameter")
    for n, f in sets[2:] + (("near and far candidates", lambda r: True),):
        light(n, [r for r in every if f(r)])
    print("== one absorption a cell?")
    for n, f in (("working sheet", lambda r: r["listed"]), ("all candidates", lambda r: True)):
        print("  ", n)
        crossed([r for r in every if f(r)])
    first = [r for r in every if r["listed"] and r["set"] == "near"]
    by_rule = table("near nodes of the working sheet", first)
    table("all nodes of the working sheet", [r for r in every if r["listed"]])
    table("near candidates, sharpest = narrowest = darkest plane", [r for r in every if r["sharp"] and r["set"] == "near"])
    table("all near and far candidates", every)
    return by_rule, first


def one_node(path, cell_id, node_id):
    """The rules of table() applied to one near node of the sheet (the same arithmetic, the supplied values printed)."""
    import scipy.stats as st
    with open(path) as f:
        q = json.load(f)
    x, nodes = np.array(q["blurs"]), [r for r in q["nodes"] if r["listed"] and r["set"] == "near"]
    own = np.array([own_blur(r, x) for r in nodes])
    ok = np.isfinite(own[:, 0])
    allen, z, cell = (np.array([r[k] for r in nodes]) for k in ("allen_um", "depth_um", "cell"))
    s2, lm, fine = own[:, 0] ** 2, np.log(own[:, 1]), np.linspace(x[0], x[-1], 400)
    i = next(k for k, r in enumerate(nodes) if (r["cell"], r["node"]) == (int(cell_id), int(node_id)))
    D, M = np.interp(fine, x, nodes[i]["d"]), np.interp(fine, x, np.log(nodes[i]["mu"]))
    away, mates = ok & (cell != cell[i]), ok & (cell == cell[i]) & (np.arange(len(nodes)) != i)
    b, a0 = st.theilslopes(s2[away], z[away])[:2]
    law = lambda zz: a0 + b * zz
    blur = [("blur 0.080 um (today)", 0.08), ("one blur for all", float(np.median(own[away, 0]))), ("blur from the depth", math.sqrt(max(law(z[i]), 0.0)))]
    if mates.sum() >= 3:
        blur.append(("blur from the depth and the cell", math.sqrt(max(law(z[i]) + np.median(s2[mates] - law(z[mates])), 0.0))))
    blur.append(("blur from the depth and the true diameter", math.sqrt(max(depth_size_law(z[away], allen[away], s2[away])[0](z[i], allen[i]), 0.0))))
    print("cell %d node %d: Allen's diameter %.3f um, depth %.1f um; own blur %.3f um, own absorption %.2f /um; misfit least %.2f gl, at 0.080 um %.2f gl" % (
        cell[i], nodes[i]["node"], allen[i], z[i], own[i, 0], own[i, 1], min(nodes[i]["misfit"]), np.interp(0.08, x, nodes[i]["misfit"])))
    for name, s in blur:
        d = float(np.interp(s, fine, D))
        print("  %-42s blur %.3f um -> diameter %.3f um, %.2f of Allen's" % (name, s, d, d / allen[i]))
    if mates.sum() >= 3:
        lmc, acc = np.median(lm[mates]), np.maximum.accumulate(M)
        d = float(np.interp(lmc, acc, D))
        print("  %-42s absorption %.2f /um (%d other nodes of the cell) -> blur %.3f um, diameter %.3f um, %.2f of Allen's" % (
            "absorption of the cell", math.exp(lmc), mates.sum(), np.interp(lmc, acc, fine), d, d / allen[i]))


def sizes():
    """One simulated dendrite a size: blur 0.22 um and absorption 1.2 /um true, seven planes, no noise; fitted with another blur, or with another absorption held."""
    global MODEL
    MODEL = MODEL or F.Tube1D(default_config())
    s0, mu0, B = 0.22, 1.2, np.full(7, 190.0)
    print("true blur %.2f um, absorption %.1f /um; d fitted / d true" % (s0, mu0))
    print("  d um | blur taken as 0.08, %s | absorption taken 20 %% too low, 25 %% too high | blur free: SE of d, of the blur (3.5 gl of noise a sample)" % ", ".join("%.2f" % (s0 + e) for e in (-0.05, -0.03, 0.03, 0.05)))
    for d in (0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0, 3.0):
        v = np.arange(-40, 41) * 0.1144
        zk, zc = np.arange(-3, 4) * DZ, 0.05
        var = F.growth_variance(KNOTS, GROWTH, s0)
        W = B[:, None] * MODEL.dips(d, mu0, 0.0, zc, v, zk, var)
        sw = np.sqrt(np.exp(-np.abs(v) / (1.25 * math.hypot(0.866 * d, 2.355 * s0))))
        data, x0 = (v, zk, W, B, sw, 1.0, 0.0, zc), np.array([math.log(d), math.log(mu0), 0.0, zc])
        by_s = [math.exp(fit(data, x0, s)[0][0]) / d for s in (0.08, s0 - 0.05, s0 - 0.03, s0 + 0.03, s0 + 0.05)]
        by_mu = []
        for c in (0.8, 1.25):                               # the absorption held, the blur free: the light removed then gives the diameter
            g = lambda y: (sw * (W - B[:, None] * MODEL.dips(math.exp(y[0]), mu0 * c, y[1], y[2], v, zk, F.growth_variance(KNOTS, GROWTH, y[3])))).ravel()
            by_mu.append(math.exp(least_squares(g, [math.log(d), 0.0, zc, s0], bounds=([-3.0, -0.6, -0.6, 0.03], [1.5, 0.6, 0.7, 0.5]), x_scale="jac").x[0]) / d)
        f = lambda y: (B[:, None] * MODEL.dips(y[0], y[1], y[2], y[3], v, zk, F.growth_variance(KNOTS, GROWTH, y[4]))).ravel()
        y0, h = np.array([d, mu0, 0.0, zc, s0]), np.array([2e-3, 2e-3, 2e-3, 2e-3, 1e-3])
        J = np.column_stack([(f(y0 + h * e) - f(y0 - h * e)) / (2 * hh) for e, hh in zip(np.eye(5), h)])
        ww = np.tile(sw ** 2, 7)
        A = np.linalg.inv(J.T @ (J * ww[:, None]))
        C = A @ (J.T @ (J * ww[:, None] ** 2)) @ A * 3.5 ** 2
        print("  %.1f  | %s | %s | %.3f um (%.0f %%), %.3f um" % (d, " ".join("%.2f" % q for q in by_s), " ".join("%.2f" % q for q in by_mu), math.sqrt(C[0, 0]), 100 * math.sqrt(C[0, 0]) / d, math.sqrt(C[4, 4])))


def _refit(job):
    return curve(job)


def _free(job):
    """One simulated dendrite, the blur fitted with the diameter: (d, blur) of the best of three starts."""
    d, data = job
    vc, zc, best = data[6], data[7], None
    for s in (0.12, 0.22, 0.32):
        f = fit(data, np.array([math.log(d), math.log(0.8), vc, zc, s]), None, free=True)
        best = f if best is None or f[1] < best[1] else best
    return math.exp(best[0][0]), best[0][4]


def separate(survey, csv, path, mu=0.8, workers=2):
    """From which size on do the images tell blur and diameter apart? Simulated dendrites of known size, each with the blur of a real near node of the sheet (its own one at
    Allen's diameter) and the fit's residual of another as noise; the blur fitted together with the diameter."""
    global MODEL
    mu = float(mu)
    jobs = [j for j in read(survey, step2_io.read_chosen_nodes(csv)) if j[0]["listed"] and j[0]["set"] == "near"]
    with open(path) as f:
        q = json.load(f)
    x, got = np.array(q["blurs"]), {(r["cell"], r["node"]): r for r in q["nodes"]}
    MODEL, real = F.Tube1D(jobs[0][2][0]), []
    for rec, data, _ in jobs:
        s, m = own_blur(got[(rec["cell"], rec["node"])], x)
        if np.isfinite(s):
            v, zk, W, B, sw, cphi, vc, zc = data
            y = fit(data, np.array([math.log(rec["allen_um"]), math.log(m), vc, zc]), s)[0]
            real.append((data, s, zc - y[3], W - B[:, None] * MODEL.dips(math.exp(y[0]), math.exp(y[1]), y[2], y[3], v, zk, F.growth_variance(KNOTS, GROWTH, s), cphi)))
    rng = np.random.default_rng(7)
    print("%d copies a size, absorption %.1f /um, blurs %.2f to %.2f um (5 to 95 %%)" % (4 * len(real), mu, *np.percentile([r[1] for r in real], [5, 95])))
    with mp.get_context("fork").Pool(workers) as pool:
        for d in (0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0):
            todo, true = [], []
            for data, s, _, _ in real * 4:
                v, zk, W, B, sw, cphi, vc, zc = data
                e = real[rng.integers(len(real))][3][:, ::rng.choice([-1, 1])]
                w = np.sqrt(np.exp(-np.abs(v) / (1.25 * math.hypot(0.866 * d, 2.355 * 0.22))))
                todo.append((d, (v, zk, B[:, None] * MODEL.dips(d, mu, 0.0, zc, v, zk, F.growth_variance(KNOTS, GROWTH, s), cphi) + e, B, w, cphi, 0.0, zc)))
                true.append(s)
            r = np.array(pool.map(_free, todo, chunksize=4))
            t, b = r[:, 0] / d, r[:, 1] - np.array(true)
            print("  d %.1f um: d fitted / true median %.2f, 16 to 84 %% %.2f to %.2f, within 20 %%: %2.0f %%; blur off by %+.3f um (median), 16 to 84 %% %+.3f to %+.3f" % (
                d, np.median(t), *np.percentile(t, [16, 84]), 100 * np.mean(abs(t - 1) <= 0.2), np.median(b), *np.percentile(b, [16, 84])), flush=True)


def recover(survey, csv, path, out, sets=6, scale=1.0, workers=2):
    """Does one blur shared by thin nodes, every diameter free, come out right? Simulated copies of the sheet's near nodes: the true diameter is scale x Allen's, blur and
    absorption the node's own ones at that diameter; the noise is the fit's residual of ANOTHER node (planes and samples kept together, mirrored at random)."""
    global MODEL
    sets, scale = int(sets), float(scale)
    jobs = [j for j in read(survey, step2_io.read_chosen_nodes(csv)) if j[0]["listed"] and j[0]["set"] == "near"]
    with open(path) as f:
        q = json.load(f)
    x, got = np.array(q["blurs"]), {(r["cell"], r["node"]): r for r in q["nodes"]}
    MODEL = F.Tube1D(jobs[0][2][0])
    truth = []
    for rec, data, _ in jobs:
        r = dict(got[(rec["cell"], rec["node"])], allen_um=scale * rec["allen_um"])
        s, mu = own_blur(r, x)
        if not np.isfinite(s):
            continue
        v, zk, W, B, sw, cphi, vc, zc = data
        y, _, _ = fit(data, np.array([math.log(r["allen_um"]), math.log(mu), vc, zc]), s)
        clean = MODEL.dips(math.exp(y[0]), math.exp(y[1]), y[2], y[3], v, zk, F.growth_variance(KNOTS, GROWTH, s), cphi)
        truth.append((rec, data, s, B[:, None] * clean, W - B[:, None] * clean))
    print("%d nodes, true diameter %.2f x Allen's, true blurs: median %.3f um" % (len(truth), scale, np.median([t[2] for t in truth])), flush=True)
    res = []
    with mp.get_context("fork").Pool(workers) as pool:
        for k in range(sets):
            rng = np.random.default_rng(100 + k)
            new = []
            for rec, data, s, clean, _ in truth:
                e = truth[rng.integers(len(truth))][4]
                n = min(e.shape[1], clean.shape[1])
                e = e[:, :n][:, ::rng.choice([-1, 1])]
                new.append((rec, data[:2] + (clean + e,) + data[3:]))
            r = pool.map(_refit, new, chunksize=2)
            E = np.array([t["misfit"] for t in r]) ** 2
            i = int(np.argmin((E / E.min(axis=1, keepdims=True)).mean(axis=0)))
            d = np.array([t["d"][i] / (scale * t["allen_um"]) for t in r])
            res.append((x[i], np.median(d), d.mean(), *np.percentile(d, [16, 84])))
            print("set %d: shared blur %.2f um; d / true: median %.2f, mean %.2f, 16 to 84 %% %.2f to %.2f" % ((k,) + res[-1]), flush=True)
    res = np.array(res)
    print("over the sets: shared blur %.3f +- %.3f um, median of d / true %.2f +- %.2f" % (res[:, 0].mean(), res[:, 0].std(ddof=1), res[:, 1].mean(), res[:, 1].std(ddof=1)))


if __name__ == "__main__":
    a = sys.argv[1:]
    dict(curves=curves, rules=rules, node=one_node, sizes=sizes, recover=recover, separate=separate)[a[0]](*a[1:])
