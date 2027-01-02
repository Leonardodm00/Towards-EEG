"""Does step 2 give back a known kernel? Simulated data on real nodes' settings, many times over, through the blocks the run
uses: the prepared twins (Block 54), the noisy 8-bit JPEG camera and the real scan (Block 55), the stages (Block 58).

One simulated set: every twin is rendered with the true table at a true axis depth drawn within +-0.08 um of the pilot's, takes
one draw of noise with seeds of its own, and is scanned; its widths stand in for the real ones. The twins of the fit take their
four draws anew in every set. Then
    near   offset_noise, stage_rows, near_stage from the start table: the three knots, one depth per twin
    far    axis_depths under the true knots, then offset_noise, stage_rows, far_stage: the slope
and the fitted values are compared with the true ones over the sets. One process; the twins are prepared once.

The true kernel on the near planes is the near stage's own table (past 0.84 um along the spline's tangent, D-265): is the estimator
right? With --one-kernel it is the final table on every plane (the slope from 0.84 um on): how far does the tangent move the fit? The two
runs draw the same noise and depths, so their difference is the mismatch alone.

    python3 checks/step2_recovery_2027-01-01/recovery.py near SCANS.json SPECIMEN OUT.jsonl --nodes 8 --sets 20 [--one-kernel]
    python3 checks/step2_recovery_2027-01-01/recovery.py far  SCANS.json SPECIMEN OUT.jsonl --nodes 3 --sets 20
    python3 checks/step2_recovery_2027-01-01/recovery.py summary OUT.jsonl

Standalone check, not pipeline code. Pure ASCII.
"""
import argparse, dataclasses, json, os, pickle, sys, time
os.environ.update({v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(WS, "src"))
import numpy as np
from allen_diameter.analysis import step2_measure as M, step2_pool as P, step2_render as R, step2_stages as S, step2_twins as T
from allen_diameter.loading import step2_io

TRUE = P.Trial("far", 0.080, (0.140, 0.350, 0.600), 0.60)            # um; the slope um per um
START = P.Trial("far", 0.080, (0.1536, 0.3924, 0.5620), 0.79)
CHOSEN = {"near": (19937, 24216), "far": (22622, 22656, 24144)}       # the user's nodes of cell 571624532, taken first
NEAR = (lambda t: dataclasses.replace(t, stage="near", gamma=None))


class LocalPool:
    """Block 57's interface on twins prepared here; remembers what it evaluated."""
    def __init__(self, prepared, twins, noise_in, cfg, s2):
        self.prepared, self.twins, self.noise_in, self.cfg, self.s2, self.known, self.n = prepared, twins, noise_in, cfg, s2, {}, 0

    def evaluate(self, items, keep=True):
        out = []
        for it in items:
            name = P.item_key(it)
            if name not in self.known:
                self.known[name] = P.evaluate_one(self.prepared[it.key], self.twins[it.key], it, self.noise_in[it.key], self.cfg, self.s2)
                self.n += 1
            out.append(self.known[name])
        return out

    def release(self, keys=None):
        pass


def kept(folder, which, twin, cfg, s2):
    """The twin prepared, from `folder` when an earlier run left it there (a near twin takes about 100 CPU s, a far one 240)."""
    path = os.path.join(folder, "%s_%d.pkl" % (which, twin.node_id)) if folder else ""
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    p = R.prepare_twin(twin, cfg, s2, 0.065)
    if path:
        with open(path, "wb") as f:
            pickle.dump(p, f, protocol=5)
    return p


def study(which, scans, sid, out, n_nodes, n_sets, first, one_kernel, keep):
    cs = step2_io.load_cell(sid, scans)
    cfg, s2 = cs.config, cs.config.step2
    n_planes = {"near": 7, "far": 25}[which]
    good = [int(s.node_id) for s in cs.scans if s.set == which and sum(x == "ok" for x in s.status) >= n_planes]
    pick = ([n for n in CHOSEN[which] if n in good] + [n for n in good if n not in CHOSEN[which]])[:n_nodes]
    twins = T.build_twins(sid, cs.scans, cs.nodes, pick)
    keys = [(t.cell_id, t.node_id) for t in twins]
    t0 = time.perf_counter()
    prepared = {k: kept(keep, which, t, cfg, s2) for k, t in zip(keys, twins)}
    print("%d %s twins prepared in %.0f s, %.2f GB: nodes %s, d %s um" % (len(twins), which, time.perf_counter() - t0, sum(
        p.nbytes for p in prepared.values()) / 1e9, pick, [round(t.d_um, 2) for t in twins]), flush=True)
    noise_in = {k: M.noise_to_put_in(t.noise_sd_gl, cfg.renderer, s2.noise_curve_seed) for k, t in zip(keys, twins)}
    pool = LocalPool(prepared, dict(zip(keys, twins)), noise_in, cfg, s2)
    for m in range(first, first + n_sets):
        rng, t0, n0 = np.random.default_rng([20270101, m]), time.perf_counter(), pool.n
        z_true = np.array([t.z_sub_um for t in twins]) + rng.uniform(-0.08, 0.08, len(twins))
        data = dataclasses.replace(s2, seed=900000 + m, noise_replicates=1)
        pool.s2 = dataclasses.replace(s2, seed=s2.seed + 1 + m)         # the twins' own noise, new in every set too
        real = []
        for k, t, z in zip(keys, twins, z_true):
            every = (True,) * len(t.ks)
            on_near = TRUE if one_kernel else NEAR(TRUE)
            r = P.evaluate_one(prepared[k], t, P.Item(k, on_near if which == "near" else TRUE, float(z), every), noise_in[k], cfg, data)
            om = np.array(r.omega_um2)
            if which == "far" and not one_kernel:
                near_planes = tuple(bool(x) for x in np.abs(t.ks - t.k_star) <= s2.near_planes)
                a = P.evaluate_one(prepared[k], t, P.Item(k, on_near, float(z), near_planes), noise_in[k], cfg, data)
                om = np.where(near_planes, a.omega_um2, om)
            real.append(dataclasses.replace(t, omega_um2=om, status=tuple("ok" if np.isfinite(x) else "lost" for x in om)))
        rec = dict(which=which, set=m, nodes=pick, one_kernel=one_kernel)
        if which == "near":
            at_start = pool.evaluate([S._item(t, NEAR(START), t.z_sub_um, T.fit_planes(t, s2, "near")) for t in real])
            noise = S.offset_noise(real, at_start, s2, "near")
            fit = S.near_stage(pool, real, S.stage_rows(real, noise, s2, cfg, "near"), NEAR(START), s2)
            rec.update(x=list(fit.x), true=list(TRUE.theta_um), se=list(fit.se_cluster), cov=np.asarray(fit.cov_cluster).tolist(),
                       dz=list(fit.z_um - z_true), cost=fit.cost, n_rows=int(fit.rows.w.size), s_omega=list(noise.s_omega_um2), message=fit.message)
        else:
            at_start = pool.evaluate([S._item(t, NEAR(START), t.z_sub_um, T.fit_planes(t, s2, "near")) for t in real])
            noise = S.offset_noise(real, at_start, s2, "near")
            depths = S.axis_depths(pool, real, NEAR(TRUE), noise, s2)
            at_start = pool.evaluate([S._item(t, START, depths[k].z_um, T.fit_planes(t, s2, "far")) for k, t in zip(keys, real)])
            far_noise = S.offset_noise(real, at_start, s2, "far")
            fit = S.far_stage(pool, real, S.stage_rows(real, far_noise, s2, cfg, "far"), NEAR(TRUE), depths, START.gamma, s2)
            rec.update(x=[fit.gamma], true=[TRUE.gamma], se=[fit.se_cluster], dz=[depths[k].z_um - z for k, z in zip(keys, z_true)],
                       dz_se=[depths[k].se_um for k in keys], cost=fit.cost, n_rows=int(fit.rows.w.size), s_omega=list(far_noise.s_omega_um2),
                       message=fit.message)
        rec.update(evaluations=pool.n - n0, seconds=time.perf_counter() - t0)
        pool.known.clear()
        with open(out, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
        print("set %d: %s, true %s, SE %s; %d evaluations of a twin, %.0f s" % (m, np.round(rec["x"], 4).tolist(), rec["true"], np.round(rec["se"], 4).tolist(),
                                                                           rec["evaluations"], rec["seconds"]), flush=True)


def summary(path):
    with open(path) as f:
        recs = [json.loads(x) for x in f if x.strip()]
    for which, one in (("near", False), ("near", True), ("far", False), ("far", True)):
        some = [r for r in recs if r["which"] == which and r["one_kernel"] == one]
        if len(some) < 2:
            continue
        err = np.array([np.subtract(r["x"], r["true"]) for r in some])
        se, n = np.array([r["se"] for r in some]), len(some)
        sd, mean = err.std(axis=0, ddof=1), err.mean(axis=0)
        print("%s, truth on the near planes: %s; %d sets of %d twins: mean error %s, its SE %s, in SEs of one fit %s; spread %s, mean SE of the fit %s, their ratio %s"
              % (which, "the final table" if one else "the near stage's own table", n, len(some[0]["nodes"]), np.round(mean, 5).tolist(), np.round(sd / n ** 0.5, 5).tolist(),
                 np.round(mean / sd, 2).tolist(), np.round(sd, 5).tolist(), np.round(se.mean(axis=0), 5).tolist(), np.round(se.mean(axis=0) / sd, 2).tolist()))
        dz = np.array([r["dz"] for r in some])
        print("   axis depths: mean error %+.4f um, spread %.4f um; cost / (rows - unknowns) x 2: %.2f" % (
            dz.mean(), dz.std(), np.mean([2 * r["cost"] / (r["n_rows"] - len(r["x"]) - (len(r["nodes"]) if which == "near" else 0)) for r in some])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("which", choices=("near", "far", "summary"))
    ap.add_argument("path")
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--nodes", type=int, default=8)
    ap.add_argument("--sets", type=int, default=20)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--one-kernel", action="store_true")
    ap.add_argument("--keep", default="", help="a folder for the prepared twins, used again by the next run with the same code")
    a = ap.parse_args()
    if a.which == "summary":
        summary(a.path)
    else:
        study(a.which, a.path, int(a.rest[0]), a.rest[1], a.nodes, a.sets, a.first, a.one_kernel, a.keep)
