"""How many evaluations does the near fit need? Simulated data with a known table on real nodes' settings, the prepared
twins as the forward model, the noisy 8-bit JPEG camera and the real scan, Block 56's solver. Standalone check."""
import os, sys, time, dataclasses
os.environ.update({v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
WS, SCANS, SID, N, HALF = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
sys.path[:0] = [os.path.join(WS, "src"), os.path.dirname(os.path.abspath(__file__))]
import numpy as np
from allen_diameter.config import Step2Config
from allen_diameter.loading import step2_io
from allen_diameter.analysis import step2_twins as T, step2_render as R, step2_measure as M, step2_fit as F
import fast_twin
TRUE, START, GAMMA = np.array([0.140, 0.350, 0.600]), np.array([0.1536, 0.3924, 0.5620]), 0.79
s2 = Step2Config(); cs = step2_io.load_cell(SID, SCANS)
ok = [int(s.node_id) for s in cs.scans if s.set == "near" and np.isfinite(np.asarray(s.omega_um2, float)).sum() == 7]
pick = [19937, 24216] + [n for n in ok if n not in (19937, 24216)]
tw = T.build_twins(SID, cs.scans, cs.nodes, pick[:N]); cfg = dataclasses.replace(cs.config, calibration=dataclasses.replace(cs.config.calibration, patch_half_um=HALF))
t0 = time.perf_counter(); P = [fast_twin.Prepared(w, cfg, s2, HALF, 3.0) for w in tw]
print("%d near twins prepared in %.0f s: d %s um" % (len(tw), time.perf_counter() - t0, [round(w.d_um, 2) for w in tw]), flush=True)
def stats(w, p, th, z, sc):
    rc = R.trial_renderer(cfg.renderer, 0.080, th, GAMMA, sc, "near")
    st = R.TwinStack(tau=p.render(rc, z, w.ks), ks=np.asarray(w.ks), left=int(p.left), top=int(p.top), res0_um=p.p)
    return M.twin_statistics(w, st, cfg, sc)
rng = np.random.default_rng(1); z_true = np.array([w.z_sub_um for w in tw]) + rng.uniform(-0.08, 0.08, len(tw))
data = dataclasses.replace(s2, seed=777, noise_replicates=1); many = dataclasses.replace(s2, seed=778, noise_replicates=8)
Y = np.stack([np.asarray(stats(w, p, TRUE, z, data)["omega_um2"], float) for w, p, z in zip(tw, P, z_true)])
SD = np.stack([np.asarray(stats(w, p, TRUE, z, many)["omega_sd_um2"], float) for w, p, z in zip(tw, P, z_true)])
s_off = np.sqrt(np.nanmean(SD ** 2, axis=0)); print("noise SD of the core width by plane (um2):", np.round(s_off, 4).tolist(), flush=True)
keep = np.isfinite(Y); g = np.repeat(np.arange(len(tw)), Y.shape[1]).reshape(Y.shape)[keep]; wt = np.broadcast_to(1 / s_off ** 2, Y.shape)[keep]
n = [0]
def model(th, loc):
    n[0] += 1
    return np.stack([np.asarray(stats(w, p, th, float(l[0]), s2)["omega_um2"], float) for w, p, l in zip(tw, P, loc)])[keep]
z0 = np.array([[w.z_sub_um] for w in tw]); t0 = time.perf_counter()
r = F.fit_shared_local(model, Y[keep], wt, g, START, (np.full(3, 0.081), np.full(3, 2.0)), local0=z0,
                       local_bounds=(z0 - s2.z_ax_bound_um, z0 + s2.z_ax_bound_um), diff_step_shared=np.full(3, s2.diff_step_knot_um), diff_step_local=np.array([s2.diff_step_z_um]), max_nfev=s2.max_nfev)
dt = time.perf_counter() - t0
print("%d evaluations of every twin in %.0f s (%.2f s per twin and evaluation); status: %s" % (n[0], dt, dt / n[0] / len(tw), {k: getattr(r, k) for k in dir(r) if k in ("nfev", "njev", "status", "message", "n_model_calls", "cost")}))
print("true table %s, start %s, fitted %s um, SE by node %s" % (TRUE.tolist(), START.tolist(), np.round(r.shared, 4).tolist(), np.round(getattr(r, "se_cluster", np.full(3, np.nan))[:3], 4).tolist()))
print("depths: fitted minus true %s um" % np.round(np.asarray(r.local)[:, 0] - z_true, 3).tolist(), flush=True)
