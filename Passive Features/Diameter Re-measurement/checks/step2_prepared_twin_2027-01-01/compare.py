"""The prepared twin (fast_twin.py) against step2_render.render_twin on a twin of a real cell: seconds per trial, the
largest difference of transmittance and of the core widths, for the start table and for another table and depth. Arguments:
the package root, the cell's scans json, the cell, the node, the patch's half-size (um). One thread. Standalone check."""
import os, sys, time, dataclasses
os.environ.update({v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
WS, SCANS, SID, NODE, HALF = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
sys.path[:0] = [os.path.join(WS, "src"), os.path.dirname(os.path.abspath(__file__))]
import numpy as np
from allen_diameter.config import Step2Config
from allen_diameter.loading import step2_io
from allen_diameter.analysis import step2_twins as T, step2_render as R, step2_measure as M
import fast_twin
s2 = Step2Config(); cs = step2_io.load_cell(SID, SCANS); w = T.build_twins(SID, cs.scans, cs.nodes, [NODE])[0]
cfg = dataclasses.replace(cs.config, calibration=dataclasses.replace(cs.config.calibration, patch_half_um=HALF))
t = time.perf_counter(); P = fast_twin.Prepared(w, cfg, s2, HALF, 8.0 if w.set == "far" else 3.0)
print("%s node %d, half %.1f um: prepared in %.1f s, %d slabs, %.0f MB kept" % (w.set, NODE, HALF, time.perf_counter() - t, len(P.zeta), P.bytes() / 2**20), flush=True)
for name, th, g, dz in (("start", (0.1536, 0.3924, 0.5620), 0.79, 0.0), ("another table and depth", (0.13, 0.33, 0.60), 0.95, 0.061)):
    rc = R.trial_renderer(cfg.renderer, 0.080, th, g, s2, w.set); z = w.z_sub_um + dz
    t = time.perf_counter(); fast = P.render(rc, z, w.ks); tf = time.perf_counter() - t
    t = time.perf_counter(); st = R.render_twin(w, z, rc, cfg, s2, ks=w.ks); ts = time.perf_counter() - t
    d = np.abs(fast - st.tau); c = st.tau.shape[1] // 2; q = int(3 / cfg.acquisition.res0_um)
    wid = lambda tau: np.sqrt(np.asarray(M.measure_twin(w, dataclasses.replace(st, tau=tau), cfg, s2, noise=False).omega_um2, float))
    t = time.perf_counter(); a = wid(fast); tm = time.perf_counter() - t; b = wid(st.tau)
    print("%s: a trial %.2f s (now %.1f s), one scan %.2f s; largest difference of transmittance %.1e, within 3 um of the node %.1e;"
          " core SD (um) differs by at most %.4f %% in %d planes" % (name, tf, ts, tm, d.max(), d[:, c - q:c + q, c - q:c + q].max(), 100 * np.nanmax(np.abs(a / b - 1)), np.isfinite(a / b).sum()), flush=True)
