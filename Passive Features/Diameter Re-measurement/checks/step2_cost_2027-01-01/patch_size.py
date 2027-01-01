"""One twin of a real cell rendered on patches of several half-sizes: the seconds spent on the absorbed light (the
slabs, which do not depend on the blur table) and on the rest (the blurring, once per trial table), and the
noise-free core widths each patch gives. One thread. Standalone check, not pipeline code."""
import os, sys, time, dataclasses
os.environ.update({v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
WS, SCANS, SID, NODE = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
HALVES = [float(x) for x in sys.argv[5].split(",")]
sys.path.insert(0, os.path.join(WS, "src"))
import numpy as np
from allen_diameter.config import Step2Config
from allen_diameter.loading import step2_io
from allen_diameter.analysis import step2_twins as T, step2_render as R, step2_measure as M
from allen_diameter.model import render
spent = [0.0]
class Timed(render._SlabCache):
    def __init__(self, slabs):
        t = time.perf_counter(); super().__init__(slabs); spent[0] += time.perf_counter() - t
render._SlabCache = Timed
s2 = Step2Config(); cs = step2_io.load_cell(SID, SCANS); w = T.build_twins(SID, cs.scans, cs.nodes, [NODE])[0]
use = T.fit_planes(w, s2, w.set); kk = np.asarray(w.ks); out = {}
print("%s node %d: d %.3f um, tilt %.1f deg, %d planes" % (w.set, NODE, w.d_um, np.degrees(w.phi_rad), kk.size), flush=True)
for half in HALVES:
    cfg = dataclasses.replace(cs.config, calibration=dataclasses.replace(cs.config.calibration, patch_half_um=half))
    rc = R.trial_renderer(cfg.renderer, 0.080, (0.1536, 0.3924, 0.5620), 0.79, s2, w.set)
    spent[0] = 0.0; t = time.perf_counter()
    st = R.render_twin(w, w.z_sub_um, rc, cfg, s2, ks=kk); tr = time.perf_counter() - t
    t = time.perf_counter(); sc = M.measure_twin(w, st, cfg, s2, noise=False); tm = time.perf_counter() - t
    om = np.asarray(sc.omega_um2, float)
    out[half] = dict(render_s=tr, slabs_s=spent[0], measure_s=tm, omega=om.tolist(), status=list(map(str, sc.status)))
    print("half %4.1f um: render %6.1f s (absorbed light %6.1f, blurring %6.1f), measure %.2f s; sd of the core um %s"
          % (half, tr, spent[0], tr - spent[0], tm, np.round(np.sqrt(om[use]), 4).tolist()), flush=True)
