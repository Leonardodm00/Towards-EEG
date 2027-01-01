"""A far twin of a real cell on a +-14 um patch against the +-25 um one, three planes (16 planes below focus, focus, 16
above): the largest difference of transmittance, over the small patch and along the measuring line (+-10 um). Standalone check."""
import os, sys, dataclasses, time
os.environ.update({v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
WS, SCANS, SID, NODE, A, B = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
sys.path.insert(0, os.path.join(WS, "src"))
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import curve_fit
from allen_diameter.config import Step2Config
from allen_diameter.loading import step2_io
from allen_diameter.analysis import step2_twins as T, step2_render as R
s2 = Step2Config(); cs = step2_io.load_cell(SID, SCANS); w = T.build_twins(SID, cs.scans, cs.nodes, [NODE])[0]
kk = np.asarray(w.ks); ks = kk[[0, kk.size // 2, kk.size - 1]]
def go(half):
    c = dataclasses.replace(cs.config, calibration=dataclasses.replace(cs.config.calibration, patch_half_um=half))
    t = time.perf_counter(); st = R.render_twin(w, w.z_sub_um, R.trial_renderer(c.renderer, 0.080, (0.1536, 0.3924, 0.5620), 0.79, s2, w.set), c, s2, ks=ks)
    print("rendered +-%g um, %d planes, %.0f s" % (half, ks.size, time.perf_counter() - t), flush=True); return st
def line(st):                                             # the intensity across the dendrite at the node
    v = np.arange(-10, 10.001, 0.1144); x = w.cx_um - np.sin(w.theta_rad) * v; y = w.cy_um + np.cos(w.theta_rad) * v
    return v, np.array([map_coordinates(p, [y / st.res0_um - st.top, x / st.res0_um - st.left], order=3) for p in st.tau])
sa, sb = go(A), go(B)
i, j = sa.top - sb.top, sa.left - sb.left; h, wd = sa.tau.shape[1:]; d = np.abs(sa.tau - sb.tau[:, i:i + h, j:j + wd])
(v, la), (_, lb) = line(sa), line(sb)
g = lambda v, a, c, s, b: b - a * np.exp(-0.5 * ((v - c) / s) ** 2)
sd = lambda l: [abs(curve_fit(g, v, p, p0=(1 - p.min(), 0.0, 1.0, 1.0))[0][2]) for p in l]
for q, k in enumerate(ks):
    print("plane %d (%+d from focus): dip %.4f; largest difference over the small patch %.2e, along the line %.2e" % (k, k - ks[1], 1 - sb.tau[q].min(), d[q].max(), np.abs(la[q] - lb[q]).max()))
print("SD (um) of a Gaussian fitted to the whole line: +-%g %s, +-%g %s" % (A, np.round(sd(la), 5).tolist(), B, np.round(sd(lb), 5).tolist()), flush=True)
