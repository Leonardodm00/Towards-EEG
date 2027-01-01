"""Facts the cost estimate rests on, on a near twin of a real cell (one thread, standalone check):
(1) a twin rendered on a small patch has the same transmittance, pixel by pixel, as on a larger one;
(2) the absorbed light of every slab is the same array under two different blur tables;
(3) and the same under two different axis depths (the slab grid moves with the tube);
(4), (5) the core widths read on the two patches, through the 8-bit JPEG camera and without rounding or JPEG."""
import os, sys, dataclasses
os.environ.update({v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
WS, SCANS, SID, NODE, A, B = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
sys.path.insert(0, os.path.join(WS, "src"))
import numpy as np
from allen_diameter.config import Step2Config
from allen_diameter.loading import step2_io
from allen_diameter.analysis import step2_twins as T, step2_render as R, step2_measure as M
from allen_diameter.model import render
kept = []
class Keep(render._SlabCache):
    def __init__(self, slabs):
        super().__init__(slabs); kept.append(self._items)
render._SlabCache = Keep
s2 = Step2Config(); cs = step2_io.load_cell(SID, SCANS); w = T.build_twins(SID, cs.scans, cs.nodes, [NODE])[0]
kk = np.asarray(w.ks); use = T.fit_planes(w, s2, w.set)
def cfg_of(half, **r):
    return dataclasses.replace(cs.config, calibration=dataclasses.replace(cs.config.calibration, patch_half_um=half),
                               renderer=dataclasses.replace(cs.config.renderer, **r))
def go(half, th, z, ks=kk):
    c = cfg_of(half); return R.render_twin(w, z, R.trial_renderer(c.renderer, 0.080, th, 0.79, s2, w.set), c, s2, ks=ks)
th1, th2 = (0.1536, 0.3924, 0.5620), (0.13, 0.33, 0.60)
sa, sb = go(A, th1, w.z_sub_um), go(B, th1, w.z_sub_um)
i, j = sa.top - sb.top, sa.left - sb.left; h, wd = sa.tau.shape[1:]
d = np.abs(sa.tau - sb.tau[:, i:i + h, j:j + wd])
print("(1) %s node %d, +-%g um against +-%g um: largest difference of transmittance per plane %s (dip of the image up to %.3f)"
      % (w.set, NODE, A, B, ["%.1e" % x for x in d.max(axis=(1, 2))], 1 - sb.tau.min()), flush=True)
def same(a, b):
    return sorted(a) == sorted(b) and max(float(np.abs(a[q][4] - b[q][4]).max()) if a[q][3].shape == b[q][3].shape and (a[q][3] == b[q][3]).all() else 9.0 for q in a)
n0 = len(kept); go(3.0, th1, w.z_sub_um, kk[:1]); go(3.0, th2, w.z_sub_um, kk[:1]); go(3.0, th1, w.z_sub_um + 0.037, kk[:1])
print("(2) absorbed light, table 1 against table 2: largest difference %r over %d slabs" % (same(kept[n0], kept[n0 + 1]), len(kept[n0])))
print("(3) absorbed light, axis depth moved by 0.037 um: largest difference %r" % same(kept[n0], kept[n0 + 2]), flush=True)
from allen_diameter.model import camera
def widths(half, st):
    return np.sqrt(np.asarray(M.measure_twin(w, st, cfg_of(half), s2, noise=False).omega_um2, float))[use]
ja, jb = widths(A, sa), widths(B, sb)
M.camera.camera_chain = lambda tau_px, rcfg, rng, qtables=None: camera.grey_mapping(tau_px, rcfg)   # no rounding, no JPEG
fa, fb = widths(A, sa), widths(B, sb)
p = lambda x: np.round(x, 5).tolist()
print("(4) core SD (um) through the 8-bit JPEG camera, no noise:\n    +-%g %s\n    +-%g %s\n    relative difference %% %s" % (A, p(ja), B, p(jb), np.round(100 * (ja / jb - 1), 2).tolist()))
print("(5) the same without rounding and JPEG:\n    +-%g %s\n    +-%g %s\n    relative difference %% %s" % (A, p(fa), B, p(fb), np.round(100 * (fa / fb - 1), 4).tolist()), flush=True)
