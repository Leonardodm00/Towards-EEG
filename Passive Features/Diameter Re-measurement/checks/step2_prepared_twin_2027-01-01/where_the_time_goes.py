"""Where the speed-up of one near trial comes from: the blurring of the present renderer, split into the slabs' Fourier
transforms and the rest; then with the transforms kept, over all frequencies and over those the blur leaves (> 1e-8).
Arguments: the package root, the cell's scans json, the cell, the near node, the patch's half-size (um). Standalone check."""
import os, sys, time, dataclasses
os.environ.update({v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
WS, SCANS, SID, NODE, HALF = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
sys.path[:0] = [os.path.join(WS, "src"), os.path.dirname(os.path.abspath(__file__))]
import numpy as np
from scipy import fft as sfft
from allen_diameter.config import Step2Config
from allen_diameter.loading import step2_io
from allen_diameter.analysis import step2_twins as T, step2_render as R
from allen_diameter.model import render
import fast_twin
s2 = Step2Config(); cs = step2_io.load_cell(SID, SCANS); w = T.build_twins(SID, cs.scans, cs.nodes, [NODE])[0]
cfg = dataclasses.replace(cs.config, calibration=dataclasses.replace(cs.config.calibration, patch_half_um=HALF))
rc = R.trial_renderer(cfg.renderer, 0.080, (0.1536, 0.3924, 0.5620), 0.79, s2, w.set)
spent = {"absorbed light": 0.0, "rfft2": 0.0, "irfft2": 0.0}; calls = {"rfft2": 0, "irfft2": 0}
class Timed(render._SlabCache):
    def __init__(self, slabs):
        t = time.perf_counter(); super().__init__(slabs); spent["absorbed light"] += time.perf_counter() - t
render._SlabCache = Timed
orig = {n: getattr(sfft, n) for n in ("rfft2", "irfft2")}
def wrap(n):
    def f(*a, **k):
        t = time.perf_counter(); r = orig[n](*a, **k); spent[n] += time.perf_counter() - t; calls[n] += 1; return r
    return f
for n in orig: setattr(sfft, n, wrap(n))
t = time.perf_counter(); st = R.render_twin(w, w.z_sub_um, rc, cfg, s2, ks=w.ks); total = time.perf_counter() - t
blur = total - spent["absorbed light"]
print("present renderer, near %d: %.1f s = absorbed light %.1f + blurring %.1f; of the blurring: %d forward transforms %.1f s, %d inverse %.1f s, the rest (weighing by the Gaussians, pixel means) %.1f s"
      % (NODE, total, spent["absorbed light"], blur, calls["rfft2"], spent["rfft2"], calls["irfft2"], spent["irfft2"], blur - spent["rfft2"] - spent["irfft2"]), flush=True)
for n in orig: setattr(sfft, n, orig[n])
P = fast_twin.Prepared(w, cfg, s2, HALF, 3.0); print("frequencies kept for the narrow blurs: %d x %d" % (P.fy.size, P.fx.size))
t = time.perf_counter(); a = P.render(rc, w.z_sub_um, w.ks); t1 = time.perf_counter() - t
keep = fast_twin.FC; fast_twin.FC = lambda s: 1e9                       # a trial over every kept frequency, no cut by the blur
t = time.perf_counter(); b = P.render(rc, w.z_sub_um, w.ks); t2 = time.perf_counter() - t; fast_twin.FC = keep
print("transforms kept: %.2f s with the cut by each blur, %.2f s over all %d x %d kept frequencies; difference %.1e; against the present renderer %.1e" % (t1, t2, P.fy.size, P.fx.size, np.abs(a - b).max(), np.abs(a - st.tau).max()), flush=True)
