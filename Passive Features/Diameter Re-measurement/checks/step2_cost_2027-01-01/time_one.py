"""Time one twin render, plane count by plane count, on a real cell's scans. One thread. Standalone check."""
import os, sys, time, resource
os.environ.update({v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")})
WS, SCANS, SID, NODE = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
NKS = [int(x) for x in sys.argv[5].split(",")]
sys.path.insert(0, os.path.join(WS, "src"))
import numpy as np
from allen_diameter.config import Step2Config
from allen_diameter.loading import step2_io
from allen_diameter.analysis import step2_twins as T, step2_render as R
from allen_diameter.model import render
s2 = Step2Config()
t0 = time.perf_counter(); cs = step2_io.load_cell(SID, SCANS)
print("loaded %d scans, %d node records in %.1f s" % (len(cs.scans), len(cs.nodes), time.perf_counter() - t0), flush=True)
w = T.build_twins(SID, cs.scans, cs.nodes, [NODE])[0]
r = cs.config.renderer
print("%s node %d: d %.3f um, mu %.3f /um, %d planes in its scan, %d fitted; patch half %.1f um; fine factor %d; %r"
      % (w.set, w.node_id, w.d_um, w.mu_per_um, len(w.ks), int(T.fit_planes(w, s2, w.set).sum()),
         cs.config.calibration.patch_half_um, render.fine_factor(w.d_um, r, cs.config.acquisition.res0_um),
         {k: getattr(r, k) for k in dir(r) if k.startswith(("n_", "hyb", "dzeta", "pad", "absor", "backend", "ray"))}), flush=True)
rc = R.trial_renderer(r, 0.080, (0.1536, 0.3924, 0.5620), 0.79, s2, w.set)
use = w.ks[T.fit_planes(w, s2, w.set)]
for n in NKS:
    ks = use[:n]
    t = time.perf_counter(); st = R.render_twin(w, w.z_sub_um, rc, cs.config, s2, ks=ks); dt = time.perf_counter() - t
    print("rendered %2d plane(s) %s in %.1f s, patch %s, min transmittance %.3f, peak memory %.2f GiB"
          % (len(ks), ks.tolist()[:4], dt, st.tau.shape[1:], float(st.tau.min()), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20), flush=True)
