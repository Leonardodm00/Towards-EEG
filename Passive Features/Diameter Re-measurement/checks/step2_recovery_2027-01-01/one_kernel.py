"""How much the near stage's tangent past the last knot (D-265) moves the calibrated kernel when the true kernel is one function, the
final table: knots, then the slope gamma from 0.84 um on. Exact widths sigma_r(|k dz - z_i|)^2 + w_i on every plane, no tube and no
noise; 112 near and 50 far training twins with the real list's offsets (z_sub uniform within half a plane spacing of k*), Block 58's whole
run. Printed: the fitted minus the true values. A second truth, the near stage's own table on the near planes, must give zero.

    python3 checks/step2_recovery_2027-01-01/one_kernel.py

Standalone check, not pipeline code. Pure ASCII.
"""
import os, sys
import numpy as np
WS = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for sub in ("src", "scripts", os.path.join("tests", "smoke")):
    sys.path.insert(0, os.path.join(WS, sub))
import test_smoke_calibrate_step2 as SM
from allen_diameter.analysis import step2_pool, step2_report, step2_stages, step2_twins
from allen_diameter.config import default_config

SEED, N_NEAR, N_FAR, CELLS = 20270102, 150, 66, 24
KNOTS, SIGMA0 = (0.1536, 0.3924, 0.5620), 0.080                       # um: the pilot's table


def twins_of(truth_near, truth_far, cfg, rng):
    dz, out = cfg.acquisition.dz_um, []
    for which, n, half in (("near", N_NEAR, 3), ("far", N_FAR, 16)):
        for i in range(n):
            cell, node, k_star = 100 + i % CELLS, (0 if which == "near" else 5000) + i, 20
            z_sub = k_star * dz + rng.uniform(-0.5, 0.5) * dz
            z = z_sub + rng.uniform(-0.05, 0.05)
            ks = np.arange(k_star - half, k_star + half + 1)
            near = np.abs(ks - k_star) <= 3
            om = np.where(near, SM.width2(truth_near, cfg, cfg.step2, z, ks, SM.own_width(cell, node)),
                          SM.width2(truth_far, cfg, cfg.step2, z, ks, SM.own_width(cell, node)))
            full = lambda v: np.full(ks.size, v)
            out.append(step2_twins.Twin(cell_id=cell, node_id=node, set=which, role="train", d_um=0.4, mu_per_um=0.5, k_star=k_star, z_sub_um=z_sub,
                                        cx_um=100.0, cy_um=100.0, theta_rad=0.3, phi_rad=0.0, B_pilot_gl=160.0, d_pilot_um=0.4, alpha_pilot=0.2,
                                        ks=ks, B_gl=full(160.0), noise_sd_gl=full(3.9), omega_um2=om, se_omega_um2=full(0.01),
                                        area_gl_um=full(10.0), status=("ok",) * ks.size))
    return step2_twins.split_twins(out, cfg.step2.validation_fraction, cfg.step2.split_seed)


if __name__ == "__main__":
    cfg = default_config()
    for gamma in (0.60, 0.79, 1.00):
        near = step2_pool.Trial("near", SIGMA0, KNOTS, None)
        far = step2_pool.Trial("far", SIGMA0, KNOTS, gamma)
        for name, on_near in (("one kernel, slope %.2f from 0.84 um on" % gamma, far), ("the near stage's own table on the near planes", near)):
            tw = twins_of(on_near, far, cfg, np.random.default_rng(SEED))
            start = dict(kernel_table_delta_um=(0.0,) + tuple(cfg.step2.knots_um), kernel_table_sigma_um=(SIGMA0, 0.16, 0.38, 0.58), sigma_r0_um=SIGMA0, gamma=0.79)
            pool = SM.StandInPool(tw, {t.cell_id: cfg for t in tw}, cfg.step2, dict(near=0.065, far=0.065))
            res = step2_stages.run_step2(pool, tw, start, cfg, cfg.step2, lambda m: None)
            rows = [r for r in step2_report.residual_rows(res, tw) if r["role"] == "validation" and r["entered"]]
            by = {j: np.median([r["residual_um"] for r in rows if abs(r["offset"]) == j]) for j in (0, 1, 2, 3, 4, 8, 16)}
            print("%-50s knots %s um, slope %+.4f; median residual by |k - k*| (um): %s" % (
                name, np.round(np.subtract(res.near.x, KNOTS), 4).tolist(), res.far.gamma - gamma,
                ", ".join("%d: %+.4f" % kv for kv in by.items())), flush=True)
