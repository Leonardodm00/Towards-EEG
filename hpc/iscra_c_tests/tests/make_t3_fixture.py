#!/usr/bin/env python3
"""Fixture of the T3 smoke test: three synthetic Phase-0 archive cells under <root>/L3_exc, with I_h, that differ
in their number of hyperpolarising long steps (so the picker ranks them), built by the I_h fit's own generator
(synthetic_ground_truth, as smoke_ih_fit.make_ih_archive builds its cell).

    python3 make_t3_fixture.py --code-dir "<Ih Fit>" --root /tmp/t3arch

Run from the code dir's parent or anywhere: it changes into --code-dir (the mechanisms in ./x86_64).
Pure ASCII, LF line endings (hpc-python-compat).
"""
import argparse
import os
import sys

CELLS = {
    900000201: (-30.0, -70.0, -110.0),                                 # 3 steps
    900000202: (-10.0, -30.0, -50.0, -70.0, -90.0),                    # 5 steps
    900000203: (-10.0, -30.0, -50.0, -70.0, -90.0, -110.0, -150.0),    # 7 steps
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--root", required=True)
    a = ap.parse_args(argv)
    os.chdir(a.code_dir)
    sys.path.insert(0, os.path.abspath(a.code_dir))
    from pathlib import Path
    import synthetic_ground_truth as sgt
    group = Path(a.root) / "L3_exc"
    group.mkdir(parents=True, exist_ok=True)
    for sid, amps in CELLS.items():
        swc = sgt.write_ball_and_stick_swc(group / ("ih_%d.swc" % sid), soma_r_um=10.0, dend_len_um=400.0,
                                           dend_r_um=1.0, apic_len_um=600.0, apic_r_um=1.2, step_um=20.0)
        ih = sgt.IhConfig(gIhbar_S_cm2=1.2e-4, ehcn_mV=-49.85, distribution="uniform", mechanism="Ih_human",
                          vshift_minf_mV=0.0, tau_scale=1.0)
        gt = sgt.GroundTruthParams(cm_uF_cm2=0.9, rm_Ohm_cm2=30000.0, ra_Ohm_cm=200.0, e_pas_mV=-78.0, ih=ih,
                                   active=True, active_regions=("soma", "axon"))
        proto = sgt.ProtocolConfig(ss_n_repeats=6, ls_hyp_amplitudes_pA=amps, ls_dep_amplitudes_pA=(20.0, 50.0))
        syn = sgt.generate_synthetic_cell(swc, gt, proto=proto, noise=sgt.NoiseConfig(sigma_mV=0.05, seed=7),
                                          specimen_id=sid, verbose=False)
        sgt.write_archive_cell(syn, group / ("specimen_%d" % sid), verbose=False)
        sgt._clear_neuron_sections()
        print("fixture cell %d: %d hyperpolarising long steps" % (sid, len(amps)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
