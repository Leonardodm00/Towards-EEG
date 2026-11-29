"""Illustrative simulation for the deck: what the fit's data look like, and the "fingerprint" each
parameter leaves on them.

NOT a twin of the runs. A simplified neuron (a soma, one apical and four basal dendrites) with the
project's mechanisms (passive membrane + Ih_human, the kinetics of Rich et al. 2021 as the code holds
them), the spine factor F = 1.9 beyond 60 um, and the resting potential held by the same rest balance as
the pipeline (e_pas chosen per segment so that V_rest is a steady state). Parameters: illustrative values
inside the twins' truth ranges. Long current steps of 1 s at the fit's time step (0.1 ms). Noise: one draw
of the project's noise law (noise_law.py) at a typical amplitude, for the look of a recording only.

Model logic only: writes data/illustration_*.csv; deck_figures.py plots them.

Usage:  python deck_illustration.py --ihfit "<path to Passive Features/HPC script/Ih Fit>" --out ../data
        (the folder must hold the compiled mechanisms, x86_64/, and noise_law.py)
"""
import argparse
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CellGeometry:
    soma_L_um: float = 20.0
    soma_diam_um: float = 20.0
    apic_L_um: float = 700.0
    apic_diam_um: float = 2.5
    apic_nseg: int = 35
    n_basal: int = 4
    basal_L_um: float = 200.0
    basal_diam_um: float = 1.2
    basal_nseg: int = 9
    spine_factor: float = 1.9          # F: scales cm and g_pas beyond the cutoff (not gbar), as in the pipeline
    spine_cutoff_um: float = 60.0


@dataclass(frozen=True)
class Params:
    Cm: float = 0.8            # uF/cm2
    Rm: float = 25000.0        # Ohm cm2
    Ra: float = 230.0          # Ohm cm
    gbar: float = 1.0e-4       # S/cm2, uniform in soma and dendrites
    kappa_tau: float = 1.0     # scale of the h-current's time constant
    dv_h: float = 0.0          # mV, shift of the activation curve only (vshift_minf)


@dataclass(frozen=True)
class Protocol:
    v_rest_mV: float = -60.0
    e_h_mV: float = -49.85          # Ih_human's reversal potential
    v_half_mV: float = -90.87       # Ih_human's half-activation
    k_mV: float = 8.05              # Ih_human's slope
    dt_ms: float = 0.1              # the fit's time step
    t_pre_ms: float = 200.0
    step_ms: float = 1000.0
    t_post_ms: float = 400.0
    amps_pA: tuple = (-30.0, -70.0, -110.0, -150.0)
    fingerprint_amp_pA: float = -110.0
    fd_step_ln: float = 0.05        # central differences in ln(parameter)
    fd_step_dvh_mV: float = 0.5
    noise_law: tuple = (0.038, 0.0, 0.010, 0.0508, 0.0366)   # (sigma_f mV, sigma_m mV, tau_m s, sigma_s mV, tau_s s)
    noise_seed: int = 20261129


class IllustrativeCell:
    """The NEURON cell; parameters are set in place between runs."""

    def __init__(self, h, geom: CellGeometry):
        self.h, self.geom = h, geom
        self.soma = h.Section(name="soma")
        self.soma.L, self.soma.diam, self.soma.nseg = geom.soma_L_um, geom.soma_diam_um, 1
        self.apic = h.Section(name="apic")
        self.apic.L, self.apic.diam, self.apic.nseg = geom.apic_L_um, geom.apic_diam_um, geom.apic_nseg
        self.apic.connect(self.soma(1.0))
        self.basal = []
        for i in range(geom.n_basal):
            b = h.Section(name="dend%d" % i)
            b.L, b.diam, b.nseg = geom.basal_L_um, geom.basal_diam_um, geom.basal_nseg
            b.connect(self.soma(0.0))
            self.basal.append(b)
        self.sections = [self.soma, self.apic] + self.basal
        for s in self.sections:
            s.insert("pas")
            s.insert("Ih_human")
        self.stim = h.IClamp(self.soma(0.5))
        self.v = h.Vector()

    def set(self, p: Params, prot: Protocol):
        h, g = self.h, self.geom
        m_rest = 1.0 / (1.0 + np.exp((prot.v_rest_mV - prot.v_half_mV - p.dv_h) / prot.k_mV))
        for s in self.sections:
            s.Ra = p.Ra
            for seg in s:
                F = g.spine_factor if h.distance(self.soma(0.5), seg) >= g.spine_cutoff_um else 1.0
                seg.cm = p.Cm * F
                seg.g_pas = F / p.Rm
                seg.Ih_human.gIhbar = p.gbar
                seg.Ih_human.tau_scale = p.kappa_tau
                seg.Ih_human.vshift_minf = p.dv_h
                seg.Ih_human.ehcn = prot.e_h_mV
                # rest balance: g_pas (V - e_pas) + gbar m_inf(V) (V - E_h) = 0 at V = V_rest
                seg.e_pas = prot.v_rest_mV + p.gbar * m_rest * (prot.v_rest_mV - prot.e_h_mV) / seg.g_pas

    def run(self, amp_pA: float, prot: Protocol):
        h = self.h
        self.stim.delay, self.stim.dur, self.stim.amp = prot.t_pre_ms, prot.step_ms, amp_pA * 1e-3   # nA
        h.dt = prot.dt_ms
        h.steps_per_ms = 1.0 / prot.dt_ms
        tstop = prot.t_pre_ms + prot.step_ms + prot.t_post_ms
        self.v.record(self.soma(0.5)._ref_v, prot.dt_ms)
        h.finitialize(prot.v_rest_mV)
        h.continuerun(tstop)
        v = np.array(self.v)
        t = np.arange(v.size) * prot.dt_ms
        return t, v


def simulate_family(cell, p, prot):
    out = {}
    for a in prot.amps_pA:
        cell.set(p, prot)
        t, v = cell.run(a, prot)
        out[a] = v
    return t, out


def fingerprints(cell, p, prot):
    """dV(t)/d(ln parameter) at one step, by central differences; for dv_h, dV/d(dv_h) in mV per mV."""
    out = {}
    for name in ("Cm", "Rm", "Ra", "gbar", "kappa_tau"):
        vals = []
        for sgn in (+1, -1):
            q = replace(p, **{name: getattr(p, name) * np.exp(sgn * prot.fd_step_ln)})
            cell.set(q, prot)
            vals.append(cell.run(prot.fingerprint_amp_pA, prot)[1])
        out[name] = (vals[0] - vals[1]) / (2.0 * prot.fd_step_ln)
    vals = []
    for sgn in (+1, -1):
        q = replace(p, dv_h=p.dv_h + sgn * prot.fd_step_dvh_mV)
        cell.set(q, prot)
        vals.append(cell.run(prot.fingerprint_amp_pA, prot)[1])
    out["dv_h_per_mV"] = (vals[0] - vals[1]) / (2.0 * prot.fd_step_dvh_mV)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ihfit", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    ihfit = Path(a.ihfit)
    import neuron
    from neuron import h
    if not neuron.load_mechanisms(str(ihfit)):
        raise SystemExit("could not load the compiled mechanisms from %s" % ihfit)
    h.load_file("stdrun.hoc")
    sys.path.insert(0, str(ihfit))
    import noise_law as NL

    geom, p, prot = CellGeometry(), Params(), Protocol()
    cell = IllustrativeCell(h, geom)
    t, fam = simulate_family(cell, p, prot)

    # noise: one draw per step, the project's simulator (dt in s)
    law = NL.NoiseLaw(*prot.noise_law)
    rng = np.random.default_rng(prot.noise_seed)
    units = NL.draw_units(rng, len(prot.amps_pA), t.size)
    tr = pd.DataFrame({"t_ms": t})
    for i, amp in enumerate(prot.amps_pA):
        noise = NL.simulate_traces(law, prot.dt_ms * 1e-3, units.fast[i:i + 1], units.mid[i:i + 1],
                                   units.slow[i:i + 1])[0]
        tr["I_pA_%d" % amp] = np.where((t >= prot.t_pre_ms) & (t < prot.t_pre_ms + prot.step_ms), amp, 0.0)
        tr["V_clean_%d" % amp] = fam[amp]
        tr["V_noisy_%d" % amp] = fam[amp] + noise
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tr.to_csv(out / "illustration_traces.csv", index=False, float_format="%.6g")

    fp = fingerprints(cell, p, prot)
    cell.set(p, prot)
    t2, v0 = cell.run(prot.fingerprint_amp_pA, prot)
    f = pd.DataFrame({"t_ms": t2, "V_ms": v0})
    for k, v in fp.items():
        f["dV_" + k] = v
    f.to_csv(out / "illustration_fingerprints.csv", index=False, float_format="%.6g")

    # the gbar / dv_h degeneracy at every step: shape similarity of the two fingerprints during the step
    deg = []
    on = (t2 >= prot.t_pre_ms) & (t2 < prot.t_pre_ms + prot.step_ms)
    for amp in prot.amps_pA:
        fpa = fingerprints(cell, p, replace(prot, fingerprint_amp_pA=amp))
        g, d = fpa["gbar"][on], prot.k_mV * fpa["dv_h_per_mV"][on]
        deg.append(dict(amp_pA=amp, cosine=float(np.dot(g, d) / np.linalg.norm(g) / np.linalg.norm(d)),
                        size_ratio_k_dvh_over_gbar=float(np.linalg.norm(d) / np.linalg.norm(g))))
    pd.DataFrame(deg).to_csv(out / "illustration_degeneracy.csv", index=False, float_format="%.8g")
    print(pd.DataFrame(deg).round(5).to_string())
    cell.set(p, prot)

    # summary numbers of the illustration
    i0 = int(prot.t_pre_ms / prot.dt_ms) - 1
    s = []
    for amp in prot.amps_pA:
        v = fam[amp]
        seg = v[int(prot.t_pre_ms / prot.dt_ms): int((prot.t_pre_ms + prot.step_ms) / prot.dt_ms)]
        vmin, vend = float(seg.min()), float(seg[-50:].mean())
        s.append(dict(amp_pA=amp, v_rest=float(v[i0]), v_min=vmin, v_end_of_step=vend,
                      sag_mV=vend - vmin, t_min_ms=float(np.argmin(seg) * prot.dt_ms)))
    pd.DataFrame(s).to_csv(out / "illustration_summary.csv", index=False, float_format="%.6g")
    params = dict(geometry=geom.__dict__, params=p.__dict__, protocol={k: v for k, v in prot.__dict__.items()})
    pd.Series({k: str(v) for k, v in params.items()}).to_csv(out / "illustration_settings.csv", header=False)
    print(pd.DataFrame(s).round(3).to_string())


if __name__ == "__main__":
    main()
