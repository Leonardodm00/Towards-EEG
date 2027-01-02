"""A straight, nearly horizontal tube seen in a few planes along one line across it: the pipeline's forward model (line_fast.line_profiles, hybrid absorption)
reduced to one dimension, about 200 times faster, for checks that need thousands of fits.

Far from its ends a horizontal tube looks the same all along, so blurring its image in two dimensions and reading a line across it is blurring the light it absorbs
in one dimension. The absorbed light per unit volume is mu h, h the pipeline's own (line_fast's cross-section, the cone of condenser rays), which depends on the
position over the radius and on mu d alone: it is tabulated once in ln(mu d) at the points of a polar quadrature of the section. In the plane z_k

    1 - tau_k(v) = sum_q  mu h_q (r^2 / cos phi) w_q  N(v - v0 - r x_q ; sigma_r(z + r y_q / cos phi - z_k)^2 + p^2 / 4),

N the normal density, (x_q, y_q) the quadrature's points on the unit disc (w_q their weights), p the pixel: p^2/12 from the pixel's own mean and p^2/6 from the
bilinear read of the line. The tilt phi (at most 10 deg for these nodes) enters by the longer vertical path only.
python3 fast_tube.py compares it with line_profiles. Standalone check, not pipeline code. Pure ASCII.
"""
import math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src"))
import numpy as np
from scipy.interpolate import CubicSpline
from allen_diameter.model import geometry, line_fast, ray_world

N_R, N_A = 7, 20                                            # the quadrature of the disc: radial Gauss points, equal angles


class Tube1D:
    def __init__(self, cfg, n_rho=8, n_psi=16):
        x, w = np.polynomial.legendre.leggauss(N_R)
        rho, wr = 0.5 * (x + 1), 0.5 * w
        ang = 2 * np.pi * (np.arange(N_A) + 0.5) / N_A
        R, A = np.meshgrid(rho, ang, indexing="ij")
        self.x, self.y = (R * np.cos(A)).ravel(), (R * np.sin(A)).ravel()
        self.w = (np.repeat(wr * rho, N_A) * 2 * np.pi / N_A)          # sums to pi
        S, W = ray_world.directions(n_rho, n_psi, cfg.renderer.ray_na, cfg.renderer.ray_n_oil)
        tube = geometry.Tube(c=(0.0, 0.0, 0.0), r=0.5, phi=0.0, theta=0.7, aspect=1.0, half_length=5.0, end_cut=cfg.renderer.end_cut)
        la = np.linspace(math.log(0.01), math.log(200.0), 45)
        q = 0.5 * (self.x[:, None] * np.asarray(tube.e_v)[None, :] + self.y[:, None] * np.array([0.0, 0.0, 1.0])[None, :])
        H = [line_fast._section_for(tube, math.exp(a), S, W, cfg.acquisition.light_direction, line_fast.SectionCache()).h(q) for a in la]
        self.h = CubicSpline(la, np.array(H), axis=0)                  # h at the points, against ln(mu d) at d = 1 um
        self.p2 = float(cfg.acquisition.res0_um) ** 2 / 4.0

    def dips(self, d, mu, v0, z, v, z_planes, variance, cos_phi=1.0):
        """(n_planes, n_v): 1 - tau; variance(delta um) -> the kernel's variance (um2) at a defocus."""
        r = 0.5 * d
        light = mu * self.h(math.log(mu * d / cos_phi)) * self.w * r * r / cos_phi
        s2 = variance(np.abs(z + r * self.y[None, :] / cos_phi - z_planes[:, None])) + self.p2        # (K, Q)
        u2 = (v[:, None] - v0 - r * self.x[None, :]) ** 2                                             # (V, Q)
        return np.einsum("kq,kvq->kv", light[None, :] / np.sqrt(2 * np.pi * s2), np.exp(-0.5 * u2[None, :, :] / s2[:, None, :]))


def growth_variance(knots, growth, s):
    """delta -> s^2 + G(delta), G the pipeline's spline of the growth (KER-SPLINE: not-a-knot through the mirrored knots, floored at 0, its tangent past the last knot)."""
    k, g = np.asarray(knots, float), np.r_[0.0, growth]
    sp = CubicSpline(np.r_[-k[:0:-1], k], np.r_[g[:0:-1], g], bc_type="not-a-knot")
    top, slope = float(sp(k[-1])), float(sp(k[-1], 1))

    def f(a):
        return s * s + np.maximum(np.where(a <= k[-1], sp(np.minimum(a, k[-1])), top + slope * (a - k[-1])), 0.0)
    return f


def compare():
    """Largest difference from the pipeline's renderer over seven planes and 53 samples, as a fraction of the background, for six tubes (tilt 7.3 deg)."""
    import dataclasses
    from allen_diameter.analysis import profiles
    from allen_diameter.config import default_config
    cfg = default_config()
    m, fast = cfg.measure, Tube1D(cfg)
    knots, growth, th, phi, o = (0.0, 0.28, 0.56, 0.84), (0.0195, 0.0854, 0.1970), -2.936, 0.1275, np.array([1057.58, 650.95])
    yh, eu, v, ks = np.array([-math.sin(th), math.cos(th)]), np.array([math.cos(th), math.sin(th)]), np.arange(-26, 27) * 0.1144, np.arange(154, 161)
    for d, mu, s, dz in ((0.533, 1.2, 0.22, 0.0), (0.835, 0.445, 0.08, 0.08), (0.30, 6.0, 0.28, -0.1), (0.45, 1.0, 0.08, 0.05), (1.2, 0.8, 0.22, 0.1), (2.0, 0.6, 0.15, 0.0)):
        rc = dataclasses.replace(cfg.renderer, kernel_family="gaussian_table_spline", kernel_table_delta_um=knots, sigma_r0_um=s, kernel_continuation="tangent",
                                 kernel_table_sigma_um=tuple([s] + [math.sqrt(s * s + g) for g in growth]))
        c = o + 0.03 * yh
        tube = geometry.Tube(c=(float(c[0]), float(c[1]), 43.83 + dz), r=0.5 * d, phi=phi, theta=th, aspect=1.0, half_length=5.0, end_cut=cfg.renderer.end_cut)
        a = 1.0 - line_fast.line_profiles(tube, mu, ks, o, yh, eu, v, profiles.n_along(m), m.profile_step_um, dataclasses.replace(cfg, renderer=rc))
        b = fast.dips(d, mu, 0.03, 43.83 + dz, v, ks * 0.28, growth_variance(knots, growth, s), math.cos(phi))
        print("d %.3f um, mu %.3f /um, blur %.2f um: largest difference %.4f of the background (deepest dip %.3f)" % (d, mu, s, np.abs(a - b).max(), a.max()))


if __name__ == "__main__":
    compare()
