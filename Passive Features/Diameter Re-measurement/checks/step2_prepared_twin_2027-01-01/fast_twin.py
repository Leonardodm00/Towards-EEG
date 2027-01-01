"""Prototype: a twin prepared once, then rendered cheaply for any trial table and axis depth. Same model as
render.render_transmittance (hybrid absorption, one Gaussian blur per slab and plane); what does not depend on the
trial -- each slab's absorbed light and its Fourier transform -- is computed once. A trial only weighs the transforms
by the blurs' Gaussians, where these exceed TOL, and sums them. Standalone check, not pipeline code."""
import math
import numpy as np
from scipy import fft as sfft
from allen_diameter.model import geometry, render, ray_world
from allen_diameter.model.kernel import sigma_r
from allen_diameter.analysis import calibration_scene, step2_render as R

TOL, SPLIT, S_MIN = 1e-8, 0.5, 0.06                # Gaussian cut; um: narrow/wide blur split, smallest blur allowed
FC = lambda s: math.sqrt(-math.log(TOL) / (2.0 * math.pi ** 2)) / s                       # cut-off frequency (1/um)

class Prepared:
    def __init__(self, twin, cfg, s2, half_um, s_max):   # s_max: the largest blur a trial may ask for (um)
        acq, r = cfg.acquisition, R.trial_renderer(cfg.renderer, 0.08, (0.15, 0.39, 0.56), 0.79, s2, "far")
        self.p, self.dz = float(acq.res0_um), float(acq.dz_um)
        left, top, w, hgt = calibration_scene.patch_bounds(twin.cx_um, twin.cy_um, half_um, self.p)
        tube = R.twin_tube(twin, 0.0, cfg, s2)                                            # axis at depth 0
        f = render.fine_factor(tube.d, r, self.p)
        g, inner = render.block_fine_grid(left, top, w, hgt, self.p, f, int(math.ceil(r.pad_um / self.p)))
        X, Y = g.mesh(); z_lo, z_hi, ins = geometry.column_interval(X, Y, tube)
        self.zeta = geometry.slab_centres(float(z_lo[ins].min()), float(z_hi[ins].max()), float(r.dzeta_um))
        S, W = ray_world.directions(r.ray_n_rho, r.ray_n_psi, r.ray_na, r.ray_n_oil)
        self.left, self.top, self.h = left, top, g.h
        y = g.ys[inner[0]].reshape(-1, f).mean(1); x = g.xs[inner[1]].reshape(-1, f).mean(1)   # pixel centres (um)
        box = lambda q: np.sinc(q * f * g.h) / np.sinc(q * g.h)                            # mean over f samples of a pixel
        # narrow set: FFT on the padded grid, rows -M..M, columns 0..M of it kept
        pad = int(math.ceil(6.0 * SPLIT / g.h)); sh = [sfft.next_fast_len(n + pad, real=True) for n in (g.ny, g.nx)]
        M = [min(int(FC(S_MIN) * n * g.h) + 1, n // 2 - 1) for n in sh]
        self.fy, self.fx = np.arange(-M[0], M[0] + 1) / (sh[0] * g.h), np.arange(0, M[1] + 1) / (sh[1] * g.h)
        rows = np.arange(-M[0], M[0] + 1) % sh[0]
        two = np.where(self.fx == 0, 1.0, 2.0)
        self.Ey = np.exp(2j * np.pi * (y - g.y0)[:, None] * self.fy) * box(self.fy) / sh[0]
        self.Ex = (np.exp(2j * np.pi * (x - g.x0)[:, None] * self.fx) * (box(self.fx) * two) / sh[1]).T
        # wide set: the transform at a few low frequencies, on a length padded by 6 S_MAX
        self.s_max = S_MAX = float(s_max)
        Ly, Lx = g.ny * g.h + 6 * S_MAX, g.nx * g.h + 6 * S_MAX
        my, mx = int(FC(SPLIT) * Ly) + 1, int(FC(SPLIT) * Lx) + 1
        self.gy, self.gx = np.arange(-my, my + 1) / Ly, np.arange(0, mx + 1) / Lx
        two = np.where(self.gx == 0, 1.0, 2.0)
        self.Fy = np.exp(2j * np.pi * (y - g.y0)[:, None] * self.gy) * box(self.gy) * g.h / Ly
        self.Fx = (np.exp(2j * np.pi * (x - g.x0)[:, None] * self.gx) * (box(self.gx) * two) * g.h / Lx).T
        ty, tx = np.exp(-2j * np.pi * self.gy[:, None] * (g.ys - g.y0)), np.exp(-2j * np.pi * (g.xs - g.x0)[:, None] * self.gx)
        self.near_hat, self.far_hat = [], []; work = np.zeros((g.ny, g.nx))
        for j, rs, cs, dA in render._slabs(z_lo, z_hi, ins, self.zeta, float(r.dzeta_um), float(twin.mu_per_um),
                                           acq.light_direction, "hybrid", hybrid=(tube, g.xs, g.ys, S, W)):
            work[rs, cs] = dA
            self.near_hat.append((j, sfft.rfft2(work, s=sh)[rows][:, :self.fx.size].astype(np.complex64)))
            work[rs, cs] = 0.0
            self.far_hat.append((j, (ty[:, rs] @ (dA @ tx[cs])).astype(np.complex64)))
    def bytes(self):
        return sum(a.nbytes for _, a in self.near_hat) + sum(a.nbytes for _, a in self.far_hat)
    @staticmethod
    def _sum(hats, sig, use, fy, fx):
        acc = np.zeros((fy.size, fx.size), complex); m = (fy.size - 1) // 2
        for (j, H) in hats:
            if use[j]:
                fc = FC(sig[j]); a = min(int(fc / fx[1]) + 1, fx.size) ; b = min(int(fc / (fy[-1] / m)) + 1, m)
                q = -2.0 * math.pi ** 2 * sig[j] ** 2; r = slice(m - b, m + b + 1)
                acc[r, :a] += H[r, :a] * (np.exp(q * fy[r] ** 2)[:, None] * np.exp(q * fx[:a] ** 2)[None, :])
        return acc
    def render(self, rcfg_trial, z_ax, ks):
        out = []
        for k in np.asarray(ks):
            sig = sigma_r(self.zeta + float(z_ax) - k * self.dz, rcfg_trial); nr = sig <= SPLIT
            assert sig.min() >= S_MIN and sig.max() <= self.s_max, (sig.min(), sig.max())
            img = 0.0
            if nr.any():
                img = img + (self.Ey @ self._sum(self.near_hat, sig, nr, self.fy, self.fx) @ self.Ex).real
            if (~nr).any():
                img = img + (self.Fy @ self._sum(self.far_hat, sig, ~nr, self.gy, self.gx) @ self.Fx).real
            out.append(1.0 - img)
        return np.stack(out)
