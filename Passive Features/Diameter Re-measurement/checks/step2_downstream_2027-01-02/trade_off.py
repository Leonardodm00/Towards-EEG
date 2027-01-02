"""Why does a fit of diameter, absorption and blur work for thick dendrites and not for thin ones? (the user's question, 2027-01-02, 14:56)

    shape                                   simulated, no noise, by size: how far the dip in focus is from a plain Gaussian, and how well a dendrite of a WRONG
                                            diameter (1.3 times the true one, or the true one over 1.3) imitates the seven planes once absorption, blur, position and
                                            depth are refitted to them
    tell                                    simulated, no noise, by size: the most that ANY reader of one node's seven planes -- a fit, a network, a person -- can do
                                            in telling a dendrite from one 1.2 or 1.3 times thicker or thinner, if the noise is independent from sample to sample
    both SURVEY NODES.csv CURVES.json MU    the simulation of hidden_diameter.py separate (same draws, same fits), the fitted absorption reported beside the diameter,
                                            and how the two move together
Forward model and fit: fast_tube.Tube1D, hidden_diameter.fit. Standalone check, not pipeline code. Pure ASCII.
"""
import json, math, multiprocessing as mp, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hidden_diameter as H                                 # sets one thread a process before numpy loads
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr, theilslopes
import fast_tube as F
from allen_diameter.config import default_config
from allen_diameter.loading import step2_io

BLUR = 0.225                                                # um: the median blur in focus of the sheet's near nodes
BACKGROUND = 169.0                                          # grey levels: the median background of the same nodes
NOISE = 3.4                                                 # grey levels: the median weighted RMS residual of their fits (printed by `both`)
WRONG = 1.3                                                 # factor on the diameter
MUS = (0.8, 0.3)                                            # 1/um, as in panel c
SIZES = (0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.6, 2.0)            # um
SHOWN = (0.5, 0.8, 1.0, 1.2, 1.6)                           # the sizes fitted in `both`


def weights(v, d):
    """The samples' weights of hidden_diameter.separate."""
    return np.sqrt(np.exp(-np.abs(v) / (1.25 * math.hypot(0.866 * d, 2.355 * 0.22))))


def gaussian(v, y):
    """Least-squares Gaussian through a dip: (area, centre, SD) and its curve."""
    f = lambda q: q[0] * np.exp(-0.5 * ((v - q[1]) / q[2]) ** 2) / (q[2] * math.sqrt(2 * math.pi))
    q = least_squares(lambda q: f(q) - y, [y.sum() * (v[1] - v[0]), 0.0, 0.3], x_scale=[0.1, 0.1, 0.1]).x
    return q, f(q)


def shape():
    M = F.Tube1D(default_config())
    v, zk, zc = np.arange(-40, 41) * 0.1144, np.arange(-3, 4) * H.DZ, 0.0
    B = np.full(7, BACKGROUND)
    dips = lambda d, mu, v0, z, s: M.dips(d, mu, v0, z, v, zk, F.growth_variance(H.KNOTS, H.GROWTH, s))
    print("true blur in focus %.3f um (full width at half height %.2f um), background %.0f gl, noise of the real fits %.1f gl" % (BLUR, 2.355 * BLUR, BACKGROUND, NOISE))
    faint = dips(0.5, 0.01, 0.0, zc, BLUR)[3].sum() * (v[1] - v[0]) / (0.01 * 0.5 ** 2)
    print("light removed for faint absorption (mu d = 0.005): a = %.3f mu d^2, %.2f times the pi / 4 of light that goes straight up (the condenser's oblique rays cross more of the tube)" % (faint, faint / (math.pi / 4)))
    for mu in MUS:
        print("\nabsorption %.1f /um" % mu)
        print("  d um | dip in focus, gl | area a um, a / (mu pi d^2 / 4) | largest difference from a Gaussian, gl (%% of the dip) | imitation by %.1f d: absorption, blur, largest and weighted RMS difference gl | by d / %.1f: the same" % (WRONG, WRONG))
        for d in SIZES:
            W, sw = B[:, None] * dips(d, mu, 0.0, zc, BLUR), weights(v, d)
            _, g = gaussian(v, W[3] / BACKGROUND)
            off, text = np.abs(W[3] - BACKGROUND * g).max(), []
            for c in (WRONG, 1 / WRONG):
                # ln mu, v0, z, blur refitted with the diameter held at c d; the weights of the fit
                f = lambda y: (sw * (W - B[:, None] * dips(c * d, math.exp(y[0]), y[1], y[2], y[3]))).ravel()
                y = min((least_squares(f, [math.log(mu / c ** 2), 0.0, zc, s], bounds=([-4, -0.6, -0.6, 0.03], [4, 0.6, 0.6, 0.5]), x_scale=[1, 0.1, 0.1, 0.1]) for s in (0.10, 0.20, 0.30)),
                        key=lambda q: q.cost).x
                D = W - B[:, None] * dips(c * d, math.exp(y[0]), y[1], y[2], y[3])
                text.append("%.2f of the true one, %.3f um, %5.2f, %5.2f" % (math.exp(y[0]) / mu, y[3], np.abs(D).max(), math.sqrt(np.sum((sw * D) ** 2) / np.sum(sw ** 2) / 7)))
            a = W[3].sum() * (v[1] - v[0]) / BACKGROUND
            print("  %.1f  | %5.1f | %.3f, %.2f | %5.2f (%4.1f %%) | %s | %s" % (d, W[3].max(), a, a / (mu * math.pi * d * d / 4), off, 100 * off / W[3].max(), *text))


def tell():
    """Two dendrites of different diameter, each with whatever absorption, blur, position and depth suits it. Their images differ least by D (grey levels; the
    root of the summed squares over the 7 x 53 samples of a node, the alternative's other four unknowns refitted without weights). With independent Gaussian noise
    of SD NOISE a sample, no test tells the two apart better than the likelihood ratio: d' = D / NOISE, and of two equally likely dendrites the right one is named
    with probability Phi(d' / 2) at best (0.5 is a coin). A method can do better only with something beyond these images: a prior, or more of the stack."""
    from scipy.stats import norm
    M = F.Tube1D(default_config())
    v, zk, zc = np.arange(-26, 27) * 0.1144, np.arange(-3, 4) * H.DZ, 0.0     # the 53 samples within 3 um that the fits read
    B = np.full(7, BACKGROUND)
    dips = lambda d, mu, v0, z, s: M.dips(d, mu, v0, z, v, zk, F.growth_variance(H.KNOTS, H.GROWTH, s))
    factors = (1.2, 1 / 1.2, WRONG, 1 / WRONG)
    print("true blur in focus %.3f um, background %.0f gl, independent noise of %.1f gl a sample, 7 planes x %d samples" % (BLUR, BACKGROUND, NOISE, len(v)))
    for mu in MUS:
        print("\nabsorption %.1f /um" % mu)
        print("  d um | against a dendrite x 1.2, / 1.2, x 1.3, / 1.3: d' (best share of right calls)")
        for d in SIZES:
            W, text = B[:, None] * dips(d, mu, 0.0, zc, BLUR), []
            for c in factors:
                f = lambda y: (W - B[:, None] * dips(c * d, math.exp(y[0]), y[1], y[2], y[3])).ravel()
                cost = min(least_squares(f, [math.log(mu / c ** 2), 0.0, zc, s], bounds=([-4, -0.6, -0.6, 0.03], [4, 0.6, 0.6, 0.5]), x_scale=[1, 0.1, 0.1, 0.1]).cost for s in (0.10, 0.20, 0.30))
                dp = math.sqrt(2 * cost) / NOISE
                text.append("%5.1f (%3.0f %%)" % (dp, 100 * norm.cdf(dp / 2)))
            print("  %.1f  | %s" % (d, " | ".join(text)), flush=True)


def _free(job):
    """hidden_diameter._free, the absorption returned too."""
    d, data = job
    vc, zc, best = data[6], data[7], None
    for s in (0.12, 0.22, 0.32):
        f = H.fit(data, np.array([math.log(d), math.log(0.8), vc, zc, s]), None, free=True)
        best = f if best is None or f[1] < best[1] else best
    return math.exp(best[0][0]), math.exp(best[0][1]), best[0][4]


def both(survey, csv, path, mu, workers=1):
    mu = float(mu)
    jobs = [j for j in H.read(survey, step2_io.read_chosen_nodes(csv)) if j[0]["listed"] and j[0]["set"] == "near"]
    with open(path) as f:
        q = json.load(f)
    x, got = np.array(q["blurs"]), {(r["cell"], r["node"]): r for r in q["nodes"]}
    H.MODEL, real, rms = F.Tube1D(jobs[0][2][0]), [], []
    for rec, data, _ in jobs:
        s, m = H.own_blur(got[(rec["cell"], rec["node"])], x)
        if np.isfinite(s):
            v, zk, W, B, sw, cphi, vc, zc = data
            y = H.fit(data, np.array([math.log(rec["allen_um"]), math.log(m), vc, zc]), s)
            p = y[0]
            real.append((data, s, W - B[:, None] * H.MODEL.dips(math.exp(p[0]), math.exp(p[1]), p[2], p[3], v, zk, F.growth_variance(H.KNOTS, H.GROWTH, s), cphi)))
            rms.append(y[1])
    rng = np.random.default_rng(7)
    print("%d copies a size, absorption %.1f /um; the residuals used as noise: weighted RMS %.1f gl (median node), 16 to 84 %% %.1f to %.1f; backgrounds %.0f gl (median)" % (
        4 * len(real), mu, np.median(rms), *np.percentile(rms, [16, 84]), np.median([np.median(r[0][3]) for r in real])), flush=True)
    with mp.get_context("fork").Pool(workers) as pool:
        for d in SIZES:
            todo, true = [], []
            for data, s, _ in real * 4:
                v, zk, W, B, sw, cphi, vc, zc = data
                e = real[rng.integers(len(real))][2][:, ::rng.choice([-1, 1])]
                todo.append((d, (v, zk, B[:, None] * H.MODEL.dips(d, mu, 0.0, zc, v, zk, F.growth_variance(H.KNOTS, H.GROWTH, s), cphi) + e, B, weights(v, d), cphi, 0.0, zc)))
                true.append(s)
            if d not in SHOWN:                              # drawn all the same, so that the draws are those of `separate`
                continue
            r = np.array(pool.map(_free, todo, chunksize=4))
            t, m, b = r[:, 0] / d, r[:, 1] / mu, r[:, 2] - np.array(true)
            close = np.abs(np.log(t)) < math.log(WRONG)     # the trade near the true diameter, outliers aside
            line = theilslopes(np.log(m[close]), np.log(t[close]))[0]
            print("  d %.1f um: d fitted / true %.2f, 16 to 84 %% %.2f to %.2f, within 20 %%: %3.0f %% | absorption fitted / true %.2f, 16 to 84 %% %.2f to %.2f, within 20 %%: %3.0f %% | absorption ~ d^%.1f (the %.0f %% within a factor %.1f of the true d), rank r %.2f | rank r of d with the blur's error %.2f"
                  " | absorption x d^2 fitted / true %.2f, 16 to 84 %% %.2f to %.2f, within 20 %%: %3.0f %%" % (
                d, np.median(t), *np.percentile(t, [16, 84]), 100 * np.mean(abs(t - 1) <= 0.2), np.median(m), *np.percentile(m, [16, 84]), 100 * np.mean(abs(m - 1) <= 0.2),
                line, 100 * close.mean(), WRONG, spearmanr(t, m)[0], spearmanr(t, b)[0], np.median(m * t * t), *np.percentile(m * t * t, [16, 84]), 100 * np.mean(abs(m * t * t - 1) <= 0.2)), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["shape"]:
        shape()
    elif a == ["tell"]:
        tell()
    elif len(a) == 5 and a[0] == "both":
        both(*a[1:])
    else:
        raise SystemExit(__doc__)
