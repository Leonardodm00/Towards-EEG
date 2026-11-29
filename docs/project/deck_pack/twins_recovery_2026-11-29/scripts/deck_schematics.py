"""Schematic figures of the twins' deck, written as SVG by hand (editable: text is text, shapes are paths)
and rendered to PNG with Chromium (Playwright) at 2x.

    fig01_twin_test      the twin test in five steps
    fig02_model          the cell model and its five settings
    fig15_thicker_twin   test 4: the twin's dendrites 1.5x thicker within 300 um of the soma

The neuron is a stylised pyramidal cell generated here (not a reconstruction): a soma, an apical trunk with
oblique branches and a tuft, and basal dendrites. Its path lengths are computed, so fig15 marks exactly
the parts within 300 um of path length from the soma, as the test does on the real reconstructions.

Usage:  python deck_schematics.py --out ../figures
"""
import argparse
from pathlib import Path

import numpy as np

import deck_style as S

C = S.PALETTE
W, H = 1600, 900
FONT = "Inter, 'Helvetica Neue', Arial, sans-serif"


# ----------------------------------------------------------------------------------------- the neuron
def _grow(x, y, ang, length, d0, d1, p, kind, rng, out, step=12.0, wiggle=0.05):
    n = max(2, int(round(length / step)))
    dl = length / n
    for i in range(n):
        ang += rng.normal(0.0, wiggle)
        x2, y2 = x + dl * np.cos(ang), y + dl * np.sin(ang)
        out.append(dict(x0=x, y0=y, x1=x2, y1=y2, d0=d0 + (d1 - d0) * i / n, d1=d0 + (d1 - d0) * (i + 1) / n,
                        p0=p, p1=p + dl, kind=kind))
        x, y, p = x2, y2, p + dl
    return x, y, ang, p


def _subtree(x, y, ang, length, d0, d1, p, kind, rng, out, depth):
    """A branch that bifurcates `depth` more times."""
    if depth == 0:
        _grow(x, y, ang, length, d0, d1, p, kind, rng, out)
        return
    f = rng.uniform(0.35, 0.55)
    xm, ym, am, pm = _grow(x, y, ang, f * length, d0, d0 + (d1 - d0) * f, p, kind, rng, out)
    dm = d0 + (d1 - d0) * f
    for s in (-1, 1):
        _subtree(xm, ym, am + s * rng.uniform(0.3, 0.55), (1 - f) * length * rng.uniform(0.8, 1.2), dm * 0.8, d1,
                 pm, kind, rng, out, depth - 1)


def neuron(seed=11):
    """Segments of a stylised L2/3 pyramidal neuron, in um, y up, soma centre at (0, 0)."""
    rng = np.random.default_rng(seed)
    out = []
    # apical trunk with obliques every ~65 um, then a tuft
    x, y, ang, p = 0.0, 14.0, np.pi / 2, 14.0
    side = 1
    for k in range(6):
        x, y, ang, p = _grow(x, y, ang + rng.normal(0, 0.03), 65.0, 3.0 - 0.25 * k, 2.75 - 0.25 * k, p, "apic",
                             rng, out, wiggle=0.03)
        _subtree(x, y, np.pi / 2 + side * rng.uniform(0.95, 1.2), rng.uniform(80, 130), 1.1, 0.5, p, "apic", rng,
                 out, depth=1 if k % 2 else 0)
        side = -side
    for a in (0.95, 1.3, 1.75, 2.15):
        _subtree(x, y, a + rng.normal(0, 0.05), rng.uniform(170, 240), 1.3, 0.5, p, "apic", rng, out, depth=1)
    # basal dendrites
    for a_deg in (-168, -135, -105, -75, -45, -12):
        a = np.deg2rad(a_deg) + rng.normal(0, 0.05)
        x0, y0 = 13 * np.cos(a), 6 * np.sin(a) - 2
        _subtree(x0, y0, a, rng.uniform(150, 215), 1.5, 0.5, 13.0, "basal", rng, out, depth=2)
    return out


def soma_path(cx, cy, s, scale=1.0):
    """A teardrop soma (apex up) centred at (cx, cy) in px, size s px."""
    k = s * scale
    return ("M {ax:.1f} {ay:.1f} C {c1x:.1f} {c1y:.1f} {c2x:.1f} {c2y:.1f} {bx:.1f} {by:.1f} "
            "C {c3x:.1f} {c3y:.1f} {c4x:.1f} {c4y:.1f} {ax:.1f} {ay:.1f} Z").format(
        ax=cx, ay=cy - 1.25 * k, c1x=cx + 0.35 * k, c1y=cy - 0.7 * k, c2x=cx + 1.1 * k, c2y=cy + 0.2 * k,
        bx=cx, by=cy + 0.75 * k, c3x=cx - 1.1 * k, c3y=cy + 0.2 * k, c4x=cx - 0.35 * k, c4y=cy - 0.7 * k)


def svg_neuron(segs, cx, cy, um_px, color, width_um_px=1.5, min_w=1.0, highlight=None, hi_color=None,
               hi_factor=1.0, soma_size=11.0):
    """SVG group of the neuron centred at (cx, cy) px. highlight(seg) -> True draws that segment in hi_color,
    hi_factor times thicker (the soma too when highlight is given)."""
    parts = ['<g stroke-linecap="round" fill="none">']
    for s in segs:
        hi = highlight is not None and highlight(s)
        d = 0.5 * (s["d0"] + s["d1"]) * (hi_factor if hi else 1.0)
        w = max(min_w, width_um_px * d)
        col = hi_color if hi else color
        parts.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="%.2f"/>'
                     % (cx + um_px * s["x0"], cy - um_px * s["y0"], cx + um_px * s["x1"], cy - um_px * s["y1"], col, w))
    parts.append("</g>")
    sc = hi_factor if highlight is not None else 1.0
    parts.append('<path d="%s" fill="%s"/>' % (soma_path(cx, cy, soma_size, sc), hi_color if highlight else color))
    return "\n".join(parts)


# ----------------------------------------------------------------------------------------- svg helpers
def text(x, y, s, size=18, color=None, weight=400, anchor="start", italic=False):
    color = color or C["ink"]
    st = ' font-style="italic"' if italic else ""
    return ('<text x="%.1f" y="%.1f" font-family="%s" font-size="%g" font-weight="%d" fill="%s" text-anchor="%s"%s>%s</text>'
            % (x, y, FONT, size, weight, color, anchor, st, s))


def lines(x, y, rows, size=17, color=None, weight=400, anchor="start", lh=1.32):
    return "\n".join(text(x, y + i * size * lh, r, size, color, weight, anchor) for i, r in enumerate(rows))


def card(x, y, w, h, fill="#ffffff", stroke=None, r=18):
    stroke = stroke or C["grid"]
    return '<rect x="%g" y="%g" width="%g" height="%g" rx="%g" fill="%s" stroke="%s" stroke-width="1.5"/>' % (
        x, y, w, h, r, fill, stroke)


def arrow(x0, y0, x1, y1, color=None, width=3.0):
    color = color or C["ink2"]
    ang = np.arctan2(y1 - y0, x1 - x0)
    a, b = ang + 2.6, ang - 2.6
    head = "%.1f,%.1f %.1f,%.1f %.1f,%.1f" % (x1, y1, x1 + 14 * np.cos(a), y1 + 14 * np.sin(a),
                                               x1 + 14 * np.cos(b), y1 + 14 * np.sin(b))
    return ('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="%g" stroke-linecap="round"/>'
            '<polygon points="%s" fill="%s"/>' % (x0, y0, x1 - 8 * np.cos(ang), y1 - 8 * np.sin(ang), color, width,
                                                  head, color))


def trace_path(x, y, w, h, sag=0.35, noise=0.0, seed=0, n=260):
    """A voltage-response icon: baseline, a step down with a sag, recovery, an overshoot back to rest."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    on, off = 0.15, 0.75
    v = np.zeros(n)
    m = (t >= on) & (t < off)
    tt = (t[m] - on) / (off - on)
    v[m] = -(1 - np.exp(-tt / 0.05)) * (1 - sag * (1 - np.exp(-tt / 0.18)) * (1 - np.exp(-tt / 0.03)))
    m2 = t >= off
    v_end = v[m][-1]
    tt2 = (t[m2] - off) / (1 - off)
    v[m2] = v_end * np.exp(-tt2 / 0.06) + 0.18 * sag * np.exp(-tt2 / 0.35) * (1 - np.exp(-tt2 / 0.05))
    v = v + noise * rng.standard_normal(n)
    pts = " ".join("%.1f,%.1f" % (x + w * ti, y - h * vi) for ti, vi in zip(t, v))
    return pts


def noise_path(x, y, w, amp, seed=0, n=140):
    """A noise squiggle icon: correlated random wiggle of about +-amp px around the line y."""
    rng = np.random.default_rng(seed)
    e = np.convolve(rng.standard_normal(n + 4), np.ones(3) / 3, mode="valid")[:n]
    e = amp * e / np.abs(e).max()
    return " ".join("%.1f,%.1f" % (x + w * i / (n - 1), y + ei) for i, ei in enumerate(e))


def polyline(pts, color, width=2.5, opacity=1.0, dash=None):
    ds = ' stroke-dasharray="%s"' % dash if dash else ""
    return ('<polyline points="%s" fill="none" stroke="%s" stroke-width="%g" stroke-linejoin="round" '
            'stroke-linecap="round" opacity="%g"%s/>' % (pts, color, width, opacity, ds))


def svg_doc(body, w=W, h=H):
    return ('<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d">\n'
            '<rect width="100%%" height="100%%" fill="#ffffff"/>\n%s\n</svg>\n' % (w, h, w, h, body))


SYM = {"Cm": "C<tspan baseline-shift='sub' font-size='70%'>m</tspan>",
       "Rm": "R<tspan baseline-shift='sub' font-size='70%'>m</tspan>",
       "Ra": "R<tspan baseline-shift='sub' font-size='70%'>a</tspan>",
       "gbar": "ḡ<tspan baseline-shift='sub' font-size='70%'>h</tspan>",
       "kappa_tau": "κ<tspan baseline-shift='sub' font-size='70%'>τ</tspan>",
       "dv_h": "Δv<tspan baseline-shift='sub' font-size='70%'>h</tspan>"}


# ----------------------------------------------------------------------------------------- figures
def fig01_twin_test():
    segs = neuron()
    b = []
    xs = [30, 342, 654, 966, 1278]
    cw, ch, cy = 292, 640, 60
    heads = ["1  A real cell", "2  Choose the truth", "3  Simulate the twin", "4  Fit it as if real",
             "5  Compare"]
    caps = [["its reconstructed shape,", "its resting voltage, its", "current steps and the", "noise of its recordings"],
            ["five settings drawn at", "random inside the", "physiological ranges:", "the known answer"],
            ["same model, same steps;", "noise with the real cell's", "statistics, sweep by", "sweep"],
            ["the same fit as for real", "cells; it never sees", "the true settings"],
            ["estimate ÷ true value", "for every setting"]]
    for i, x in enumerate(xs):
        b.append(card(x, cy, cw, ch, fill="#fbfbfb"))
        b.append(text(x + 22, cy + 46, heads[i], 22, C["ink"], 700))
        b.append(lines(x + 22, cy + ch - 110, caps[i], 17, C["ink2"]))
    # 1: real cell + noisy recording
    b.append(svg_neuron(segs, xs[0] + cw / 2, cy + 335, 0.4, C["ink2"], width_um_px=1.3, soma_size=9))
    b.append(polyline(trace_path(xs[0] + 40, cy + 455, 212, 40, noise=0.03, seed=1), C["ink2"], 1.6))
    # 2: the five settings
    names = ["Cm", "Rm", "Ra", "gbar", "kappa_tau"]
    for k, n in enumerate(names):
        yy = cy + 90 + k * 64
        b.append('<rect x="%g" y="%g" width="%g" height="48" rx="12" fill="%s"/>' % (xs[1] + 30, yy, cw - 60,
                                                                                    C["tw5_light"]))
        b.append(text(xs[1] + 52, yy + 32, SYM[n], 22, C["tw5_dark"], 600))
        dx = np.random.default_rng(k + 3).uniform(0.2, 0.85)
        b.append('<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="%s" stroke-width="4" stroke-linecap="round"/>' % (
            xs[1] + 118, yy + 24, xs[1] + cw - 52, yy + 24, "#ffffff"))
        b.append('<circle cx="%g" cy="%g" r="9" fill="%s"/>' % (xs[1] + 118 + dx * (cw - 170), yy + 24, C["tw5"]))
    # 3: twin = model neuron + clean response + noise
    b.append(svg_neuron(segs, xs[2] + cw / 2, cy + 300, 0.36, C["tw5"], width_um_px=1.3, soma_size=8))
    b.append(polyline(trace_path(xs[2] + 40, cy + 380, 212, 36), C["tw5"], 2.4))
    b.append(text(xs[2] + 146, cy + 432, "+ recording noise", 15, C["ink2"], 400, "middle"))
    b.append(polyline(noise_path(xs[2] + 40, cy + 470, 212, 9, seed=4), C["ink2"], 1.4))
    # 4: optimiser cartoon: contour ellipses, dots, three paths to the minimum
    ox, oy = xs[3] + cw / 2, cy + 280
    for r_ in (30, 62, 96, 130):
        b.append('<ellipse cx="%g" cy="%g" rx="%g" ry="%g" fill="none" stroke="%s" stroke-width="1.5" '
                 'transform="rotate(-28 %g %g)"/>' % (ox, oy, r_ * 1.0, r_ * 0.55, C["grid"], ox, oy))
    rng = np.random.default_rng(5)
    for _ in range(26):
        b.append('<circle cx="%.1f" cy="%.1f" r="4" fill="%s"/>' % (ox + rng.uniform(-125, 125), oy + rng.uniform(-110, 110),
                                                                   C["axis"]))
    for sx, sy in ((-80, -55), (70, 40), (20, -80)):
        b.append(polyline("%.1f,%.1f %.1f,%.1f %.1f,%.1f" % (ox + sx, oy + sy, ox + sx * 0.35, oy + sy * 0.3, ox + 2, oy + 1),
                          C["tw5"], 2.4))
        b.append('<circle cx="%g" cy="%g" r="6" fill="%s"/>' % (ox + sx, oy + sy, C["tw5"]))
    b.append('<circle cx="%g" cy="%g" r="9" fill="%s" stroke="#ffffff" stroke-width="2"/>' % (ox + 2, oy + 1, C["ink"]))
    # 5: compare: five dots around x1
    lx0, lx1, ly = xs[4] + 70, xs[4] + cw - 30, cy + 110
    b.append(text(xs[4] + 22, cy + 90, "estimate ÷ truth", 15, C["ink2"]))
    b.append('<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="%s" stroke-width="2"/>' % ((lx0 + lx1) / 2, ly, (lx0 + lx1) / 2,
                                                                                    ly + 330, C["ink2"]))
    b.append(text((lx0 + lx1) / 2, ly + 352, "×1", 15, C["ink2"], 400, "middle"))
    for k, (n, off) in enumerate(zip(names, (-6, 8, -10, 26, -18))):
        yy = ly + 30 + k * 64
        b.append(text(xs[4] + 22, yy + 8, SYM[n], 20, C["tw5_dark"], 600))
        b.append('<circle cx="%g" cy="%g" r="9" fill="%s"/>' % ((lx0 + lx1) / 2 + off, yy, C["tw5"]))
    for x in xs[:4]:
        gx, gy = x + cw + 10, cy + ch / 2
        b.append('<circle cx="%g" cy="%g" r="19" fill="%s"/>' % (gx, gy, C["ink2"]))
        b.append('<polyline points="%g,%g %g,%g %g,%g" fill="none" stroke="#ffffff" stroke-width="3.5" '
                 'stroke-linecap="round" stroke-linejoin="round"/>' % (gx - 4, gy - 8, gx + 5, gy, gx - 4, gy + 8))
    b.append(lines(800, cy + ch + 62, ["Repeated on ten twins, each built on a different real cell: human cortical "
                                       "layer-3 pyramidal neurons (Allen Cell Types Database)."], 19, C["ink"], 500,
                   "middle"))
    return svg_doc("\n".join(b))


def fig02_model():
    segs = neuron()
    b = []
    cx, cy = 360, 560
    b.append(svg_neuron(segs, cx, cy, 0.66, C["ink"], width_um_px=1.6, soma_size=13))
    # electrode
    b.append('<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="%s" stroke-width="5" stroke-linecap="round"/>' % (
        cx + 140, cy + 230, cx + 10, cy + 8, C["ink2"]))
    b.append(lines(cx + 150, cy + 250, ["electrode at the soma:", "injects the current steps,", "records the voltage"], 16,
                   C["ink2"]))
    def leader(x0, y0, x1, y1):
        return '<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="%s" stroke-width="1.2"/>' % (x0, y0, x1, y1, C["axis"])
    b.append(leader(cx + 165, cy - 335, cx + 12, cy - 290))
    b.append(lines(cx + 172, cy - 330, ["apical dendrite"], 17, C["ink2"]))
    b.append(leader(cx - 205, cy + 158, cx - 95, cy + 95))
    b.append(lines(cx - 330, cy + 165, ["basal dendrites"], 17, C["ink2"]))
    b.append(leader(cx - 105, cy - 181, cx - 60, cy - 215))
    b.append(lines(cx - 330, cy - 175, ["spines: extra membrane,", "counted as ×1.9 beyond", "60 µm from the soma"],
                   16, C["ink2"]))
    b.append(leader(cx - 150, cy - 40, cx - 12, cy - 4))
    b.append(lines(cx - 205, cy - 38, ["soma"], 17, C["ink2"]))
    # setting cards
    rows = [("Cm", "membrane capacitance", "how fast the voltage can change"),
            ("Rm", "membrane resistance", "how far the voltage moves for a given current"),
            ("Ra", "axial resistance", "how easily current flows along the dendrites"),
            ("gbar", "h-channel density", "how deep the sag is"),
            ("kappa_tau", "h-current time scale", "how fast the sag develops"),
            ("dv_h", "h-curve shift", "where on the voltage axis the h-channels open")]
    x0, y0, cw, chh = 830, 70, 730, 106
    for k, (n, name, what) in enumerate(rows):
        fixed = n == "dv_h"
        y = y0 + k * (chh + 22)
        b.append(card(x0, y, cw, chh, fill=C["band"] if fixed else C["tw5_light"], stroke="none", r=16))
        b.append(text(x0 + 28, y + 64, SYM[n], 36, C["ink2"] if fixed else C["tw5_dark"], 600))
        b.append(text(x0 + 150, y + 44, name, 22, C["ink"], 700))
        b.append(text(x0 + 150, y + 78, what, 18, C["ink"]))
        if fixed:
            b.append(text(x0 + cw - 24, y + 44, "fixed at 0 (published value)", 16, C["ink2"], 600, "end"))
        elif k < 3:
            b.append(text(x0 + cw - 24, y + 44, "passive membrane", 15, C["tw5_dark"], 600, "end"))
        else:
            b.append(text(x0 + cw - 24, y + 44, "h-current", 15, C["tw5_dark"], 600, "end"))
    return svg_doc("\n".join(b))


def fig15_thicker_twin():
    segs = neuron()
    near = lambda s: 0.5 * (s["p0"] + s["p1"]) <= 300.0
    b = []
    um = 0.62
    b.append(svg_neuron(segs, 400, 600, um, C["tw7_dark"], width_um_px=2.2, highlight=near, hi_color=C["tw7_dark"],
                        hi_factor=1.5, soma_size=10))
    for s in segs:
        if not near(s):
            pass
    b.append(svg_neuron([s for s in segs if not near(s)], 400, 600, um, C["ink2"], width_um_px=2.2, soma_size=0.01))
    b.append(svg_neuron(segs, 1200, 600, um, C["ink2"], width_um_px=2.2, soma_size=10))
    b.append(lines(400, 810, ["the twin's cell: soma and dendrites", "1.5× thicker within 300 µm of the soma"],
                   20, C["tw7_dark"], 600, "middle"))
    b.append(lines(1200, 810, ["the cell the fit is given:", "the original thickness everywhere"], 20, C["ink"], 600,
                   "middle"))
    b.append(arrow(640, 470, 960, 470, C["ink2"]))
    b.append(lines(800, 425, ["the twin's recordings are", "fitted using this shape"], 17, C["ink2"], 400, "middle"))
    # scale bar
    b.append('<line x1="%g" y1="%g" x2="%g" y2="%g" stroke="%s" stroke-width="4"/>' % (1460, 700, 1460 + 100 * um, 700,
                                                                                    C["ink"]))
    b.append(text(1460 + 50 * um, 730, "100 µm", 15, C["ink"], 400, "middle"))
    b.append(lines(60, 60, ["Schematic neuron, not a reconstruction: in the test the real cells' reconstructions are "
                            "thickened the same way."], 15, C["ink2"]))
    return svg_doc("\n".join(b))


def render_png(svg_path, png_path, w=W, h=H, scale=2):
    from playwright.sync_api import sync_playwright
    html = "<html><body style='margin:0'>%s</body></html>" % Path(svg_path).read_text(encoding="utf-8")
    with sync_playwright() as p:
        br = p.chromium.launch()
        pg = br.new_page(viewport={"width": w, "height": h}, device_scale_factor=scale)
        pg.set_content(html)
        pg.screenshot(path=str(png_path), clip={"x": 0, "y": 0, "width": w, "height": h})
        br.close()


FIGS = dict(fig01_twin_test=fig01_twin_test, fig02_model=fig02_model, fig15_thicker_twin=fig15_thicker_twin)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [n.strip() for n in a.only.split(",") if n.strip()] or list(FIGS)
    for n in names:
        svg = out / (n + ".svg")
        svg.write_text(FIGS[n](), encoding="utf-8")
        render_png(svg, out / (n + ".png"))
        print("wrote", n)


if __name__ == "__main__":
    main()
