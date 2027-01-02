"""Is the picked plane k* really the sharpest one? (the user's question, 2027-01-02)

    python3 sharpest_plane.py SURVEY NODES.csv      (SURVEY: <id>/calibration/scans_<id>.json)

k* is the plane, within 3 planes of the traced depth, whose profile has the steepest edges (focus_rule "gradient_energy", SPEC Block 5). Two other
signs of focus are read from the scans: the plane with the least width (the SD of the Gaussian fitted to the core) and the one with the deepest dip.
The focus can also lie between two planes (0.28 um apart): it is read from a parabola through the squared width in the narrowest plane and its two
neighbours, and so is the width there. Near nodes: 3 planes each side of k*. Far nodes: 16 each side, the dip's depth only (their widths near focus are often too few samples to fit).
Then the blur in focus that makes Allen's diameter right, with the width taken in k*, in the narrowest plane instead, and on subsets of the nodes.
Standalone check, not pipeline code. Pure ASCII.
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "src"))
import numpy as np
from allen_diameter.loading import step2_io

PER_D, HELD = 0.362, 0.080                                  # a twin's width in focus over its diameter (focus_width.py); um
survey, listed = sys.argv[1], step2_io.read_chosen_nodes(sys.argv[2])


def numbers(v):
    return np.array([np.nan if x is None else x for x in v], float)


rows = []
for s in sorted(os.listdir(survey)):
    with open(os.path.join(survey, s, "calibration", "scans_%s.json" % s)) as f:
        d = json.load(f)
    diameter = {int(n["node_id"]): float(n["allen_diameter_um"]) for n in d["meta"]["nodes"]}
    for c in d["scans"]:
        n = int(c["node_id"])
        rows.append(dict(key=(int(s), n), set=c["set"], off=np.array(c["ks"]) - int(c["k_star"]), w=np.sqrt(numbers(c["omega_um2"])), dip=numbers(c["depth_gl"]),
                         d=diameter[n], listed=n in listed.get(int(s), ())))


def where(o):
    return "k* in %.0f %%, within one plane of it in %.0f %%, two or more away in %.0f %%" % (100 * np.mean(o == 0), 100 * np.mean(abs(o) <= 1), 100 * np.mean(abs(o) >= 2))


def between(r):
    """(offset of the focus from k* in planes, width there in um); NaN where the narrowest plane is the scan's last one or a neighbour has no width."""
    i = int(np.nanargmin(r["w"]))
    if i in (0, len(r["w"]) - 1) or not np.isfinite(r["w"][i - 1:i + 2]).all():
        return np.nan, np.nan
    lo, mid, hi = r["w"][i - 1:i + 2] ** 2
    a, b = 0.5 * (lo + hi) - mid, 0.5 * (hi - lo)
    return (r["off"][i] - b / (2 * a), np.sqrt(max(mid - b * b / (4 * a), 0.0))) if a > 0 else (float(r["off"][i]), np.sqrt(mid))


def near(rs, name):
    rs = [r for r in rs if np.isfinite(r["w"][abs(r["off"]) <= 1]).all()]
    narrow, deep = (np.array([r["off"][g(r[k])] for r in rs]) for g, k in ((np.nanargmin, "w"), (np.nanargmax, "dip")))
    d, w0, least = (np.array([h(r) for r in rs]) for h in (lambda r: r["d"], lambda r: r["w"][r["off"] == 0][0], lambda r: np.nanmin(r["w"])))

    def need(w, m):
        x = np.sqrt(np.maximum(w[m] ** 2 - (PER_D * d[m]) ** 2 + HELD ** 2, 0.0))
        return "%.3f um (median; above 0.080 in %.0f %%, %d nodes)" % (np.median(x), 100 * np.mean(x > HELD), m.sum()) if m.any() else "-"
    every, agree, apart = np.ones(len(rs), bool), (narrow == 0) & (deep == 0), (abs(narrow) >= 2) | (abs(deep) >= 2)
    print("%s, %d nodes\n  narrowest plane: %s\n  deepest dip:     %s\n  blur needed in focus: in k* %s; in the narrowest plane instead %s\n    nodes where the three signs agree %s; where one is two or more planes away %s" % (
        name, len(rs), where(narrow), where(deep), need(w0, every), need(least, every), need(w0, agree), need(w0, apart)))
    at, w = np.array([between(r) for r in rs]).T
    ok = np.isfinite(at)
    print("  focus read between the planes, %d nodes: %.2f um from k* (median; 95 %% within %.2f um); blur needed there %s" % (
        ok.sum(), 0.28 * np.median(abs(at[ok])), 0.28 * np.percentile(abs(at[ok]), 95), need(w, ok)))


def far(rs, name):
    rs = [r for r in rs if np.isfinite(r["dip"][abs(r["off"]) <= 1]).all()]
    print("%s, %d nodes\n  deepest dip of up to 33 planes: %s" % (name, len(rs), where(np.array([r["off"][np.nanargmax(r["dip"])] for r in rs]))))


for kind, show in (("near", near), ("far", far)):
    show([r for r in rows if r["set"] == kind], kind + " candidates")
    show([r for r in rows if r["set"] == kind and r["listed"]], kind + " nodes of the list")

r = next(r for r in rows if r["key"] == (571624532, 19937))
print("node 19937 of cell 571624532\n  planes from k*: %s\n  width (um):     %s\n  dip (gl):       %s\n  focus read between the planes: %+.2f um from k*, width there %.3f um (its twin in focus %.3f um)" % (
    "  ".join("%+d" % o for o in r["off"]), "  ".join("%.3f" % x for x in r["w"]), "  ".join("%.1f" % x for x in r["dip"]), 0.28 * between(r)[0], between(r)[1], PER_D * r["d"]))
