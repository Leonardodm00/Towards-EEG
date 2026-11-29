"""Check that every number written in the brief's prose comes from data/key_numbers.json or from the short
list of fixed constants below (model constants, run settings, dates). Prints every number it cannot place;
exit code 1 if there is any.

Usage:  python check_brief.py --brief ../README.md --numbers ../data/key_numbers.json
"""
import argparse
import json
import re
import sys

# fixed constants that are not results: model, run settings, protocol, design, counts of things in the pack
CONSTANTS = {
    # model and kinetics (mod/Ih_human.mod), spine factor and its cutoff (SPEC 2.8 (a))
    "-90.87", "90.87", "8.05", "-49.85", "49.85", "1.9", "60",
    # run settings: twins, evaluations, starts, steps, cores, time steps, budget of D-267, tolerances
    "10", "200", "100", "3", "30", "24", "0.025", "0.1", "300", "5", "1.25", "1.5", "0.223", "0.405", "25", "50",
    "0.2231", "0.4055", "18", "2",
    # truth ranges and search boxes (fig19, SPEC 2.8 (e), 2.9 (d))
    "0.4", "40", "500", "150", "700", "-5", "+5", "-10", "+10", "1", "1000",
    # test 4 geometry: factor, path length, expected factors
    "2.25", "0.67", "4", "-4",
    # numbering and layout: sections, slides, figures, equations, colours, image sizes
    "0", "6", "7", "8", "9", "11", "12", "13", "14", "15", "16", "17", "19", "3200", "3:1", "600",
    # the illustration's steps and noise draws
    "-30", "-70", "-110", "-150",
    # e^0.45 as a factor; the two visibility thresholds used by deck_numbers.py to describe the twins
    "1.57", "0.15", "0.02",
}


def flatten(x, out):
    if isinstance(x, dict):
        for v in x.values():
            flatten(v, out)
    elif isinstance(x, (list, tuple)):
        for v in x:
            flatten(v, out)
    elif isinstance(x, bool):
        pass
    elif isinstance(x, (int, float)):
        out.append(float(x))
    return out


def forms(v):
    s = set()
    for d in (0, 1, 2, 3, 4):
        t = ("%." + str(d) + "f") % v
        s.add(t)
        s.add(t.rstrip("0").rstrip(".") if "." in t else t)
    s.add("%g" % v)
    if abs(v) < 1:
        s.add("%g" % (100 * v))
    return {x.replace("-", "-") for x in s} | {("-" + x) if not x.startswith("-") else x[1:] for x in s}


def prose(text):
    text = text.split("\n## 12. Sources")[0]                   # bibliographic numbers are not results
    text = re.sub(r"```.*?```", " ", text, flags=re.S)           # code blocks
    text = re.sub(r"^#+ \d+(?:\.\d+)?", " ", text, flags=re.M)     # section headings
    text = re.sub(r"\|\s*\d\.\d\s*\|", "| |", text)               # table cells holding a section number
    text = re.sub(r"(?:sections?|SPEC)\s+\d+(?:\.\d+)?(?:,\s*\d+(?:\.\d+)?)*", " ", text)
    text = re.sub(r"`[^`]*`", " ", text)                         # inline code: file names, run names, commits
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", text)            # images
    text = re.sub(r"\bD-\d+\b|\bfig\d+\b|\bE\d\b|\btw\d\b", " ", text)
    text = re.sub(r"\b20\d\d-\d\d-\d\d\b|\b20\d\d\b", " ", text)  # dates and years
    text = re.sub(r"twins? (\d\d)( and (\d\d))?", " ", text)     # twin labels
    text = re.sub(r"\b\d\d\b(?= and \d\d)| and \d\d\b", " ", text)
    text = re.sub(r"\(twin \d\d\)", " ", text)
    text = re.sub(r"\b0[0-9]\b", " ", text)                      # two-digit twin ids such as 03, 06
    text = text.replace("−", "-").replace("×", " ")
    return text


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--brief", required=True)
    ap.add_argument("--numbers", required=True)
    a = ap.parse_args(argv)
    N = json.load(open(a.numbers))
    allowed = set(CONSTANTS)
    for v in flatten(N, []):
        allowed |= forms(v)
    txt = prose(open(a.brief, encoding="utf-8").read())
    found = re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?::\d)?", txt)
    bad = sorted({f for f in found if f not in allowed and f.lstrip("-") not in allowed}, key=lambda s: float(s.split(":")[0]))
    print("numbers in the prose: %d; distinct: %d; not placed: %d" % (len(found), len(set(found)), len(bad)))
    for b in bad:
        i = txt.find(b)
        print("  %-8s ...%s..." % (b, txt[max(0, i - 60):i + 40].replace("\n", " ")))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
