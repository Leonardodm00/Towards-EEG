"""Smoke test for the identification codes -- Block 64 in specs/SPEC.md (allen_diameter/codes.py,
scripts/check_codes.py; D-293).

Checks, from the strongest oracle to the weakest
    test_known_answer   the regions of a small file written here: keys, revisions, symbols, nesting; the fingerprint
                        against SHA-256 of the token list written out by hand
    test_reference      the register of the repository agrees with its source (the check itself), and every code it holds
                        has an entry "Identification codes" in SPEC.md
    test_convergence    SKIP: not a discretisation
    test_invariants     what must not change a fingerprint (comments, docstrings, blank lines, re-wrapped lines, a deeper
                        nesting, a move to another function) and what must (an operator, a constant, a name, a statement
                        moved into the loop above it, a removed line); a change inside a nested region changes the inner
                        fingerprint only, its removal the outer one too
    test_contract       every failure the rules name is reported, on a copy of a small repository: a region changed and
                        its code did not; a code missing from the register, and from the source; a code used twice; a
                        revision skipped, and lowered; a retired code used again; a marker never closed, crossed, or
                        malformed; begin() refuses to run then, and otherwise writes codes_<digest>.json once
    test_write          check_codes.py --write: a raised, a new, a rewritten and a retired code written into the small register,
                        after which the check finds nothing; rows that do not fit the source or the register are refused
    test_entry_points   every script with a main() stops before anything else when the code does not agree with the
                        register, and records the codes beside its results; shown on a copy of the package: one script
                        runs and writes the record, and refuses after one line is added to one region
    test_no_trace       the record makes no folder (the change audit's F1 and F3): beside() on a folder that is not there;
                        four commands that are refused, or whose output folder is missing, fail as before the codes and
                        leave nothing
    test_determinism    two scans give the same digest; the digest changes with one code; every other Python version
                        found here gives the repository's digest (Colab's Python need not be this one)
    test_edge_cases     f-strings, strings holding "# [[", decorators, regions inside a bracket, shell scripts, non-ASCII

Run (from the package root)
    python3 tests/smoke/test_smoke_codes.py
        Prints the environment and a PASS / FAIL / ERROR / TODO / SKIP table,
        then the full message of every failure. Exit code 1 if any check
        failed, errored or is still TODO.
    python3 -m pytest tests/smoke/test_smoke_codes.py -q
        The same checks through pytest.

Keep this file pure ASCII.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import unittest
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))
from allen_diameter import codes  # noqa: E402

SEED = 0                          # nothing random here
REPORT_PACKAGES = ()
_SAVED_ARTIFACTS = []

SMALL = '''"""A module."""
import math

# [[AAA-CONST-01]] the constant
K = 2.0  # a comment
# [[/AAA-CONST]]


# [[AAA-OUTER-03]] a function with an equation inside
def f(x, n):
    """Doc."""
    total = 0.0
    for i in range(n):
        # [[AAA-INNER-02]] one term
        t = K * x ** i
        # [[/AAA-INNER]]
        total += t
    return total
# [[/AAA-OUTER]]


class C:
    # [[BB-METH-01]] a method
    @property
    def g(self):
        return math.pi
    # [[/BB-METH]]
'''


def one(text, key, file="m.py"):
    regions, bad = codes.scan_text(text, file)
    assert not bad, bad
    return {r.key: r for r in regions}[key]


def fp(text, key="AAA-XX"):
    return one(text, key).fingerprint


def wrap(body, key="AAA-XX"):
    return "# [[%s-01]] x\n%s\n# [[/%s]]\n" % (key, body, key)


def sha(parts):
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------- checks ---

def test_known_answer():
    regions, bad = codes.scan_text(SMALL, "m.py")
    assert not bad, bad
    got = [(r.code, r.symbol, r.names) for r in regions]
    assert got == [("AAA-CONST-01", "(module)", "the constant"), ("AAA-OUTER-03", "f", "a function with an equation inside"),
                   ("AAA-INNER-02", "f", "one term"), ("BB-METH-01", "C.g", "a method")], got
    by = {r.key: r for r in regions}
    assert by["AAA-CONST"].fingerprint == sha(["\n0", "K", "=", "2.0"])
    assert by["AAA-INNER"].fingerprint == sha(["\n0", "t", "=", "K", "*", "x", "**", "i"])
    assert by["AAA-OUTER"].fingerprint == sha(
        ["\n0", "def", "f", "(", "x", ",", "n", ")", ":", "\n1", "total", "=", "0.0",
         "\n1", "for", "i", "in", "range", "(", "n", ")", ":", "<AAA-INNER>", "\n2", "total", "+=", "t",
         "\n1", "return", "total"])
    assert by["AAA-OUTER"].where == "`m.py`, `f`"


def test_reference():
    bad = codes.check()
    assert not bad, "\n".join(bad[:10])
    root = codes.repository_root()
    with open(os.path.join(root, codes.REGISTER), encoding="utf-8") as f:
        reg = codes.read_register(f.read())
    with open(os.path.join(root, "specs", "SPEC.md"), encoding="utf-8") as f:
        spec = f.read()
    named = set(re.findall(r"`([A-Z0-9]{2,4}-[A-Z0-9]{2,10})`", "\n".join(l for l in spec.splitlines())))
    missing = sorted(set(reg.in_force) - named)
    assert not missing, "codes that no SPEC entry names: %s" % missing[:20]


def test_convergence():
    raise unittest.SkipTest("not a discretisation")


def test_invariants():
    base = "def f(a, b):\n    c = a + b\n    for i in range(3):\n        c *= 2\n    return c"
    ref = fp(wrap(base))
    same = {
        "a comment": base.replace("c = a + b", "c = a + b   # the sum"),
        "a docstring": base.replace("def f(a, b):\n", 'def f(a, b):\n    """Two\n    lines."""\n'),
        "blank lines and spaces": base.replace("c = a + b", "\n\n    c  =  a   +   b"),
        "wider indentation": base.replace("    ", "  "),
        "a re-wrapped call": base.replace("range(3)", "range(\n            3)"),
    }
    for what, text in same.items():
        assert fp(wrap(text)) == ref, what
    nested = "if True:\n" + "\n".join("    " + l for l in wrap(base).rstrip("\n").split("\n")) + "\n"
    assert fp(nested) == ref, "a deeper nesting"
    other = {
        "an operator": base.replace("a + b", "a - b"), "a constant": base.replace("range(3)", "range(4)"),
        "a name": base.replace("return c", "return a"), "a statement moved into the loop": base.replace("\n    return c", "\n        return c"),
        "a removed line": base.replace("        c *= 2\n", "        pass\n"), "an integer made a float": base.replace("c *= 2", "c *= 2."),
    }
    seen = {ref}
    for what, text in other.items():
        h = fp(wrap(text))
        assert h not in seen, what
        seen.add(h)
    a, b = one(SMALL, "AAA-OUTER"), one(SMALL, "AAA-INNER")
    edited = SMALL.replace("t = K * x ** i", "t = K * x ** i / 2\n        if t > 1:\n            t = 1")
    assert one(edited, "AAA-INNER").fingerprint != b.fingerprint and one(edited, "AAA-OUTER").fingerprint == a.fingerprint
    cut = re.sub(r"        # \[\[AAA-INNER-02.*?AAA-INNER\]\]\n", "        t = 1.0\n", SMALL, flags=re.S)
    regions, bad = codes.scan_text(cut, "m.py")
    assert not bad and "AAA-INNER" not in {r.key for r in regions} and one(cut, "AAA-OUTER").fingerprint != a.fingerprint


REGISTER = """# Register

Sources: `src/*.py`,
`run/*.sh`

## 1. Codes in force

| Code | Names | Statement | Where | Fingerprint | Since | Block |
|---|---|---|---|---|---|---|
%s

## 2. History

| Code | Date | Commit | Decision | What changed | Evidence | Results |
|---|---|---|---|---|---|---|
%s

## 3. Rewrites without a new revision

| Code | Date | Commit | What was rewritten | Evidence |
|---|---|---|---|---|
| -- | | | | |

## 4. Retired codes

| Code (last revision) | Retired on | Commit | Decision | What replaced it |
|---|---|---|---|---|
%s
"""


def small_repository(folder, text=SMALL, history=None, retired=""):
    """A repository of one module whose register agrees with SMALL."""
    for d in ("specs", "src", "run"):
        os.makedirs(os.path.join(folder, d), exist_ok=True)
    with open(os.path.join(folder, "src", "m.py"), "w") as f:
        f.write(text)
    regions = codes.scan_text(SMALL, "src/m.py")[0]
    rows = "\n".join("| %s | %s | $a \\| b$ | %s | `%s` | x | 1 |" % (r.code, r.names, r.where, r.fingerprint) for r in regions)
    past = history if history is not None else "\n".join("| %s-%02d | d | c | D | w | e | r |" % (r.key, n) for r in regions
                                                         for n in range(1, r.rev + 1))
    with open(os.path.join(folder, "specs", "REGISTER.md"), "w") as f:
        f.write(REGISTER % (rows, past, retired))
    return folder


def problems(text=SMALL, **k):
    with tempfile.TemporaryDirectory() as d:
        return codes.check(small_repository(d, text, **k))


def test_contract():
    assert problems() == [], problems()
    hist = ["| %s | d | c | D | w | e | r |" % c for c in ("AAA-CONST-01", "AAA-OUTER-01", "AAA-OUTER-02", "AAA-OUTER-03",
                                                          "AAA-INNER-01", "AAA-INNER-02", "BB-METH-01")]
    cases = [
        ("the region changed", dict(text=SMALL.replace("K * x ** i", "K * x ** (i + 1)")), ["AAA-INNER-02", "raise the code to AAA-INNER-03"]),
        ("raised in the source only", dict(text=SMALL.replace("[[AAA-CONST-01", "[[AAA-CONST-02")), ["AAA-CONST-02", "revision 01 in force"]),
        ("lowered", dict(text=SMALL.replace("[[AAA-OUTER-03", "[[AAA-OUTER-02")), ["AAA-OUTER-02", "revision 03 in force"]),
        ("new, unregistered", dict(text=SMALL + "\n# [[AAA-NEW-01]] n\nz = 1\n# [[/AAA-NEW]]\n"), ["AAA-NEW-01", "not in the register"]),
        ("gone from the source", dict(text=SMALL.replace("# [[AAA-CONST-01]] the constant\n", "").replace("# [[/AAA-CONST]]\n", "")),
         ["AAA-CONST-01", "not in the source"]),
        ("used twice", dict(text=SMALL + "\n# [[AAA-CONST-01]] again\nK = 2.0\n# [[/AAA-CONST]]\n"), ["AAA-CONST is used twice"]),
        ("never closed", dict(text=SMALL.replace("# [[/AAA-CONST]]\n", "")), ["AAA-CONST"]),
        ("crossed", dict(text=SMALL.replace("        # [[/AAA-INNER]]\n", "").replace("# [[/AAA-OUTER]]", "# [[/AAA-OUTER]]\n# [[/AAA-INNER]]")),
         ["AAA-OUTER closes here, but AAA-INNER is the region open"]),
        ("malformed", dict(text=SMALL.replace("# [[AAA-CONST-01]]", "# [[AAA-CONST-1]]")), ["not a valid marker"]),
        ("a revision skipped in the history", dict(history="\n".join(h for h in hist if "OUTER-02" not in h)), ["AAA-OUTER-03", "01, 03"]),
        ("moved to another function", dict(text=SMALL.replace("def f(", "def h(")), ["AAA-INNER-02: the register places it in"]),
        ("a retired code used again", dict(retired="| BB-METH-01 | d | c | D | gone |"), ["BB-METH-01", "never used again"]),
    ]
    for what, k, want in cases:
        text = "\n".join(problems(**k))
        for w in want:
            assert w in text, "%s: %r not in\n%s" % (what, w, text or "(no problem reported)")
    # begin(): refuses on a disagreement, writes its record once otherwise
    prog = ("import sys; sys.path.insert(0, %r)\nfrom allen_diameter import codes\ncodes.repository_root = lambda start=None: %r\n"
            "print(codes.begin(%r))")
    with tempfile.TemporaryDirectory() as d:
        for text, ok in ((SMALL, True), (SMALL.replace("K = 2.0", "K = 3.0"), False)):
            repo, out = small_repository(os.path.join(d, str(ok)), text), os.path.join(d, "out_%s" % ok)
            for _ in range(2):
                p = subprocess.run([sys.executable, "-c", prog % (str(PACKAGE_ROOT / "src"), repo, out)], capture_output=True, text=True)
                assert (p.returncode == 0) == ok, p.stderr
            if ok:
                files = os.listdir(out)
                assert files == ["codes_%s.json" % p.stdout.strip()], files
                with open(os.path.join(out, files[0])) as f:
                    rec = json.load(f)
                assert rec["codes"] == {"AAA-CONST": 1, "AAA-INNER": 2, "AAA-OUTER": 3, "BB-METH": 1}, rec
            else:
                assert "AAA-CONST-01" in p.stderr and not os.path.exists(out), p.stderr


def test_write():
    sys.path.insert(0, str(PACKAGE_ROOT / "scripts"))
    import check_codes
    text = SMALL.replace("[[AAA-CONST-01]]", "[[AAA-CONST-02]]").replace("K = 2.0", "K = 3.0")       # raised
    text = text.replace("t = K * x ** i", "t = K * (x ** i)")                                        # rewritten
    text = re.sub(r"    # \[\[BB-METH-01.*?BB-METH\]\]\n", "    pass\n", text, flags=re.S)            # retired
    text += "\n# [[AAA-NEW-01]] a new one\nZ = 1\n# [[/AAA-NEW]]\n"                                   # new
    rows = [dict(code="AAA-CONST-02", decision="D-9", what="3, not 2 | because", evidence="t", commit="block 9"),
            dict(code="AAA-INNER-02", rewrite=True, what="a bracket", evidence="the same numbers"),
            dict(code="BB-METH-01", retired=True, decision="D-9", what="not needed"),
            dict(code="AAA-NEW-01", decision="D-9", what="one", evidence="t", names="a new one", statement="$Z = 1$", block="9")]
    with tempfile.TemporaryDirectory() as d:
        small_repository(d, text)
        path = os.path.join(d, codes.REGISTER)
        regions, reg, bad = codes._load(d)
        assert not bad and len(codes.compare(regions, reg)) >= 4
        with open(path) as f:
            register = f.read()
        out = check_codes.write_rows(register, rows, regions, "2027-01-02")
        with open(path, "w") as f:
            f.write(out)
        assert codes.check(d) == [], codes.check(d)
        new = codes.read_register(out)
        assert new.in_force["AAA-CONST"][0] == 2 and new.history["AAA-CONST"] == [1, 2] and new.retired == {"BB-METH": 1}
        assert "3, not 2 \\| because" in out and out.index("| AAA-NEW-01 | a new one") > out.index("| AAA-INNER-02 |")
        for wrong, why in ((dict(rows[0], code="AAA-CONST-03"), "the source has AAA-CONST-02"),
                           (dict(rows[1], rewrite=False, decision="D-9"), "revision 02 in force"),
                           (dict(rows[2], code="AAA-NEW-01"), "gone from the source")):
            try:
                check_codes.write_rows(register, [wrong], regions, "2027-01-02")
            except ValueError as e:
                assert why in str(e), e
            else:
                raise AssertionError("accepted: %r" % wrong)


NO_RESULTS = {"check_codes.py": "the check itself", "colab_bootstrap.py": "sets up the clone and computes nothing"}
NO_RECORD = {"survey_parallel.py": "its workers, survey_cells.py, write it in the same folder"}
SWC = "1 1 0 0 0 8 -1\n" + "".join("%d 3 %.1f 0 0 0.5 %d\n" % (i, 4.0 * i, i - 1) for i in range(2, 15))


def _calls(tree):
    """{function of codes: [line, ...]} called in tree."""
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) \
                and n.func.value.id == "codes":
            out.setdefault(n.func.attr, []).append(n.lineno)
    return out


def test_entry_points():
    seen = 0
    for path in sorted((PACKAGE_ROOT / "scripts").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        mains = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"]
        if not mains or path.name in NO_RESULTS:
            continue
        seen += 1
        body = mains[0].body
        k = [i for i, n in enumerate(body) if isinstance(n, ast.Expr) and _calls(n).get("require")]
        assert k, "%s: main() does not call codes.require()" % path.name
        parsed = [i for i, n in enumerate(body) if "parse_args" in ast.dump(n)]
        assert k[0] == parsed[-1] + (2 if path.name == "survey_cells.py" else 1), (     # its "status" computes nothing
            "%s: codes.require() is not the first thing after the arguments" % path.name)
        made = _calls(tree)
        assert made.get("begin") or made.get("beside") or path.name in NO_RECORD, "%s writes no record of the codes" % path.name
    assert seen >= 24, seen
    root, ws = Path(codes.repository_root()), PACKAGE_ROOT.relative_to(codes.repository_root())
    with tempfile.TemporaryDirectory() as d:
        copy = Path(d) / "copy"
        for part in ("src", "scripts"):
            shutil.copytree(PACKAGE_ROOT / part, copy / ws / part, ignore=shutil.ignore_patterns("__pycache__"))
        (copy / "specs").mkdir()
        shutil.copy(root / codes.REGISTER, copy / codes.REGISTER)
        (Path(d) / "t.swc").write_text(SWC)

        def run(out):
            return subprocess.run([sys.executable, str(copy / ws / "scripts" / "list_stretches.py"), "--specimen", "1", "--swc",
                                   str(Path(d) / "t.swc"), "--out-dir", str(out)], capture_output=True, text=True)
        p = run(Path(d) / "a")
        assert p.returncode == 0, p.stderr
        want = codes.digest()
        rec = json.loads((Path(d) / "a" / ("codes_%s.json" % want)).read_text())
        assert rec["digest"] == want and len(rec["codes"]) == len(codes._load(None)[0]), rec["digest"]
        assert json.loads((Path(d) / "a" / "stretches_1.json").read_text())["codes"] == want
        target = codes._load(None)[0][-1]                    # any region: one line more, which changes no result
        lines = (copy / target.file).read_text(encoding="utf-8").split("\n")
        close = lines[target.last - 1]
        lines.insert(target.last - 1, close[:len(close) - len(close.lstrip())] + "_one_more = 1")
        (copy / target.file).write_text("\n".join(lines), encoding="utf-8")
        p = run(Path(d) / "b")
        assert p.returncode != 0 and target.code in p.stderr and not (Path(d) / "b").exists(), p.stderr


def test_no_trace():
    with tempfile.TemporaryDirectory() as d:
        d, want = Path(d), codes.digest()
        assert codes.beside(str(d / "no" / "x.csv")) == want and not (d / "no").exists()
        (d / "yes").mkdir()
        assert codes.beside(str(d / "yes" / "x.csv")) == want and (d / "yes" / ("codes_%s.json" % want)).exists()
        (d / "t.swc").write_text(SWC)
        (d / "sel.csv").write_text("specimen_id\n1\n")
        (d / "file").write_text("")                          # no cache can be made here
        for name, args, out in (
                ("survey_cells.py", ["run", "--selection", d / "sel.csv", "--out-dir", d / "a", "--steps", "wrong"], "a"),
                ("projection_check.py", ["--specimens", 1, "--check", "", "--cache-dir", d / "file", "--out-dir", d / "e"], "e"),
                ("camera_calibration.py", ["--specimen", 1, "--cache-dir", d, "--out-dir", d / "b", "--config-json", d / "none.json"], "b"),
                ("allen_radius_distribution.py", ["--swc", d / "t.swc", "--out", d / "c" / "s.csv", "--out-nodes", d / "n.csv"], "c")):
            p = subprocess.run([sys.executable, str(PACKAGE_ROOT / "scripts" / name)] + [str(a) for a in args], capture_output=True, text=True)
            assert p.returncode == 1 and not (d / out).exists(), "%s: exit %d, %s" % (name, p.returncode, p.stderr[-400:])


def test_determinism():
    def versions(folder):
        return codes.versions(codes._load(folder)[0])
    with tempfile.TemporaryDirectory() as d:
        a = versions(small_repository(d))
        assert versions(d) == a
        small_repository(d, SMALL.replace("K = 2.0", "K = 2.5"))
        assert versions(d)["digest"] != a["digest"]
    here, want = PACKAGE_ROOT / "src" / "allen_diameter", codes.digest()
    for exe in ("python3.%d" % v for v in range(9, 20) if v != sys.version_info[1]):
        if shutil.which(exe):                                # codes.py alone: the package needs numpy, which it may lack
            p = subprocess.run([exe, "-c", "import sys; sys.path.insert(0, %r); import codes; print(codes.digest())" % str(here)],
                               capture_output=True, text=True)
            assert p.returncode == 0 and p.stdout.strip() == want, "%s: %s %s, not %s" % (exe, p.stdout.strip(), p.stderr[-300:], want)


def test_edge_cases():
    # one f-string is one token, and its text counts
    f1, f2 = wrap('s = f"{x:.3f} um {y!r}"'), wrap('s = f"{x:.4f} um {y!r}"')
    assert fp(f1) == sha(["\n0", "s", "=", 'f"{x:.3f} um {y!r}"']) and fp(f1) != fp(f2)
    nested = wrap("s = f\"{d['a']:{w}.2f}\"\nt = 1")
    assert fp(nested) == sha(["\n0", "s", "=", "f\"{d['a']:{w}.2f}\"", "\n0", "t", "=", "1"]), "a nested f-string"
    # text that only looks like a marker, inside a string, is not one
    regions, bad = codes.scan_text('s = """\n# [[AAA-YY-01]] no\n"""\n' + wrap("z = 1"), "m.py")
    assert not bad and [r.key for r in regions] == ["AAA-XX"], (regions, bad)
    # a region inside a bracket
    inside = "D = dict(\n    # [[AAA-XX-01]] one entry\n    a=1,\n    # [[/AAA-XX]]\n    b=2)\n"
    assert fp(inside) == sha(["a", "=", "1", ","])
    # non-ASCII before and inside a docstring does not shift the columns
    uni = 'x = "\u00b5"; y = 1\n' + wrap('def f():\n    """\u00b5m \u03c3."""\n    return "\u00b5"')
    assert fp(uni) == sha(["\n0", "def", "f", "(", ")", ":", "\n1", "return", '"\u00b5"'])
    # a shell script: comments and blanks do not count, scheduler lines do
    sh = "#!/bin/bash\n# [[RUN-XX-01]] the split\n#PBS -J 1-4\nN=$((A / B))   \n# a comment\n# [[/RUN-XX]]\n"
    assert one(sh, "RUN-XX", "a.sh").fingerprint == one(sh.replace("# a comment", "# another").replace("$((A / B))", "$((A  /  B))"),
                                                       "RUN-XX", "a.sh").fingerprint
    assert one(sh, "RUN-XX", "a.sh").fingerprint != one(sh.replace("1-4", "1-5"), "RUN-XX", "a.sh").fingerprint
    assert one(sh, "RUN-XX", "a.sh").symbol == "(module)"
    # an empty region, and no register
    assert any("holds no code" in b for b in codes.scan_text("# [[AAA-XX-01]] x\n# only this\n# [[/AAA-XX]]\n", "m.py")[1])
    with tempfile.TemporaryDirectory() as d:
        try:
            codes.repository_root(d)
        except FileNotFoundError as e:
            assert "full clone" in str(e)
        else:
            raise AssertionError("a folder without a register was accepted")


# ---------------------------------------------------------------- runner ---

def _environment():
    parts = [f"python {platform.python_version()}"]
    for package in REPORT_PACKAGES:
        try:
            parts.append(f"{package} {importlib.metadata.version(package)}")
        except importlib.metadata.PackageNotFoundError:
            parts.append(f"{package} (not installed)")
    parts.append(platform.platform())
    parts.append(f"seed {SEED}")
    return " | ".join(parts)


def main():
    checks = [(name, obj) for name, obj in globals().items()
              if name.startswith("test_") and callable(obj)]
    print(f"== {Path(__file__).name}")
    print(_environment())

    results = []
    for name, func in checks:
        start = time.perf_counter()
        try:
            func()
            status, detail = "PASS", ""
        except unittest.SkipTest as exc:
            status, detail = "SKIP", str(exc)
        except NotImplementedError as exc:
            status, detail = "TODO", str(exc)
        except AssertionError as exc:
            status, detail = "FAIL", str(exc)
        except Exception:  # unexpected errors are reported, never hidden
            status, detail = "ERROR", traceback.format_exc()
        results.append((name, status, time.perf_counter() - start, detail))

    width = max([len(name) for name, _, _, _ in results] + [4])
    for name, status, seconds, detail in results:
        lines = detail.strip().splitlines()
        headline = lines[0] if lines else ""
        print(f"{status:<5}  {name:<{width}}  {seconds:8.3f}s  {headline}".rstrip())

    for name, status, _seconds, detail in results:
        if status in ("FAIL", "ERROR"):
            print(f"\n---- {status}: {name}\n{detail.strip()}")

    counts = {s: sum(1 for r in results if r[1] == s)
              for s in ("PASS", "FAIL", "ERROR", "TODO", "SKIP")}
    print("\n-- " + ", ".join(f"{n} {s.lower()}" for s, n in counts.items()))
    for path in _SAVED_ARTIFACTS:
        print(f"-- arrays from a failed comparison: {path}")
    failed = counts["FAIL"] + counts["ERROR"] + counts["TODO"]
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
