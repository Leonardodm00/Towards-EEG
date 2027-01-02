"""Identification codes -- Block 64 in specs/SPEC.md (D-293; the scientific-coding skill, section 12).

Every equation and every implementation of an algorithm of the package has a code <AREA>-<OBJECT>-<NN>, <NN> its
two-digit revision. In the source it stands on two comment lines around the whole statements it names:

    # [[REN-BLUR-01]] each slab blurred by its Gaussian and summed
    ... the statements ...
    # [[/REN-BLUR]]

The register, specs/REGISTER.md, holds every code with the fingerprint of its region: a hash of the region's tokens
without comments, docstrings, blank lines and layout, so that only a change of the code itself changes it. Regions may be
nested; the outer fingerprint holds the inner code's name, not its content, so that a change of an inner equation is seen
at the inner code only, and its removal at both.

check()    compares the source with the register and returns what disagrees, one line each.
require()  stops the program when check() finds anything. Every entry point that produces results calls it before anything
           else; no option skips it.
begin()    require(), then the record of the codes in the folder of a run's results: codes_<digest>.json, the revision of
           every code; beside() does the same in the folder of an output file, when that folder exists.
digest()   12 hexadecimal digits that change with any code: the JSON records of a run carry them under "codes".
source_digest()  the same for the source that some modules run through, whatever holds a code in it or not: a store of
           results that a later session goes on with compares it.

Standard library only. Reads the source and the register; writes only the record of begin().
"""
from __future__ import annotations

import ast
import dataclasses
import glob
import hashlib
import io
import json
import modulefinder
import os
import re
import token as _token
import tokenize
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REGISTER = os.path.join("specs", "REGISTER.md")
MARK = re.compile(r"^#\s*\[\[(?P<close>/?)(?P<key>[A-Z0-9]{2,4}-[A-Z0-9]{2,10})(?:-(?P<rev>\d{2}))?\]\]\s*(?P<names>.*)$")
LOOKS_LIKE_A_MARK = re.compile(r"^#\s*\[\[\s*/?\s*[A-Za-z0-9]+-[A-Za-z0-9]+")
CODE = re.compile(r"^(?P<key>[A-Z0-9]{2,4}-[A-Z0-9]{2,10})-(?P<rev>\d{2})$")
_SKIP = {tokenize.COMMENT, tokenize.NL, tokenize.ENDMARKER, tokenize.ENCODING}
_FSTART = {getattr(_token, n) for n in ("FSTRING_START", "TSTRING_START") if hasattr(_token, n)}
_FEND = {getattr(_token, n) for n in ("FSTRING_END", "TSTRING_END") if hasattr(_token, n)}


@dataclasses.dataclass(frozen=True)
class Region:
    """One marked region. first, last: the lines of its two markers; file is relative to the repository's root."""
    key: str
    rev: int
    names: str
    file: str
    symbol: str
    first: int
    last: int
    fingerprint: str

    @property
    def code(self) -> str:
        return "%s-%02d" % (self.key, self.rev)

    @property
    def where(self) -> str:
        return "`%s`, `%s`" % (self.file, self.symbol)


@dataclasses.dataclass(frozen=True)
class Register:
    """What check() reads of specs/REGISTER.md: the globs of the sources; section 1 as {key: (rev, where,
    fingerprint)}; section 2 as {key: [revisions in the order written]}; section 4 as {key: last revision}."""
    sources: Tuple[str, ...]
    in_force: Dict[str, Tuple[int, str, str]]
    history: Dict[str, List[int]]
    retired: Dict[str, int]
    problems: Tuple[str, ...]


# ---- the source

@dataclasses.dataclass
class _Tok:
    row: int
    text: str
    starts_line: bool
    depth: int


def _docstring_spans(tree):
    out = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.body:
            e = n.body[0]
            if isinstance(e, ast.Expr) and isinstance(e.value, ast.Constant) and isinstance(e.value.value, str):
                out.append(((e.lineno, e.col_offset), (e.end_lineno, e.end_col_offset)))
    return out


# [[COD-TOKENS-01]] the tokens of a file that count for a fingerprint
def _python_tokens(text, tree):
    """(tokens that count, comment lines {row: text of a comment alone on its line}). Left out: comments, docstrings,
    blank lines, line breaks and the width of the indentation (its depth is kept at each statement's first token). An
    f-string is one token, its source text, in every Python version."""
    lines = text.split("\n")
    spans = _docstring_spans(tree)
    rows_utf8 = {}

    def column(row, col):                                # ast counts bytes, tokenize characters
        if row not in rows_utf8:
            rows_utf8[row] = lines[row - 1].encode("utf-8")
        return len(rows_utf8[row][:col].decode("utf-8"))

    docs = [((a, column(a, ca)), (b, column(b, cb))) for (a, ca), (b, cb) in spans]
    toks, comments, depth, fresh = [], {}, 0, True
    fdepth, fstart, ffresh = 0, None, False
    for t in tokenize.generate_tokens(io.StringIO(text).readline):
        if t.type in _FSTART:
            if fdepth == 0:
                fstart, ffresh, fresh = t.start, fresh, False
            fdepth += 1
            continue
        if fdepth:
            if t.type in _FEND:
                fdepth -= 1
                if fdepth == 0:
                    (r0, c0), (r1, c1) = fstart, t.end
                    piece = lines[r0 - 1][c0:c1] if r0 == r1 else "\n".join(
                        [lines[r0 - 1][c0:]] + lines[r0:r1 - 1] + [lines[r1 - 1][:c1]])
                    toks.append(_Tok(r0, piece, ffresh, depth))
            continue
        if t.type == tokenize.INDENT:
            depth += 1
        elif t.type == tokenize.DEDENT:
            depth -= 1
        elif t.type == tokenize.NEWLINE:
            fresh = True
        elif t.type == tokenize.COMMENT:
            if lines[t.start[0] - 1].strip() == t.string.strip():
                comments[t.start[0]] = t.string.strip()
        elif t.type in _SKIP:
            pass
        elif any(a <= t.start < b for a, b in docs):
            pass
        else:
            toks.append(_Tok(t.start[0], t.string, fresh, depth))
            fresh = False
    return toks, comments


def _other_tokens(text):
    """A shell or job script: one token per line, its runs of blanks made one; comment lines are left out, except the
    interpreter's and the scheduler's (#!, #PBS, #SBATCH)."""
    toks, comments = [], {}
    for row, line in enumerate(text.split("\n"), 1):
        s = " ".join(line.split())
        if s.startswith("#") and not re.match(r"^#(!|PBS\b|SBATCH\b)", s):
            comments[row] = s
        elif s:
            toks.append(_Tok(row, s, True, 0))
    return toks, comments
# [[/COD-TOKENS]]


def _definitions(tree):
    out = []

    def walk(node, prefix):
        for n in ast.iter_child_nodes(node):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                first = min([n.lineno] + [d.lineno for d in n.decorator_list])
                out.append((first, n.end_lineno, prefix + n.name))
                walk(n, prefix + n.name + ".")
            else:
                walk(n, prefix)
    walk(tree, "")
    return out


def _symbol(defs, first, last):
    """The innermost function or class around lines first..last; else the outermost ones inside them; else (module)."""
    around = [d for d in defs if d[0] <= first and last <= d[1]]
    if around:
        return min(around, key=lambda d: d[1] - d[0])[2]
    inside = [d for d in defs if first <= d[0] and d[1] <= last]
    outer = [d[2] for d in inside if not any(o is not d and o[0] <= d[0] and d[1] <= o[1] for o in inside)]
    return ", ".join(outer[:4]) + (", ..." if len(outer) > 4 else "") if outer else "(module)"


# [[COD-FPRINT-01]] the fingerprint of a region
def _fingerprint(toks, first, last, children):
    """SHA-256, 12 hex digits, of the region's own tokens in order: each statement's first token preceded by its depth
    relative to the region's first statement, each directly nested region replaced by its key."""
    parts, base, pending = [], None, sorted(children, key=lambda c: c.first)
    for t in toks:
        if not first < t.row < last:
            continue
        while pending and pending[0].last < t.row:
            parts.append("<%s>" % pending.pop(0).key)
        if pending and pending[0].first < t.row < pending[0].last:
            continue
        if t.starts_line:
            base = t.depth if base is None else base
            parts.append("\n%d" % (t.depth - base))
        parts.append(t.text)
    parts += ["<%s>" % c.key for c in pending]
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:12]
# [[/COD-FPRINT]]


def scan_text(text, file) -> Tuple[List[Region], List[str]]:
    """The regions of one file's text, in the order they open, and what is wrong with its markers."""
    bad: List[str] = []
    if file.endswith(".py"):
        tree = ast.parse(text)
        (toks, comments), defs = _python_tokens(text, tree), _definitions(tree)
    else:
        (toks, comments), defs = _other_tokens(text), []
    stack, found = [], []
    for row in sorted(comments):
        m = MARK.match(comments[row])
        if m is None:
            if LOOKS_LIKE_A_MARK.match(comments[row]):
                bad.append("%s:%d: not a valid marker: %s" % (file, row, comments[row][:60]))
            continue
        if not m.group("close"):
            if m.group("rev") is None or int(m.group("rev")) < 1:
                bad.append("%s:%d: %s opens without a revision (01, 02, ...)" % (file, row, m.group("key")))
                continue
            stack.append(dict(key=m.group("key"), rev=int(m.group("rev")), names=m.group("names").strip(), first=row, children=[]))
        elif not stack or stack[-1]["key"] != m.group("key"):
            bad.append("%s:%d: %s closes here, but %s" % (file, row, m.group("key"),
                       "%s is the region open" % stack[-1]["key"] if stack else "no region is open"))
        else:
            r = stack.pop()
            own = [t.row for t in toks if r["first"] < t.row < row]
            if not own:
                bad.append("%s:%d: %s holds no code" % (file, r["first"], r["key"]))
                continue
            reg = Region(key=r["key"], rev=r["rev"], names=r["names"], file=file, symbol=_symbol(defs, own[0], own[-1]),
                         first=r["first"], last=row, fingerprint=_fingerprint(toks, r["first"], row, r["children"]))
            found.append(reg)
            if stack:
                stack[-1]["children"].append(reg)
    bad += ["%s:%d: %s is never closed" % (file, r["first"], r["key"]) for r in stack]
    return sorted(found, key=lambda g: g.first), bad


def repository_root(start: Optional[str] = None) -> str:
    """The first folder above this file (or start) that holds specs/REGISTER.md."""
    here = Path(start or __file__).resolve()
    for d in [here] + list(here.parents):
        if (d / REGISTER).is_file():
            return str(d)
    raise FileNotFoundError("no %s above %s: the codes cannot be checked, so nothing is run; use a full clone of the "
                            "repository" % (REGISTER, here))


def source_files(root, sources) -> List[str]:
    """The files of the register's globs, relative to root, sorted."""
    out = set()
    for pattern in sources:
        out |= {os.path.relpath(p, root).replace(os.sep, "/") for p in glob.glob(os.path.join(glob.escape(str(root)), pattern),
                                                                              recursive=True) if os.path.isfile(p)}
    return sorted(out)


def scan(root, sources) -> Tuple[List[Region], List[str]]:
    """The regions of every source file, and what is wrong with their markers; a key used twice is an error."""
    found, bad = [], []
    for f in source_files(root, sources):
        with open(os.path.join(root, f), encoding="utf-8") as h:
            r, b = scan_text(h.read(), f)
        found += r
        bad += b
    seen: Dict[str, Region] = {}
    for r in found:
        if r.key in seen:
            s = seen[r.key]
            bad.append("%s is used twice: %s:%d and %s:%d" % (r.key, s.file, s.first, r.file, r.first))
        else:
            seen[r.key] = r
    return found, bad


# ---- the register

def _cells(line):
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]


def read_register(text) -> Register:
    """Parse the register's text (the format of the skill's references/register_template.md, plus one line
    'Sources: `glob`, `glob`, ...' naming the files the check reads)."""
    bad: List[str] = []
    m = re.search(r"^Sources:(.*(?:\n(?!\s*$).*)*)", text, re.M)
    sources = tuple(re.findall(r"`([^`]+)`", m.group(1))) if m else ()
    if not sources:
        bad.append("the register names no sources (a line 'Sources: `...`')")
    section, in_force, history, retired = "", {}, {}, {}
    for line in text.splitlines():
        if line.startswith("## "):
            section = line[3:].split(".")[0].strip()
            continue
        if not line.startswith("|") or section not in ("1", "2", "4"):
            continue
        c = _cells(line)
        k = CODE.match(c[0]) if c else None
        if k is None:
            continue
        key, rev = k.group("key"), int(k.group("rev"))
        if section == "1":
            if len(c) != 7:
                bad.append("register, section 1, %s: %d cells instead of 7" % (c[0], len(c)))
            elif key in in_force:
                bad.append("register, section 1: %s has two rows" % key)
            else:
                in_force[key] = (rev, c[3], c[4].strip("`"))
        elif section == "2":
            history.setdefault(key, []).append(rev)
        elif key in retired:
            bad.append("register, section 4: %s has two rows" % key)
        else:
            retired[key] = rev
    return Register(sources, in_force, history, retired, tuple(bad))


def compare(regions, register) -> List[str]:
    """What disagrees between the source's regions and the register."""
    bad = list(register.problems)
    src = {}
    for r in regions:
        src.setdefault(r.key, r)
    for key, r in sorted(src.items()):
        at = "%s:%d" % (r.file, r.first)
        if key in register.retired:
            bad.append("%s (%s) is retired in the register: a code is never used again" % (r.code, at))
        if key not in register.in_force:
            bad.append("%s (%s) is not in the register" % (r.code, at))
            continue
        rev, where, mark = register.in_force[key]
        if r.rev != rev:
            bad.append("%s (%s): the register has revision %02d in force" % (r.code, at, rev))
        elif r.fingerprint != mark:
            bad.append("%s (%s): the region changed (%s, registered %s) and its code did not. Undo the change; or, if it "
                       "is meant, raise the code to %s-%02d; or, if no result changes, record it in the register's section 3"
                       % (r.code, at, r.fingerprint, mark, key, rev + 1))
        if where != r.where:
            bad.append("%s: the register places it in %s, the source in %s" % (r.code, where, r.where))
    for key, (rev, where, _) in sorted(register.in_force.items()):
        if key not in src:
            bad.append("%s-%02d is in force in the register (%s) but not in the source: restore it, or retire it" % (key, rev, where))
        h = register.history.get(key, [])
        if h != list(range(1, rev + 1)):
            bad.append("%s-%02d: the register's history lists the revisions %s; expected 01 to %02d, one row each, in order"
                       % (key, rev, ", ".join("%02d" % x for x in h) or "none", rev))
    for key in sorted(set(register.history) - set(register.in_force) - set(register.retired)):
        bad.append("%s has a history but is neither in force nor retired" % key)
    return bad


def _load(root):
    root = root or repository_root()
    with open(os.path.join(root, REGISTER), encoding="utf-8") as f:
        reg = read_register(f.read())
    regions, bad = scan(root, reg.sources)
    return regions, reg, bad


def check(root: Optional[str] = None) -> List[str]:
    """Every disagreement between the source and the register, one line each; empty when they agree."""
    regions, reg, bad = _load(root)
    return bad + compare(regions, reg)


def versions(regions) -> dict:
    """{"digest": 12 hexadecimal digits that change with any code or fingerprint, "codes": {key: revision}}."""
    rows = sorted(regions, key=lambda r: r.key)
    text = "\n".join("%s %s" % (r.code, r.fingerprint) for r in rows)
    return dict(digest=hashlib.sha256(text.encode("ascii")).hexdigest()[:12], codes={r.key: r.rev for r in rows})


_CURRENT: Optional[dict] = None


def require() -> dict:
    """Stop the program when the source and the register disagree; else versions(). Read once per process."""
    global _CURRENT
    if _CURRENT is None:
        regions, reg, bad = _load(None)
        bad += compare(regions, reg)
        if bad:
            more = "\n  ... and %d more" % (len(bad) - 20) if len(bad) > 20 else ""
            raise SystemExit("the code does not agree with specs/REGISTER.md, so nothing is run (D-293):\n  %s%s\n"
                             "See scripts/check_codes.py." % ("\n  ".join(bad[:20]), more))
        _CURRENT = versions(regions)
    return _CURRENT


def digest() -> str:
    """The digest of the codes this process runs with, for the records of a run."""
    return require()["digest"]


def begin(out_dir) -> str:
    """require(), then <out_dir>/codes_<digest>.json with the revision of every code (one file per set of versions; the
    folder is made if needed). Returns the digest."""
    v = require()
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "codes_%s.json" % v["digest"])
    if not os.path.exists(path):
        tmp = "%s.tmp.%d" % (path, os.getpid())           # several processes may begin in one folder at once
        with open(tmp, "w", encoding="ascii") as f:
            json.dump(v, f, indent=0, sort_keys=True)
        os.replace(tmp, path)
    return v["digest"]


def beside(path) -> str:
    """begin() in the folder of the output file path. A folder that does not exist is not made, and nothing is written: the script
    then stops at its own output, as it would without the record. A script that makes the folder itself calls this after."""
    folder = os.path.dirname(os.path.abspath(path))
    return begin(folder) if os.path.isdir(folder) else digest()


# [[COD-SOURCE-01]] the source that some modules run through
def source_digest(modules, leave_out=("allen_diameter.config",)) -> str:
    """12 hexadecimal digits of the source of these modules (dotted names) and of every module of src/ that they import,
    directly or through others, also inside a function: comments, docstrings and layout aside. It changes with any code a
    result computed by them can depend on, and with nothing else (a figure, a report, another block). leave_out: modules
    that do not count; the configuration's values are recorded by who stores the results."""
    src = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    finder = modulefinder.ModuleFinder(path=[src])
    for m in modules:
        package, _, name = m.rpartition(".")
        finder.import_hook(package, None, [name]) if package else finder.import_hook(m)
    parts = []
    for name, mod in sorted(finder.modules.items()):
        if not mod.__file__ or name in leave_out:
            continue
        with open(mod.__file__, encoding="utf-8") as f:
            text = f.read()
        toks, _ = _python_tokens(text, ast.parse(text))
        parts.append("%s %s" % (name, _fingerprint(toks, 0, text.count("\n") + 2, [])))
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:12]
# [[/COD-SOURCE]]
