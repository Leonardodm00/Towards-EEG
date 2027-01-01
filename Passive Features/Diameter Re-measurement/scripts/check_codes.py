#!/usr/bin/env python3
"""Check the identification codes of the package against specs/REGISTER.md (Block 64; D-293), and help to keep it.

    python3 scripts/check_codes.py                    compare the source with the register; exit 1 on any disagreement
    python3 scripts/check_codes.py --list [TEXT ...]  the codes whose line holds every TEXT: code, file:line, what it is
    python3 scripts/check_codes.py --row CODE ...     the "Where" and "Fingerprint" cells of a code as the source stands,
                                                      to paste into the register after a change
    python3 scripts/check_codes.py --since COMMIT     the codes raised, added, retired, or rewritten without a new
                                                      revision since COMMIT (read with git from its register)
    python3 scripts/check_codes.py --write ROWS.jsonl write what changed into the register, from one JSON object a line

After a change that can change a result: raise the code's revision at its opening marker, describe the change in a file of
rows, write it into the register with --write, and run the check. A line of the file:

    {"code": "REN-BLUR-02", "date": "2027-01-05", "commit": "block 4, amendment 5", "decision": "D-300",
     "what": "what changed on the equation, and why", "evidence": "the test or report that shows it",
     "statement": "the equation as it is now (only when it changed)", "names": "(only when it changed)", "block": "4"}

A code at 01 is new: "names", "statement" and "block" are needed. With "rewrite" true the revision stays, no result changes, and
the line goes to section 3. With "retired" true the code is gone from the source and "what" says what replaced it. "commit" is a
hash, or the title of the commit that will hold the row.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from allen_diameter import codes  # noqa: E402


def since(root, commit):
    """Lines that say how the register's codes in force differ from those at commit."""
    p = subprocess.run(["git", "-C", root, "show", "%s:%s" % (commit, codes.REGISTER.replace(os.sep, "/"))],
                       capture_output=True, text=True)
    if p.returncode:
        raise SystemExit("no register at %s: %s" % (commit, p.stderr.strip()))
    old = codes.read_register(p.stdout)
    with open(os.path.join(root, codes.REGISTER), encoding="utf-8") as f:
        new = codes.read_register(f.read())
    out = []
    for key in sorted(set(old.in_force) | set(new.in_force)):
        a, b = old.in_force.get(key), new.in_force.get(key)
        if a is None:
            out.append("new       %s-%02d  %s" % (key, b[0], b[1]))
        elif b is None:
            out.append("%s %s-%02d  %s" % ("retired  " if key in new.retired else "GONE     ", key, a[0], a[1]))
        elif a[0] != b[0]:
            out.append("raised    %s-%02d -> %02d  %s" % (key, a[0], b[0], b[1]))
        elif a[2] != b[2]:
            out.append("rewritten %s-%02d  %s (no new revision: see the register's section 3)" % (key, b[0], b[1]))
        elif a[1] != b[1]:
            out.append("moved     %s-%02d  %s -> %s" % (key, b[0], a[1], b[1]))
    return out


SECTION = {1: "## 1. Codes in force", 2: "## 2. History", 3: "## 3. Rewrites without a new revision", 4: "## 4. Retired codes"}


def _table_end(lines, n):
    """The index after the last row of section n's table."""
    i = lines.index(SECTION[n])
    while not lines[i].startswith("|"):
        i += 1
    while i < len(lines) and lines[i].startswith("|"):
        i += 1
    return i


def write_rows(text, rows, regions, today):
    """The register's text with these rows (see the module's docstring) written in; ValueError naming a row that does not fit
    the source or the register."""
    lines, src = text.split("\n"), {r.key: r for r in regions}

    def cell(x):
        return " ".join(str(x).split()).replace("|", "\\|")

    def put(n, *cells):
        i = _table_end(lines, n)
        if lines[i - 1].replace(" ", "") in ("|--|||||", "||||||"):           # the placeholder of an empty table
            i -= 1
            del lines[i]
        lines.insert(i, "| %s |" % " | ".join(cells))

    for row in rows:
        m = codes.CODE.match(row["code"])
        if m is None:
            raise ValueError("%r is not a code with its revision" % row["code"])
        key, rev, r = m.group("key"), int(m.group("rev")), src.get(m.group("key"))
        reg = codes.read_register("\n".join(lines))
        at = [i for i, l in enumerate(lines) if codes.CODE.match((codes._cells(l) or [""])[0] if l.startswith("|") else "")
              and codes._cells(l)[0].rsplit("-", 1)[0] == key and i < lines.index(SECTION[2])]
        date, commit = row.get("date", today), row.get("commit", "--")
        if row.get("retired"):
            if r is not None or key not in reg.in_force or reg.in_force[key][0] != rev:
                raise ValueError("%s: a retired code is gone from the source and in force in the register" % row["code"])
            del lines[at[0]]
            put(4, row["code"], date, commit, row["decision"], cell(row["what"]))
            continue
        if r is None or r.rev != rev:
            raise ValueError("%s: the source has %s" % (row["code"], "no such code" if r is None else r.code))
        old = codes._cells(lines[at[0]]) if at else None
        had = reg.in_force.get(key, (0,))[0]
        if row.get("rewrite"):
            if had != rev:
                raise ValueError("%s: a rewrite keeps the revision, the register has %02d" % (row["code"], had))
            put(3, row["code"], date, commit, cell(row["what"]), cell(row["evidence"]))
            since = old[5]
        elif rev != had + 1:
            raise ValueError("%s: the register has revision %02d in force" % (row["code"], had))
        else:
            put(2, row["code"], date, commit, row["decision"], cell(("first revision: " if rev == 1 else "") + row["what"]),
                cell(row["evidence"]), cell(row.get("results", "--")))
            since = date if rev == 1 else "%s, %s" % (date, commit)
        new = [row["code"], cell(row["names"]) if "names" in row else old[1], cell(row["statement"]) if "statement" in row else old[2],
               r.where, "`%s`" % r.fingerprint, since, cell(row["block"]) if "block" in row else old[6]]
        if at:
            lines[at[0]] = "| %s |" % " | ".join(new)
        else:                                               # a new code: after the last row of its area
            area = key.split("-")[0] + "-"
            same = [i for i, l in enumerate(lines[:lines.index(SECTION[2])]) if l.startswith("| " + area)]
            lines.insert(same[-1] + 1 if same else _table_end(lines, 1), "| %s |" % " | ".join(new))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Check the identification codes against specs/REGISTER.md.")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--list", nargs="*", metavar="TEXT", help="list the codes whose line holds every TEXT")
    g.add_argument("--row", nargs="+", metavar="CODE", help="print a code's register cells as the source stands")
    g.add_argument("--since", metavar="COMMIT", help="how the codes differ from those at COMMIT")
    g.add_argument("--write", metavar="ROWS", help="write the rows of this JSON-lines file into the register")
    a = ap.parse_args(argv)
    root = codes.repository_root()
    with open(os.path.join(root, codes.REGISTER), encoding="utf-8") as f:
        text = f.read()
    reg = codes.read_register(text)
    regions, bad = codes.scan(root, reg.sources)
    if a.list is not None:
        for r in sorted(regions, key=lambda r: r.key):
            s = "%-18s %s:%d  %s  [%s]" % (r.code, r.file, r.first, r.names, r.symbol)
            if all(t.lower() in s.lower() for t in a.list):
                print(s)
        return 0
    if a.row:
        want = {c.rsplit("-", 1)[0] if codes.CODE.match(c) else c for c in a.row}
        for r in regions:
            if r.key in want:
                print("| %s | ... | ... | %s | `%s` | ..." % (r.code, r.where, r.fingerprint))
                want.discard(r.key)
        for c in sorted(want):
            print("not in the source: %s" % c)
        return 1 if want else 0
    if a.since:
        lines = since(root, a.since)
        print("\n".join(lines) if lines else "no code changed since %s" % a.since)
        return 0
    if a.write:
        with open(a.write, encoding="ascii") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        text = write_rows(text, rows, regions, datetime.date.today().isoformat())
        with open(os.path.join(root, codes.REGISTER), "w", encoding="ascii", newline="\n") as f:
            f.write(text)
        print("%d rows written into %s" % (len(rows), codes.REGISTER))
        reg = codes.read_register(text)
    bad += codes.compare(regions, reg)
    for b in bad:
        print(b)
    print("%d codes in %d files%s" % (len(regions), len({r.file for r in regions}), ", %d disagreement(s) with the register"
                                      % len(bad) if bad else " agree with specs/REGISTER.md; digest %s" % codes.versions(regions)["digest"]))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
