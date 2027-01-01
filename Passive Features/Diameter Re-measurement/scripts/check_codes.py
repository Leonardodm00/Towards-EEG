#!/usr/bin/env python3
"""Check the identification codes of the package against specs/REGISTER.md (Block 64; D-293), and help to keep it.

    python3 scripts/check_codes.py                    compare the source with the register; exit 1 on any disagreement
    python3 scripts/check_codes.py --list [TEXT ...]  the codes whose line holds every TEXT: code, file:line, what it is
    python3 scripts/check_codes.py --row CODE ...     the "Where" and "Fingerprint" cells of a code as the source stands,
                                                      to paste into the register after a change
    python3 scripts/check_codes.py --since COMMIT     the codes raised, added, retired, or rewritten without a new
                                                      revision since COMMIT (read with git from its register)

After a change that can change a result: raise the code's revision at its opening marker, update its row in the
register's section 1, append a row to section 2 (date, commit, decision, what changed and why, evidence), and run the
check. After a rewrite that changes no result: renew the fingerprint in section 1 and add a row to section 3.
"""
from __future__ import annotations

import argparse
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


def main(argv=None):
    ap = argparse.ArgumentParser(description="Check the identification codes against specs/REGISTER.md.")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--list", nargs="*", metavar="TEXT", help="list the codes whose line holds every TEXT")
    g.add_argument("--row", nargs="+", metavar="CODE", help="print a code's register cells as the source stands")
    g.add_argument("--since", metavar="COMMIT", help="how the codes differ from those at COMMIT")
    a = ap.parse_args(argv)
    root = codes.repository_root()
    with open(os.path.join(root, codes.REGISTER), encoding="utf-8") as f:
        reg = codes.read_register(f.read())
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
    bad += codes.compare(regions, reg)
    for b in bad:
        print(b)
    print("%d codes in %d files%s" % (len(regions), len({r.file for r in regions}), ", %d disagreement(s) with the register"
                                      % len(bad) if bad else " agree with specs/REGISTER.md; digest %s" % codes.versions(regions)["digest"]))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
