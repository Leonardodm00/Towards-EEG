#!/usr/bin/env python3
"""Smoke tests of the ISCRA Class C test scripts (hpc/iscra_c_tests).

Oracles, strongest first:
  * analytic: path distances on hand-built trees (chains of known length; a two-node soma's centroid);
    the stratified estimator's T_cell and SE recomputed independently from the fabricated per-node times;
  * reproduction of a recorded number: a fixture pilot built to hold exactly D-210's counts passes T1's
    gate, and one node moved beyond 250 um fails it (exit 3, nothing written);
  * invariants: row order of the SWC does not change the distances; the class counts sum to N_250; the
    sample is deterministic under its seed and lies inside the nodes within 250 um;
  * contracts: every shell script passes `bash -n` and holds no CR byte; every .py is pure ASCII; the
    submitters' dry runs print the qsub lines expected, and refuse the broken inputs (negative paths);
    the job scripts, run with stub conda and python, invoke the right command and skip finished work;
  * the fit's own parser accepts T3's command line with D-267's budget (needs the sci/twins code:
    ISCRA_IH_CODE, else skipped).
Slow, opt-in (ISCRA_SLOW=1): t2_time_node.py on the diameter pipeline's synthetic cell (ISCRA_DIAM_WS), and
T3 end to end on a synthetic archive (ISCRA_IH_CODE compiled, NEURON; ISCRA_NRN_PYTHON) -- each a few minutes.

Run:
    cd hpc/iscra_c_tests && python3 tests/test_smoke_iscra.py -v
    ISCRA_IH_CODE=/tmp/ihfit ISCRA_NRN_PYTHON=/tmp/venv_nrn/bin/python python3 tests/test_smoke_iscra.py -v
    ISCRA_SLOW=1 ISCRA_DIAM_WS="<...>/Diameter Re-measurement" ... python3 tests/test_smoke_iscra.py -v

Pure ASCII, LF line endings (hpc-python-compat).
"""
from __future__ import annotations

import csv
import glob
import io
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

import numpy as np

TESTS = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(TESTS)
sys.path.insert(0, PKG)
import iscra_morph as M  # noqa: E402
import t1_node_counts as T1  # noqa: E402
import t2_aggregate as T2A  # noqa: E402
import t2_sample_nodes as T2S  # noqa: E402
import t2_time_node as T2N  # noqa: E402
import t3_common  # noqa: E402
import t3_pick_cells as T3P  # noqa: E402
import t3_report as T3R  # noqa: E402

IH_CODE = os.environ.get("ISCRA_IH_CODE", "")
NRN_PY = os.environ.get("ISCRA_NRN_PYTHON", "")
DIAM_WS = os.environ.get("ISCRA_DIAM_WS", "")
SLOW = os.environ.get("ISCRA_SLOW", "") == "1"


# ----------------------------------------------------------------------------------------------- fixtures --

def write_swc(path, rows):
    """rows: (id, type, x, y, z, r, parent)."""
    with open(path, "w") as f:
        f.write("# fixture\n")
        for r in rows:
            f.write("%d %d %.4f %.4f %.4f %.4f %d\n" % r)


def chain(rows, start_id, parent, typ, origin, step, n, radius_fn):
    """n nodes along +x (or step vector) from origin, each `step` apart; returns the next free id."""
    nid = start_id
    p = parent
    for k in range(1, n + 1):
        xyz = np.asarray(origin, float) + k * np.asarray(step, float)
        rows.append((nid, typ, xyz[0], xyz[1], xyz[2], radius_fn(k), p))
        p = nid
        nid += 1
    return nid


def pilot_fixture(path, move_one_basal_out=False):
    """A tree with exactly D-210's counts: N_dend 8496, N_250 5509 (3141 basal, 2368 apical).

    Soma: two type-1 nodes at (-1,0,0) and (1,0,0), centroid at the origin. Every chain has 1 um steps, so a
    node's path distance is exact. Basal: 13 chains of 241 nodes and one of 8 from the centroid (3141, all
    within 241 um). Apical: a trunk along +z of 400 nodes (250 within, 150 beyond); off its node at 10 um, 8
    side chains of 239 nodes and one of 206 (2118 more within, the farthest at 249 um); off its last node
    (400 um), a chain of 2837 (all beyond). Apical 400 + 2118 + 2837 = 5355, as the pilot's. The trunk's
    node at exactly 250 um is within (the closed bound).
    move_one_basal_out: the 8-node chain's last node (a leaf) re-hung beyond 400 um -> 3140 basal within."""
    rows = [(1, 1, -1.0, 0.0, 0.0, 6.0, -1), (2, 1, 1.0, 0.0, 0.0, 6.0, 1)]
    nid = 3
    radius = lambda k: 0.2 + 0.002 * (k % 300)        # noqa: E731 -- diameters spread for the terciles
    # basal: 13 x 241 + 8 = 3141 nodes, all within 241 um
    for j in range(14):
        ang = 2 * np.pi * j / 14.0
        step = (np.cos(ang), np.sin(ang), -0.0)
        nid = chain(rows, nid, 1, 3, (0, 0, -1.0 * 0), step, 241 if j < 13 else 8, radius)
    # apical trunk along +z: 400 nodes 1 um apart (z = 1..400): 250 within, 150 beyond
    trunk_ids = []
    p = 2
    for k in range(1, 401):
        rows.append((nid, 4, 0.0, 0.0, float(k), radius(k), p))
        trunk_ids.append(nid)
        p = nid
        nid += 1
    # apical side chains off trunk node 10 (path 10 um): 2118 more within, 8 x 239 + 206 (the farthest at 249 um:
    # a 1 um margin, since the oblique steps are written at 4 decimals and are not exactly 1 um long)
    within_needed = 2368 - 250
    parent_node = trunk_ids[9]           # path 10 um
    for j in range(9):
        n_in = 239 if j < 8 else within_needed - 8 * 239
        ang = 2 * np.pi * j / 9.0
        nid = chain(rows, nid, parent_node, 4, (0.0, 0.0, 10.0), (np.cos(ang), np.sin(ang), 0.0), n_in, radius)
    # apical beyond 250 um: from the trunk's last node (path 400): 2987 - 150 more nodes
    beyond_needed = (8496 - 5509) - 150
    nid = chain(rows, nid, trunk_ids[-1], 4, (0.0, 0.0, 400.0), (0.0, 1.0, 0.0), beyond_needed, radius)
    if move_one_basal_out:
        # re-hang the last basal node beyond 250 um (path 401 + 1): basal within drops to 3140
        k = next(i for i in range(len(rows) - 1, -1, -1) if rows[i][1] == 3)
        r = rows[k]
        rows[k] = (r[0], r[1], 0.0, 1.0, 401.0, r[5], trunk_ids[-1])
    write_swc(path, rows)
    return path


class FakeEnv(object):
    """A stub conda whose hook defines conda(); `conda activate X` prepends <root>/envs/X/bin to PATH. Each env's
    python3 is a link to a real interpreter (or a stub script)."""

    def __init__(self, root, envs):
        self.root = root
        os.makedirs(os.path.join(root, "bin"))
        with open(os.path.join(root, "bin", "conda"), "w") as f:
            f.write("#!/bin/bash\n"
                    "if [ \"$1\" = shell.bash ] && [ \"$2\" = hook ]; then\n"
                    "cat <<'EOF'\n"
                    "conda() { if [ \"$1\" = activate ]; then export PATH=\"%s/envs/$2/bin:$PATH\"; "
                    "export CONDA_DEFAULT_ENV=\"$2\"; return 1; fi; return 0; }\n"
                    "EOF\n"
                    "fi\n" % root)            # activate returns 1: davinci's spine_env quirk (checked by outcome)
        os.chmod(os.path.join(root, "bin", "conda"), 0o755)
        for env, target in envs.items():
            b = os.path.join(root, "envs", env, "bin")
            os.makedirs(b)
            body = target if target.startswith("#!") else "#!/bin/bash\nexec %s \"$@\"\n" % target
            with open(os.path.join(b, "python3"), "w") as f:      # a wrapper, not a link: a venv's python
                f.write(body)                                      # finds its venv from the path it is run by
            os.chmod(os.path.join(b, "python3"), 0o755)
        with open(os.path.join(root, "bin", "qsub"), "w") as f:
            f.write("#!/bin/bash\necho \"$@\" >> %s/qsub_calls.txt\necho 4242.pbsserver01\n" % root)
        os.chmod(os.path.join(root, "bin", "qsub"), 0o755)

    def env(self, **extra):
        e = dict(os.environ)
        e["PATH"] = os.path.join(self.root, "bin") + os.pathsep + e["PATH"]
        for k in ("CODE", "ROOT", "ENV_NAME", "PBS_ARRAY_INDEX", "PBS_JOBID", "NCPUS"):
            e.pop(k, None)
        e.update({k: str(v) for k, v in extra.items()})
        return e


def run(cmd, env=None, cwd=None):
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=cwd, timeout=900)
    return p.returncode, p.stdout + p.stderr


# ---------------------------------------------------------------------------------------- the tests --

class TestMorphology(unittest.TestCase):

    def test_path_lengths_analytic(self):
        """Two soma nodes (centroid at the origin); a basal chain along +x from (1,0,0): distances 1, 2, 3; an
        apical node from the second soma node at (1,0,3): sqrt(1 + 9); a child 4 um up."""
        ids = np.array([1, 2, 3, 4, 5, 6, 7])
        types = np.array([1, 1, 3, 3, 3, 4, 4])
        xyz = np.array([[-1, 0, 0], [1, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [1, 0, 3], [1, 0, 7]], float)
        par = np.array([-1, 1, 2, 3, 4, 2, 6])
        pl = M.path_lengths(ids, types, xyz, par)
        np.testing.assert_allclose(pl, [0, 0, 1, 2, 3, math.sqrt(10), math.sqrt(10) + 4], atol=1e-12)

    def test_order_invariance_and_unreached(self):
        ids = np.array([1, 2, 3, 4, 5])
        types = np.array([1, 3, 3, 3, 4])
        xyz = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [9, 9, 9]], float)
        par = np.array([-1, 1, 2, 3, -1])            # node 5: a second root, no soma -> NaN
        perm = np.array([3, 0, 4, 2, 1])
        a = M.path_lengths(ids, types, xyz, par)
        b = M.path_lengths(ids[perm], types[perm], xyz[perm], par[perm])
        np.testing.assert_allclose(a, [0, 1, 2, 3, np.nan], equal_nan=True)
        np.testing.assert_allclose(b, a[perm], equal_nan=True)
        self.assertFalse(M.within_mask(types, a, 250.0)[4])
        with self.assertRaises(ValueError):
            M.path_lengths(ids, types, xyz, np.array([-1, 1, 2, 3, 99]))
        with self.assertRaises(ValueError):
            M.path_lengths(ids, np.array([3, 3, 3, 3, 3]), xyz, par)

    def test_classes(self):
        d = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, np.nan])
        q = M.tercile_thresholds(d)
        np.testing.assert_allclose(q, np.quantile(d[:6], [1 / 3, 2 / 3]))
        c = M.diameter_class(d, q)
        self.assertEqual(list(c), ["thin", "thin", "middle", "middle", "thick", "thick", ""])
        self.assertEqual(list(M.diameter_class([q[0], q[1]], q)), ["thin", "middle"])     # closed upper ends


class TestT1(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="t1_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def archive(self, move_one=False):
        root = os.path.join(self.tmp, "archive")
        for sid, grp in ((529878215, "L3_exc"), (571464200, "L3_exc"), (111, "L5_inh"), (222, "L2_exc"),
                         (333, "L6_exc")):
            os.makedirs(os.path.join(root, grp, "specimen_%d" % sid))
        pilot_fixture(os.path.join(root, "L3_exc", "specimen_529878215", "reconstruction.swc"), move_one)
        pilot_fixture(os.path.join(root, "L3_exc", "specimen_571464200", "reconstruction.swc"))
        # 111: a small cell; 222: no SWC; 333: unreadable
        rows = [(1, 1, 0, 0, 0, 5, -1)]
        chain(rows, 2, 1, 3, (0, 0, 0), (1, 0, 0), 300, lambda k: 0.5)
        write_swc(os.path.join(root, "L5_inh", "specimen_111", "reconstruction.swc"), rows)
        with open(os.path.join(root, "L6_exc", "specimen_333", "reconstruction.swc"), "w") as f:
            f.write("1 1 0 0\n")
        os.makedirs(os.path.join(root, "L3_exc", "notaspecimen"))
        os.makedirs(os.path.join(root, "misc", "specimen_444"))
        return root

    def test_pilot_fixture_counts(self):
        p = pilot_fixture(os.path.join(self.tmp, "p.swc"))
        rec, _ = M.cell_counts(p, 250.0)
        self.assertEqual((rec["n_dend"], rec["n_250"], rec["n_250_basal"], rec["n_250_apical"]),
                         (8496, 5509, 3141, 2368))

    def test_gate_pass_table(self):
        root = self.archive()
        out = os.path.join(self.tmp, "out")
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = T1.main(["--archive", root, "--out", out])
        self.assertEqual(rc, 0, buf.getvalue())
        self.assertIn("T1 GATE PASS: pilot 529878215 N_dend 8496, N_250 5509 (basal 3141, apical 2368)", buf.getvalue())
        with open(os.path.join(out, "t1_node_counts.csv")) as f:
            rows = {int(r["specimen_id"]): r for r in csv.DictReader(f)}
        self.assertEqual(sorted(rows), [111, 222, 333, 529878215, 571464200])      # misc/ and notaspecimen out
        self.assertEqual(rows[529878215]["liable"], "True")
        self.assertIn("D-286", rows[571464200]["reason"])
        self.assertEqual(rows[222]["reason"], "no reconstruction.swc")
        self.assertIn("unreadable SWC", rows[333]["reason"])
        self.assertEqual(int(rows[111]["n_250"]), 250)                             # 300 nodes 1 um apart
        p = rows[529878215]
        self.assertEqual(sum(int(p["n_250_" + k]) for k in M.CLASS_NAMES), int(p["n_250"]))
        self.assertEqual((p["layer"], p["class"]), ("3", "excitatory"))
        self.assertEqual(p["ih_inputs_missing"], "metadata.json ss_pulses.npz ls_sweeps.npz")       # Q4's column
        self.assertEqual(rows[222]["ih_inputs_missing"], "metadata.json reconstruction.swc ss_pulses.npz ls_sweeps.npz")
        with open(os.path.join(out, "t1_summary.txt")) as f:
            s = f.read()
        self.assertIn("liable: 2", s)
        self.assertIn("N_250 over the liable set: sum 5759", s)                   # 5509 + 250

    def test_gate_fail_writes_nothing(self):
        root = self.archive(move_one=True)
        out = os.path.join(self.tmp, "out")
        buf, err = io.StringIO(), io.StringIO()
        with redirect_stdout(buf), redirect_stderr(err):
            rc = T1.main(["--archive", root, "--out", out])
        self.assertEqual(rc, 3)
        self.assertIn("T1 GATE FAIL", buf.getvalue())
        self.assertFalse(os.path.exists(os.path.join(out, "t1_node_counts.csv")))

    def test_exclusions(self):
        root = self.archive()
        ex = os.path.join(self.tmp, "ex.csv")
        with open(ex, "w") as f:
            f.write("specimen_id,reason\n111,no usable planes\n")
        out = os.path.join(self.tmp, "out")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(T1.main(["--archive", root, "--out", out, "--exclude-csv", ex]), 0)
        with open(os.path.join(out, "t1_node_counts.csv")) as f:
            rows = {int(r["specimen_id"]): r for r in csv.DictReader(f)}
        self.assertEqual((rows[111]["liable"], rows[111]["reason"]), ("False", "no usable planes"))


class TestT2(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="t2_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_sample(self):
        p = pilot_fixture(os.path.join(self.tmp, "p.swc"))
        out1, out2 = os.path.join(self.tmp, "a.json"), os.path.join(self.tmp, "b.json")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(T2S.main(["--swc", p, "--out", out1]), 0)
            self.assertEqual(T2S.main(["--swc", p, "--out", out2]), 0)
        a, b = json.load(open(out1)), json.load(open(out2))
        self.assertEqual(a["example_ids"], b["example_ids"])                       # seeded
        self.assertEqual(len(a["example_ids"]), 100)
        self.assertEqual(len(set(a["example_ids"])), 100)
        rec, arr = M.cell_counts(p, 250.0)
        inside_ids = set(int(i) for i in arr["ids"][arr["inside"]])
        self.assertTrue(set(a["example_ids"]) <= inside_ids)
        cnt = {k: sum(1 for v in a["classes"].values() if v == k) for k in M.CLASS_NAMES}
        self.assertEqual(cnt, {"thin": 33, "middle": 33, "thick": 34})
        self.assertEqual(sum(a["t2"]["class_sizes_250"].values()), 5509)
        q = M.tercile_thresholds(arr["d_allen_um"][arr["inside"]])                # T1's thresholds = T2's
        np.testing.assert_allclose(a["t2"]["thresholds_um"], q)
        d_of = dict(zip(arr["ids"].tolist(), arr["d_allen_um"].tolist()))
        for i, k in a["classes"].items():                                         # each drawn node in its class
            self.assertEqual(M.diameter_class([d_of[int(i)]], q)[0], k)
        with redirect_stdout(io.StringIO()):
            self.assertEqual(T2S.main(["--swc", p, "--out", out1, "--seed", "7"]), 0)
        self.assertNotEqual(json.load(open(out1))["example_ids"], a["example_ids"])

    def test_sample_gate(self):
        p = pilot_fixture(os.path.join(self.tmp, "p.swc"), move_one_basal_out=True)
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(T2S.main(["--swc", p, "--out", os.path.join(self.tmp, "x.json")]), 3)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "x.json")))

    def test_aggregate(self):
        """Fabricated: 3 classes x 4 nodes with known times; one node dropped at the preparation, one missing."""
        root = os.path.join(self.tmp, "t2")
        prep = os.path.join(root, "prep")
        os.makedirs(prep)
        rng = np.random.default_rng(3)
        sizes = {"thin": 1000, "middle": 2000, "thick": 2509}
        ids = list(range(100, 112))
        cls = {i: M.CLASS_NAMES[(i - 100) // 4] for i in ids}
        ex = dict(specimen="529878215", example_ids=ids, classes={str(i): c for i, c in cls.items()},
                  t2=dict(seed=1, radius_um=250.0, thresholds_um=[0.4, 0.7], class_sizes_250=sizes, n_250=5509))
        json.dump(ex, open(os.path.join(prep, "t2_examples_529878215.json"), "w"))
        t_prep = {i: float(rng.uniform(10, 30)) for i in ids}
        sec = {i: float(rng.uniform(100, 5000)) for i in ids}
        with open(os.path.join(prep, "t2_prep_times.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["node_id", "class", "t_prep_cold_s", "t_prep_warm_s", "prep_status", "reason"])
            for i in ids:
                w.writerow([i, cls[i], t_prep[i] + 50, t_prep[i], "dropped" if i == 105 else "prepared",
                            "ValueError: x" if i == 105 else ""])
        for i in ids:
            if i in (105, 111):                    # 105 dropped (no fit), 111 missing (no JSON)
                continue
            d = os.path.join(root, "fit", "node_%d" % i)
            os.makedirs(d)
            json.dump(dict(node_id=i, seconds=sec[i], t_cov_s=sec[i] / 2, t_fit_s=sec[i] / 2, t_post_s=1.0,
                           wall_s=sec[i] + 2, cpu_s=sec[i] + 1, peak_rss_mb=600.0, nfev=20, outcome="converged",
                           d_allen_um=0.5, d_hat_um=0.6, host="h", cpu_model="cpu"),
                      open(os.path.join(d, "t2_node_%d.json" % i), "w"))
        t1 = os.path.join(self.tmp, "t1.csv")
        with open(t1, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["specimen_id", "group", "liable", "n_250", "n_250_thin", "n_250_middle", "n_250_thick"])
            w.writerow([529878215, "L3_exc", "True", 5509, 1000, 2000, 2509])
            w.writerow([1, "L2_exc", "True", 300, 100, 100, 100])
            w.writerow([2, "L2_exc", "False", 999, 333, 333, 333])
        with redirect_stdout(io.StringIO()) as buf:
            self.assertEqual(T2A.main(["--root", root, "--t1", t1]), 0)
        # independent recomputation
        t_i = {i: (t_prep[i] if i == 105 else t_prep[i] + sec[i]) for i in ids if i != 111}
        tot, var = 0.0, 0.0
        tot2, var_all = 0.0, 0.0
        for k in M.CLASS_NAMES:
            v = np.array([t_i[i] for i in t_i if cls[i] == k])
            n = v.size
            tot += sizes[k] * v.mean()
            var += sizes[k] ** 2 * (1 - n / sizes[k]) * v.var(ddof=1) / n
            nk = sizes[k] + 100
            tot2 += nk * v.mean()
            var_all += nk ** 2 * v.var(ddof=1) / n
        text = buf.getvalue()
        self.assertIn("T_cell = %.0f +- %.0f core-h" % (tot / 3600, math.sqrt(var) / 3600), text)
        self.assertIn("All 2 liable cells**: %.0f +- %.0f core-h" % (tot2 / 3600, math.sqrt(var_all) / 3600), text)
        with open(os.path.join(root, "t2_nodes.csv")) as f:
            rows = {int(r["node_id"]): r for r in csv.DictReader(f)}
        self.assertEqual(rows[105]["outcome"], "dropped_at_prep")
        self.assertEqual(rows[111]["outcome"], "missing")
        self.assertIn("1 missing (111)", text)


class TestPrepLogAndDisk(unittest.TestCase):

    def test_node_times_on_real_lines(self):
        """Lines as clean_cell.py printed them on the synthetic cell (2026-12-13, this sandbox)."""
        import t2_prep_log as P
        lines = ["[19:57:14 +   39.2 s] node 8: pilot d 0.600 um, mu 1.611 /um, k* 0 (converged); 9 planes -4..4, "
                 "B 210.3..210.9 gl, noise SD 0.74 gl (pixel 2.77 gl x 0.267), 11 own nodes, tube -5.90..+5.90 um, "
                 "support 0.71..0.76; 15.4 s\n",
                 "[19:58:29 +  114.5 s] example node 8: /tmp/syn/c/cleaning_0_node8.npz, no figure (RuntimeError: "
                 "nothing cleaned)\n",
                 "[19:58:30 +  115.0 s] node 12: dropped (ValueError: a one-node stretch) in 0.3 s\n",
                 "[19:58:31 +  116.0 s] round 0 (work list and preparation): shadow images 0 reused, 90 rendered\n"]
        self.assertEqual(P.node_times(lines), {8: ("prepared", 15.4, ""),
                                               12: ("dropped", 0.3, "ValueError: a one-node stretch")})

    def test_t4_disk(self):
        import t4_disk
        tmp = tempfile.mkdtemp(prefix="t4_")
        try:
            arch = os.path.join(tmp, "arch")
            for sid, grp, nbytes in ((1, "L3_exc", 1000), (2, "L5_inh", 3000)):
                d = os.path.join(arch, grp, "specimen_%d" % sid)
                os.makedirs(d)
                open(os.path.join(d, "ss_pulses.npz"), "wb").write(b"x" * nbytes)
            out = os.path.join(tmp, "out")
            os.makedirs(os.path.join(out, "t2", "prep"))
            os.makedirs(os.path.join(out, "t2", "fit", "node_1"))
            for i in (1, 2):
                open(os.path.join(out, "t2", "prep", "cleaning_5_node%d.npz" % i), "wb").write(b"y" * 500)
            open(os.path.join(out, "t2", "fit", "node_1", "a.png"), "wb").write(b"z" * 200)
            json.dump(dict(image_bytes_per_node=1e6, crops_downloaded=10),
                      open(os.path.join(out, "t2", "prep", "t2_machine.json"), "w"))
            with redirect_stdout(io.StringIO()) as buf:
                self.assertEqual(t4_disk.main(["--archive", arch, "--out-root", out]), 0)
            txt = buf.getvalue()
            self.assertIn("archive (the ih5 fit's inputs), 2 cells: median 2.00 kB, max 3.00 kB", txt)
            js = os.path.getsize(os.path.join(out, "t2", "prep", "t2_machine.json"))
            self.assertIn("for 2 nodes = %s per node" % t4_disk.human((1000 + js) / 2.0), txt)   # all files / nodes
            self.assertIn("1.00 MB per node; x N_250 median 5.51 GB", txt)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


class TestT2NodeHelpers(unittest.TestCase):

    def test_strict_and_outcome(self):
        self.assertEqual(T2N.strict({"a": float("nan"), "b": (1, float("inf"))}), {"a": None, "b": [1, None]})
        self.assertEqual(T2N.outcome_of({}), "failed")
        self.assertEqual(T2N.outcome_of({"status": "converged", "d_hat_um": "0.8", "at_bound": ""}), "converged")
        self.assertEqual(T2N.outcome_of({"status": "converged", "d_hat_um": "0.8", "at_bound": "z_ax"}), "at_bound")
        self.assertEqual(T2N.outcome_of({"status": "x", "d_hat_um": "", "flags": "fit_error"}), "failed")

    def test_call_timer_passes_none_and_counts_once(self):
        cov = T2N.CallTimer()
        fwd = T2N.CallTimer(outer=cov)
        base = lambda *a, **k: (lambda x: x + 1)       # noqa: E731
        ffwd = fwd.wrap_factory(base)
        fcov = cov.wrap_factory(lambda *a, **k: ffwd())             # cov built through the fit's factory
        self.assertIsNone(cov.wrap_factory(lambda: None)())
        g, h = ffwd(), fcov()
        self.assertEqual((g(1), h(2), g(3)), (2, 3, 4))
        self.assertEqual((fwd.n, cov.n), (2, 1))                     # the cov call is not counted twice


class TestT3Pure(unittest.TestCase):

    def test_rank(self):
        rows = [dict(specimen_id=s, n_train=n, ls_sim_s=t) for s, n, t in
                ((5, 4, 3.0), (1, 2, 9.0), (3, 4, 1.0), (2, 6, 0.5), (4, 4, 3.0))]
        order, picks = T3P.rank(rows)
        self.assertEqual([r["specimen_id"] for r in order], [1, 3, 4, 5, 2])
        self.assertEqual(picks, {"fewest": 1, "middle": 4, "most": 2})

    def test_report_parsers(self):
        self.assertEqual(T3R.hms("33:02:01"), 33 * 3600 + 2 * 60 + 1)
        self.assertTrue(math.isnan(T3R.hms("")))
        rec = T3R.parse_qstat("Job Id: 1.pbs\n    resources_used.cput = 500:00:00\n"
                              "    resources_used.walltime = 25:00:00\n    Output_Path = host:/a/very/long/pa\n\tth/file.o1\n"
                              "    Resource_List.ncpus = 24\n    Exit_status = 0\n")
        self.assertEqual(rec["Output_Path"], "host:/a/very/long/path/file.o1")
        u = T3R.hms(rec["resources_used.cput"]) / (int(rec["Resource_List.ncpus"]) * T3R.hms(rec["resources_used.walltime"]))
        self.assertAlmostEqual(u, 500.0 / (24 * 25.0))
        tmp = tempfile.mkdtemp()
        try:
            log = os.path.join(tmp, "fit.log")
            with open(log, "w") as f:
                f.write("[t3-timing] fit_one_cell start epoch=100.0 cpu_self_s=1\n"
                        "[t3-timing] refine_trf start epoch=160.5 cpu_self_s=1\n"
                        "[t3-timing] refine_trf end epoch=200.0 cpu_self_s=1 wall_s=39.5\n"
                        "[t3-timing] fit_one_cell end epoch=201.0 cpu_self_s=1 wall_s=101.0\n")
            st = T3R.stamps(log)
            self.assertEqual(T3R.first_span(st, "fit_one_cell"), (100.0, 201.0))
            self.assertEqual(T3R.first_span(st, "refine_trf"), (160.5, 200.0))
        finally:
            shutil.rmtree(tmp)

    def test_fit_argv_budget(self):
        a = t3_common.fit_argv("A", "O", "C", 24)
        self.assertEqual(a[a.index("--n-calls") + 1], "300")
        self.assertEqual(a[a.index("--n-initial") + 1], "200")
        self.assertEqual(a[a.index("--refine-starts") + 1], "5")
        self.assertEqual(a[a.index("--refine-max-nfev") + 1], "60")
        self.assertEqual(a[a.index("--arm") + 1], "ih5")
        self.assertEqual(a[a.index("--phase3-subset") + 1], "none")
        self.assertNotIn("--bootstrap-B", a)
        b = t3_common.fit_argv("A", "O", "C", 8, phase3_b=2)
        self.assertEqual((b[b.index("--phase3-subset") + 1], b[b.index("--bootstrap-B") + 1]), ("all", "2"))
        with self.assertRaises(ValueError):
            t3_common.fit_argv("A", "O", "C", 0)

    @unittest.skipUnless(IH_CODE and os.path.isfile(os.path.join(IH_CODE, "run_ih_fit.py")),
                         "ISCRA_IH_CODE (the sci/twins 'Ih Fit' folder) not given")
    def test_fit_argv_accepted_by_run_ih_fit(self):
        py = NRN_PY or sys.executable
        code = ("import sys; sys.path[:0] = [%r, %r]; import t3_common, run_ih_fit as R; "
                "a = R._parse_args(t3_common.fit_argv('/x', '/y', %r, 24)); c = R.resolve_arm_config(a); "
                "print(c.name, a.n_calls, a.n_initial, a.refine, a.refine_starts, a.refine_max_nfev, a.n_workers, "
                "a.phase3_subset, a.F)" % (PKG, IH_CODE, IH_CODE))
        rc, out = run([py, "-c", code], cwd=IH_CODE)
        self.assertEqual(rc, 0, out)
        self.assertIn("ih5 300 200 trf 5 60 24 none 1.9", out)


class TestShell(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="sh_")

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_syntax_and_bytes(self):
        for p in glob.glob(os.path.join(PKG, "*.sh")) + glob.glob(os.path.join(PKG, "*.pbs")):
            rc, out = run(["bash", "-n", p])
            self.assertEqual(rc, 0, "%s: %s" % (p, out))
            self.assertEqual(open(p, "rb").read().count(b"\r"), 0, p)
        for p in glob.glob(os.path.join(PKG, "*.py")) + glob.glob(os.path.join(PKG, "tests", "*.py")):
            bad = [b for b in open(p, "rb").read() if b > 127]
            self.assertEqual(bad, [], p)

    def fake_prep(self, n=3, specimen="529878215"):
        prep = os.path.join(self.tmp, "prep")
        os.makedirs(prep)
        ids = list(range(10, 10 + n))
        json.dump(dict(example_ids=ids, dropped={"99": "x"}), open(os.path.join(prep, "cleaning_%s.json" % specimen), "w"))
        open(os.path.join(prep, "features_%s.csv" % specimen), "w").write("node_id\n")
        for i in ids:
            open(os.path.join(prep, "cleaning_%s_node%d.npz" % (specimen, i)), "wb").write(b"x")
        return prep, ids

    def fake_ws(self):
        """A workstream stand-in holding the two options t2_submit.sh greps for (idempotent)."""
        ws = os.path.join(self.tmp, "ws")
        os.makedirs(os.path.join(ws, "scripts"), exist_ok=True)
        open(os.path.join(ws, "scripts", "infer_nodes.py"), "w").write(
            'r.add_argument("--nodes", default="")\nr.add_argument("--cov-fine-factor", type=int)\n')
        return ws

    def test_t2_submit_dry_run_and_refusals(self):
        fake = FakeEnv(os.path.join(self.tmp, "fake"), {"spine_env": sys.executable})
        prep, ids = self.fake_prep(3)
        out = os.path.join(self.tmp, "out")
        env = fake.env(ISCRA_OUT=out, ISCRA_DIAM_WS=self.fake_ws(), DRY_RUN=1)
        rc, txt = run(["bash", os.path.join(PKG, "t2_submit.sh"), prep], env=env)
        self.assertEqual(rc, 0, txt)
        self.assertIn("[iscra t2] nodes: 3 prepared (1 dropped at the preparation)", txt)
        self.assertIn("-J 0-2 -v T2_RUN_FILE=%s/t2/run_t2.sh" % out, txt)
        self.assertIn("select=1:ncpus=1:mem=4gb", txt)
        self.assertEqual(open(os.path.join(out, "t2", "nodes.txt")).read().split(), [str(i) for i in ids])
        runf = open(os.path.join(out, "t2", "run_t2.sh")).read()
        self.assertIn("--weight-kappa 1.25 --bump-sd 2.0 --starts 1.0\\,1.6 --cov-fine-factor 32 --kernel-width fixed", runf)
        rc, txt = run(["bash", "-c", ". %s; echo \"${T2_ARGS[*]}\"" % os.path.join(out, "t2", "run_t2.sh")])
        self.assertIn("--starts 1.0,1.6 --cov-fine-factor 32", txt)              # the array survives sourcing
        # the probe: one plain job, no array
        rc, txt = run(["bash", os.path.join(PKG, "t2_submit.sh"), prep], env=fake.env(
            ISCRA_OUT=out, ISCRA_DIAM_WS=self.fake_ws(), DRY_RUN=1, T2_PROBE=1))
        self.assertEqual(rc, 0, txt)
        self.assertIn("T2_INDEX=0", txt)
        self.assertNotIn("-J 0-", txt)
        # refusals: a workstream without the options -> 4; no cleaning json -> 3
        bad_ws = os.path.join(self.tmp, "badws")
        os.makedirs(os.path.join(bad_ws, "scripts"))
        open(os.path.join(bad_ws, "scripts", "infer_nodes.py"), "w").write("# old\n")
        rc, txt = run(["bash", os.path.join(PKG, "t2_submit.sh"), prep], env=fake.env(
            ISCRA_OUT=out, ISCRA_DIAM_WS=bad_ws, DRY_RUN=1))
        self.assertEqual(rc, 4, txt)
        os.remove(os.path.join(prep, "cleaning_529878215.json"))
        rc, txt = run(["bash", os.path.join(PKG, "t2_submit.sh"), prep], env=env)
        self.assertEqual(rc, 3, txt)

    def test_t2_fit_node_pbs(self):
        """The job, run with bash and a stub python: the right node, the right command, and a finished node
        skipped; without a run file it refuses (exit 2)."""
        stub = ("#!/bin/bash\necho \"STUB-PY $*\" >> %s/py_calls.txt\n" % self.tmp)
        fake = FakeEnv(os.path.join(self.tmp, "fake"), {"spine_env": stub})
        prep, ids = self.fake_prep(3)
        fit = os.path.join(self.tmp, "fit")
        nodes = os.path.join(self.tmp, "nodes.txt")
        open(nodes, "w").write("".join("%d\n" % i for i in ids))
        runf = os.path.join(self.tmp, "run_t2.sh")
        with open(runf, "w") as f:
            f.write("ISCRA_TESTS=%s\nISCRA_DIAM_WS=%s\nISCRA_DIAM_ENV=spine_env\nT2_PREP=%s\nT2_FIT=%s\n"
                    "T2_NODES=%s\nT2_SPECIMEN=529878215\nT2_ARGS=(--weights allen --starts 1.0,1.6)\n"
                    % (PKG, self.fake_ws(), prep, fit, nodes))
        rc, txt = run(["bash", os.path.join(PKG, "t2_fit_node.pbs")], env=fake.env(T2_RUN_FILE=runf, PBS_ARRAY_INDEX=1))
        self.assertEqual(rc, 0, txt)
        calls = open(os.path.join(self.tmp, "py_calls.txt")).read()
        self.assertIn("t2_time_node.py --ws", calls)
        self.assertIn("--node 11 --out %s/node_11 -- --weights allen --starts 1.0,1.6" % fit, calls)
        open(os.path.join(fit, "node_11", "t2_node_11.json"), "w").write("{}")
        rc, txt = run(["bash", os.path.join(PKG, "t2_fit_node.pbs")], env=fake.env(T2_RUN_FILE=runf, PBS_ARRAY_INDEX=1))
        self.assertEqual(rc, 0, txt)
        self.assertIn("exists, skipped", txt)
        rc, txt = run(["bash", os.path.join(PKG, "t2_fit_node.pbs")], env=fake.env(PBS_ARRAY_INDEX=1))
        self.assertEqual(rc, 2, txt)
        rc, txt = run(["bash", os.path.join(PKG, "t2_fit_node.pbs")], env=fake.env(T2_RUN_FILE=runf, PBS_ARRAY_INDEX=7))
        self.assertEqual(rc, 4, txt)

    @unittest.skipUnless(IH_CODE and NRN_PY and os.path.isfile(os.path.join(IH_CODE, "x86_64", "special")),
                         "ISCRA_IH_CODE (compiled) and ISCRA_NRN_PYTHON not given")
    def test_t3_submit_dry_run(self):
        fake = FakeEnv(os.path.join(self.tmp, "fake"), {"prova": NRN_PY})
        arch = os.path.join(self.tmp, "arch")
        for s in (11, 22, 33):
            os.makedirs(os.path.join(arch, "L3_exc", "specimen_%d" % s))
        out = os.path.join(self.tmp, "out")
        env = fake.env(ISCRA_OUT=out, ISCRA_ARCHIVE=arch, ISCRA_IH_CODE=IH_CODE, DRY_RUN=1, T3_CELLS="11,22,33",
                       T3_PHASE3_B=2)
        rc, txt = run(["bash", os.path.join(PKG, "t3_submit.sh"), "submit"], env=env)
        self.assertEqual(rc, 0, txt)
        self.assertIn("CLI contract: run_ih_fit's parser accepts T3's arguments: arm ih5, n_calls 300, n_initial 200, "
                      "refine trf x 5 starts, max_nfev 60, workers 24, phase3 all", txt)
        self.assertEqual(txt.count("DRY RUN: qsub"), 4)                          # 3 cells x 24 + the middle x 8
        self.assertIn("T3_SID=22,T3_NCPUS=24,T3_PHASE3_B=2,T3_LABEL=22_n24_p3b2", txt)
        self.assertIn("T3_SID=22,T3_NCPUS=8,T3_PHASE3_B=0,T3_LABEL=22_n8", txt)
        self.assertIn("select=1:ncpus=24 -l walltime=96:00:00", txt)
        # refusals: no picks file -> 3; a cell not in the archive -> 3
        rc, txt = run(["bash", os.path.join(PKG, "t3_submit.sh"), "submit"],
                      env=fake.env(ISCRA_OUT=out, ISCRA_ARCHIVE=arch, ISCRA_IH_CODE=IH_CODE, DRY_RUN=1))
        self.assertEqual(rc, 3, txt)
        rc, txt = run(["bash", os.path.join(PKG, "t3_submit.sh"), "submit"],
                      env=fake.env(ISCRA_OUT=out, ISCRA_ARCHIVE=arch, ISCRA_IH_CODE=IH_CODE, DRY_RUN=1, T3_CELLS="11,99"))
        self.assertEqual(rc, 3, txt)

    def test_t3_fit_cell_pbs(self):
        stub = ("#!/bin/bash\necho \"STUB-PY $*\" >> %s/py_calls.txt\nexit 0\n" % self.tmp)
        fake = FakeEnv(os.path.join(self.tmp, "fake"), {"prova": stub})
        arch = os.path.join(self.tmp, "arch")
        os.makedirs(os.path.join(arch, "L3_exc", "specimen_11"))
        code = os.path.join(self.tmp, "code")
        os.makedirs(os.path.join(code, "x86_64"))
        open(os.path.join(code, "x86_64", "special"), "w").write("#!/bin/sh\n")
        os.chmod(os.path.join(code, "x86_64", "special"), 0o755)
        root = os.path.join(self.tmp, "t3")
        runf = os.path.join(self.tmp, "run_t3.sh")
        open(runf, "w").write("ISCRA_TESTS=%s\nISCRA_OUT=%s\nISCRA_ARCHIVE=%s\nISCRA_IH_CODE=%s\nISCRA_IH_ENV=prova\n"
                              "T3_ROOT=%s\nT3_GROUP=L3_exc\n" % (PKG, self.tmp, arch, code, root))
        rc, txt = run(["bash", os.path.join(PKG, "t3_fit_cell.pbs")],
                      env=fake.env(T3_RUN_FILE=runf, T3_SID=11, T3_NCPUS=24, T3_LABEL="11_n24", T3_PHASE3_B=0))
        self.assertEqual(rc, 0, txt)
        link = os.path.join(root, "runs", "11_n24", "archive", "L3_exc_11", "specimen_11")
        self.assertEqual(os.path.realpath(link), os.path.realpath(os.path.join(arch, "L3_exc", "specimen_11")))
        calls = open(os.path.join(self.tmp, "py_calls.txt")).read()
        self.assertIn("t3_run_timed.py --code-dir %s --archive-dir %s/runs/11_n24/archive/L3_exc_11" % (code, root), calls)
        self.assertIn("--n-workers 24 --phase3-b 0", calls)
        rc, txt = run(["bash", os.path.join(PKG, "t3_fit_cell.pbs")],
                      env=fake.env(T3_RUN_FILE=runf, T3_SID=99, T3_NCPUS=24, T3_LABEL="99_n24"))
        self.assertEqual(rc, 3, txt)


@unittest.skipUnless(SLOW, "slow: ISCRA_SLOW=1")
class TestSlow(unittest.TestCase):

    @unittest.skipUnless(DIAM_WS and os.path.isdir(DIAM_WS), "ISCRA_DIAM_WS not given")
    def test_t2_time_node_on_the_synthetic_cell(self):
        tmp = tempfile.mkdtemp(prefix="t2slow_")
        try:
            env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1")
            c = os.path.join(tmp, "c")
            rc, out = run([sys.executable, "scripts/clean_cell.py", "survey", "--synthetic", "--specimen", "0",
                           "--B", "210", "--mu", "1.0", "--out", c], env=env, cwd=DIAM_WS)
            self.assertEqual(rc, 0, out)
            rc, out = run([sys.executable, "scripts/clean_cell.py", "clean", "--synthetic", "--specimen", "0",
                           "--examples", os.path.join(c, "examples_0.json"), "--out", c, "--B", "210", "--mu", "1.0",
                           "--no-clean"], env=env, cwd=DIAM_WS)
            self.assertEqual(rc, 0, out)
            node = json.load(open(os.path.join(c, "cleaning_0.json")))["example_ids"][0]
            o = os.path.join(tmp, "fit")
            rc, out = run([sys.executable, os.path.join(PKG, "t2_time_node.py"), "--ws", DIAM_WS, "--prep-dir", c,
                           "--specimen", "0", "--node", str(node), "--out", o, "--", "--weights", "allen",
                           "--bump-sd", "2.0", "--weight-kappa", "1.25", "--starts", "1.0,1.6",
                           "--cov-fine-factor", "32"], env=env)
            self.assertEqual(rc, 0, out)
            r = json.load(open(os.path.join(o, "t2_node_%d.json" % node)))
            self.assertEqual(r["outcome"], "converged", r)
            self.assertEqual(r["cov_source"], "fine")
            self.assertGreater(r["n_cov"], 0)
            self.assertAlmostEqual(r["t_fit_s"] + r["t_cov_s"], r["seconds"], places=6)
            self.assertLess(abs(r["d_hat_um"] - 0.8), 0.05)                       # the fixture's true d 0.8 um
            print("\n[slow] node %d: %s" % (node, {k: r[k] for k in ("seconds", "t_fit_s", "t_cov_s", "n_cov",
                                                                       "nfev", "peak_rss_mb", "d_hat_um")}))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @unittest.skipUnless(IH_CODE and NRN_PY and os.path.isfile(os.path.join(IH_CODE, "x86_64", "special")),
                         "ISCRA_IH_CODE (compiled) and ISCRA_NRN_PYTHON not given")
    def test_t3_end_to_end(self):
        tmp = tempfile.mkdtemp(prefix="t3slow_")
        try:
            env = dict(os.environ, MPLBACKEND="Agg", OMP_NUM_THREADS="1")
            rc, out = run([NRN_PY, os.path.join(TESTS, "make_t3_fixture.py"), "--code-dir", IH_CODE, "--root", tmp],
                          env=env)
            self.assertEqual(rc, 0, out)
            picks = os.path.join(tmp, "t3", "t3_cells.csv")
            rc, out = run([NRN_PY, os.path.join(PKG, "t3_pick_cells.py"), "--code-dir", IH_CODE, "--archive-dir",
                           os.path.join(tmp, "L3_exc"), "--out", picks], env=env)
            self.assertEqual(rc, 0, out)
            self.assertIn("T3 PICK fewest 900000201 (n_train 2", out)                # D-207: 3 steps -> 1 trained
            self.assertIn("T3 PICK middle 900000202 (n_train 4", out)                # 5 steps -> 3 trained
            self.assertIn("T3 PICK most 900000203 (n_train 6", out)                  # 7 steps -> 5 trained
            run_dir = os.path.join(tmp, "t3", "runs", "900000201_n2")
            arch = os.path.join(run_dir, "archive", "L3_exc_900000201")
            os.makedirs(arch)
            os.symlink(os.path.join(tmp, "L3_exc", "specimen_900000201"), os.path.join(arch, "specimen_900000201"))
            log = os.path.join(run_dir, "fit.log")
            with open(log, "w") as f:
                p = subprocess.run([NRN_PY, os.path.join(PKG, "t3_run_timed.py"), "--code-dir", IH_CODE,
                                    "--archive-dir", arch, "--output-dir", os.path.join(run_dir, "fit"),
                                    "--n-workers", "2", "--budget", "8,5,2,3"], stdout=f, stderr=subprocess.STDOUT,
                                   env=env, timeout=900)
            txt = open(log).read()
            self.assertEqual(p.returncode, 0, txt[-3000:])
            for what in ("fit_one_cell", "refine_trf", "run_ih_fit"):
                self.assertIn("[t3-timing] %s end" % what, txt)
            self.assertTrue(os.path.isfile(os.path.join(run_dir, "fit", "phase2_results.csv")))
            # the report, with a stub qstat
            fake = os.path.join(tmp, "bin")
            os.makedirs(fake)
            with open(os.path.join(fake, "qstat"), "w") as f:
                f.write("#!/bin/bash\nprintf 'Job Id: %%s\\n    resources_used.cput = 00:00:12\\n    resources_used.mem = "
                        "512000kb\\n    resources_used.walltime = 00:00:06\\n    Resource_List.ncpus = 2\\n    "
                        "Exit_status = 0\\n' \"$2\"\n")
            os.chmod(os.path.join(fake, "qstat"), 0o755)
            open(os.path.join(tmp, "t3", "jobs.txt"), "w").write("77.pbs 900000201_n2 now\n")
            rc, out = run([sys.executable, os.path.join(PKG, "t3_report.py"), "--root", os.path.join(tmp, "t3")],
                          env=dict(env, PATH=fake + os.pathsep + env["PATH"]))
            self.assertEqual(rc, 0, out)
            self.assertIn("| 900000201_n2 | 77.pbs | 0 | 2 | 0.00 | 0.00 | 1.000 |", out)
            row = list(csv.DictReader(open(os.path.join(tmp, "t3", "t3_summary.csv"))))[0]
            self.assertEqual(row["n_calls"], "8")
            self.assertGreater(int(row["refine_n_evals"]), 0)
            self.assertGreater(float(row["t_search_s"]), 0)
            self.assertGreater(float(row["t_refine_s"]), 0)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
