"""Smoke test for step 2's entry point, scripts/calibrate_step2.py -- Block 65 in specs/SPEC.md (D-292).

The rendering is replaced: a stand-in pool returns each twin's squared core widths as sigma_r(|k dz - z_i|)^2 + w_i under the
trial table, and the "real" scans of a synthetic survey are the same function at a known table and depths. So the run must give
that table back, and everything around the fits -- the survey's files, step 1's two files, the twins and their split, the
outputs, the store's identity -- is the real code.

Checks
    test_known_answer   three near cells and two far cells, exact widths: the three widths, the slope and the kernel in step2.json
                        [1e-4 um]; the validation twins are not in the fit; their residuals under the calibrated table [1e-4 um]:
                        zero, but past the last knot on the near planes, where the near stage's table is the tangent (D-265)
    test_reference      kernel.csv against kernel.sigma_r on the kernel of step2.json
    test_convergence    not a discretisation (SkipTest)
    test_invariants     evaluation_identity: the same for another role, another max_nfev or diff_step; different for another number of
                        replicates, another scan configuration, another mu; codes.source_digest: unchanged by a comment, changed by a
                        line of a module that an evaluation runs through, unchanged by a figure's
    test_contract       the files written, residuals.csv's columns and rows, codes_<digest>.json, the pool's arguments
    test_progress       the line that says the run is at work: when it is due, what it counts; the readings pass through
    test_determinism    the same run twice: identical step2.json apart from the minutes
    test_edge_cases     a chosen node without a scan; a folder of another identity refused by the store; the command line

Run (from Passive Features/Diameter Re-measurement/)
    python3 tests/smoke/test_smoke_calibrate_step2.py
    python3 -m pytest tests/smoke/test_smoke_calibrate_step2.py -q

Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

import csv
import dataclasses
import functools
import glob
import importlib.metadata
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time
import traceback
import unittest
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
for _p in (WS / "src", WS / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import calibrate_step2 as CS  # noqa: E402
from allen_diameter import codes  # noqa: E402
from allen_diameter.analysis import step2_pool, step2_render  # noqa: E402
from allen_diameter.analysis.calibration import PILOT_RECORD_FIELDS, PlaneScan  # noqa: E402
from allen_diameter.config import default_config  # noqa: E402
from allen_diameter.loading import calibration_io, step2_io  # noqa: E402
from allen_diameter.model import kernel as K  # noqa: E402

SEED = 20270101
TRUTH = dict(sigma0=0.14, theta=(0.31, 0.52, 0.75), gamma=0.55)       # um; gamma um per um
START = dict(theta=(0.36, 0.60, 0.68), gamma=0.40)
NEAR = {101: 4, 102: 4, 103: 2}                                       # cell: nodes
FAR = {101: 3, 104: 3}


def make_rng(seed: int = SEED) -> np.random.Generator:
    return np.random.default_rng(seed)


def width2(trial, cfg, s2, z_um, ks, w):
    """The stand-in's omega (um^2) at planes ks for an axis at z_um: sigma_r(k dz - z)^2 + w."""
    rcfg = step2_render.trial_renderer(cfg.renderer, trial.sigma0_um, trial.theta_um, trial.gamma, s2, trial.stage)
    return K.sigma_r(np.asarray(ks) * cfg.acquisition.dz_um - z_um, rcfg) ** 2 + w


def own_width(cell_id, node_id):
    return 0.002 + 0.0001 * ((cell_id * 7 + node_id) % 13)            # um^2: the tube's own squared width


class StandInPool:
    """Block 57's interface without rendering; keeps what it was given."""
    made = []

    def __init__(self, twins, scan_cfgs, s2cfg, sigma_min_um, workers=1, store=None, log=None):
        self.twins = {(t.cell_id, t.node_id): t for t in twins}
        self.cfgs, self.s2, self.sigma_min_um, self.workers, self.store = scan_cfgs, s2cfg, sigma_min_um, workers, store
        self.items, self.closed = [], False
        StandInPool.made.append(self)

    def evaluate(self, items, keep=True):
        out = []
        for it in items:
            t = self.twins[it.key]
            self.items.append(it)
            asked = np.array(it.planes, dtype=bool)
            om = np.where(asked, width2(it.trial, self.cfgs[t.cell_id], self.s2, it.z_ax_um, t.ks, own_width(*it.key)), np.nan)
            out.append(step2_pool.Reading(omega_um2=om, omega_sd_um2=np.where(asked, 0.01 + 0.002 * np.abs(t.ks - t.k_star), np.nan),
                                          n_ok=np.where(asked, 4, 0), area_gl_um=np.where(asked, 10.0, np.nan),
                                          bg_sd_gl=np.where(asked, 3.0, np.nan)))
        return out

    def release(self, keys=None):
        pass

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def write_survey(folder, rng):
    """A survey with exact scans at TRUTH, step 1's two files, and the list of the nodes. Returns the paths and the axis depths."""
    cfg = default_config()
    s2, dz = cfg.step2, cfg.acquisition.dz_um
    truth = {w: step2_pool.Trial(w, TRUTH["sigma0"], TRUTH["theta"], TRUTH["gamma"] if w == "far" else None) for w in ("near", "far")}
    depths, rows = {}, []
    for sid in sorted(set(NEAR) | set(FAR)):
        scans, records = [], []
        for which, counts, half in (("near", NEAR, 3), ("far", FAR, 16)):
            for j in range(counts.get(sid, 0)):
                nid, k_star = (10 if which == "near" else 50) + j, 20 + j
                z_sub = k_star * dz + 0.03
                z = z_sub + float(rng.uniform(-0.05, 0.05))
                ks = np.arange(k_star - half, k_star + half + 1)
                # near planes follow the near stage's table, the far ones the far stage's: the two agree at the knots
                om = np.where(np.abs(ks - k_star) <= 3, width2(truth["near"], cfg, s2, z, ks, own_width(sid, nid)),
                              width2(truth["far"], cfg, s2, z, ks, own_width(sid, nid)))
                n = ks.size
                scans.append(PlaneScan(node_id=nid, d_hat_um=0.4, phi_rad=0.02, alpha_hat=0.2, k_star=k_star, z_sub_um=z_sub, ks=ks,
                                       z_um=ks * dz, omega_um2=om, vw_um2=om, area_gl_um=np.full(n, 10.0), depth_gl=np.full(n, 20.0),
                                       B_bar=np.full(n, 160.0), status=("ok",) * n, set=which, se_omega_um2=np.full(n, 0.01),
                                       bg_sd_gl=np.full(n, 3.9)))
                pilot = {k: None for k in PILOT_RECORD_FIELDS}
                pilot.update(k_star=k_star, z_sub_um=z_sub, cx_um=100.0, cy_um=100.0, theta_rad=0.3, phi_rad=0.02, B_bar=160.0,
                             mu_hat_per_um=0.5, d_hat_um=0.4, alpha_hat=0.2, fit_status="ok", flags=[], reg_verdict="ON")
                records.append(dict(node_id=nid, set=which, allen_diameter_um=0.35, reasons="", scanned=True, pilot=pilot))
                depths[(sid, nid)] = z
                rows.append((sid, nid))
        path = os.path.join(folder, "survey", str(sid), "calibration", "scans_%d.json" % sid)
        os.makedirs(os.path.dirname(path))
        calibration_io.save_scans(scans, path, dict(config=json.loads(cfg.to_json()), calibration=dataclasses.asdict(cfg.calibration),
                                                    nodes=records))
    files = {k: os.path.join(folder, k) for k in ("calibration.json", "far_fit.json", "chosen.csv")}
    table = dict(kernel_table_delta_um=[0.0] + list(s2.knots_um), kernel_table_sigma_um=[TRUTH["sigma0"]] + list(START["theta"]),
                 sigma_r0_um=TRUTH["sigma0"], kernel_continuation="linear", kernel_continuation_slope=START["gamma"])
    for name in ("calibration.json", "far_fit.json"):
        with open(files[name], "w") as f:
            json.dump(dict(kernel=table), f)
    with open(files["chosen.csv"], "w") as f:
        f.write("specimen_id,node_id\n" + "".join("%d,%d\n" % r for r in rows))
    return os.path.join(folder, "survey"), files, depths


def run_in(folder, out="out", **kw):
    survey, files, depths = write_survey(folder, make_rng())
    result, summ = CS.run(survey, files["chosen.csv"], files["calibration.json"], files["far_fit.json"], os.path.join(folder, out),
                          log=kw.pop("log", lambda m: None), pool_class=StandInPool, **kw)
    return result, summ, depths


@functools.lru_cache(maxsize=None)
def one_run():
    folder = tempfile.mkdtemp(prefix="step2_entry_")
    result, summ, depths = run_in(folder, figures=True)
    return folder, result, summ, depths


# ---------------------------------------------------------------- checks ---

def test_known_answer():
    folder, result, _summ, depths = one_run()
    # exact widths: the solver's own tolerances and the step of its central differences bound the error, far below 1e-4 um
    assert np.allclose(result.near.x, TRUTH["theta"], atol=1e-4), result.near.x
    assert abs(result.far.gamma - TRUTH["gamma"]) < 1e-4, result.far.gamma
    got = step2_io.load_step2(os.path.join(folder, "out", "step2.json"))
    k = got["kernel"]
    assert np.allclose(k["kernel_table_sigma_um"], (TRUTH["sigma0"],) + TRUTH["theta"], atol=1e-4), k
    assert abs(k["kernel_continuation_slope"] - TRUTH["gamma"]) < 1e-4 and k["kernel_continuation"] == "linear", k
    held = {tuple(x) for x in got["meta"]["validation"]}
    assert held and not held & set(result.near.keys) and not held & set(result.far.keys), held
    for key, z in zip(result.near.keys, result.near.z_um):
        assert abs(z - depths[key]) < 1e-3, (key, z, depths[key])
    with open(os.path.join(folder, "out", "residuals.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    # the widths are exact, so a validation twin differs from its node only where the two stages' tables do: on a near plane that lies
    # past the last knot the near stage goes on along the spline's tangent, the calibrated table with the fitted slope (D-265)
    cfg = default_config()
    final = step2_pool.Trial("far", TRUTH["sigma0"], TRUTH["theta"], TRUTH["gamma"])
    seen = {"within": 0, "past": 0}
    for r in rows:
        if r["role"] == "validation" and r["entered"] == "True":
            key = (int(r["cell_id"]), int(r["node_id"]))
            k = 20 + key[1] % 10 + int(r["offset"])                # write_survey's k*
            twin = math.sqrt(width2(final, cfg, cfg.step2, depths[key], np.array([k]), own_width(*key))[0])
            assert abs(float(r["residual_um"]) - (float(r["width_um"]) - twin)) < 1e-4, (r, twin)
            past = abs(k * cfg.acquisition.dz_um - depths[key]) > cfg.step2.knots_um[-1]
            assert abs(float(r["residual_um"])) < (0.05 if past else 1e-4), r
            seen["past" if past else "within"] += 1
    assert min(seen.values()) > 0, seen


def test_reference():
    folder, *_ = one_run()
    k = step2_io.load_step2(os.path.join(folder, "out", "step2.json"))["kernel"]
    rcfg = dataclasses.replace(default_config().renderer, kernel_family=k["kernel_family"],
                               kernel_table_delta_um=tuple(k["kernel_table_delta_um"]), sigma_r0_um=k["sigma_r0_um"],
                               kernel_table_sigma_um=tuple(k["kernel_table_sigma_um"]), kernel_continuation=k["kernel_continuation"],
                               kernel_continuation_slope=k["kernel_continuation_slope"])
    with open(os.path.join(folder, "out", "kernel.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    d = np.array([float(r["delta_um"]) for r in rows])
    s = np.array([float(r["sigma_um"]) for r in rows])
    assert d[0] == 0.0 and abs(d[-1] - 16 * 0.28) < 0.02 and np.all(np.diff(d) > 0), d[[0, -1]]
    assert np.allclose(s, K.sigma_r(d, rcfg), atol=2e-6), np.abs(s - K.sigma_r(d, rcfg)).max()      # written with 6 digits


def test_convergence():
    raise unittest.SkipTest("not a discretisation")


def test_invariants():
    with tempfile.TemporaryDirectory() as d:
        survey, files, _ = write_survey(d, make_rng())
        cfg = default_config()
        s2 = cfg.step2
        twins, cfgs = CS.load_twins(survey, step2_io.read_chosen_nodes(files["chosen.csv"]), s2, log=lambda m: None)
        sm = CS.narrowest_blur(step2_io.load_start(files["calibration.json"], files["far_fit.json"]), s2)
        assert sm == dict(near=0.065, far=0.065), sm
        base = CS.evaluation_identity(twins, cfgs, s2, sm)
        assert json.loads(json.dumps(base)) == json.loads(json.dumps(base, sort_keys=True)) and len(base["twins"]) == len(twins)
        same = [CS.evaluation_identity([dataclasses.replace(t, role="validation") for t in twins], cfgs, s2, sm),
                CS.evaluation_identity(twins, cfgs, dataclasses.replace(s2, max_nfev=3, diff_step_z_um=0.5, weights="none"), sm)]
        assert all(x == base for x in same), "a fit's own setting or a role changed the identity"
        t0 = twins[0]
        other = [CS.evaluation_identity(twins, cfgs, dataclasses.replace(s2, noise_replicates=5), sm),
                 CS.evaluation_identity([dataclasses.replace(t0, mu_per_um=t0.mu_per_um * 1.01)] + list(twins[1:]), cfgs, s2, sm),
                 CS.evaluation_identity(twins, {**cfgs, t0.cell_id: dataclasses.replace(cfgs[t0.cell_id], renderer=dataclasses.replace(
                     cfgs[t0.cell_id].renderer, jpeg_quality=80))}, s2, sm),
                 CS.evaluation_identity(twins, cfgs, s2, dict(near=0.07, far=0.065))]
        assert all(x != base for x in other), [x == base for x in other]
        # the source: a copy of src/, then one change at a time
        src = os.path.join(d, "src")
        shutil.copytree(WS / "src", src, ignore=shutil.ignore_patterns("__pycache__"))
        probe = "import sys; sys.path.insert(0, %r); from allen_diameter import codes; print(codes.source_digest(%r))" % (src, CS.EVALUATED_BY)

        def digest():
            import subprocess
            p = subprocess.run([sys.executable, "-B", "-c", probe], capture_output=True, text=True)
            assert p.returncode == 0, p.stderr
            return p.stdout.strip()
        first = digest()
        assert first == codes.source_digest(CS.EVALUATED_BY) == base["source"], first

        def append(path, text):
            with open(os.path.join(src, "allen_diameter", path), "a") as f:
                f.write(text)
        append("model/render.py", "\n# a comment\n")
        append("plotting/step2_figures.py", "\nX = 1\n")
        append("config.py", "\nX = 1\n")
        assert digest() == first, "a comment, a figure or the configuration's file changed the source an evaluation runs through"
        append("model/render.py", "\nX = 1\n")
        assert digest() != first, "a line of the renderer did not change it"


def test_contract():
    folder, result, summ, _ = one_run()
    out = os.path.join(folder, "out")
    for name in ("step2.json", "residuals.csv", "kernel.csv", "codes_%s.json" % codes.digest()):
        assert os.path.getsize(os.path.join(out, name)) > 0, name
    assert len(glob.glob(os.path.join(out, "figures", "*.png"))) >= 4
    assert os.path.exists(os.path.join(out, "evaluations", "identity.json"))
    from allen_diameter.analysis import step2_report
    with open(os.path.join(out, "residuals.csv"), newline="") as f:
        r = csv.DictReader(f)
        assert tuple(r.fieldnames) == step2_report.ROW_FIELDS, r.fieldnames
        n = len(list(r))
    assert n == sum(NEAR.values()) * 7 + sum(FAR.values()) * 33, n
    pool = StandInPool.made[0]
    assert pool.closed and pool.workers == 1 and pool.sigma_min_um == dict(near=0.065, far=0.065) and pool.store is not None
    got = step2_io.load_step2(os.path.join(out, "step2.json"))
    assert got["meta"]["codes"] == codes.digest() and set(got["meta"]["chosen_nodes"]) == {"101", "102", "103", "104"}
    assert set(got["step2"]) == set(json.loads(json.dumps(summ, default=str)))
    with open(os.path.join(out, "sessions.jsonl")) as f:
        last = json.loads(f.read().splitlines()[-1])
    assert last["codes"] == codes.digest() and last["versions"]["numpy"] == np.__version__ and last["workers"] == 1, last
    with tempfile.TemporaryDirectory() as d:
        said = []
        CS.session_record(d, 2, "x", said.append)
        assert said == []
        path = os.path.join(d, "sessions.jsonl")
        with open(path) as f:
            text = f.read().replace(np.__version__, "0.1")
        with open(path, "w") as f:
            f.write(text)
        CS.session_record(d, 2, "x", said.append)
        assert len(said) == 1 and "numpy 0.1 -> %s" % np.__version__ in said[0], said


def test_progress():
    lines, asked, freed, stored = [], [], [], [0]

    class Pool:
        def evaluate(self, items, keep=True):
            asked.append((items, keep))
            stored.append(stored[-1] + len(items))
            return ["r%d" % i for i in items]

        def release(self, keys=None):
            freed.append(keys)

    class Store:
        def __len__(self):
            return stored[-1]
    told = CS.Told(Pool(), Store(), lines.append, every_s=0.0)
    assert told.evaluate([1, 2, 3], keep=False) == ["r1", "r2", "r3"] and told.evaluate([4]) == ["r4"]
    told.release([7])
    assert asked == [([1, 2, 3], False), ([4], True)] and freed == [[7]], (asked, freed)
    assert len(lines) == 2 and "3 twins measured" in lines[0] and "4 measurements stored" in lines[1], lines
    quiet = CS.Told(Pool(), Store(), lines.append, every_s=60.0)
    quiet.evaluate([5])
    assert len(lines) == 2, lines


def test_determinism():
    a = []
    for _ in range(2):
        with tempfile.TemporaryDirectory() as d:
            run_in(d, figures=False)
            got = step2_io.load_step2(os.path.join(d, "out", "step2.json"))
            got["meta"] = {k: v for k, v in got["meta"].items() if k not in ("minutes_this_session", "survey_dir", "calibration", "far_fit")}
            a.append(json.dumps(got, sort_keys=True))
    assert a[0] == a[1]


def test_edge_cases():
    with tempfile.TemporaryDirectory() as d:
        survey, files, _ = write_survey(d, make_rng())
        with open(files["chosen.csv"], "a") as f:
            f.write("101,999\n")
        args = (survey, files["chosen.csv"], files["calibration.json"], files["far_fit.json"])
        try:
            CS.run(*args, os.path.join(d, "a"), log=lambda m: None, pool_class=StandInPool, figures=False)
        except ValueError as e:
            assert "999" in str(e) and "101" in str(e), e
        else:
            raise AssertionError("a chosen node without a scan was accepted")
    with tempfile.TemporaryDirectory() as d:
        run_in(d, figures=False)
        path = os.path.join(d, "out", "evaluations", "identity.json")
        with open(path) as f:
            identity = json.load(f)
        text = json.dumps(identity)
        assert "noise_replicates" in text
        with open(path, "w") as f:
            f.write(text.replace('"noise_replicates": 4', '"noise_replicates": 3'))
        args = [os.path.join(d, x) for x in ("survey", "chosen.csv", "calibration.json", "far_fit.json", "out")]
        try:
            CS.run(*args, log=lambda m: None, pool_class=StandInPool, figures=False)
        except ValueError as e:
            assert "settings" in str(e) or "noise_replicates" in str(e), e
        else:
            raise AssertionError("evaluations made under other settings were accepted")
        seen = []
        saved, CS.run = CS.run, lambda *a, **k: seen.append(a)
        try:
            assert CS.main(["run", "--survey-dir", "s", "--chosen-nodes", "n", "--calibration", "c", "--far-fit", "f", "--out", "o",
                            "--workers", "3"]) == 0
        finally:
            CS.run = saved
        assert seen == [("s", "n", "c", "f", "o", 3, "")], seen


# ---------------------------------------------------------------- runner ---

def main():
    checks = [(name, obj) for name, obj in globals().items() if name.startswith("test_") and callable(obj)]
    print("== %s" % Path(__file__).name)
    print("python %s, %s" % (platform.python_version(), ", ".join("%s %s" % (p, importlib.metadata.version(p)) for p in ("numpy", "scipy", "matplotlib"))))
    results = []
    for name, func in checks:
        t0 = time.perf_counter()
        try:
            func()
            status, detail = "PASS", ""
        except unittest.SkipTest as exc:
            status, detail = "SKIP", str(exc)
        except AssertionError as exc:
            status, detail = "FAIL", "%s\n%s" % (exc, traceback.format_exc())
        except Exception:
            status, detail = "ERROR", traceback.format_exc()
        results.append((name, status, time.perf_counter() - t0, detail))
    for name, status, seconds, detail in results:
        print("%-5s  %-18s %8.3fs  %s" % (status, name, seconds, detail.strip().splitlines()[0] if detail else ""))
    for name, status, _s, detail in results:
        if status in ("FAIL", "ERROR"):
            print("\n---- %s: %s\n%s" % (status, name, detail.strip()))
    counts = {s: sum(1 for r in results if r[1] == s) for s in ("PASS", "FAIL", "ERROR", "TODO", "SKIP")}
    print("\n-- " + ", ".join("%d %s" % (n, s.lower()) for s, n in counts.items()))
    return 1 if counts["FAIL"] + counts["ERROR"] else 0


if __name__ == "__main__":
    sys.exit(main())
