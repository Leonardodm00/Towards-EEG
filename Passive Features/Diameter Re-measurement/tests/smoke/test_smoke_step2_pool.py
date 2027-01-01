"""Smoke test for the twins' evaluations -- Block 57 in specs/SPEC.md (section 5, "Step 2, wave 2"; D-292):
analysis/step2_pool.py (worker processes that hold the prepared twins) and loading/step2_store.py (the store on disk).

Checks (the oracles of the Block 57 entry first)
    test_known_answer      evaluate_one: widths at the knots and beyond them written out by hand; NaN and n_ok 0 in a
                           plane not asked for
    test_reference         the direct call, one worker and two workers: bit-identical readings, in the items' order
    test_invariants        two processes: each twin prepared once and always in one process, the far twins on both, one
                           thread each; release and keep False free the prepared twins; a reading does not depend on
                           the other items of its call
    test_determinism       a second pool on the same folder prepares and evaluates nothing and returns the same arrays
    test_store_identity    another identity is refused, naming the field
    test_store_files       dtypes and shapes survive; a truncated .npz is skipped with a message and its evaluations are
                           made again; a write that is cut leaves no file under its final name
    test_blur_out_of_range a trial that asks for a blur the twin was not prepared for gives a reading without a width on
                           every plane, stored like any other, and no error; the rest of the call is as without it; no
                           other exception is taken for it (amendment 1)
    test_failure           an exception names the twin and its text comes through, with one worker and with two; the other
                           readings are stored and the pool goes on; a process that ends, a store that cannot be written
    test_noise             one call of noise_to_put_in per camera configuration; the camera's fields are all in the key
    test_contract          item_key by hand; shapes and dtypes; the arrays returned are the caller's own
    test_edge_cases        each refusal; an item that asks for no plane; no item
    test_real_functions    the first oracles again with Blocks 54 and 55 themselves, on a thin short near twin and a far
                           one; skipped while these blocks are not in their wave 2 form
    test_convergence       not a discretisation: skipped

The stand-ins (below) have the contract's signatures of step2_render.prepare_twin, step2_measure.noise_to_put_in and
step2_measure.twin_statistics, and no optics: a plane's "image" is its blur, sigma_r(k dz - z | T), and its core width
that blur squared + d^2 / 16 + a noise draw. They stand in the two modules while a check runs; a worker process puts them
there itself, when it unpickles the configuration of the test (StandInConfig). What they do they write, with the process's
number, into a journal file, which is how a check sees what was done where.

Not covered: Ctrl-C, and the memory that release gives back to the system (both were tried by hand with real prepared arrays
when the block was written: the commit's message).

Run (from Passive Features/Diameter Re-measurement/)
    python tests/smoke/test_smoke_step2_pool.py
        Prints the environment and a PASS / FAIL / ERROR / TODO / SKIP table,
        then the full message of every failure. Exit code 1 if any check
        failed, errored or is still TODO.
    python -m pytest tests/smoke/test_smoke_step2_pool.py -q

Keep this file pure ASCII so it survives transfer to the cluster.
"""
from __future__ import annotations

import contextlib
import dataclasses
import functools
import gc
import importlib.metadata
import inspect
import io
import json
import math
import multiprocessing
import os
import platform
import re
import shutil
import sys
import tempfile
import time
import traceback
import unittest
import weakref
from pathlib import Path
from unittest import mock

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one thread here as in the workers
    os.environ.setdefault(_name, "1")

import numpy as np  # noqa: E402
from numpy.testing import assert_allclose, assert_array_equal  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = HERE.parent.parent / "src"
for _p in (SRC, HERE):                      # HERE: a worker process imports this file by its name
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from allen_diameter.analysis import step2_measure, step2_pool as P, step2_render  # noqa: E402
from allen_diameter.analysis.step2_pool import Item, Reading, Trial, TwinPool  # noqa: E402
from allen_diameter.analysis.step2_render import TwinStack  # noqa: E402
from allen_diameter.analysis.step2_twins import Twin  # noqa: E402
from allen_diameter.config import Step2Config, default_config  # noqa: E402
from allen_diameter.loading.step2_store import EvaluationStore  # noqa: E402
from allen_diameter.model import kernel  # noqa: E402

SEED = 20261127  # Step2Config.seed
REPORT_PACKAGES = ("numpy", "scipy")
ARTIFACT_DIR = Path(__file__).resolve().parent / "artifacts"
_SAVED_ARTIFACTS = []  # files written by check_close during this run


# --------------------------------------------------------------- helpers ---

def make_rng(seed: int = SEED) -> np.random.Generator:
    """Fresh generator, to be passed explicitly to the code under test."""
    return np.random.default_rng(seed)


def check_close(name, actual, expected, rtol=1e-12, atol=0.0):
    """numpy.testing.assert_allclose that keeps the evidence on failure.

    On failure both arrays are saved to ARTIFACT_DIR/<name>.npz before the
    AssertionError propagates. Justify rtol and atol at the call site
    (float64 roundoff, discretisation-error estimate, statistical spread).
    """
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    try:
        assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=name)
    except AssertionError:
        ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
        path = ARTIFACT_DIR / f"{safe_name}.npz"
        np.savez(path, actual=actual, expected=expected)
        _SAVED_ARTIFACTS.append(path)
        raise


def observed_order(h, err):
    """Least-squares slope p of log e(h) = log C + p * log h.

    h: step sizes (any order); err: positive errors e(h) at those steps.
    """
    h = np.asarray(h, dtype=float)
    err = np.asarray(err, dtype=float)
    if np.any(err <= 0.0):
        raise ValueError("observed_order needs strictly positive errors")
    slope, _intercept = np.polyfit(np.log(h), np.log(err), 1)
    return float(slope)


# ------------------------------------------------------- the stand-ins ---

@dataclasses.dataclass(frozen=True)
class StandInConfig(Step2Config):
    """Step 2's settings for the checks with the stand-ins. journal: the file they write into; fail, die: the node whose
    rendering raises, or ends its process. Unpickled, so in a worker process, it puts the stand-ins in their place."""
    journal: str = ""
    fail: int = -1
    die: int = -1

    def __reduce__(self):
        return _unpickled, (dataclasses.asdict(self),)


_WHERE = ["here"]                           # "spawned" in a worker process: a forked one would have unpickled nothing


def _unpickled(fields):                     # a worker calls these two; noise_to_put_in is called by the pool itself
    step2_render.prepare_twin = prepare_twin
    step2_measure.twin_statistics = twin_statistics
    _WHERE[0] = "spawned"
    return StandInConfig(**fields)


def _note(journal, what, key):
    """A line of the journal: what, cell, node, process, "<here or spawned>,<threads>"; one write, so that the processes do
    not mix their lines."""
    how = "%s,%s" % (_WHERE[0], os.environ.get("OPENBLAS_NUM_THREADS"))
    with open(journal, "a") as f:
        f.write("%s %d %d %d %s\n" % (what, key[0], key[1], os.getpid(), how))


class PreparedTwin:
    """Block 54's PreparedTwin without its optics: the image of plane k is one row of two pixels, sigma_r(k dz - z) and k."""

    def __init__(self, twin, cfg, s2cfg, sigma_min_um):
        self.key, self.res0_um = (twin.cell_id, twin.node_id), cfg.acquisition.res0_um
        self.left, self.top, self.width, self.height = 10, 20, 2, 1
        self.sigma_min_um = sigma_min_um
        self.sigma_max_um = s2cfg.sigma_max_far_um if twin.set == "far" else s2cfg.sigma_max_near_um
        self.nbytes = 1000
        self._dz_um, self._s2cfg, self._self = cfg.acquisition.dz_um, s2cfg, self     # refers to itself: see _Bench.release
        _note(s2cfg.journal, "prepare", self.key)
        weakref.finalize(self, _note, s2cfg.journal, "free", self.key).atexit = False

    def render(self, rcfg_trial, z_ax_um, ks):
        _note(self._s2cfg.journal, "render", self.key)
        if self.key[1] == self._s2cfg.fail:
            raise ValueError("damaged arrays")                                # not a BlurOutOfRange, which is a ValueError
        if self.key[1] == self._s2cfg.die:
            os._exit(3)
        ks = np.asarray(ks, dtype=np.int64)
        sigma = kernel.sigma_r(ks * self._dz_um - z_ax_um, rcfg_trial)
        if sigma.min() < self.sigma_min_um or sigma.max() > self.sigma_max_um:
            raise step2_render.BlurOutOfRange("a blur outside [%g, %g] um" % (self.sigma_min_um, self.sigma_max_um))
        return TwinStack(tau=np.stack([sigma, ks.astype(float)], axis=1)[:, None, :], ks=ks, left=self.left, top=self.top,
                         res0_um=self.res0_um)


def prepare_twin(twin, cfg, s2cfg, sigma_min_um):
    return PreparedTwin(twin, cfg, s2cfg, sigma_min_um)


NOISE_CALLS = []                            # of noise_to_put_in: (how many SDs, the JPEG quality, the seed)


def noise_to_put_in(sd_gl, rcfg, seed):
    NOISE_CALLS.append((np.asarray(sd_gl).size, rcfg.jpeg_quality, seed))
    return 1.25 * np.asarray(sd_gl, dtype=float) + 0.01 * rcfg.jpeg_quality


def twin_statistics(twin, stack, scan_cfg, s2cfg, noise_sd_gl, planes=None):
    """The mean and SD over the replicates of sigma^2 + d^2 / 16 + 1e-3 x draw x SD, the draws Block 55's own."""
    n, sd = len(twin.ks), np.asarray(noise_sd_gl, dtype=float)
    planes = np.ones(n, dtype=bool) if planes is None else np.asarray(planes, dtype=bool)
    assert_array_equal(stack.ks, np.asarray(twin.ks)[planes])
    assert_array_equal(stack.tau[:, 0, 1], stack.ks)
    replicates = s2cfg.noise_replicates if np.any(sd) else 1
    draws = np.array([[g.normal() for g in step2_measure.noise_rngs(twin, n, s2cfg, r)] for r in range(replicates)])
    omega = (stack.tau[:, 0, 0] ** 2 + twin.d_um ** 2 / 16.0)[None, :] + 1e-3 * (draws * sd)[:, planes]
    out = {name: np.full(n, np.nan) for name in ("omega_um2", "omega_sd_um2", "area_gl_um", "bg_sd_gl")}
    out["omega_um2"][planes] = omega.mean(axis=0)
    if replicates > 1:
        out["omega_sd_um2"][planes] = omega.std(axis=0, ddof=1)
    out["area_gl_um"][planes] = twin.mu_per_um * scan_cfg.renderer.jpeg_quality
    out["bg_sd_gl"][planes] = sd[planes]
    out["n_ok"] = np.where(planes, replicates, 0)
    return out


def with_stand_ins(check):
    """The check run with the stand-ins in the two modules, and with a folder of its own (removed afterwards)."""
    @functools.wraps(check)
    def run():
        folder = tempfile.mkdtemp(prefix="step2_pool_")
        del NOISE_CALLS[:]
        try:
            with mock.patch.object(step2_render, "prepare_twin", prepare_twin, create=True), \
                    mock.patch.object(step2_measure, "noise_to_put_in", noise_to_put_in, create=True), \
                    mock.patch.object(step2_measure, "twin_statistics", twin_statistics):
                check(Path(folder))
        finally:
            gc.collect()                    # the stand-ins still held write their last line before the folder goes
            shutil.rmtree(folder, ignore_errors=True)
    del run.__wrapped__                     # pytest would take the check's argument for a fixture
    return run


# ------------------------------------------------------------ fixtures ---

SIGMA0, THETA, GAMMA, DZ = 0.08, (0.15, 0.39, 0.56), 0.79, 0.28            # um, um, um per um, um
NEAR, FAR = Trial("near", SIGMA0, THETA), Trial("far", SIGMA0, THETA, GAMMA)
NEAR2 = Trial("near", SIGMA0, (0.14, 0.35, 0.60))
SIGMA_MIN = {"near": 0.06, "far": 0.06}
# Outside what the twins are prepared for (amendment 1): in focus 0.05 um, below SIGMA_MIN; 16 planes from focus 0.56 +
# 3 (4.48 - 0.84) = 11.5 um, above sigma_max_far_um = 9 (and at 9 planes 5.6 um, inside).
TOO_NARROW, TOO_WIDE = Trial("near", 0.05, THETA), Trial("far", SIGMA0, THETA, 3.0)


def _twin(node_id, set_="near", cell_id=7, role="train", d_um=0.4, sd_gl=3.9):
    """A twin whose scan has the planes k* +- 3 (near) or +- 16 (far), k* = 100 + node_id, its axis in the plane k*; the SDs
    of its planes' backgrounds rise from sd_gl by 0.1 gl a plane."""
    half, k_star = 3 if set_ == "near" else 16, 100 + node_id
    ks = np.arange(-half, half + 1) + k_star
    one = np.ones(ks.size)
    return Twin(cell_id=cell_id, node_id=node_id, set=set_, role=role, d_um=d_um, mu_per_um=1.5, k_star=k_star,
                z_sub_um=k_star * DZ, cx_um=50.0, cy_um=60.0, theta_rad=0.3, phi_rad=0.1, B_pilot_gl=200.0,
                d_pilot_um=d_um, alpha_pilot=1.5 * d_um, ks=ks, B_gl=200.0 * one,
                noise_sd_gl=sd_gl + 0.1 * np.arange(ks.size), omega_um2=0.1 * one, se_omega_um2=0.01 * one,
                area_gl_um=one, status=("ok",) * ks.size)


def _item(twin, trial=NEAR, dz=0.0, planes=None):
    """The twin under the trial, its axis dz (um) from the pilot's depth; planes None: all."""
    return Item((twin.cell_id, twin.node_id), trial, twin.z_sub_um + dz,
                (True,) * len(twin.ks) if planes is None else tuple(bool(p) for p in planes))


def _inner(twin, most=3, least=0):
    """The planes least <= |k - k*| <= most."""
    j = np.abs(twin.ks - twin.k_star)
    return (j >= least) & (j <= most)


def _five():
    """Three near twins and two far ones, in no order; the second cell was scanned with other settings."""
    return [_twin(11), _twin(21, "far", d_um=0.7), _twin(12, cell_id=8), _twin(22, "far", cell_id=8, d_um=0.65), _twin(13)]


def _scan_cfgs():
    """Cell 7: the default. Cell 8: another kernel table and another JPEG quality."""
    cfg = default_config()
    other = dataclasses.replace(cfg.renderer, kernel_table_sigma_um=(0.08, 0.09, 0.13, 0.27, 0.45, 0.62), jpeg_quality=70)
    return {7: cfg, 8: dataclasses.replace(cfg, renderer=other)}


def _settings(folder, name="journal", **fields):
    return StandInConfig(journal=str(folder / name), **fields)


def _journal(s2cfg, what=None):
    """[(what, key, process, "<here or spawned>,<threads>")] so far; only the lines `what`."""
    if not os.path.exists(s2cfg.journal):
        return []
    rows = [line.split() for line in Path(s2cfg.journal).read_text().splitlines()]
    return [(r[0], (int(r[1]), int(r[2])), int(r[3]), r[4]) for r in rows if what in (None, r[0])]


def _many_items(twins):
    """Two tables and three depths per twin, some on part of the planes, some twice, and one or two trials that the prepared
    twin refuses; not in the order of the twins."""
    items = []
    for t in twins:
        items += [_item(t), _item(t, NEAR2, 0.05, _inner(t, 2)), _item(t, NEAR, -0.1, _inner(t)), _item(t, TOO_NARROW)]
        if t.set == "far":
            items += [_item(t, FAR, 0.02, _inner(t, 16, 4)), _item(t, FAR, 0.02, _inner(t, 9, 4)),
                      _item(t, TOO_WIDE, 0.0, _inner(t, 16, 4))]
    return [items[i] for i in np.random.default_rng(0).permutation(len(items))] + items[:4]


def _assert_no_width(reading, n):
    """NaN in each of the n planes, no replicate."""
    for name in Reading.__dataclass_fields__:
        a, none = getattr(reading, name), np.zeros(n, dtype=np.int64) if name == "n_ok" else np.full(n, np.nan)
        assert a.dtype == none.dtype, (name, a.dtype)
        assert_array_equal(a, none, err_msg=name)


def _assert_same(a, b, what=""):
    """Bit-identical readings: values (NaN where NaN), shapes and dtypes."""
    for name in Reading.__dataclass_fields__:
        x, y = getattr(a, name), getattr(b, name)
        assert x.dtype == y.dtype and x.shape == y.shape, (what, name, x.dtype, y.dtype, x.shape, y.shape)
        assert x.tobytes() == y.tobytes(), "%s %s: %s is not %s" % (what, name, x, y)


def _raises(kind, *texts):
    """A block that has to raise `kind` with every one of the texts in its message."""
    @contextlib.contextmanager
    def block():
        try:
            yield
        except kind as exc:
            missing = [t for t in texts if t not in str(exc)]
            assert not missing, "%r is not in the message: %s" % (missing, exc)
        else:
            raise AssertionError("no %s was raised" % kind.__name__)
    return block()


# ---------------------------------------------------------------- checks ---

@with_stand_ins
def test_known_answer(folder):
    # The trial's axis depth in the plane k* (the pilot's is 0.13 um off): the defocus of plane k* + j is j x 0.28 um, so
    # sigma_r is sigma0, theta_1, theta_2, theta_3 at |j| = 0 to 3 (the knots) and, in the far stage, theta_3 +
    # gamma (0.28 |j| - 0.84) beyond them. Without noise the stand-in's width is sigma_r^2 + d^2 / 16. rtol 1e-12: the knots
    # are read back to 1e-13 (SPEC Block 4, amendment 4).
    s2, cfg = _settings(folder), default_config()
    at_knots = np.array([0.08, 0.15, 0.39, 0.56])
    near, far = (dataclasses.replace(t, z_sub_um=t.z_sub_um + 0.13) for t in (_twin(11), _twin(21, "far", d_um=0.7)))
    got = P.evaluate_one(prepare_twin(near, cfg, s2, 0.06), near, _item(near, NEAR, -0.13), np.zeros(7), cfg, s2)
    check_close("near_widths", got.omega_um2, at_knots[[3, 2, 1, 0, 1, 2, 3]] ** 2 + 0.4 ** 2 / 16, rtol=1e-12)
    assert_array_equal(got.n_ok, np.ones(7, dtype=int))                     # no noise: one replicate, no SD
    assert np.isnan(got.omega_sd_um2).all()
    j = np.abs(np.arange(-16, 17))
    noise = np.linspace(1.0, 4.0, 33)
    asked = (j >= 4) & (j <= 12)
    got = P.evaluate_one(prepare_twin(far, cfg, s2, 0.06), far, _item(far, FAR, -0.13, asked), noise, cfg, s2)
    check_close("far_noise", got.bg_sd_gl[asked], noise[asked], rtol=0.0)   # the SDs put in, plane by plane
    for name in ("omega_um2", "omega_sd_um2", "area_gl_um", "bg_sd_gl"):
        assert_array_equal(np.isfinite(getattr(got, name)), asked, err_msg=name)
    assert_array_equal(got.n_ok, np.where(asked, 4, 0))                     # noise_replicates
    got = P.evaluate_one(prepare_twin(far, cfg, s2, 0.06), far, _item(far, FAR, -0.13, asked), 0.0 * noise, cfg, s2)
    beyond = 0.56 + 0.79 * (0.28 * j[asked] - 0.84)
    check_close("far_widths", got.omega_um2[asked], beyond ** 2 + 0.7 ** 2 / 16, rtol=1e-12)


def _direct(twins, scan_cfgs, s2cfg, items):
    """The readings without a pool: each twin prepared here, the noise of each twin from its own call."""
    by_key = {(t.cell_id, t.node_id): t for t in twins}
    ready = {key: step2_render.prepare_twin(t, scan_cfgs[key[0]], s2cfg, SIGMA_MIN[t.set]) for key, t in by_key.items()}
    noise = {key: step2_measure.noise_to_put_in(t.noise_sd_gl, scan_cfgs[key[0]].renderer, s2cfg.noise_curve_seed)
             for key, t in by_key.items()}
    return [P.evaluate_one(ready[i.key], by_key[i.key], i, noise[i.key], scan_cfgs[i.key[0]], s2cfg) for i in items]


@with_stand_ins
def test_reference(folder):
    twins, cfgs, s2 = _five(), _scan_cfgs(), _settings(folder)
    items = _many_items(twins)
    direct = _direct(twins, cfgs, s2, items)
    for workers in (1, 2):
        with TwinPool(twins, cfgs, s2, SIGMA_MIN, workers=workers) as pool:
            got = pool.evaluate(items)
        assert len(got) == len(items)
        for i, (a, b) in enumerate(zip(got, direct)):
            _assert_same(a, b, "workers %d, item %d" % (workers, i))
    for r, i in zip(direct, items):
        assert np.isfinite(r.omega_um2).sum() == (0 if i.trial in (TOO_NARROW, TOO_WIDE) else sum(i.planes)), (i, r)


def test_convergence():
    raise unittest.SkipTest("not a discretisation: the block hands work to processes and keeps what comes back")


@with_stand_ins
def test_invariants(folder):
    twins, cfgs, s2 = _five(), _scan_cfgs(), _settings(folder)
    keys = sorted((t.cell_id, t.node_id) for t in twins)

    def done(journal, what):
        return sorted(key for _w, key, _p, _t in _journal(journal, what))
    with mock.patch.dict(os.environ, {"OPENBLAS_NUM_THREADS": "5"}):
        os.environ.pop("OMP_NUM_THREADS", None)
        before, said = dict(os.environ), []
        with TwinPool(twins, cfgs, s2, SIGMA_MIN, workers=2, log=said.append) as pool:
            one_by_one = [pool.evaluate([i])[0] for i in _many_items(twins)[:6]]
            pool.evaluate(_many_items(twins))
            pool.evaluate([_item(t, NEAR2, 0.11) for t in twins])
            assert dict(os.environ) == before, "the caller's environment was changed"
            # each twin prepared once, and always read in the process that prepared it; the far twins (7, 21) and (8, 22) in
            # different processes, neither of them this one; the numerical libraries there have one thread, here they have more
            assert done(s2, "prepare") == keys, _journal(s2, "prepare")
            at = {key: process for _w, key, process, _t in _journal(s2, "prepare")}
            assert all(at[key] == process for _w, key, process, _t in _journal(s2, "render"))
            assert at[(7, 21)] != at[(8, 22)] and len(set(at.values())) == 2 and os.getpid() not in at.values(), at
            assert {how for _w, _k, _p, how in _journal(s2)} == {"spawned,1"}, _journal(s2)
            assert sum("prepared in" in line for line in said) == len(twins), said
            # release: these twins and no other are freed, before it returns
            pool.release([(7, 21), (7, 11)])
            assert done(s2, "free") == [(7, 11), (7, 21)], _journal(s2, "free")
            # keep False: the twin prepared for the call, (7, 11), is freed; (7, 13) was there and stays
            pool.evaluate([_item(twins[0], NEAR, 0.21), _item(twins[4], NEAR, 0.21)], keep=False)
            assert done(s2, "prepare") == sorted(keys + [(7, 11)]), _journal(s2, "prepare")
            assert done(s2, "free") == [(7, 11), (7, 11), (7, 21)], _journal(s2, "free")
            pool.release()
            assert done(s2, "free") == done(s2, "prepare"), _journal(s2)
    assert multiprocessing.active_children() == []
    # alone or with others, in this process or in two: the same reading
    for a, b in zip(one_by_one, _direct(twins, cfgs, s2, _many_items(twins)[:6])):
        _assert_same(a, b, "alone")
    # one worker: with keep False a twin is freed before the next one is prepared
    s1 = _settings(folder, "one")
    with TwinPool(twins, cfgs, s1, SIGMA_MIN) as pool:
        pool.evaluate([_item(twins[0]), _item(twins[2]), _item(twins[0], NEAR2)], keep=False)
        assert [(what, key[1]) for what, key, _p, _t in _journal(s1)] == [
            ("prepare", 11), ("render", 11), ("render", 11), ("free", 11), ("prepare", 12), ("render", 12), ("free", 12)]
        pool.evaluate([_item(twins[1], FAR)])
        assert (7, 21) not in done(s1, "free")
        pool.release([(7, 21)])
        assert (7, 21) in done(s1, "free")


@with_stand_ins
def test_determinism(folder):
    twins, cfgs, s2 = _five(), _scan_cfgs(), _settings(folder)
    items, identity = _many_items(twins), {"step2": {"seed": SEED}}
    with TwinPool(twins, cfgs, s2, SIGMA_MIN, store=EvaluationStore(folder / "e", identity)) as pool:
        first = pool.evaluate(items)
        made = len(_journal(s2, "render"))
        again = pool.evaluate(items)
        assert len(_journal(s2, "render")) == made == len({P.item_key(i) for i in items}) < len(items)     # nothing twice
    assert len(list((folder / "e").glob("*.npz"))) == 1                                      # one file per call
    store, calls = EvaluationStore(folder / "e", identity), len(NOISE_CALLS)
    assert len(store) == made
    s3 = _settings(folder, "second")
    with TwinPool(twins, cfgs, s3, SIGMA_MIN, workers=2, store=store) as pool:
        second = pool.evaluate(items[::-1])[::-1]
        assert _journal(s3) == [] and multiprocessing.active_children() == [] and len(NOISE_CALLS) == calls
    for i, (a, b, c) in enumerate(zip(first, again, second)):
        _assert_same(a, b, "asked again, item %d" % i)
        _assert_same(a, c, "second pool, item %d" % i)
    # without a store the pool remembers by itself
    s4 = _settings(folder, "memory")
    with TwinPool(twins, cfgs, s4, SIGMA_MIN) as pool:
        for r in pool.evaluate(items):
            r.omega_um2[:] = -1.0                                             # the caller's arrays, not the pool's
        for a, b in zip(first, pool.evaluate(items)):
            _assert_same(a, b, "no store")
        assert len(_journal(s4, "render")) == made
    # a long call stores what is back on the way: one file per twin when the interval is 0
    with mock.patch.object(P, "_STORE_EVERY_S", 0.0):
        with TwinPool(twins, cfgs, s2, SIGMA_MIN, store=EvaluationStore(folder / "f", identity)) as pool:
            pool.evaluate(items)
    assert len(list((folder / "f").glob("*.npz"))) == len(twins)
    assert len(EvaluationStore(folder / "f", identity)) == made


@with_stand_ins
def test_store_identity(folder):
    identity = {"step2": {"noise_replicates": 4, "knots_um": (0.28, 0.56, 0.84)}, "codes": "0123456789ab",
                "cells": {7: {"gain": 1.0}, 8: {"gain": 1.0}},
                "twins": [{"node": 11, "d_um": 0.4}, {"node": 12, "d_um": np.float64(0.5)}]}
    EvaluationStore(folder / "e", identity).put({"a": {"x": np.arange(3)}})
    as_json = json.loads((folder / "e" / "identity.json").read_text())
    assert as_json["step2"]["knots_um"] == [0.28, 0.56, 0.84] and as_json["cells"]["7"] == {"gain": 1.0}, as_json
    for again in (identity, as_json):                                         # tuples or lists, 7 or "7": one identity
        assert len(EvaluationStore(str(folder / "e"), again)) == 1

    def other(**change):
        return dict(as_json, **change)
    for new, texts in (
            (other(step2={"noise_replicates": 8, "knots_um": [0.28, 0.56, 0.84]}), ["step2.noise_replicates", "4", "8"]),
            (other(codes="ba9876543210"), ["codes", "0123456789ab", "ba9876543210"]),
            (other(cells={"7": {"gain": 1.0}, "8": {"gain": 1.5}}), ["cells.8.gain"]),
            (other(cells={"7": {"gain": 1.0}}), ["cells.8"]),
            (other(more=1), ["more"]),
            (other(twins=as_json["twins"][:1]), ["twins", "2 entries", "1 now"]),
            (other(twins=[{"node": 11, "d_um": 0.4}, {"node": 12, "d_um": 0.5000000000000001}]), ["twins[1].d_um"])):
        with _raises(ValueError, str(folder / "e"), *texts):
            EvaluationStore(folder / "e", new)
    with _raises(ValueError, "b0", "and 5 more"):
        EvaluationStore(folder / "e", other(**{"b%d" % i: i for i in range(15)}))
    assert len(EvaluationStore(folder / "e", identity)) == 1                  # the refusals changed nothing
    (folder / "e" / "identity.json").write_text("{")
    with _raises(ValueError, "identity.json"):
        EvaluationStore(folder / "e", identity)
    (folder / "e" / "identity.json").unlink()
    with _raises(ValueError, "identity.json"):                                # evaluations of unknown settings
        EvaluationStore(folder / "e", identity)


@with_stand_ins
def test_store_files(folder):
    said = []
    store = EvaluationStore(folder / "new" / "e", {"a": 1}, said.append)
    assert store.put({}) is None and len(store) == 0 and store.get("a") is None
    assert os.listdir(folder / "new" / "e") == ["identity.json"]
    nan = np.frombuffer(b"\x01\x00\x00\x00\x00\x00\xf8\x7f")                  # a NaN with a payload of its own
    one = {"k|1": {"omega_um2": np.array([0.1, np.nan, -0.0, np.inf]), "n_ok": np.array([4, 0, 3, 4]), "nan": nan},
           "k|2, 'x'": {"omega_um2": np.zeros((0,)), "n_ok": np.int32(5), "m": np.arange(6.0).reshape(2, 3)}}
    path = store.put(one)
    assert os.path.dirname(path) == str(folder / "new" / "e") and path.endswith(".npz") and os.path.exists(path)
    paths = [path] + [store.put({"k%d" % i: {"omega_um2": np.array([i / 3.0])}}) for i in range(3)]
    assert len(set(paths)) == 4 and len(store) == 5
    back = EvaluationStore(folder / "new" / "e", {"a": 1}, said.append)
    assert len(back) == 5 and said == [], said
    for st in (store, back):
        for key, arrays in one.items():
            got = st.get(key)
            assert list(got) == list(arrays)
            for name, a in arrays.items():
                assert got[name].dtype == np.asarray(a).dtype and got[name].shape == np.shape(a), (key, name, got[name])
                assert got[name].tobytes() == np.asarray(a).tobytes(), (key, name, got[name])
        st.get("k|1")["n_ok"][:] = 9                                          # the caller's copy, not the store's
        assert_array_equal(st.get("k|1")["n_ok"], [4, 0, 3, 4])
    with _raises(TypeError, "bad"):
        store.put({"bad": {"x": np.array([None, "a"], dtype=object)}})
    # a write that is cut: nothing under a final name, and the next session reads the rest without a word
    def cut(f, **arrays):
        f.write(b"PK\x03\x04 and then the session ends")
        raise KeyboardInterrupt
    with mock.patch.object(np, "savez", cut), _raises(KeyboardInterrupt):
        store.put({"late": {"omega_um2": np.ones(3)}})
    assert sorted(f for f in os.listdir(folder / "new" / "e") if f.endswith(".npz")) == sorted(map(os.path.basename, paths))
    assert store.get("late") is None
    assert len(EvaluationStore(folder / "new" / "e", {"a": 1}, said.append)) == 5 and said == [], said
    # truncated, empty and foreign files: each skipped with a message that names it, the others read
    whole = Path(paths[1]).read_bytes()
    foreign = io.BytesIO()
    np.savez(foreign, a=np.arange(3))
    for content in (whole[:len(whole) // 2], whole[:-1], b"", b"hello", foreign.getvalue()):
        Path(paths[1]).write_bytes(content)
        del said[:]
        st = EvaluationStore(folder / "new" / "e", {"a": 1}, said.append)
        assert len(st) == 4 and st.get("k0") is None and st.get("k1") is not None
        assert len(said) == 1 and os.path.basename(paths[1]) in said[0], said
        assert len(EvaluationStore(folder / "new" / "e", {"a": 1})) == 4       # and without a log
    # a pool makes the evaluations of a truncated file again, and only those
    twins, cfgs, s2 = _five(), _scan_cfgs(), _settings(folder)
    with TwinPool(twins, cfgs, s2, SIGMA_MIN, store=EvaluationStore(folder / "p", {})) as pool:
        first = pool.evaluate([_item(twins[0]), _item(twins[2])]) + pool.evaluate([_item(twins[4])])
    lost = min((folder / "p").glob("*.npz"), key=lambda f: f.stat().st_size)       # the file of the one reading
    lost.write_bytes(lost.read_bytes()[:-30])
    s3 = _settings(folder, "again")
    with TwinPool(twins, cfgs, s3, SIGMA_MIN, store=EvaluationStore(folder / "p", {})) as pool:
        for a, b in zip(pool.evaluate([_item(twins[0]), _item(twins[2]), _item(twins[4])]), first):
            _assert_same(a, b, "after a truncated file")
    assert [key for _w, key, _p, _t in _journal(s3, "render")] == [(7, 13)], _journal(s3)


@with_stand_ins
def test_blur_out_of_range(folder):
    twins, cfgs, s2, said = _five(), _scan_cfgs(), _settings(folder), []
    near, far = twins[0], twins[1]
    ask = [_item(near, TOO_NARROW), _item(near), _item(far, TOO_WIDE, 0.0, _inner(far, 16, 4)),
           _item(far, TOO_WIDE, 0.0, _inner(far, 9, 4)), _item(twins[2])]
    store = EvaluationStore(folder / "e", {})
    with TwinPool(twins, cfgs, s2, SIGMA_MIN, store=store, log=said.append) as pool:
        got = pool.evaluate(ask)
    # no width on any plane, whichever the planes are on which the blur is out of range; no error, and nothing said of one
    _assert_no_width(got[0], 7)
    _assert_no_width(got[2], 33)
    assert not any("failed" in line for line in said), said
    # the rest of the call, the same twins under it included, is what it is without the two; so is the table that is too wide
    # at 16 planes on the planes where it is not
    kept = [1, 3, 4]
    for i, r in zip(kept, _direct(twins, cfgs, s2, [ask[i] for i in kept])):
        _assert_same(got[i], r, "item %d" % i)
        assert_array_equal(np.isfinite(r.omega_um2), np.array(ask[i].planes), err_msg="item %d" % i)
    # it is stored like any other: another pool renders nothing
    assert len(store) == len(ask)
    s3 = _settings(folder, "second")
    with TwinPool(twins, cfgs, s3, SIGMA_MIN, store=EvaluationStore(folder / "e", {})) as pool:
        for i, (a, b) in enumerate(zip(pool.evaluate(ask), got)):
            _assert_same(a, b, "from the store, item %d" % i)
    assert _journal(s3) == [], _journal(s3)

    # BlurOutOfRange and no other exception, its base class ValueError least of all
    class Refuses:
        def __init__(self, exc):
            self.exc = exc

        def render(self, rcfg_trial, z_ax_um, ks):
            raise self.exc
    _assert_no_width(P.evaluate_one(Refuses(step2_render.BlurOutOfRange("")), near, _item(near), np.ones(7), cfgs[7], s2), 7)
    for exc in (ValueError("another refusal"), FloatingPointError("overflow"), MemoryError("no room")):
        with _raises(type(exc), str(exc)):
            P.evaluate_one(Refuses(exc), near, _item(near), np.ones(7), cfgs[7], s2)


@with_stand_ins
def test_failure(folder):
    twins, cfgs = _five(), _scan_cfgs()
    ask = [_item(twins[i]) for i in (1, 3, 0, 4, 2)]                          # the far ones, then (7, 11), (7, 13), (8, 12)
    for workers in (1, 2):
        s2, said = _settings(folder, "fail%d" % workers, fail=13), []
        store = EvaluationStore(folder / ("e%d" % workers), {})
        with TwinPool(twins, cfgs, s2, SIGMA_MIN, workers=workers, store=store, log=said.append) as pool:
            try:
                pool.evaluate(ask)
            except RuntimeError as exc:
                text, cause = str(exc), str(exc.__cause__)
            else:
                raise AssertionError("nothing was raised")
            assert "(7, 13)" in text and "ValueError: damaged arrays" in text, text
            assert "in render" in cause, cause                               # the traceback in the process
            assert any("(7, 13) failed" in line for line in said), said
            # what was made is stored: with one worker all that came before, with two at least the far twins, asked for first
            have = [store.get(P.item_key(i)) is not None for i in ask]
            assert have[:2] == [True, True] and not have[3] and len(store) == sum(have), have
            assert workers == 2 or have == [True, True, True, False, False], have
            assert len(pool.evaluate(ask[:3] + ask[4:])) == 4                # the pool goes on
        s3 = _settings(folder, "mended%d" % workers)
        with TwinPool(twins, cfgs, s3, SIGMA_MIN, store=EvaluationStore(folder / ("e%d" % workers), {})) as pool:
            pool.evaluate(ask)
        assert [key for _w, key, _p, _t in _journal(s3, "render")] == [(7, 13)], _journal(s3)
    # a process that ends before it answers; the pool starts another for the next call
    s2 = _settings(folder, "die", die=13)
    with TwinPool(twins, cfgs, s2, SIGMA_MIN, workers=2) as pool:
        with _raises(RuntimeError, "(7, 13)", "ended before it answered", "exit code 3"):
            pool.evaluate([ask[3]])
        for a, b in zip(pool.evaluate(ask[:3]), _direct(twins, cfgs, s2, ask[:3])):
            _assert_same(a, b, "after a process ended")

    # a store that cannot be written ends the call and closes the pool: answers may still be under way
    class Full:
        def get(self, key):
            return None

        def put(self, entries):
            raise OSError("no space left on device")
    with mock.patch.object(P, "_STORE_EVERY_S", 0.0):
        pool = TwinPool(twins, cfgs, _settings(folder, "full"), SIGMA_MIN, workers=2, store=Full())
        with _raises(OSError, "no space left"):
            pool.evaluate(ask)
    assert multiprocessing.active_children() == []
    with _raises(RuntimeError, "closed"):
        pool.evaluate(ask)


@with_stand_ins
def test_noise(folder):
    # cells 7 and 9 share the camera and not the kernel table, cell 8 has another JPEG quality: two curves, on all the SDs of
    # the twins that share each; every twin gets its own planes' values back (the stand-in works value by value)
    cfgs = _scan_cfgs()
    cfgs[9] = dataclasses.replace(cfgs[8], renderer=dataclasses.replace(cfgs[8].renderer, jpeg_quality=85))
    twins = _five() + [_twin(14, cell_id=9, sd_gl=2.7)]
    s2 = _settings(folder)
    with TwinPool(twins, cfgs, s2, SIGMA_MIN) as pool:
        assert NOISE_CALLS == []                                              # not before it is needed
        for t in twins:
            got = pool.noise_in_gl((t.cell_id, t.node_id))
            assert got.shape == t.ks.shape and got.dtype == np.float64
            check_close("noise_in", got, 1.25 * t.noise_sd_gl + (0.7 if t.cell_id == 8 else 0.85), rtol=1e-14)
            got[:] = -1.0                                                     # the caller's copy
        reading = pool.evaluate([_item(twins[2])])[0]
        check_close("noise_used", reading.bg_sd_gl, 1.25 * twins[2].noise_sd_gl + 0.7, rtol=1e-14)
    assert sorted(NOISE_CALLS) == [(7 + 33, 70, s2.noise_curve_seed), (7 + 33 + 7 + 7, 85, s2.noise_curve_seed)], NOISE_CALLS
    # the camera's fields are those that model/camera.py reads: one added there has to be added here
    read = set(re.findall(r"rcfg\.(\w+)", (SRC / "allen_diameter" / "model" / "camera.py").read_text()))
    assert read == set(P._CAMERA_FIELDS) | {"noise_sd_gl"}, read


@with_stand_ins
def test_contract(folder):
    item = Item((571624532, 19937), Trial("near", 0.08, (0.1536, 0.3924, 0.562)), 35.25, (True, False, True))
    text = "571624532,19937|near|0.08|0.1536,0.3924,0.562|None|35.25|101"
    assert P.item_key(item) == text, P.item_key(item)
    same = Item((np.int64(571624532), np.int32(19937)), Trial("near", np.float64(0.08), np.array([0.1536, 0.3924, 0.562])),
                np.float64(35.25), np.array([True, False, True]))
    assert P.item_key(same) == text, P.item_key(same)
    far = Trial("far", 0.08, (0.1536, 0.3924, 0.562), 0.79)
    change = dataclasses.replace
    others = [change(item, key=(571624532, 19938)), change(item, key=(571624533, 19937)), change(item, trial=far),
              change(item, trial=change(far, gamma=0.8)), change(item, planes=(True, True, True)),
              change(item, z_ax_um=math.nextafter(35.25, 36.0)),              # the next number is another evaluation
              change(item, trial=change(item.trial, sigma0_um=math.nextafter(0.08, 1.0))),
              change(item, trial=change(item.trial, theta_um=(0.1536, 0.3924, math.nextafter(0.562, 1.0))))]
    assert len({text} | {P.item_key(i) for i in others}) == 1 + len(others), others
    twins, cfgs, s2 = _five(), _scan_cfgs(), _settings(folder)
    ask = [_item(twins[1], FAR, 0.0, _inner(twins[1], 16, 4)), _item(twins[0])]
    with TwinPool(twins, cfgs, s2, SIGMA_MIN, store=EvaluationStore(folder / "e", {})) as pool:
        got = pool.evaluate(ask)
        for r, i, n in zip(got, ask, (33, 7)):
            assert isinstance(r, Reading)
            for name in Reading.__dataclass_fields__:
                a = getattr(r, name)
                assert a.shape == (n,) and a.dtype == (np.int64 if name == "n_ok" else np.float64), (name, a.shape, a.dtype)
                assert_array_equal(np.isfinite(a) & (a != 0), np.array(i.planes), err_msg=name)
        got[1].omega_um2[:] = 0.0                                             # the caller's own arrays
        assert pool.evaluate(ask)[1].omega_um2.min() > 0.0


@with_stand_ins
def test_edge_cases(folder):
    twins, cfgs, s2 = _five(), _scan_cfgs(), _settings(folder)
    with _raises(ValueError, "(7, 11)"):
        TwinPool(twins + [_twin(11)], cfgs, s2, SIGMA_MIN)
    with _raises(ValueError, "[8]"):
        TwinPool(twins, {7: cfgs[7]}, s2, SIGMA_MIN)
    with _raises(ValueError, "far"):
        TwinPool(twins, cfgs, s2, {"near": 0.06})
    for workers in (0, -1, 1.5):
        with _raises(ValueError, "workers"):
            TwinPool(twins, cfgs, s2, SIGMA_MIN, workers=workers)
    with TwinPool(twins, cfgs, s2, SIGMA_MIN) as pool:
        assert pool.evaluate([]) == []
        with _raises(ValueError, "(7, 99)"):
            pool.evaluate([dataclasses.replace(_item(twins[0]), key=(7, 99))])
        with _raises(ValueError, "(7, 99)"):
            pool.release([(7, 99)])
        with _raises(ValueError, "(7, 99)"):
            pool.noise_in_gl((7, 99))
        with _raises(ValueError, "(7, 11)", "6 planes", "7"):
            pool.evaluate([_item(twins[0], planes=(True,) * 6)])
        _assert_no_width(pool.evaluate([_item(twins[0], planes=(False,) * 7)])[0], 7)     # no plane asked for: nothing is
        assert _journal(s2) == [], _journal(s2)                                           # prepared
        # a trial that cannot be: Block 54's refusals come through with the twin's key
        for trial, why in ((Trial("middle", 0.08, THETA), "stage"), (Trial("far", 0.08, THETA), "gamma"),
                           (Trial("near", 0.08, (0.15, 0.39, -0.56)), "theta_um")):
            with _raises(RuntimeError, "(7, 11)", "ValueError", why):
                pool.evaluate([_item(twins[0], trial)])
        pool.release()                                                        # twice, and on a pool with nothing prepared
        pool.release()
    with _raises(RuntimeError, "closed"):
        pool.evaluate([])
    pool.close()

    # twin_statistics over the stack's planes instead of the scan's: refused, not taken for another plane's widths
    def wrong(twin, stack, scan_cfg, s2cfg, noise_sd_gl, planes=None):
        return {name: np.ones(len(stack.ks)) for name in Reading.__dataclass_fields__}
    with mock.patch.object(step2_measure, "twin_statistics", wrong), TwinPool(twins, cfgs, s2, SIGMA_MIN) as pool:
        with _raises(RuntimeError, "(7, 11)", "(5,)", "7 planes"):
            pool.evaluate([_item(twins[0], planes=_inner(twins[0], 2))])


def _arguments(function):
    return [(p.name, p.default) for p in inspect.signature(function).parameters.values() if p.name != "self"]


def test_real_functions():
    # The oracles above with Blocks 54 and 55 themselves: a thin near twin and a far one, each on a small crop, a short tube,
    # a coarse grid and few condenser rays (equality is checked, not accuracy), a few planes, two noise replicates.
    missing = [what for what, there in (
        ("step2_render.prepare_twin", hasattr(step2_render, "prepare_twin")),
        ("step2_measure.noise_to_put_in", hasattr(step2_measure, "noise_to_put_in")),
        ("step2_measure.twin_statistics(noise_sd_gl)", "noise_sd_gl" in dict(_arguments(step2_measure.twin_statistics))))
        if not there]
    if missing:
        raise unittest.SkipTest("Blocks 54 and 55 are not in their wave 2 form here: no " + ", ".join(missing))
    # the stand-ins take the arguments of the functions they stand for (which may have more, with a default)
    for mine, real in ((prepare_twin, step2_render.prepare_twin), (noise_to_put_in, step2_measure.noise_to_put_in),
                       (twin_statistics, step2_measure.twin_statistics),
                       (PreparedTwin.render, step2_render.PreparedTwin.render)):
        a, b = _arguments(mine), _arguments(real)
        assert b[:len(a)] == a and all(default is not inspect.Parameter.empty for _n, default in b[len(a):]), (a, b)

    base = default_config()
    h = base.acquisition.res0_um / 4
    cfg = dataclasses.replace(
        base, calibration=dataclasses.replace(base.calibration, patch_half_um=8.0, far_profile_half_um=6.0),
        renderer=dataclasses.replace(base.renderer, ray_n_rho=2, ray_n_psi=4, dzeta_um=0.05, h_g_um_thin=h, h_g_um_thick=h))
    cfgs = {7: cfg, 8: cfg}
    s2 = Step2Config(box_half_near_um=3.5, box_half_far_um=6.5, tube_half_length_um=10.0, noise_replicates=2)
    near, far = _twin(11, d_um=0.3), _twin(22, "far", cell_id=8, d_um=0.65)
    items = [_item(far, FAR, 0.05, np.isin(far.ks - far.k_star, (-9, -5, 6))), _item(near),
             _item(near, NEAR2, 0.07, _inner(near, 1)), _item(far, NEAR, 0.0, _inner(far, 1)), _item(near, NEAR2, -0.07),
             _item(near, TOO_NARROW), _item(far, TOO_WIDE, 0.0, _inner(far, 16, 14))]
    try:
        from threadpoolctl import threadpool_limits as held_to                # numpy may have been loaded with more threads
    except ImportError:
        held_to = contextlib.nullcontext
    folder = Path(tempfile.mkdtemp(prefix="step2_pool_"))
    try:
        with held_to(1):
            direct = _direct([near, far], cfgs, s2, items)
            for r, i in zip(direct[:-2], items):                              # a core fit may fail in a plane asked for
                there, asked = np.isfinite(r.omega_um2), np.array(i.planes)
                assert there.sum() >= 2 and not there[~asked].any() and not r.n_ok[~asked].any(), (i, r)
            _assert_no_width(direct[-2], 7)                                   # the two blurs out of range (amendment 1)
            _assert_no_width(direct[-1], 33)
            for workers in (1, 2):
                store = EvaluationStore(folder / ("e%d" % workers), {"step2": dataclasses.asdict(s2)})
                with TwinPool([near, far], cfgs, s2, SIGMA_MIN, workers=workers, store=store) as pool:
                    got = pool.evaluate(items, keep=False)
                for i, (a, b) in enumerate(zip(got, direct)):
                    _assert_same(a, b, "workers %d, item %d" % (workers, i))
        with mock.patch.object(step2_render, "prepare_twin", side_effect=AssertionError("prepared again")):
            store = EvaluationStore(folder / "e2", {"step2": dataclasses.asdict(s2)})
            with TwinPool([near, far], cfgs, s2, SIGMA_MIN, store=store) as pool:
                for a, b in zip(pool.evaluate(items), direct):
                    _assert_same(a, b, "from the store")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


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
