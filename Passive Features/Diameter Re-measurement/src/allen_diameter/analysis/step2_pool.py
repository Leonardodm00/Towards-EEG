"""The twins' evaluations -- Block 57 in specs/SPEC.md (section 5, "Step 2, wave 2"; D-292).

One evaluation is a twin's squared core widths under a trial table at a trial axis depth. Each twin is prepared once
(Block 54, amendment 1) and kept by one process; a store on disk (loading/step2_store.py) keeps every evaluation, so that
nothing is computed twice. No file access here.

    with TwinPool(twins, scan_cfgs, s2cfg, {"near": 0.06, "far": 0.06}, workers=4, store=store, log=print) as pool:
        readings = pool.evaluate([Item((cell_id, node_id), Trial("near", 0.08, (0.15, 0.39, 0.56)), z_um, planes), ...])

A process is asked for one twin at a time, with all the items of the call that concern it. What comes back goes into the
store at the end of the call, and in a long call every _STORE_EVERY_S. An evaluation that fails ends the call: nothing more
is asked for, the evaluations under way in the other processes are waited for and stored, then RuntimeError is raised with
the twin's key and the exception's text (its cause: the traceback in the process). The pool can be used on. Anything else,
Ctrl-C or a store that cannot be written, ends the processes at once and closes the pool. A trial that asks for a blur the
twin was not prepared for is no failure: its reading has no width, and is stored like any other (amendment 1).

What the calling script has to see to. With workers > 1 every process imports it: its work stands under
if __name__ == "__main__". With workers = 1 the numerical libraries keep the threads they have there, and a matrix product
differs in its last digits with their number: readings equal to a worker's bit for bit need one thread there too
(OMP_NUM_THREADS = 1 and the like, set before numpy is imported).

Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

import ctypes
import gc
import multiprocessing
import os
import signal
import sys
import time
import traceback
from dataclasses import dataclass
from multiprocessing import connection
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import step2_measure, step2_render

Key = Tuple[int, int]                                     # (cell_id, node_id)

_STORE_EVERY_S = 60.0                                     # seconds of a call after which what is back goes into the store
# the variables from which the numerical libraries read their number of threads, when they are loaded
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS")


@dataclass(frozen=True)
class Trial:
    """A trial table: stage "near" (tangent beyond the last knot, gamma None) or "far" (linear with slope gamma, um per
    um); sigma0_um = sigma_r(0) (um); theta_um: the widths at step2.knots_um (um)."""
    stage: str
    sigma0_um: float
    theta_um: Tuple[float, ...]
    gamma: Optional[float] = None


@dataclass(frozen=True)
class Item:
    """One evaluation asked for: the twin's key, the trial, the axis depth (um), and planes, n bools over twin.ks."""
    key: Key
    trial: Trial
    z_ax_um: float
    planes: Tuple[bool, ...]


@dataclass(frozen=True)
class Reading:
    """Block 55's twin_statistics for one item: (n,) arrays over twin.ks; NaN (n_ok 0) in a plane not asked for, and in every
    plane when the twin was not prepared for the trial's blur (amendment 1)."""
    omega_um2: np.ndarray
    omega_sd_um2: np.ndarray
    n_ok: np.ndarray
    area_gl_um: np.ndarray
    bg_sd_gl: np.ndarray


# [[KC2-ITEMKEY-01]] what makes two evaluations the same
def item_key(item: Item) -> str:
    """The item as one string, every number by repr: equal strings, equal evaluations (the store's key).
    "<cell>,<node>|<stage>|<sigma0>|<theta, by commas>|<gamma or None>|<z_ax>|<a 0 or 1 per plane>"."""
    t = item.trial
    return "|".join(("%d,%d" % (item.key[0], item.key[1]), t.stage, repr(float(t.sigma0_um)),
                     ",".join(repr(float(x)) for x in t.theta_um), repr(None if t.gamma is None else float(t.gamma)),
                     repr(float(item.z_ax_um)), "".join("1" if p else "0" for p in item.planes)))
# [[/KC2-ITEMKEY]]


# [[KC2-READING-01]] a twin's core widths under a trial table at an axis depth
def evaluate_one(prepared, twin, item: Item, noise_in_gl, scan_cfg, s2cfg) -> Reading:
    """step2_render.trial_renderer(scan_cfg.renderer, ...) for item.trial; prepared.render at item.z_ax_um on the planes
    asked for; step2_measure.twin_statistics under scan_cfg with the SDs noise_in_gl (n,) gl.
    No width in any plane (NaN, n_ok 0) for an item that asks for no plane, which needs none of this, and for a blur that
    prepared refuses (step2_render.BlurOutOfRange, no other exception): a step of the fit far from the solution can ask for
    one (amendment 1)."""
    ks, planes, t = np.asarray(twin.ks), np.asarray(item.planes, dtype=bool), item.trial
    nan = np.full(ks.size, np.nan)
    no_width = Reading(nan, nan.copy(), np.zeros(ks.size, dtype=np.int64), nan.copy(), nan.copy())
    if not planes.any():
        return no_width
    rcfg = step2_render.trial_renderer(scan_cfg.renderer, t.sigma0_um, t.theta_um, t.gamma, s2cfg, t.stage)
    try:
        stack = prepared.render(rcfg, item.z_ax_um, ks[planes])
    except step2_render.BlurOutOfRange:
        return no_width
    got = step2_measure.twin_statistics(twin, stack, scan_cfg, s2cfg, noise_in_gl, planes)
    out = Reading(omega_um2=np.asarray(got["omega_um2"], dtype=np.float64),
                  omega_sd_um2=np.asarray(got["omega_sd_um2"], dtype=np.float64),
                  n_ok=np.asarray(got["n_ok"], dtype=np.int64),
                  area_gl_um=np.asarray(got["area_gl_um"], dtype=np.float64),
                  bg_sd_gl=np.asarray(got["bg_sd_gl"], dtype=np.float64))
    bad = {name: a.shape for name, a in vars(out).items() if a.shape != ks.shape}
    if bad:
        raise ValueError("twin_statistics gave %s for a scan of %d planes" % (bad, ks.size))
    return out
# [[/KC2-READING]]


# [[KC2-NOISEIN-01]] noise put into the twins' planes, one curve per camera
# what model/camera.py reads of a renderer's configuration, besides the noise SD that is put in
_CAMERA_FIELDS = ("background_B_gl", "black_level_gl", "gain", "bit_depth", "jpeg", "jpeg_quality", "jpeg_qtables")


def _noise_put_in(twins, scan_cfgs, s2cfg) -> Dict[Key, np.ndarray]:
    """{key: (n,) gl} for twins {key: Twin}: step2_measure.noise_to_put_in, called once per camera configuration on the
    real planes' SDs of all the twins that have it."""
    cameras: Dict[tuple, List[Key]] = {}
    for key in twins:
        rcfg = scan_cfgs[key[0]].renderer
        cameras.setdefault(tuple(getattr(rcfg, name) for name in _CAMERA_FIELDS), []).append(key)
    out: Dict[Key, np.ndarray] = {}
    for keys in cameras.values():
        sd = [np.asarray(twins[key].noise_sd_gl, dtype=np.float64) for key in keys]
        put_in = step2_measure.noise_to_put_in(np.concatenate(sd), scan_cfgs[keys[0][0]].renderer, s2cfg.noise_curve_seed)
        out.update(zip(keys, np.split(np.asarray(put_in, dtype=np.float64), np.cumsum([a.size for a in sd])[:-1])))
    return out
# [[/KC2-NOISEIN]]


class _Bench:
    """The prepared twins of one process, and what it does when asked. With workers = 1 the pool uses it directly, by the
    methods it also finds at a _Worker: send (here the request is carried out at once), recv, end."""
    gone = False

    def __init__(self, s2cfg, sigma_min_um):
        self._s2cfg, self._sigma_min_um, self._prepared, self._answer = s2cfg, sigma_min_um, {}, None

    def evaluate(self, twin, scan_cfg, noise_in_gl, items, keep):
        """(the items' readings, the seconds the twin took to prepare; None when it was there)."""
        key, seconds = (int(twin.cell_id), int(twin.node_id)), None
        if key not in self._prepared:
            start = time.perf_counter()
            self._prepared[key] = step2_render.prepare_twin(twin, scan_cfg, self._s2cfg, self._sigma_min_um[twin.set])
            seconds = time.perf_counter() - start
        try:
            return [evaluate_one(self._prepared[key], twin, item, noise_in_gl, scan_cfg, self._s2cfg)
                    for item in items], seconds
        finally:
            if seconds is not None and not keep:
                self.release([key])

    def release(self, keys):
        """Free these twins, and give their memory back to the system: the twins of two stages do not fit in it together."""
        for key in keys:
            self._prepared.pop(key, None)
        gc.collect()                                        # a prepared twin may refer to itself
        if sys.platform.startswith("linux"):                # glibc keeps freed arrays of up to 32 MB unless it is asked
            trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
            if trim is not None:
                trim(ctypes.c_size_t(0))

    def answer(self, what, *args):
        """(True, the result, held) or (False, (the exception's text, its traceback), held); held: how many prepared twins
        this process has, and their bytes."""
        try:
            ok, value = True, getattr(self, what)(*args)
        except Exception as exc:
            ok, value = False, ("%s: %s" % (type(exc).__name__, exc), traceback.format_exc())
        return ok, value, (len(self._prepared), sum(int(p.nbytes) for p in self._prepared.values()))

    def send(self, request):
        self._answer = self.answer(*request)

    def recv(self):
        return self._answer

    def end(self):
        self.release(list(self._prepared))


def _serve(conn, s2cfg, sigma_min_um):
    """What a worker process does: one answer per request, until the pipe is closed."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)            # Ctrl-C reaches every process of a terminal; the caller acts
    bench = _Bench(s2cfg, sigma_min_um)
    try:
        while True:
            conn.send(bench.answer(*conn.recv()))
    except (EOFError, OSError):                             # the calling process has closed its end, or is gone
        pass


# Custom: a twin's prepared arrays are in one process, and a request has to go there. Checked: multiprocessing.Pool and
# concurrent.futures.ProcessPoolExecutor, which give a task to whichever process is free.
class _Worker:
    """A process started with "spawn", its numerical libraries held to one thread, and the pipe to it."""

    def __init__(self, s2cfg, sigma_min_um):
        context = multiprocessing.get_context("spawn")
        self.conn, its_end = context.Pipe()
        self._process = context.Process(target=_serve, args=(its_end, s2cfg, sigma_min_um), daemon=True)
        before = {name: os.environ.get(name) for name in _THREAD_VARS}
        os.environ.update(dict.fromkeys(_THREAD_VARS, "1"))         # a spawned process gets the environment of this moment
        try:
            self._process.start()
        finally:
            for name, value in before.items():
                if value is None:
                    del os.environ[name]
                else:
                    os.environ[name] = value
        its_end.close()                                     # the process has its own copy: the pipe ends when it ends
        self.gone = False

    def send(self, request):
        try:
            self.conn.send(request)
        except OSError:                                     # the process has ended: recv says so
            pass

    def recv(self):
        try:
            return self.conn.recv()
        except (EOFError, OSError):
            self._process.join(10.0)
            self.gone = True
            return False, ("its process ended before it answered (exit code %s; -9 is often a lack of memory)"
                           % self._process.exitcode, ""), (0, 0)

    def end(self):
        """End the process, whatever it is at: it holds nothing that is not in the store or made again."""
        self._process.terminate()
        self._process.join()
        self.conn.close()


class TwinPool:
    """Context manager. twins: Block 53's Twin; scan_cfgs {cell_id: DiameterConfig}, the real scans' own; sigma_min_um
    {"near": um, "far": um}, the narrowest blur a trial will ask of each set; workers 1: in this process; store: a
    step2_store.EvaluationStore or None; log: a function of one string or None.

    Without a store the pool remembers its readings itself, as long as it lives. A process is started when it is first
    needed."""

    def __init__(self, twins: Sequence, scan_cfgs: Dict[int, object], s2cfg, sigma_min_um: Dict[str, float],
                 workers: int = 1, store=None, log: Optional[Callable[[str], None]] = None):
        self._twins: Dict[Key, object] = {}
        for twin in twins:
            key = (int(twin.cell_id), int(twin.node_id))
            if key in self._twins:
                raise ValueError("two twins with the key %s" % (key,))
            self._twins[key] = twin
        cells = {cell for cell, _node in self._twins} - set(scan_cfgs)
        sets = {twin.set for twin in self._twins.values()} - set(sigma_min_um)
        if cells or sets:
            raise ValueError("no scan configuration for the cells %s, no narrowest blur for the sets %s"
                             % (sorted(cells), sorted(sets)))
        if int(workers) != workers or workers < 1:
            raise ValueError("workers must be a whole number >= 1, got %r" % (workers,))
        self._scan_cfgs, self._s2cfg, self._sigma_min_um = dict(scan_cfgs), s2cfg, dict(sigma_min_um)
        self._workers, self._store, self._log = int(workers), store, log
        # [[KC2-SPREAD-01]] which process holds a twin
        order = sorted(self._twins, key=lambda k: (self._twins[k].set != "far", self._twins[k].role != "train"))
        self._place = {key: m % self._workers for m, key in enumerate(order)}
        # [[/KC2-SPREAD]]
        self._processes: Dict[int, object] = {}             # place -> its _Worker; with workers = 1 this process's _Bench
        self._held: Dict[int, Tuple[int, int]] = {}         # place -> prepared twins there, their bytes
        self._noise: Optional[Dict[Key, np.ndarray]] = None
        self._memory: Dict[str, Reading] = {}               # the readings of a pool without a store
        self._closed = False

    def evaluate(self, items: Sequence[Item], keep: bool = True) -> List[Reading]:
        """The readings in the order of the items: from the store where they are, else from the workers (then stored).
        keep False: a twin prepared for this call is freed as soon as its items are done."""
        if self._closed:
            raise RuntimeError("the pool is closed")
        items = list(items)
        names = [item_key(item) for item in items]
        found: Dict[str, Reading] = {}                      # by item key
        todo: Dict[Key, Dict[str, Item]] = {}               # by twin, then by item key: what is not in the store
        for name, item in zip(names, items):
            key = self._known(item.key)
            n = len(self._twins[key].ks)
            if len(item.planes) != n:
                raise ValueError("twin %s: an item with %d planes, its scan has %d" % (key, len(item.planes), n))
            if name in found or name in todo.get(key, ()):
                continue
            if any(item.planes):
                reading = self._stored(name)
            else:                                           # no plane asked for: nothing to prepare
                reading = evaluate_one(None, self._twins[key], item, None, None, self._s2cfg)
            if reading is None:
                todo.setdefault(key, {})[name] = item
            else:
                found[name] = reading
        if todo:
            found.update(self._make(todo, keep))
        return [Reading(**{field: a.copy() for field, a in vars(found[name]).items()}) for name in names]

    def release(self, keys: Optional[Sequence[Key]] = None) -> None:
        """Free these twins' prepared arrays (None: all)."""
        keys = list(self._twins) if keys is None else [self._known(key) for key in keys]
        try:
            for place, process in self._processes.items():
                here = [key for key in keys if self._place[key] == place]
                if here:
                    process.send(("release", here))
                    _ok, _value, self._held[place] = process.recv()
        except BaseException:                               # as in _make: an answer may still be to come
            self.close()
            raise

    def noise_in_gl(self, key: Key) -> np.ndarray:
        """(n,) gl: the noise SD put into each plane of the twin (step2_measure.noise_to_put_in)."""
        key = self._known(key)
        if self._noise is None:
            self._noise = _noise_put_in(self._twins, self._scan_cfgs, self._s2cfg)
        return self._noise[key].copy()

    def close(self) -> None:
        """End the processes and free every prepared twin; the readings are in the store. A closed pool evaluates no more.
        A second call does nothing."""
        self._closed = True
        for process in self._processes.values():
            process.end()
        self._processes.clear()
        self._held.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    # ------------------------------------------------------- the work ---

    def _known(self, key) -> Key:
        key = (int(key[0]), int(key[1]))
        if key not in self._twins:
            raise ValueError("no twin %s in this pool" % (key,))
        return key

    def _say(self, text):
        if self._log is not None:
            self._log(text)

    def _stored(self, name) -> Optional[Reading]:
        if self._store is None:
            return self._memory.get(name)
        entry = self._store.get(name)
        return None if entry is None else Reading(**entry)

    def _put(self, new: Dict[str, Reading]):
        if self._store is None:
            self._memory.update(new)
        else:
            self._store.put({name: vars(reading) for name, reading in new.items()})

    def _started(self, place):
        """The process at this place, started when there is none."""
        if place not in self._processes or self._processes[place].gone:
            self._processes[place] = (_Bench if self._workers == 1 else _Worker)(self._s2cfg, self._sigma_min_um)
        return self._processes[place]

    def _back(self, asked) -> List[int]:
        """Those of the places asked whose answer is there; waits until one is."""
        if self._workers == 1:
            return list(asked)
        ready = connection.wait([self._processes[place].conn for place in asked])
        return [place for place in asked if self._processes[place].conn in ready]

    def _make(self, todo: Dict[Key, Dict[str, Item]], keep) -> Dict[str, Reading]:
        """{item key: Reading} for todo; what was made is in the store when this returns or raises (module's docstring)."""
        noise = {key: self.noise_in_gl(key) for key in todo}
        waiting: Dict[int, List[Key]] = {}                  # place -> its twins not asked for yet
        for key in todo:
            waiting.setdefault(self._place[key], []).append(key)
        asked: Dict[int, Key] = {}                          # place -> the twin it is at
        made: Dict[str, Reading] = {}
        new: Dict[str, Reading] = {}                        # of these, the ones not in the store yet
        failure, n_back, stored = None, 0, time.monotonic()
        try:
            while True:
                for place, keys in waiting.items():
                    if keys and place not in asked and failure is None:
                        key = asked[place] = keys.pop(0)
                        self._started(place).send(("evaluate", self._twins[key], self._scan_cfgs[key[0]], noise[key],
                                                   list(todo[key].values()), keep))
                if not asked:
                    break
                for place in self._back(asked):
                    ok, value, self._held[place] = self._processes[place].recv()
                    key = asked.pop(place)
                    n_back += 1
                    if ok:
                        readings, seconds = value
                        made.update(zip(todo[key], readings))
                        new.update(zip(todo[key], readings))
                        if seconds is not None:
                            n_held, n_bytes = (sum(x) for x in zip(*self._held.values()))
                            self._say("twin %s, %s: prepared in %.1f s; %d of the %d twins of this call are back; "
                                      "%d prepared twins are held, %.2f GB"
                                      % (key, self._twins[key].set, seconds, n_back, len(todo), n_held, n_bytes / 1e9))
                    else:
                        rest = "; waiting for the twins %s" % sorted(asked.values()) if asked else ""
                        self._say("twin %s failed: %s%s" % (key, value[0], rest))
                        failure = failure or (key, value)
                if time.monotonic() - stored >= _STORE_EVERY_S:
                    self._put(new)
                    new, stored = {}, time.monotonic()
        except BaseException:                               # answers may still be to come: no process can be asked again
            self.close()
            raise
        finally:
            self._put(new)
        if failure is not None:
            key, (text, trace) = failure
            cause = RuntimeError("in its process:\n" + trace) if trace else None
            raise RuntimeError("twin %s: %s" % (key, text)) from cause
        return made
