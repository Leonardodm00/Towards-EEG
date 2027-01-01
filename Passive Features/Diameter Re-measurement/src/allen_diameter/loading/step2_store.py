"""The store of step 2's evaluations on disk -- Block 57 in specs/SPEC.md (section 5, "Step 2, wave 2"; D-292).

A folder: identity.json (what every evaluation in it depends on besides its key) and one .npz per put(). Written whole
through a temporary file and renamed, so that a session killed while writing leaves no half file under its final name.

A .npz holds the entries of one put(): "index", the JSON text [[key, [the names of its arrays]], ...], and the array <name>
of entry i as "<i>/<name>", dtype and shape kept. The file's own name is the UTC time of the writing and eight random digits,
so that two sessions in one folder never write one file; of two files with one key the later name stands.

Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

import json
import os
import time
import uuid
import zipfile
from typing import Callable, Dict, List, Optional

import numpy as np

from . import survey_io

_IDENTITY = "identity.json"
_DIFFERENCES_SHOWN = 10                  # of two identities, in the refusal's message
# what numpy, zipfile and json raise on a file that is empty, cut short, damaged, or not one that put() wrote
_UNREADABLE = (OSError, EOFError, ValueError, KeyError, TypeError, RuntimeError, zipfile.BadZipFile)


def _short(value) -> str:
    text = repr(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _differences(old, new, at="") -> List[str]:
    """Where two JSON values differ: one text per field, its dotted name first."""
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for k in sorted(set(old) | set(new)):
            name = "%s.%s" % (at, k) if at else k
            if k not in new:
                out.append("%s: only in the folder's" % name)
            elif k not in old:
                out.append("%s: not in the folder's" % name)
            else:
                out += _differences(old[k], new[k], name)
        return out
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return ["%s: %d entries in the folder's, %d now" % (at, len(old), len(new))]
        return [d for i, (a, b) in enumerate(zip(old, new)) for d in _differences(a, b, "%s[%d]" % (at, i))]
    return [] if old == new else ["%s: %s in the folder's, %s now" % (at, _short(old), _short(new))]


def _read(path) -> Dict[str, Dict[str, np.ndarray]]:
    """The entries of one file that put() wrote, all of them or an exception: the index says what has to be there."""
    with np.load(path, allow_pickle=False) as d:
        index = json.loads(d["index"].item())
        return {key: {name: d["%d/%s" % (i, name)] for name in names} for i, (key, names) in enumerate(index)}


class EvaluationStore:
    """folder is made if needed. identity: a JSON-ready dict; written in a new folder, compared in an old one (ValueError naming
    the fields that differ). Reads every .npz it finds; one that cannot be read is reported to log and skipped.

    A folder with evaluations but without an identity.json that can be read is refused too (ValueError): what they were made
    with is not known."""

    def __init__(self, folder, identity: dict, log: Optional[Callable[[str], None]] = None):
        self._folder = os.fspath(folder)
        os.makedirs(self._folder, exist_ok=True)
        files = sorted(f for f in os.listdir(self._folder) if f.endswith(".npz"))
        path = os.path.join(self._folder, _IDENTITY)
        mine = survey_io.clean(identity)                      # as JSON holds it: tuples as lists, keys as strings
        if os.path.exists(path):
            try:
                theirs = survey_io.read_json(path)
            except ValueError as exc:
                raise ValueError("%s cannot be read (%s): what the evaluations beside it were made with is not known"
                                 % (path, exc)) from exc
            bad = _differences(theirs, mine)
            if bad:
                more = ["and %d more" % (len(bad) - _DIFFERENCES_SHOWN)] if len(bad) > _DIFFERENCES_SHOWN else []
                raise ValueError("the evaluations in %s were made with other settings, use another folder: %s"
                                 % (self._folder, "; ".join(bad[:_DIFFERENCES_SHOWN] + more)))
        elif files:
            raise ValueError("%s holds evaluations but no %s: what they were made with is not known"
                             % (self._folder, _IDENTITY))
        else:
            survey_io.write_json(path, mine)
        self._entries: Dict[str, Dict[str, np.ndarray]] = {}
        for f in files:
            try:
                self._entries.update(_read(os.path.join(self._folder, f)))
            except _UNREADABLE as exc:
                if log is not None:
                    log("%s cannot be read and is skipped (%s: %s)"
                        % (os.path.join(self._folder, f), type(exc).__name__, exc))

    def get(self, key: str) -> Optional[Dict[str, np.ndarray]]:
        """The arrays stored under key, or None. Copies: what the caller does to them does not reach the store."""
        entry = self._entries.get(key)
        return None if entry is None else {name: a.copy() for name, a in entry.items()}

    def put(self, entries: Dict[str, Dict[str, np.ndarray]]) -> Optional[str]:
        """Write these entries as one new .npz (none: nothing, None); returns its path."""
        if not entries:
            return None
        new = {key: {name: np.array(a) for name, a in arrays.items()} for key, arrays in entries.items()}
        for key, arrays in new.items():
            for name, a in arrays.items():
                if a.dtype.hasobject:                        # numpy would pickle it, and _read takes no pickles
                    raise TypeError("%s of %s is not an array of numbers or text" % (name, key))
        index = json.dumps([[key, list(arrays)] for key, arrays in new.items()])
        flat = {"%d/%s" % (i, name): a for i, arrays in enumerate(new.values()) for name, a in arrays.items()}
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        path = os.path.join(self._folder, "%s_%s.npz" % (stamp, uuid.uuid4().hex[:8]))
        tmp = "%s.tmp.%d" % (path, os.getpid())
        with open(tmp, "wb") as f:
            np.savez(f, index=np.array(index.encode("ascii")), **flat)
        os.replace(tmp, path)
        self._entries.update(new)
        return path

    def __len__(self) -> int:
        return len(self._entries)
