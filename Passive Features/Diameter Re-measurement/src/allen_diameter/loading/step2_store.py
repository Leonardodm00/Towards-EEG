"""The store of step 2's evaluations on disk -- Block 57 in specs/SPEC.md (section 5, "Step 2, wave 2"; D-292). Stub: the
contract.

A folder: identity.json (what every evaluation in it depends on besides its key) and one .npz per put(). Written whole
through a temporary file and renamed, so that a session killed while writing leaves no half file under its final name.

Pure ASCII, for the cluster (hpc-python-compat).
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np


class EvaluationStore:
    """folder is made if needed. identity: a JSON-ready dict; written in a new folder, compared in an old one (ValueError naming
    the fields that differ). Reads every .npz it finds; one that cannot be read is reported to log and skipped."""

    def __init__(self, folder, identity: dict, log: Optional[Callable[[str], None]] = None):
        raise NotImplementedError

    def get(self, key: str) -> Optional[Dict[str, np.ndarray]]:
        """The arrays stored under key, or None."""
        raise NotImplementedError

    def put(self, entries: Dict[str, Dict[str, np.ndarray]]) -> Optional[str]:
        """Write these entries as one new .npz (none: nothing, None); returns its path."""
        raise NotImplementedError

    def __len__(self) -> int:
        raise NotImplementedError
