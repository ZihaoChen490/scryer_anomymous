import logging
import os
import sys
from importlib import import_module

import numpy as np


FASTL0_BUILD_HINT = (
    "To build the FastLZero python wrapper, run:\n"
    "  cd external/FastLZeroSpikeInference/python && ./make.sh\n"
    "If needed, add it to PYTHONPATH:\n"
    "  export PYTHONPATH=$PYTHONPATH:$HOME/scryer/external/FastLZeroSpikeInference/python"
)

_FASTL0_WARNED = False
_FASTL0_ENABLED_LOGGED = False


def _warn_once(msg: str):
    global _FASTL0_WARNED
    if not _FASTL0_WARNED:
        logging.warning(msg)
        _FASTL0_WARNED = True


def load_fastl0():
    global _FASTL0_ENABLED_LOGGED
    last_err = None
    try:
        fast = import_module("FastLZeroSpikeInference.fast")
        if not _FASTL0_ENABLED_LOGGED:
            logging.info("FastLZero enabled: FastLZeroSpikeInference.fast")
            _FASTL0_ENABLED_LOGGED = True
        return fast
    except Exception as exc:
        last_err = exc

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    fastl0_py = os.path.join(
        repo_root, "external", "FastLZeroSpikeInference", "python"
    )
    if fastl0_py not in sys.path:
        sys.path.insert(0, fastl0_py)
    try:
        fast = import_module("FastLZeroSpikeInference.fast")
        if not _FASTL0_ENABLED_LOGGED:
            logging.info("FastLZero enabled: FastLZeroSpikeInference.fast")
            _FASTL0_ENABLED_LOGGED = True
        return fast
    except Exception as exc:
        last_err = exc
        _warn_once(f"FastLZero import unavailable: {exc}\n{FASTL0_BUILD_HINT}")
        return None


def estimate_spikes_1d(y, gam, lam, constraint=False):
    fast = load_fastl0()
    if fast is None:
        return None
    try:
        y = np.ascontiguousarray(np.asarray(y, dtype=float).reshape(-1))
        if y.shape[0] < 3:
            return {"spikes": np.zeros((0,), dtype=np.int64)}
        return fast.estimate_spikes(y, gam, lam, constraint, False)
    except Exception as exc:
        _warn_once(f"FastLZero runtime failure: {exc}\n{FASTL0_BUILD_HINT}")
        return None
