"""Golden outputs: what the reference code returns on fixed inputs.

A ``record_*.py`` script runs the reference code and saves the inputs and the outputs with ``save``.  The matching
``test_golden_*.py`` feeds the same inputs to the rewritten code and compares with ``assert_same_bits``.  Outputs
too large to store (masks, points, grids) are kept elsewhere; their ``digest`` goes into a JSON file here.

The files in ``data/`` were recorded on CPU, the small ones on an Intel Xeon Gold 6148 (AVX-512) with torch 2.10.0,
NumPy 2.4.2 and SciPy 1.17.1; ``completion_runs_full.json`` and the digests of real cases (``real_*.json``) on AMD EPYC
Milan nodes.  Bitwise equality is only guaranteed on the type of CPU and with the library versions of the recording:
matrix products and vectorized reductions take other paths on another CPU (on an AMD EPYC, many small goldens differ
in the last bits: the tokenizer, PPCA-EM, HD50 Geometric, generation, the WHS3D masks, some completion commands, the
Class mean of the co-occurrence).  To check elsewhere, record a copy there and set ``GESTALTHEART_GOLDEN`` to its
directory.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np


def directory() -> Path:
    """Where the golden files are: ``$GESTALTHEART_GOLDEN``, else ``data/`` next to this file."""
    return Path(os.environ.get("GESTALTHEART_GOLDEN") or Path(__file__).resolve().parent / "data")


def save(name: str, arrays: dict[str, np.ndarray], out_dir: Path | None = None) -> Path:
    """Write the arrays of one golden to ``<name>.npz`` and return the path."""
    path = (out_dir or directory()) / f"{name}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return path


def load(name: str) -> dict[str, np.ndarray]:
    """Read the arrays of one golden."""
    with np.load(directory() / f"{name}.npz") as archive:
        return {key: archive[key] for key in archive.files}


def save_json(name: str, content: Any, out_dir: Path | None = None) -> Path:
    """Write a golden made of tables rather than arrays to ``<name>.json`` and return the path."""
    path = (out_dir or directory()) / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1, sort_keys=True) + "\n")
    return path


def load_json(name: str) -> Any:
    """Read a golden written by ``save_json``."""
    return json.loads((directory() / f"{name}.json").read_text())


def digest(array: np.ndarray) -> dict[str, Any]:
    """A fingerprint of an array too large to store: equal fingerprints mean equal shape, dtype and bytes.

    ``nonzero`` (the voxel count of a mask) tells how far two arrays are when the fingerprints differ.
    """
    array = np.ascontiguousarray(array)
    return {
        "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "nonzero": int(np.count_nonzero(array)),
    }


def assert_same_bits(actual: np.ndarray, expected: np.ndarray, what: str) -> None:
    """Fail unless the two arrays have the same shape, dtype and bytes (so that -0.0 differs from 0.0)."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(
            f"{what}: {actual.dtype} {actual.shape} instead of the reference {expected.dtype} {expected.shape}"
        )
    if actual.tobytes() == expected.tobytes():
        return
    width = actual.itemsize
    different = _bytes(actual).reshape(-1, width) != _bytes(expected).reshape(-1, width)
    count = int(different.any(axis=1).sum())
    with np.errstate(invalid="ignore"):
        largest = float(np.nanmax(np.abs(actual.astype(np.float64) - expected.astype(np.float64))))
    raise AssertionError(
        f"{what}: {count} of {actual.size} values differ from the reference, largest difference {largest:.3e} "
        "(on another type of CPU or with other library versions than the recording, see the docstring of golden.py)"
    )


def _bytes(array: np.ndarray) -> np.ndarray:
    """The bytes of an array, of any shape (a 0-d array too), as a flat uint8 array."""
    return np.ascontiguousarray(array).reshape(-1).view(np.uint8)
