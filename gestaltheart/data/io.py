"""Writing the files of the data products and of the entry points: masks as NIfTI, everything else as JSON.

Every file is first written under a temporary name and then renamed, so that an interrupted run never leaves a
partly written file under its final name.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

from gestaltheart import structures


def frame_affine(voxel_mm: float) -> np.ndarray:
    """The affine stored with every mask in the common frame: diag(t, t, t, 1), not the patient's affine."""
    t = float(voxel_mm)
    return np.diag([t, t, t, 1.0])


def write_mask(path: Path, mask: np.ndarray, voxel_mm: float, affine: np.ndarray | None = None) -> None:
    """A mask in the common frame, as uint8 NIfTI with units mm; ``affine`` replaces the affine of the frame."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(np.asarray(mask, dtype=np.uint8), frame_affine(voxel_mm) if affine is None else affine)
    if affine is not None:  # viewers that read the qform first see the same affine
        image.set_qform(np.asarray(affine, dtype=np.float64), code=2)
    image.header.set_xyzt_units("mm")
    partial = path.with_name(path.name + ".part.nii.gz")
    nib.save(image, str(partial))
    os.replace(partial, path)


def write_structures(
    directory: Path, occupancy: np.ndarray, slot_ids: Sequence[int], voxel_mm: float, affine: np.ndarray
) -> dict[str, int]:
    """A heart as one mask per structure, ``<directory>/<name>.nii.gz``; returns the voxels of each structure.

    ``occupancy`` is ``[D, H, W, k]`` over the slots ``slot_ids``.  The two auxiliary parents are not written.
    """
    voxels = {}
    for position, slot in enumerate(slot_ids):
        if int(slot) in structures.PARENT_IDS:
            continue
        name = structures.NAMES[int(slot)]
        write_mask(Path(directory) / f"{name}.nii.gz", occupancy[..., position], voxel_mm, affine)
        voxels[name] = int(np.count_nonzero(occupancy[..., position]))
    return voxels


def write_json(path: Path, payload: Any) -> None:
    """JSON with an indent of 2 and a final newline; NumPy values and paths are converted (``to_json``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part")
    partial.write_text(json.dumps(to_json(payload), indent=2) + "\n", encoding="utf-8")
    os.replace(partial, path)


def to_json(value: Any) -> Any:
    """``value`` with NumPy scalars and arrays, tuples and paths turned into plain JSON types; keys become strings."""
    if isinstance(value, dict):
        return {str(key): to_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json(item) for item in value]
    if isinstance(value, np.ndarray):
        return to_json(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value
