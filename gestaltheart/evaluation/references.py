"""The reference masks of a case and the surface distances of a prediction to them.

The masks are the files ``<masks>/<dataset>/<case>/class_NN.nii.gz`` of the common frame
(``gestaltheart.data.masks``); a case of the point data is named ``<dataset>__<case>``.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage


def mask_directory(masks: str | Path, case_name: str) -> Path:
    dataset, case = case_name.split("__", 1)
    return Path(masks) / dataset / case


def load_masks(masks: str | Path, case_name: str, slot_ids: Sequence[int], volume_shape: Sequence[int]) -> np.ndarray:
    """``[D, H, W, S]`` bool: the mask of each slot; all False where the case has no file for a slot."""
    directory = mask_directory(masks, case_name)
    if not any((directory / f"class_{int(slot):02d}.nii.gz").is_file() for slot in slot_ids):
        raise FileNotFoundError(f"{case_name}: no mask under {directory}")
    occupancy = np.zeros((*(int(size) for size in volume_shape), len(slot_ids)), dtype=bool)
    for position, slot in enumerate(slot_ids):
        path = directory / f"class_{int(slot):02d}.nii.gz"
        if path.is_file():
            mask = np.asanyarray(nib.load(str(path)).dataobj) > 0
            if mask.shape != occupancy.shape[:3]:
                raise ValueError(f"{case_name}: {path.name} has shape {mask.shape}, not {occupancy.shape[:3]}")
            occupancy[..., position] = mask
    return occupancy


def surface_distances(pred: np.ndarray, true: np.ndarray, voxel_mm: float | None) -> dict[str, Any] | None:
    """Symmetric surface distances in mm between two 3-D masks; None without a voxel size.

    The surface of a mask is its voxels with a face neighbour outside it.  ASSD averages both directed distance sets
    together; HD95 is the larger of the two directed 95th percentiles; HD the larger maximum.  Computed in the
    bounding box of the union plus two voxels, which holds every surface voxel, so the values are those of the full
    grid.  The distances are None when a mask is empty.
    """
    if voxel_mm is None:
        return None
    pred, true = np.asarray(pred, dtype=bool), np.asarray(true, dtype=bool)
    if not pred.any() or not true.any():
        return {
            "assd_mm": None,
            "hd95_mm": None,
            "hd_mm": None,
            "pred_empty": not pred.any(),
            "gt_empty": not true.any(),
        }
    box = _bounding_box(pred | true, margin=2)
    faces = ndimage.generate_binary_structure(3, 1)
    p, t = pred[box], true[box]
    surface_p = p & ~ndimage.binary_erosion(p, structure=faces)
    surface_t = t & ~ndimage.binary_erosion(t, structure=faces)
    step = float(voxel_mm)
    p_to_t = ndimage.distance_transform_edt(~surface_t)[surface_p] * step
    t_to_p = ndimage.distance_transform_edt(~surface_p)[surface_t] * step
    return {
        "assd_mm": float(np.concatenate([p_to_t, t_to_p]).mean()),
        "hd95_mm": float(max(np.percentile(p_to_t, 95), np.percentile(t_to_p, 95))),
        "hd_mm": float(max(p_to_t.max(), t_to_p.max())),
        "pred_empty": False,
        "gt_empty": False,
        "n_surface_pred": int(surface_p.sum()),
        "n_surface_gt": int(surface_t.sum()),
    }


def _bounding_box(mask: np.ndarray, margin: int) -> tuple[slice, ...]:
    box = []
    for axis in range(3):
        hits = np.flatnonzero(mask.any(axis=tuple(a for a in range(3) if a != axis)))
        box.append(slice(max(int(hits[0]) - margin, 0), min(int(hits[-1]) + margin + 1, mask.shape[axis])))
    return tuple(box)
