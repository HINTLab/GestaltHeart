"""Numbers that describe how a case came through processing.

They are written to the check files of a run and read by people; no step of the pipeline decides on them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from gestaltheart.data.frame import grid_index_to_mm
from gestaltheart.data.resample import GridTransform, to_input


def centroid(mask: np.ndarray) -> np.ndarray | None:
    """Mean voxel index of a mask, or None if it is empty."""
    voxels = np.argwhere(mask)
    if voxels.size == 0:
        return None
    return voxels.mean(axis=0)


def iou(a: np.ndarray, b: np.ndarray) -> float | None:
    """Intersection over union of two masks, or None if both are empty."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return None
    return float(np.logical_and(a, b).sum() / union)


def dice(a: np.ndarray, b: np.ndarray) -> float | None:
    """Dice of two masks, or None if both are empty."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    total = int(a.sum() + b.sum())
    if total == 0:
        return None
    return float(2.0 * np.logical_and(a, b).sum() / total)


def overlap_voxels(masks: Iterable[np.ndarray]) -> int:
    """Number of voxels that belong to two or more of the masks."""
    count = None
    for mask in masks:
        mask = np.asarray(mask, dtype=np.uint8)
        count = mask.astype(np.int16) if count is None else count + mask
    if count is None:
        return 0
    return int((count >= 2).sum())


def resampling(
    masks: Mapping[int, np.ndarray],
    resampled: Mapping[int, np.ndarray],
    transform: GridTransform,
    foreground: np.ndarray,
) -> dict:
    """What resampling did to each structure of a case: voxel counts, volume ratio, round trip, centroid shift.

    ``foreground`` is the interpolated union of the structures on the grid.  Seam voxels are foreground voxels that
    no resampled structure covers; outside voxels are covered but not foreground.
    """
    v = np.asarray(transform.input_voxel_mm, dtype=np.float64)
    t = float(transform.voxel_mm)
    per_structure = {}
    for slot in sorted(masks):
        source, target = masks[slot], resampled[slot]
        source_voxels, target_voxels = int(source.sum()), int(target.sum())
        source_centre, target_centre = centroid(source), centroid(target)
        shift = None
        if source_centre is not None and target_centre is not None:
            target_mm = grid_index_to_mm(target_centre, transform.centre_mm, t)
            shift = float(np.linalg.norm(target_mm - source_centre * v))
        per_structure[str(slot)] = {
            "src_voxels": source_voxels,
            "out_voxels": target_voxels,
            "volume_ratio": None
            if source_voxels == 0
            else float(target_voxels * t**3 / (source_voxels * float(np.prod(v)))),
            "roundtrip_iou": iou(to_input(target, transform), source),
            "centroid_offset_mm": shift,
            "vanished": bool(source_voxels > 0 and target_voxels == 0),
        }
    covered = np.zeros_like(foreground)
    for mask in resampled.values():
        covered |= mask
    return {
        "per_class": per_structure,
        "seam_voxels": int((foreground & ~covered).sum()),
        "outside_outline_voxels": int((covered & ~foreground).sum()),
        "src_multi_voxels": overlap_voxels(masks.values()),
        "out_multi_voxels": overlap_voxels(resampled.values()),
    }
