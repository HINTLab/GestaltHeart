"""The common frame: every case on an isotropic 256^3 grid in millimetres, in one orientation (Supp. A.3).

A case is first resampled onto a grid whose axes follow the axes of its input array (``resample.py``).  One
discrete operation per dataset then brings the grid into the common orientation: TotalSeg is mirrored along x, the
WHS3D MRI cases are permuted, HD50 is flipped anterior-posterior.  A voxel therefore has two indices:

    grid index    on the resampled grid, before the orientation operation.  The centre of grid voxel i lies at
                  centre_mm + (i - 127.5) * voxel_mm along the axes of the input array.
    frame index   after the operation: the index into the stored masks.

The axes of the frame point to the left, anterior and superior of the patient, a left-handed frame.  The masks are
stored with the affine diag(t, t, t, 1), which viewers read as right, anterior, superior: left and right appear
swapped there.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

GRID_SIZE = 256
LAST_INDEX = GRID_SIZE - 1
CENTRE_INDEX = (GRID_SIZE - 1) / 2.0
MARGIN_VOXELS = 10  # empty voxels around the foreground along its longest extent

# The orientation operations.  Their names are written into the metadata of every case.
IDENTITY = "identity"
MIRROR_X = "x_mirror"
PERMUTE_AXES = "axis_perm_-z-x+y"
FLIP_AP = "ap_flip_axis1"
ORIENTATIONS = (IDENTITY, MIRROR_X, PERMUTE_AXES, FLIP_AP)

# Frame index (a, b, c) -> grid index (i, j, k), in the words written into the metadata of every case.
FRAME_TO_GRID = {
    IDENTITY: "(i, j, k) = (a, b, c)",
    MIRROR_X: "(i, j, k) = (255 - a, b, c)",
    PERMUTE_AXES: "(i, j, k) = (255 - b, c, 255 - a)",
    FLIP_AP: "(i, j, k) = (a, 255 - b, c)",
}


def orientation(dataset: str, case_id: str = "", subset: str | None = None) -> str:
    """The orientation operation of a case.  The WHS3D MRI cases are recognized by their subset or case id."""
    dataset = str(dataset).lower()
    if dataset == "imagecas":
        return IDENTITY
    if dataset == "totalseg":
        return MIRROR_X
    if dataset == "whs3d":
        if subset == "mri30" or str(case_id).startswith("whs_mri_"):
            return PERMUTE_AXES
        return IDENTITY
    if dataset == "zenodo_hd":
        return FLIP_AP
    raise ValueError(f"unknown dataset {dataset!r}")


def orient(grid: np.ndarray, operation: str) -> np.ndarray:
    """An array on the grid, brought into the frame.  The result is C-contiguous."""
    array = np.asarray(grid)
    if operation == IDENTITY:
        return np.ascontiguousarray(array)
    if operation == MIRROR_X:
        return np.ascontiguousarray(np.flip(array, axis=0))
    if operation == PERMUTE_AXES:
        return np.ascontiguousarray(np.flip(np.transpose(array, (2, 0, 1)), axis=(0, 1)))
    if operation == FLIP_AP:
        return np.ascontiguousarray(np.flip(array, axis=1))
    raise ValueError(f"unknown orientation {operation!r}")


def frame_to_grid_index(index: np.ndarray, operation: str) -> np.ndarray:
    """Frame indices ``[M, 3]`` -> grid indices ``[M, 3]``, float64."""
    index = np.asarray(index, dtype=np.float64).reshape(-1, 3)
    a, b, c = index[:, 0], index[:, 1], index[:, 2]
    if operation == IDENTITY:
        return index.copy()
    if operation == MIRROR_X:
        return np.stack([LAST_INDEX - a, b, c], axis=1)
    if operation == PERMUTE_AXES:
        return np.stack([LAST_INDEX - b, c, LAST_INDEX - a], axis=1)
    if operation == FLIP_AP:
        return np.stack([a, LAST_INDEX - b, c], axis=1)
    raise ValueError(f"unknown orientation {operation!r}")


def grid_to_frame_index(index: np.ndarray, operation: str) -> np.ndarray:
    """Grid indices ``[M, 3]`` -> frame indices ``[M, 3]``, float64."""
    index = np.asarray(index, dtype=np.float64).reshape(-1, 3)
    i, j, k = index[:, 0], index[:, 1], index[:, 2]
    if operation == IDENTITY:
        return index.copy()
    if operation == MIRROR_X:
        return np.stack([LAST_INDEX - i, j, k], axis=1)
    if operation == PERMUTE_AXES:
        return np.stack([LAST_INDEX - k, LAST_INDEX - i, j], axis=1)
    if operation == FLIP_AP:
        return np.stack([i, LAST_INDEX - j, k], axis=1)
    raise ValueError(f"unknown orientation {operation!r}")


def grid_index_to_mm(index: np.ndarray, centre_mm: Sequence[float], voxel_mm: float) -> np.ndarray:
    """Grid indices -> millimetres along the axes of the input array."""
    return np.asarray(centre_mm, dtype=np.float64) + (np.asarray(index, dtype=np.float64) - CENTRE_INDEX) * float(
        voxel_mm
    )


def mm_to_grid_index(mm: np.ndarray, centre_mm: Sequence[float], voxel_mm: float) -> np.ndarray:
    """Millimetres along the axes of the input array -> grid indices (not rounded)."""
    return (np.asarray(mm, dtype=np.float64) - np.asarray(centre_mm, dtype=np.float64)) / float(voxel_mm) + CENTRE_INDEX


def viewer_affine(voxel_mm: float, shape: Sequence[int] = (GRID_SIZE,) * 3) -> np.ndarray:
    """An affine under which a viewer shows a grid of the frame the right way round.

    NIfTI coordinates run to the right, anterior and superior, the frame to the left, anterior and superior: the
    affine mirrors the first axis and puts the centre of the grid at the origin.  It states the orientation and the
    voxel size of the grid, not where the patient lay in the scanner.
    """
    t = float(voxel_mm)
    affine = np.diag([-t, t, t, 1.0])
    affine[:3, 3] = [t * (int(shape[0]) - 1) / 2.0, -t * (int(shape[1]) - 1) / 2.0, -t * (int(shape[2]) - 1) / 2.0]
    return affine


def support_box(
    lo_mm: Sequence[float], hi_mm: Sequence[float], centre_mm: Sequence[float], voxel_mm: float, operation: str
) -> list[list[int]]:
    """The frame voxels whose centres lie inside a box given in millimetres along the axes of the input array.

    Returns ``[[first, last]] * 3``, inclusive, per frame axis; an axis without such a voxel has first > last.  The
    anatomical rules use it to tell whether a completed structure leaves the region that the scan covers.
    """
    lo = mm_to_grid_index(np.asarray(lo_mm, dtype=np.float64), centre_mm, voxel_mm)
    hi = mm_to_grid_index(np.asarray(hi_mm, dtype=np.float64), centre_mm, voxel_mm)
    first = np.clip(np.ceil(lo - 1e-9), 0, LAST_INDEX).astype(int)
    last = np.clip(np.floor(hi + 1e-9), 0, LAST_INDEX).astype(int)
    box = [[int(first[axis]), int(last[axis])] for axis in range(3)]

    def reverse(interval: list[int]) -> list[int]:
        return [LAST_INDEX - interval[1], LAST_INDEX - interval[0]]

    if operation == IDENTITY:
        oriented = box
    elif operation == MIRROR_X:
        oriented = [reverse(box[0]), box[1], box[2]]
    elif operation == PERMUTE_AXES:
        oriented = [reverse(box[2]), reverse(box[0]), box[1]]
    elif operation == FLIP_AP:
        oriented = [box[0], reverse(box[1]), box[2]]
    else:
        raise ValueError(f"unknown orientation {operation!r}")
    return [[int(a), int(b)] for a, b in oriented]
