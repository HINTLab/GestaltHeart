"""Resampling a case onto the grid of the common frame (``frame.py``).

The grid is centred on the foreground of the case (the union of its structures) and sized so that the foreground
keeps a margin of ten voxels along its longest extent.  With ``first`` and ``last`` the indices of the first and
last foreground voxels and ``v`` the voxel size of the input, per axis:

    centre = (first + last) / 2 * v           extent = (last - first) * v + v
    cube = max(extent) * 256 / (256 - 2 * 10)  voxel_mm = cube / 256

Input voxel j has its centre at j * v, grid voxel i at centre + (i - 127.5) * voxel_mm, along the axes of the input
array.  Everything outside the input array is background.

Each structure is interpolated linearly as a 0/1 volume.  Exclusive label maps (ImageCAS, WHS3D): the interpolated
union of the structures decides which grid voxels are foreground (> 0.5), and each foreground voxel goes to the
structure with the largest interpolated value.  Overlapping masks (TotalSeg): each structure keeps the grid voxels
where its own value exceeds 0.5, and the foreground voxels that none keeps go to the structure with the largest
value.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi

from gestaltheart.data.frame import GRID_SIZE, MARGIN_VOXELS


@dataclass(frozen=True)
class GridTransform:
    """Where the grid of a case lies in its input array.  Lengths in millimetres, along the input axes."""

    input_voxel_mm: tuple[float, float, float]
    input_shape: tuple[int, int, int]
    centre_mm: tuple[float, float, float]  # centre of the grid
    extent_mm: tuple[float, float, float]  # extent of the foreground
    cube_mm: float  # edge of the grid
    voxel_mm: float  # edge of a grid voxel
    size: int = GRID_SIZE


def grid_transform(
    foreground: np.ndarray, input_voxel_mm: Sequence[float], size: int = GRID_SIZE, margin_voxels: int = MARGIN_VOXELS
) -> GridTransform:
    """The grid of a case, from its foreground (bool, on the input array)."""
    voxels = np.argwhere(foreground)
    if voxels.size == 0:
        raise ValueError("empty foreground")
    first, last = voxels.min(0), voxels.max(0)
    v = np.asarray(input_voxel_mm, dtype=np.float64)
    centre = (first + last) / 2.0 * v
    extent = (last - first) * v + v
    cube = float(extent.max()) * size / (size - 2 * margin_voxels)
    return GridTransform(
        input_voxel_mm=_floats(v),
        input_shape=tuple(int(n) for n in foreground.shape),
        centre_mm=_floats(centre),
        extent_mm=_floats(extent),
        cube_mm=cube,
        voxel_mm=cube / size,
        size=int(size),
    )


def resample_masks(
    masks: Mapping[int, np.ndarray], transform: GridTransform, *, exclusive: bool
) -> dict[int, np.ndarray]:
    """The masks of a case (bool, on the input array) on the grid, in the order of their slot ids."""
    cropped, local = _crop(masks, transform)
    slots = sorted(int(slot) for slot in cropped)
    inside = _interpolate(union(cropped.values()), local) > 0.5
    best = np.full((local.size,) * 3, -np.inf, dtype=np.float32)
    best_slot = np.zeros((local.size,) * 3, dtype=np.int16)
    own: dict[int, np.ndarray] = {}
    for slot in slots:
        value = _interpolate(cropped[slot], local)
        better = value > best
        if not exclusive:
            own[slot] = value > 0.5
        best[better] = value[better]
        best_slot[better] = slot
    if exclusive:
        return {slot: inside & (best_slot == slot) for slot in slots}
    unclaimed = inside & ~union(own.values())
    return {slot: own[slot] | (unclaimed & (best_slot == slot)) for slot in slots}


def foreground_on_grid(masks: Mapping[int, np.ndarray], transform: GridTransform) -> np.ndarray:
    """The grid voxels inside the union of the masks: its linear interpolation exceeds 0.5."""
    cropped, local = _crop(masks, transform)
    return _interpolate(union(cropped.values()), local) > 0.5


def to_input(mask: np.ndarray, transform: GridTransform) -> np.ndarray:
    """A mask on the grid, brought back onto the input array by nearest neighbour (for round-trip checks)."""
    v = np.asarray(transform.input_voxel_mm, dtype=np.float64)
    t = float(transform.voxel_mm)
    c = np.asarray(transform.centre_mm, dtype=np.float64)
    scale = v / t
    offset = -c / t + (transform.size - 1) / 2.0
    back = ndi.affine_transform(
        np.asarray(mask).astype(np.uint8),
        scale,
        offset=offset,
        output_shape=tuple(transform.input_shape),
        order=0,
        mode="constant",
        cval=0,
        prefilter=False,
    )
    return back > 0


def union(masks: Iterable[np.ndarray]) -> np.ndarray:
    """The union of bool masks of one shape, as a new array."""
    result = None
    for mask in masks:
        result = np.array(mask, dtype=bool) if result is None else result | mask
    if result is None:
        raise ValueError("no masks")
    return result


def _interpolate(mask: np.ndarray, transform: GridTransform) -> np.ndarray:
    """Linear interpolation of a 0/1 mask onto the grid (float32).

    The mask is padded with one background voxel, so that the outer half of a border voxel fades to background
    instead of being cut at the edge of the array.
    """
    v = np.asarray(transform.input_voxel_mm, dtype=np.float64)
    c = np.asarray(transform.centre_mm, dtype=np.float64)
    scale = float(transform.voxel_mm) / v
    offset = c / v - (transform.size - 1) / 2.0 * scale + 1
    return ndi.affine_transform(
        np.pad(np.asarray(mask).astype(np.float32), 1),
        scale,
        offset=offset,
        output_shape=(transform.size,) * 3,
        order=1,
        mode="constant",
        cval=0.0,
        prefilter=False,
    )


def _crop(
    masks: Mapping[int, np.ndarray], transform: GridTransform, margin: int = 2
) -> tuple[dict[int, np.ndarray], GridTransform]:
    """The masks cut to the part of the input array that the grid covers, and the transform of that part.

    The foreground lies inside the grid, so interpolation inside the cut part gives the same values.
    """
    v = np.asarray(transform.input_voxel_mm, dtype=np.float64)
    c = np.asarray(transform.centre_mm, dtype=np.float64)
    half = transform.voxel_mm * (transform.size - 1) / 2.0
    shape = np.asarray(transform.input_shape)
    first = np.clip(np.floor((c - half) / v).astype(int) - margin, 0, shape)
    stop = np.clip(np.ceil((c + half) / v).astype(int) + margin + 1, 0, shape)
    window = tuple(slice(a, b) for a, b in zip(first, stop, strict=True))
    local = GridTransform(
        input_voxel_mm=transform.input_voxel_mm,
        input_shape=tuple(int(b - a) for a, b in zip(first, stop, strict=True)),
        centre_mm=_floats(c - first * v),
        extent_mm=transform.extent_mm,
        cube_mm=transform.cube_mm,
        voxel_mm=transform.voxel_mm,
        size=transform.size,
    )
    return {slot: mask[window] for slot, mask in masks.items()}, local


def _floats(values: np.ndarray) -> tuple[float, ...]:
    return tuple(float(x) for x in values)
