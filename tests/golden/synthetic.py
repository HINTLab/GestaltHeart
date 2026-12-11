"""Synthetic cases for the golden tests of the common frame, made of ellipsoids and tubes.

Shapes are defined in millimetres and evaluated at the voxel centres of a grid (voxel j at j * v), so that a refined
label map and its full-resolution original agree where they overlap.  The cases are built to reach every branch of
the processing: exclusive label maps and overlapping masks; anisotropic voxels; a foreground that touches the edge of
its array; thin structures that resampling cuts and the repair joins; a coronary piece that only the original has;
a structure that vanishes; a label that maps to no structure.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

IMAGECAS_LABELS = {1: 10, 2: 7, 3: 9, 4: 3, 5: 4, 6: 15, 7: 5, 8: 8, 9: 13, 10: 6}
WHS3D_LABELS = {205: 10, 420: 7, 500: 9, 550: 3, 600: 4, 820: 11, 822: 12, 850: 5}


def voxel_centres(shape: Sequence[int], voxel_mm: Sequence[float]) -> np.ndarray:
    """Millimetre position of every voxel centre, ``[*shape, 3]``."""
    axes = [np.arange(n, dtype=np.float64) * v for n, v in zip(shape, voxel_mm, strict=True)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def ellipsoid(points: np.ndarray, centre: Sequence[float], radii: Sequence[float]) -> np.ndarray:
    return (((points - np.asarray(centre)) / np.asarray(radii)) ** 2).sum(-1) <= 1.0


def tube(points: np.ndarray, path: Sequence[Sequence[float]], radius: float) -> np.ndarray:
    """Voxels whose centre lies within ``radius`` of a polyline."""
    path = np.asarray(path, dtype=np.float64)
    inside = np.zeros(points.shape[:-1], dtype=bool)
    for a, b in zip(path[:-1], path[1:], strict=True):
        ab = b - a
        along = np.clip(((points - a) * ab).sum(-1) / (ab * ab).sum(), 0.0, 1.0)
        nearest = a + along[..., None] * ab
        inside |= ((points - nearest) ** 2).sum(-1) <= radius**2
    return inside


def _coronary_path() -> list[list[float]]:
    angles = np.linspace(0.0, 1.6 * np.pi, 41)
    return [[22 + 11.3 * np.cos(a), 20 + 10.3 * np.sin(a), 9 + 2.2 * a] for a in angles]


def imagecas_like(points: np.ndarray, *, original: bool) -> np.ndarray:
    """An ImageCAS label map (labels as in the dataset) on the voxel centres ``points``.

    Later shapes overwrite earlier ones, in the priority of the refined maps (coronary arteries over PV over LAA over
    the chambers).  The original full-resolution map also has a coronary speck that the refined map does not have.
    """
    labels = np.zeros(points.shape[:-1], dtype=np.int32)
    shapes = [
        (7, tube(points, [(14, 15, 22), (15, 12, 30), (17, 9, 36)], 2.2)),
        (6, tube(points, [(21, 19, 24), (21, 21, 32), (20, 24, 37)], 2.6)),
        (1, ellipsoid(points, (22, 20, 16), (10.5, 9.5, 11.5))),
        (4, ellipsoid(points, (10, 23, 25), (5, 5, 5))),
        (5, ellipsoid(points, (11.5, 19, 14), (5, 7, 8))),
        (2, ellipsoid(points, (27, 25, 28), (6, 5, 4.5))),
        (3, ellipsoid(points, (22, 20, 16), (8, 7, 9))),
        (
            8,
            ellipsoid(points, (32.5, 18.5, 30), (2.2, 2.2, 2.2))
            | tube(points, [(29.5, 21.5, 29.5), (32, 19, 30)], 0.7),
        ),
        (
            10,
            tube(points, [(31, 28, 28), (36.5, 33, 29)], 0.8)
            | tube(points, [(24, 29, 30), (19, 35, 33)], 0.8)
            | tube(points, [(30, 27, 25), (35, 31, 21)], 0.8),
        ),
        (9, tube(points, _coronary_path(), 0.55) | tube(points, [(31, 23, 13), (34, 27, 8)], 0.5)),
    ]
    if original:
        shapes.append((9, ellipsoid(points, (4, 4, 4), (0.7, 0.7, 0.7))))
    for label, mask in shapes:
        labels[mask] = label
    return labels


def totalseg_like(points: np.ndarray) -> dict[int, np.ndarray]:
    """Overlapping TotalSeg masks by slot.  The aorta runs from one end of the array to the other; the IVC (slot 2)
    is added by the caller as one voxel."""
    x_end = float(points[-1, 0, 0, 0])
    return {
        14: ellipsoid(points, (70, 9, 8), (45, 8, 7.5)),
        15: tube(points, [(0, 4, 4), (70, 3.5, 5), (x_end, 4.5, 4)], 2.2),
        1: tube(points, [(20, 14, 12), (5, 15, 14)], 1.6),
        6: tube(points, [(95, 12, 10), (120, 15, 12)], 0.45) | tube(points, [(90, 5, 12), (115, 2, 14)], 0.45),
        8: ellipsoid(points, (100, 10, 5), (2, 2, 2)) | tube(points, [(96, 10, 6), (100, 10, 5)], 0.35),
    }


def whs3d_like(points: np.ndarray) -> np.ndarray:
    """A WHS3D label map (labels as in the dataset), with a blob of a label that maps to no structure (999)."""
    labels = np.zeros(points.shape[:-1], dtype=np.int32)
    shapes = [
        (822, tube(points, [(45, 38, 2), (46, 37, 40)], 3.0)),
        (820, tube(points, [(26, 22, 26), (28, 25, 38), (40, 33, 41)], 3.2)),
        (850, tube(points, [(20, 14, 24), (16, 10, 36)], 2.6)),
        (205, ellipsoid(points, (27, 20, 16), (12, 10, 12))),
        (600, ellipsoid(points, (15, 15, 14), (6, 7, 8))),
        (550, ellipsoid(points, (13, 26, 26), (6, 6, 6))),
        (420, ellipsoid(points, (33, 30, 28), (7, 6, 5))),
        (500, ellipsoid(points, (27, 20, 16), (9, 8, 10))),
        (999, ellipsoid(points, (50, 5, 5), (2, 2, 2))),
    ]
    for label, mask in shapes:
        labels[mask] = label
    return labels


def vanishing_voxel(
    candidates: Sequence[Sequence[int]],
    input_voxel_mm: Sequence[float],
    centre_mm: Sequence[float],
    grid_voxel_mm: float,
    size: int,
) -> tuple[int, int, int]:
    """The first candidate voxel whose linear interpolation stays below 0.4 at every grid point.

    A single voxel j interpolates to prod(max(0, 1 - |x - j|)) at a grid point x (in input voxels), so only the
    nearest grid coordinate per axis matters.
    """
    v = np.asarray(input_voxel_mm, dtype=np.float64)
    grid_in_input = [
        (centre_mm[axis] + (np.arange(size) - (size - 1) / 2.0) * grid_voxel_mm) / v[axis] for axis in range(3)
    ]
    for candidate in candidates:
        peak = 1.0
        for axis in range(3):
            distance = np.abs(grid_in_input[axis] - candidate[axis]).min()
            peak *= max(0.0, 1.0 - distance)
        if peak < 0.4:
            return tuple(int(c) for c in candidate)
    raise ValueError("no candidate vanishes")


# ---- WHS3D files with a given header layout, and small cases for the steps after the masks

# Affines whose axis codes are LPS, LAS and PSR (the layouts of the WHS3D subsets).
AFFINES = {
    "LPS": np.diag([-0.8, -0.8, 1.2, 1.0]),
    "LAS": np.diag([-0.9, 0.9, 1.0, 1.0]),
    "PSR": np.array([[0.0, 0.0, 1.1, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]),
}


def whs3d_volume(shape: Sequence[int], flip_ap: bool, flip_lr: bool, with_pa: bool = True) -> np.ndarray:
    """A small WHS3D label array whose AP (and LR) sign is negative when ``flip_ap`` (``flip_lr``) is set."""
    labels = np.zeros(shape, dtype=np.int16)
    x, y, z = (np.asarray(shape) - 1) / 2.0
    points = np.stack(np.meshgrid(*[np.arange(n, dtype=np.float64) for n in shape], indexing="ij"), axis=-1)
    rv_y, la_y = (y + 5, y - 5) if not flip_ap else (y - 5, y + 5)
    lv_x, ra_x = (x + 5, x - 5) if not flip_lr else (x - 5, x + 5)
    shapes = [
        (205, ellipsoid(points, (lv_x, y, z - 2), (5, 5, 5))),
        (500, ellipsoid(points, (lv_x, y, z - 2), (3.5, 3.5, 3.5))),
        (550, ellipsoid(points, (ra_x, y, z + 1), (3, 3, 3))),
        (600, ellipsoid(points, (x, rv_y, z - 3), (3, 3, 4))),
        (420, ellipsoid(points, (x, la_y, z + 3), (3, 3, 3))),
        (820, tube(points, [(x, y, z), (x, y, z + 9)], 1.6)),
        (822, tube(points, [(x + 4, la_y, 1), (x + 4, la_y, z)], 1.4)),
    ]
    if with_pa:
        shapes.append((850, tube(points, [(x, rv_y, z), (x - 2, rv_y, z + 8)], 1.5)))
    for label, mask in shapes:
        labels[mask] = label
    return labels


def small_case_masks(kind: str) -> dict[int, np.ndarray]:
    """Masks by slot of a small case in the common frame (40^3), for the derived parents and the normalization."""
    points = voxel_centres((40, 40, 40), (1.0, 1.0, 1.0))
    chambers = {
        3: ellipsoid(points, (12, 20, 22), (5, 5, 5)),
        4: ellipsoid(points, (14, 13, 14), (5, 6, 7)),
        5: tube(points, [(15, 12, 20), (17, 8, 30)], 2.0),
        7: ellipsoid(points, (26, 25, 25), (5, 4, 4)),
        9: ellipsoid(points, (24, 18, 14), (6, 5, 7)),
        10: ellipsoid(points, (24, 18, 14), (8, 7, 9)) & ~ellipsoid(points, (24, 18, 14), (6, 5, 7)),
    }
    if kind == "imagecas":
        return {**chambers, 13: tube(points, [(10, 10, 10), (30, 12, 12)], 0.9)}
    if kind == "whs3d":
        return {
            **chambers,
            11: tube(points, [(22, 22, 22), (22, 24, 34)], 2.4),
            12: tube(points, [(32, 30, 4), (32, 30, 30)], 2.0),
        }
    if kind == "whs3d_without_pa":
        whs = small_case_masks("whs3d")
        del whs[5]
        return whs
    raise ValueError(kind)
