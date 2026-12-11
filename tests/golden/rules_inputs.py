"""Synthetic hearts on a small grid for the golden tests of the anatomical rules, and the requests scored on them.

Chambers are ellipsoids, vessels tubes, walls shells around their cavity, valve planes, caps and stumps small discs
where their partners meet.  The scenarios cover the datasets' requests (what is observed, what is generated, with or
without labels, voxel size and covered box) and the edge cases: empty structures, crumbs, a structure in many tiny
pieces, an overfilled one, one on the faces of the grid, partners with the same centroid, slots missing from the grid.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import ndimage

SIZE = 48
ALL_SLOTS = tuple(range(1, 32))


def _coordinates(size: int = SIZE) -> np.ndarray:
    return np.stack(np.meshgrid(*[np.arange(size, dtype=np.float64)] * 3, indexing="ij"), axis=-1)


def ellipsoid(centre: Sequence[float], radii: Sequence[float], size: int = SIZE) -> np.ndarray:
    return (((_coordinates(size) - np.asarray(centre)) / np.asarray(radii)) ** 2).sum(-1) <= 1.0


def tube(path: Sequence[Sequence[float]], radius: float, size: int = SIZE) -> np.ndarray:
    points = _coordinates(size)
    path = np.asarray(path, dtype=np.float64)
    inside = np.zeros(points.shape[:-1], dtype=bool)
    for a, b in zip(path[:-1], path[1:], strict=True):
        along = np.clip(((points - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(), 0.0, 1.0)
        inside |= ((points - (a + along[..., None] * (b - a))) ** 2).sum(-1) <= radius**2
    return inside


def heart() -> dict[int, np.ndarray]:
    """Masks of all 31 slots of one synthetic heart."""
    m = {
        9: ellipsoid((26, 22, 28), (8, 7, 7)),
        4: ellipsoid((24, 22, 15), (8, 6, 5)),
        3: ellipsoid((14, 24, 12), (6, 6, 5)),
        7: ellipsoid((14, 24, 30), (6, 6, 6)),
        5: tube([(18, 16, 18), (8, 12, 22)], 2.5),
        11: tube([(18, 18, 26), (6, 18, 26)], 2.5),
        12: tube([(6, 31, 33), (40, 31, 33)], 2.0),
        1: tube([(2, 24, 12), (9, 24, 12)], 2.0),
        2: tube([(19, 25, 12), (30, 27, 10)], 2.0),
        6: tube([(14, 33, 34), (14, 28, 32)], 1.5) | tube([(9, 31, 25), (12, 28, 27)], 1.5),
        8: ellipsoid((11, 18, 35), (2, 2, 3)),
        13: tube([(18, 14, 26), (26, 12, 31), (34, 14, 33)], 1.2) | tube([(19, 15, 20), (28, 15, 9)], 1.2),
    }
    m[10] = ellipsoid((26, 22, 28), (10, 9, 9)) & ~m[9]
    m[14] = ndimage.binary_dilation(m[3] | m[4] | m[5] | m[7] | m[9] | m[10], iterations=2)
    m[15] = m[11] | m[12]
    for wall, cavity in ((16, 4), (17, 7), (18, 3)):
        m[wall] = ndimage.binary_dilation(m[cavity], iterations=2) & ~m[cavity]
    m[16] &= ~m[10]
    m.update(
        {
            19: ellipsoid((20, 23, 29), (1.2, 3, 3)),
            20: ellipsoid((19, 23, 13), (1.2, 3, 3)),
            21: ellipsoid((19, 20, 27), (1.2, 2.5, 2.5)),
            28: ellipsoid((16.5, 16, 18), (1.2, 2.5, 2.5)),
            22: ellipsoid((14, 29, 32), (1.5, 1.5, 1.5)),
            23: ellipsoid((12, 28, 27), (1.5, 1.5, 1.5)),
            24: ellipsoid((15, 29, 33), (1.2, 1.2, 1.2)),
            25: ellipsoid((40, 40, 40), (1.5, 1.5, 1.5)),  # far from its partners
            29: ellipsoid((8.5, 24, 12), (1.2, 2.2, 2.2)),
            30: ellipsoid((19.5, 25, 12), (1.2, 2.2, 2.2)),
            31: ellipsoid((12.5, 19.5, 33.5), (1.2, 2, 2)),
            26: ellipsoid((17, 18, 26), (1, 3.2, 3.2)) & ~ellipsoid((17, 18, 26), (1, 2, 2)),
            27: ellipsoid((17.5, 15.6, 18.4), (1, 3, 3)),
        }
    )
    # crumbs: a voxel of the coronary arteries and one of the LAA cap away from their bodies
    m[13][40, 4, 4] = True
    m[31][30, 40, 6] = True
    return m


def stack(masks: dict[int, np.ndarray], slots: Sequence[int]) -> np.ndarray:
    grid = np.zeros((SIZE, SIZE, SIZE, len(slots)), dtype=bool)
    for i, slot in enumerate(slots):
        if slot in masks:
            grid[..., i] = masks[slot]
    return grid


def _edge_case() -> dict[int, np.ndarray]:
    m = heart()
    m[1] = np.zeros((SIZE,) * 3, dtype=bool)
    m[1][0, 0, :20] = True  # 20 voxels: empty
    pieces = np.zeros((SIZE,) * 3, dtype=bool)
    pieces[1:SIZE:4, 1:SIZE:4, 2:42:4] = True  # 1,440 single voxels: no piece holds 1 %
    m[2] = pieces
    m[4] = ellipsoid((24, 24, 24), (20, 22, 22))  # overfilled
    m[13] = tube([(0, 10, 10), (47, 10, 10)], 2.0) | tube([(20, 0, 30), (20, 47, 30)], 1.5)  # on the faces
    m[9] = m[7].copy()  # the mitral plane's partners share their centroid
    m[22] = np.zeros((SIZE,) * 3, dtype=bool)  # empty cap
    m[5] = np.zeros((SIZE,) * 3, dtype=bool)  # empty vessel of the PA stump
    return m


SUPPORT = [[2, 45], [0, 47], [3, 40]]


def scenarios() -> dict[str, dict]:
    """name -> occupancy (and labels), slots, request and case metadata."""
    hd50 = tuple(range(16, 32))
    full = heart()
    labels = heart()
    labels[14] = ndimage.binary_dilation(labels[3] | labels[4] | labels[7] | labels[9], iterations=1)
    labels[15] = labels[11]
    edge_slots = [1, 2, 4, 5, 6, 7, 9, 11, 13, 16, 19, 22, 26, 27]
    return {
        "imagecas_whole_heart": dict(
            occupancy=stack(full, ALL_SLOTS),
            labels=stack(labels, ALL_SLOTS),
            slots=ALL_SLOTS,
            observed=(3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15),
            targets=(1, 2, 11, 12) + hd50,
            shifts=np.array([24.0, 23.5, 24.25], dtype=np.float32),
            scale_factor=0.04,
            support_box=SUPPORT,
            voxel_mm=0.7,
        ),
        "whs3d_whole_heart": dict(
            occupancy=stack(full, ALL_SLOTS),
            slots=ALL_SLOTS,
            observed=(3, 4, 5, 7, 9, 10, 11, 12, 14, 15),
            targets=(1, 2, 6, 8, 13) + hd50,
            shifts=np.array([20.0, 22.0, 26.0], dtype=np.float32),
            scale_factor=0.031,
            voxel_mm=0.55,
        ),
        "generation": dict(
            occupancy=stack(full, ALL_SLOTS),
            slots=ALL_SLOTS,
            observed=(),
            targets=tuple(range(1, 14)) + hd50,
            shifts=np.full(3, (SIZE - 1) / 2.0, dtype=np.float32),
            scale_factor=0.045,
            voxel_mm=0.6,
        ),
        "totalseg_without_voxel_size": dict(
            occupancy=stack(full, ALL_SLOTS),
            labels=stack(labels, ALL_SLOTS),
            slots=ALL_SLOTS,
            observed=(1, 2, 6, 8, 14, 15),
            targets=(3, 4, 5, 7, 9, 10, 11, 12, 13),
            shifts=np.array([24.0, 24.0, 24.0], dtype=np.float32),
            scale_factor=0.05,
            support_box=SUPPORT,
        ),
        # A holdout request: some partners of the targets are neither observed nor generated.
        "holdout_absent_partners": dict(
            occupancy=stack(full, ALL_SLOTS),
            slots=ALL_SLOTS,
            observed=(6, 8, 13, 15),
            targets=(3, 4, 9),
            shifts=np.array([24.0, 24.0, 24.0], dtype=np.float32),
            scale_factor=0.04,
            voxel_mm=0.8,
        ),
        "edge_cases": dict(
            occupancy=stack(_edge_case(), edge_slots),
            slots=tuple(edge_slots),
            observed=(7, 9, 11),
            targets=(1, 2, 4, 5, 6, 13, 16, 19, 22, 26, 27),
            shifts=np.array([10.0, 30.0, 20.0], dtype=np.float32),
            scale_factor=0.07,
            support_box=[[5, 40], [5, 40], [5, 40]],
            voxel_mm=1.0,
        ),
    }
