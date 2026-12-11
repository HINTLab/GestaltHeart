"""Derived parents: the closing of the heart."""

from __future__ import annotations

import numpy as np

from gestaltheart.data import parents


def test_closing_contains_the_mask_and_fills_a_narrow_gap() -> None:
    mask = np.zeros((30, 20, 20), dtype=bool)
    mask[5:14, 5:15, 5:15] = True
    mask[15:25, 5:15, 5:15] = True  # a gap of one voxel at x = 14
    closed = parents.close(mask, radius_mm=1.0, voxel_mm=0.5)
    assert np.all(closed[mask])
    assert closed[14, 10, 10]
    assert not closed[2, 10, 10]


def test_closing_with_radius_zero_is_a_copy() -> None:
    mask = np.zeros((5, 5, 5), dtype=bool)
    mask[2, 2, 2] = True
    closed = parents.close(mask, radius_mm=0.0, voxel_mm=1.0)
    assert np.array_equal(closed, mask) and closed is not mask
