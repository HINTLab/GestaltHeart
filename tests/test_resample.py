"""Resampling onto the grid of the common frame, on a small grid."""

from __future__ import annotations

import numpy as np
import pytest

from gestaltheart.data import resample


def _ball(shape, centre, radius) -> np.ndarray:
    grid = np.indices(shape).transpose(1, 2, 3, 0)
    return ((grid - np.asarray(centre)) ** 2).sum(-1) <= radius**2


def test_grid_keeps_the_margin_around_the_foreground() -> None:
    foreground = np.zeros((50, 40, 30), dtype=bool)
    foreground[5:45, 10:20, 3:9] = True
    transform = resample.grid_transform(foreground, [1.0, 1.0, 2.0], size=32, margin_voxels=2)
    assert transform.extent_mm == (40.0, 10.0, 12.0)
    assert transform.cube_mm == pytest.approx(40.0 * 32 / 28)
    assert transform.centre_mm == (24.5, 14.5, 11.0)  # (first + last) / 2 * v: (5 + 44) / 2, (10 + 19) / 2, (3 + 8)
    assert transform.input_shape == (50, 40, 30)
    with pytest.raises(ValueError, match="empty"):
        resample.grid_transform(np.zeros((4, 4, 4), dtype=bool), [1, 1, 1])


def test_exclusive_masks_stay_disjoint_and_overlapping_masks_may_overlap() -> None:
    a = _ball((40, 40, 40), (15, 20, 20), 9)
    b = _ball((40, 40, 40), (25, 20, 20), 9)
    transform = resample.grid_transform(a | b, [1.0, 1.0, 1.0], size=32, margin_voxels=2)
    exclusive = resample.resample_masks({1: a & ~b, 2: b}, transform, exclusive=True)
    assert not (exclusive[1] & exclusive[2]).any()
    overlapping = resample.resample_masks({1: a, 2: b}, transform, exclusive=False)
    assert (overlapping[1] & overlapping[2]).any()
    assert list(overlapping) == [1, 2]


def test_volume_and_round_trip_of_a_ball() -> None:
    ball = _ball((60, 60, 30), (30, 30, 15), 12)
    voxel = [0.5, 0.5, 1.0]
    transform = resample.grid_transform(ball, voxel, size=48, margin_voxels=4)
    out = resample.resample_masks({1: ball}, transform, exclusive=True)[1]
    volume_in = ball.sum() * 0.5 * 0.5 * 1.0
    volume_out = out.sum() * transform.voxel_mm**3
    assert volume_out == pytest.approx(volume_in, rel=0.05)
    back = resample.to_input(out, transform)
    assert (back & ball).sum() / (back | ball).sum() > 0.9


def test_foreground_on_grid_is_the_union_of_the_exclusive_masks() -> None:
    a = _ball((30, 30, 30), (12, 15, 15), 6)
    b = _ball((30, 30, 30), (19, 15, 15), 6) & ~a
    transform = resample.grid_transform(a | b, [1.0, 1.0, 1.0], size=32, margin_voxels=2)
    out = resample.resample_masks({1: a, 2: b}, transform, exclusive=True)
    assert np.array_equal(resample.foreground_on_grid({1: a, 2: b}, transform), out[1] | out[2])


def test_union_needs_masks() -> None:
    with pytest.raises(ValueError):
        resample.union([])
