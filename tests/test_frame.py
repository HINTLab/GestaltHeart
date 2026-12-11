"""Orientation and voxel indices of the common frame."""

from __future__ import annotations

import numpy as np
import pytest

from gestaltheart.data import frame


def test_each_dataset_has_its_orientation() -> None:
    assert frame.orientation("imagecas") == frame.IDENTITY
    assert frame.orientation("totalseg", "s0001") == frame.MIRROR_X
    assert frame.orientation("zenodo_hd", "X") == frame.FLIP_AP
    assert frame.orientation("whs3d", "whs2008_ct_12") == frame.IDENTITY
    assert frame.orientation("whs3d", "whs_mri_a010") == frame.PERMUTE_AXES
    assert frame.orientation("whs3d", "any", subset="mri30") == frame.PERMUTE_AXES
    with pytest.raises(ValueError, match="unknown dataset"):
        frame.orientation("mmwhs")


@pytest.mark.parametrize("operation", frame.ORIENTATIONS)
def test_index_maps_follow_the_voxels(operation: str) -> None:
    """A single voxel moved by ``orient`` lands where ``grid_to_frame_index`` says, and back."""
    rng = np.random.default_rng(0)
    grid = np.zeros((frame.GRID_SIZE,) * 3, dtype=np.uint8)
    for _ in range(5):
        i, j, k = (int(x) for x in rng.integers(0, frame.GRID_SIZE, size=3))
        grid[:] = 0
        grid[i, j, k] = 1
        landed = np.argwhere(frame.orient(grid, operation))[0]
        assert frame.grid_to_frame_index([[i, j, k]], operation)[0].tolist() == landed.tolist()
        assert frame.frame_to_grid_index([landed], operation)[0].tolist() == [i, j, k]


@pytest.mark.parametrize("operation", frame.ORIENTATIONS)
def test_support_box_is_the_box_of_the_oriented_voxels(operation: str) -> None:
    """A box of grid voxels [10, 20] x [30, 60] x [5, 200], given in mm, comes back as the box after orientation."""
    centre, voxel = [3.0, -7.5, 12.0], 0.8
    first, last = np.array([10, 30, 5]), np.array([20, 60, 200])
    lo_mm = frame.grid_index_to_mm(first, centre, voxel) - 0.3 * voxel
    hi_mm = frame.grid_index_to_mm(last, centre, voxel) + 0.3 * voxel
    box = frame.support_box(lo_mm, hi_mm, centre, voxel, operation)
    grid = np.zeros((frame.GRID_SIZE,) * 3, dtype=bool)
    grid[10:21, 30:61, 5:201] = True
    voxels = np.argwhere(frame.orient(grid, operation))
    assert box == [[int(voxels[:, d].min()), int(voxels[:, d].max())] for d in range(3)]


def test_support_box_of_an_empty_interval_has_first_after_last() -> None:
    box = frame.support_box([0.0, 0.0, 0.0], [-1.0, 5.0, 5.0], [0.0, 0.0, 0.0], 1.0, frame.IDENTITY)
    assert box[0][0] > box[0][1] and box[1][0] <= box[1][1]


def test_millimetres_and_grid_indices_are_inverse() -> None:
    index = np.random.default_rng(1).uniform(0, 255, size=(50, 3))
    mm = frame.grid_index_to_mm(index, [1.0, 2.0, 3.0], 0.37)
    assert np.allclose(frame.mm_to_grid_index(mm, [1.0, 2.0, 3.0], 0.37), index)
    assert frame.grid_index_to_mm([frame.CENTRE_INDEX] * 3, [1.0, 2.0, 3.0], 0.37).tolist() == [1.0, 2.0, 3.0]


def test_orient_rejects_unknown_operations() -> None:
    with pytest.raises(ValueError):
        frame.orient(np.zeros((2, 2, 2)), "flip")
