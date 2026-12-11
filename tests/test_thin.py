"""Repair of thin structures."""

from __future__ import annotations

import numpy as np
import pytest

from gestaltheart.data import resample, thin


def test_drawn_path_is_6_connected_and_joins_both_ends() -> None:
    out = np.zeros((12, 12, 12), dtype=bool)
    thin._draw_path(np.array([1, 2, 3]), np.array([9, 5, 10]), out)
    assert out[1, 2, 3] and out[9, 5, 10]
    assert thin.connected_pieces(out, 1.0)["cc6"] == 1


def test_burn_only_pieces_are_dropped() -> None:
    bulk = np.zeros((10, 10, 10), dtype=bool)
    bulk[2:5, 2:5, 2:5] = True
    burn = np.zeros_like(bulk)
    burn[5, 3, 3] = True  # touches the bulk
    burn[8, 8, 8] = True  # does not
    kept = thin._drop_burn_only(bulk, burn)
    assert kept[5, 3, 3] and not kept[8, 8, 8]


def test_connected_pieces_under_three_connectivities() -> None:
    mask = np.zeros((6, 6, 6), dtype=bool)
    mask[1, 1, 1] = mask[2, 2, 2] = True  # corner contact
    mask[4, 4, 4] = True
    counts = thin.connected_pieces(mask, 1.0)
    assert (counts["cc6"], counts["cc18"], counts["cc26"], counts["cc26_ge1mm3"]) == (3, 3, 2, 2)


def test_skeleton_burn_of_a_thin_tube_is_connected_on_the_grid() -> None:
    tube = np.zeros((60, 12, 12), dtype=bool)
    tube[5:55, 4:7, 4:7] = True  # three voxels wide: the skeleton of a tube two voxels wide is empty
    transform = resample.grid_transform(tube, [0.5, 0.5, 0.5])
    burn, points = thin.skeleton_burn(tube, [0.5, 0.5, 0.5], transform)
    assert points > 0
    assert thin.connected_pieces(burn, 1.0)["cc26"] == 1


def test_skeleton_burn_needs_the_grid_of_the_common_frame() -> None:
    tube = np.zeros((20, 9, 9), dtype=bool)
    tube[2:18, 3:6, 3:6] = True
    small = resample.grid_transform(tube, [0.5, 0.5, 0.5], size=48, margin_voxels=4)
    with pytest.raises(ValueError, match="256"):
        thin.skeleton_burn(tube, [0.5, 0.5, 0.5], small)
