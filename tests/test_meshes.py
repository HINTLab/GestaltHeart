"""``tools.meshes``: the surface of a mask in the coordinates of its affine, closed, with faces pointing outwards.

A ball is meshed from a directory of NIfTI masks (the output of the entry points, a mirroring affine) and from an
``.npz`` of the dataset (bit-packed, another affine): the mesh is watertight, encloses the volume of the ball,
lies where the affine puts the ball, and its faces point outwards under both affines.  A structure cut by a face of
the grid is closed there.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import trimesh

from gestaltheart.data.frame import viewer_affine
from gestaltheart.data.io import write_mask
from tools import meshes

SIZE, RADIUS, VOXEL = 48, 12.0, 0.5
CENTRE = np.array([20.0, 24.0, 26.0])


def _ball(centre: np.ndarray = CENTRE) -> np.ndarray:
    grid = np.indices((SIZE,) * 3).transpose(1, 2, 3, 0)
    return np.linalg.norm(grid - centre, axis=-1) <= RADIUS


def _check_ball(mesh: trimesh.Trimesh, affine: np.ndarray) -> None:
    assert mesh.is_watertight
    volume = 4.0 / 3.0 * np.pi * (RADIUS * VOXEL) ** 3
    assert mesh.volume == pytest.approx(volume, rel=0.03)  # positive: the faces point outwards
    centre = affine[:3, :3] @ CENTRE + affine[:3, 3]
    assert np.allclose(mesh.centroid, centre, atol=0.05)
    assert np.allclose(np.linalg.norm(mesh.vertices - centre, axis=1), RADIUS * VOXEL, atol=VOXEL)


def test_masks_of_an_entry_point_become_meshes(tmp_path: Path) -> None:
    affine = viewer_affine(VOXEL, (SIZE,) * 3)  # mirrors the first axis
    write_mask(tmp_path / "heart" / "LV.nii.gz", _ball(), VOXEL, affine)
    write_mask(tmp_path / "heart" / "RV.nii.gz", np.zeros((SIZE,) * 3, dtype=bool), VOXEL, affine)
    meshes.main([str(tmp_path / "heart"), "--output", str(tmp_path / "meshes")])
    assert sorted(path.name for path in (tmp_path / "meshes").iterdir()) == ["LV.ply"]  # the empty one is skipped
    _check_ball(trimesh.load(tmp_path / "meshes" / "LV.ply", process=False), affine)


def test_a_file_of_the_dataset_becomes_meshes(tmp_path: Path) -> None:
    # the axes permuted in a cycle: not a symmetric matrix
    affine = np.array([[0.0, VOXEL, 0.0, 5.0], [0.0, 0.0, VOXEL, -3.0], [VOXEL, 0.0, 0.0, 7.0], [0.0, 0.0, 0.0, 1.0]])
    np.savez(
        tmp_path / "case.npz",
        SVC=np.packbits(_ball().reshape(-1)),
        affine=affine,
        shape=np.asarray((SIZE,) * 3),
        voxel_mm=np.float64(VOXEL),
    )
    meshes.main([str(tmp_path / "case.npz"), "--output", str(tmp_path / "meshes"), "--format", "stl"])
    _check_ball(trimesh.load(tmp_path / "meshes" / "SVC.stl"), affine)  # STL repeats the vertices: merged on loading


def test_a_structure_cut_by_the_grid_is_closed() -> None:
    mask = _ball(np.array([4.0, 24.0, 24.0]))  # a third of the ball lies outside the grid
    vertices, faces = meshes.surface(mask, np.diag([VOXEL, VOXEL, VOXEL, 1.0]))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    assert mesh.is_watertight and mesh.volume > 0
    assert mesh.volume == pytest.approx(mask.sum() * VOXEL**3, rel=0.03)
    assert vertices[:, 0].min() == pytest.approx(-0.5 * VOXEL)  # the cap lies half a voxel outside the first layer
