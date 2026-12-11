r"""Surface meshes of a heart: one mesh per structure, from the masks of the entry points or of the dataset.

    python -m tools.meshes hearts/heart_0000 --output meshes/               # a directory of <structure>.nii.gz
    python -m tools.meshes generated/totalseg/s0626.npz --output meshes/    # a file of the released dataset

Each mask becomes its surface at half occupancy (marching cubes), written as ``<output>/<structure>.ply`` (or
``.stl``, ``.obj``).  The vertices are in the coordinates of the affine of the masks, in millimetres: right, anterior,
superior for the masks of the entry points, the coordinates of the original data for the dataset and the examples.
The faces point outwards.  A structure that reaches a face of the grid is closed there; an empty one is skipped.
The meshes follow the voxels and are closed; in thin structures a few edges, where two voxels touch along an edge
only, carry four faces.  Smooth or remesh them if a simulation needs it.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import nibabel as nib
import numpy as np
import trimesh
from skimage import measure

GRID_KEYS = ("affine", "shape", "voxel_mm")  # what a file of the dataset holds besides its masks


def read_masks(path: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """``({structure: bool mask}, affine)`` of a directory of ``<structure>.nii.gz`` or of an ``.npz`` of the
    dataset (bit-packed masks with ``affine`` and ``shape``)."""
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.nii.gz"))
        if not files:
            raise SystemExit(f"{path} holds no <structure>.nii.gz")
        images = {file.name[: -len(".nii.gz")]: nib.load(file) for file in files}
        affine = next(iter(images.values())).affine
        return {name: np.asarray(image.dataobj) > 0 for name, image in images.items()}, np.asarray(affine)
    packed = np.load(path)
    shape = tuple(int(size) for size in packed["shape"])
    masks = {
        name: np.unpackbits(packed[name], count=int(np.prod(shape))).reshape(shape).astype(bool)
        for name in packed.files
        if name not in GRID_KEYS
    }
    return masks, np.asarray(packed["affine"], dtype=np.float64)


def surface(mask: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(vertices [n, 3] in the coordinates of the affine, faces [m, 3])`` of the surface of a non-empty mask."""
    occupied = [np.flatnonzero(mask.any(axis=tuple(a for a in range(3) if a != axis))) for axis in range(3)]
    first = np.array([index[0] for index in occupied])
    last = np.array([index[-1] for index in occupied])
    box = mask[first[0] : last[0] + 1, first[1] : last[1] + 1, first[2] : last[2] + 1]
    # one empty voxel around the box: the surface closes where the structure reaches a face of the grid
    vertices, faces, _, _ = measure.marching_cubes(np.pad(box, 1).astype(np.float32), level=0.5)
    vertices = (vertices - 1.0 + first) @ affine[:3, :3].T + affine[:3, 3]
    if _signed_volume(vertices, faces) < 0:  # a mirroring affine, or the winding of marching cubes
        faces = faces[:, ::-1]
    return vertices, np.ascontiguousarray(faces)


def _signed_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """The volume enclosed by a closed surface; positive when its faces point outwards."""
    a, b, c = (vertices[faces[:, corner]] for corner in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("heart", type=Path, help="a directory of <structure>.nii.gz, or an .npz of the dataset")
    parser.add_argument("--output", required=True, type=Path, help="the meshes are written here")
    parser.add_argument("--format", choices=("ply", "stl", "obj"), default="ply")
    args = parser.parse_args(argv)
    masks, affine = read_masks(args.heart)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, mask in masks.items():
        if not mask.any():
            print(f"{name}: empty, skipped", flush=True)
            continue
        vertices, faces = surface(mask, affine)
        trimesh.Trimesh(vertices=vertices, faces=faces, process=False).export(args.output / f"{name}.{args.format}")
        print(f"{name}: {len(vertices)} vertices, {len(faces)} faces", flush=True)


if __name__ == "__main__":
    main()
