"""Synthetic HD50 cases for the golden test of the Geometric and transplant baselines.

Ten cases on a 32^3 grid, each a shifted and scaled copy of one layout: the RV and LV pools, the myocardium around the
LV, the LA and RA cavities, the three walls lining their pools, the mitral and tricuspid planes between their pools,
and small blobs for the other HD50 structures (one of them empty in one case).  The split file also lists cases of
another dataset, which the command must skip.
"""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

SIZE = 32
SPLIT = {"train": [f"A{i}" for i in range(6)], "val": ["V0", "V1"], "test": ["T0", "T1"]}


def _ellipsoid(centre, radii) -> np.ndarray:
    points = np.stack(np.meshgrid(*[np.arange(SIZE, dtype=np.float64)] * 3, indexing="ij"), axis=-1)
    return (((points - np.asarray(centre)) / np.asarray(radii)) ** 2).sum(-1) <= 1.0


def case_masks(rng: np.random.Generator) -> dict:
    shift, scale = rng.uniform(-1.5, 1.5, 3), rng.uniform(0.9, 1.1)

    def blob(centre, radii):
        return _ellipsoid(np.asarray(centre) + shift, np.asarray(radii) * scale)

    m = {4: blob((16, 12, 10), (5, 4, 3.5)), 9: blob((16, 12, 20), (5, 4, 4)), "LA": blob((8, 18, 20), (3, 3.5, 3.5))}
    m["RA"] = blob((8, 18, 10), (3, 3.5, 3))
    m[10] = ndimage.binary_dilation(m[9], iterations=2) & ~m[9]
    for wall, pool in ((16, 4), (17, "LA"), (18, "RA")):
        m[wall] = ndimage.binary_dilation(m[pool], iterations=1) & ~m[pool] & ~m[10]
    m[19] = blob((12, 15, 20), (1, 2.5, 2.5)) & ~m[9] & ~m["LA"]
    m[20] = blob((12, 15, 10), (1, 2.5, 2.5)) & ~m[4] & ~m["RA"]
    for k, slot in enumerate(range(21, 32)):
        if slot not in (28,):
            m[slot] = blob((4 + 2 * k, 26, 6 + 2 * k), (1.5, 1.5, 1.5))
    m[28] = blob((22, 6, 14), (1.2, 2, 2))
    return m


def write_tree(root: Path) -> None:
    """``<root>/masks/zenodo_hd/<case>/`` (masks, cavities, metadata) and ``<root>/split.json``."""
    rng = np.random.default_rng(23)
    names = [c for split in SPLIT.values() for c in split]
    for i, case in enumerate(names):
        masks = case_masks(rng)
        if i == 3:
            masks[25] = np.zeros((SIZE,) * 3, dtype=bool)
        # every other case has a voxel size on the grid of thresholds, so that distances fall on thresholds
        voxel_mm = (0.5, 1.0, 1.25)[i % 3] if i % 2 == 0 else float(rng.uniform(0.8, 1.6))
        directory = root / "masks" / "zenodo_hd" / case
        directory.mkdir(parents=True)
        for key, mask in masks.items():
            name = f"cavity_{key}.nii.gz" if isinstance(key, str) else f"class_{key:02d}.nii.gz"
            nib.Nifti1Image(mask.astype(np.uint8), np.diag([voxel_mm] * 3 + [1.0])).to_filename(str(directory / name))
        (directory / "metadata.json").write_text(json.dumps({"voxel_mm": voxel_mm}))
    split = {k: [f"zenodo_hd__{c}" for c in v] + [f"imagecas__{k}0"] for k, v in SPLIT.items()}
    (root / "split.json").write_text(json.dumps(split))
