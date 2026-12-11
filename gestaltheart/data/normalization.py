"""Normalization by the heart: the two constants, fitted on the ImageCAS training cases (Supp. A.3).

Each case is scaled by the volume V (voxels) of its heart mask (``masks.HEART_MASK_FILE``).  With the longest edge of
the bounding box of the heart's marching-cubes surface, in voxels:

    k = median over the ImageCAS training cases of  longest edge / V^(1/3)
    scale_factor(case) = 2 * 0.98 / (k * V^(1/3))        so that the median ImageCAS heart spans [-0.98, 0.98]
    c = median over the ImageCAS training cases of scale_factor   (the normalized length of one voxel)

The point sampler reads k and c from the JSON written here; the per-dataset summary and the rows of every case are
for reading.
"""

from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import nibabel as nib
import numpy as np
from skimage import measure

from gestaltheart import structures
from gestaltheart.data import io, masks

HALF_EXTENT = 0.98  # where the median ImageCAS heart ends in normalized coordinates


def heart_size(item: tuple[str, Path]) -> dict:
    """Volume and longest edge of the heart of one case.  ``item`` is (case name, case directory)."""
    name, case_dir = item
    heart = np.asanyarray(nib.load(str(Path(case_dir) / masks.HEART_MASK_FILE)).dataobj) > 0
    volume = int(heart.sum())
    vertices, _, _, _ = measure.marching_cubes(heart.astype(np.uint8), level=0.5)
    longest = float(np.max(vertices.max(axis=0) - vertices.min(axis=0)))
    voxel_mm = float(json.loads((Path(case_dir) / masks.METADATA_FILE).read_text())["voxel_mm"])
    return {
        "case": name,
        "source": name.split("__")[0],
        "V": volume,
        "longest_vox": longest,
        "ratio": longest / volume ** (1.0 / 3.0),
        "voxel_mm": voxel_mm,
    }


def fit(masks_root: Path, split_file: Path, workers: int) -> dict:
    """k and c from the training cases of ImageCAS, and the normalized hearts of every case of the split."""
    split = json.loads(Path(split_file).read_text())
    split_of = {name: part for part in ("train", "val", "test") for name in split[part]}
    items = [(name, Path(masks_root) / name.split("__")[0] / name.split("__", 1)[1]) for name in sorted(split_of)]
    with Pool(int(workers)) as pool:
        rows = list(pool.imap_unordered(heart_size, items, chunksize=4))
    for row in rows:
        row["split"] = split_of[row["case"]]
    fitted_on = [row for row in rows if row["source"] == "imagecas" and row["split"] == "train"]
    k = float(np.median([row["ratio"] for row in fitted_on]))
    for row in rows:
        row["scale_factor"] = 2.0 * HALF_EXTENT / (k * row["V"] ** (1.0 / 3.0))
        row["heart_half_extent_norm"] = row["longest_vox"] * row["scale_factor"] / 2.0
        row["heart_cuberoot_mm"] = row["V"] ** (1.0 / 3.0) * row["voxel_mm"]
        row["heart_longest_mm"] = row["longest_vox"] * row["voxel_mm"]
    c = float(np.median([row["scale_factor"] for row in fitted_on]))
    return {
        "k": k,
        "c": c,
        "s": 1.0,
        "fit_on": "imagecas train (split_v1)",
        "n_fit": len(fitted_on),
        "definitions": {
            "k": "median over fit cases of heart longest edge (marching-cubes vertices, voxels) / V^(1/3)",
            "scale_factor": "2 * 0.98 / (k * V^(1/3))",
            "c": "median over fit cases of scale_factor (normalized length per voxel)",
            "heart": masks.HEART_MASK_FILE,
        },
        "per_source_all_cases": {
            dataset: _summary([r for r in rows if r["source"] == dataset]) for dataset in structures.DATASET_KEYS
        },
        "rows": sorted(rows, key=lambda row: row["case"]),
    }


def write(masks_root: Path, split_file: Path, output: Path, workers: int) -> dict:
    """Fit and write the constants to ``output`` (JSON); returns them."""
    constants = fit(masks_root, split_file, workers)
    io.write_json(output, constants)
    return constants


def _summary(rows: list[dict]) -> dict:
    def percentile(key: str, q: float) -> float | None:
        values = [row[key] for row in rows]
        return float(np.percentile(np.asarray(values, dtype=np.float64), q)) if len(values) else None

    return {
        "n": len(rows),
        "heart_half_extent_norm_median": percentile("heart_half_extent_norm", 50),
        "heart_half_extent_norm_p90": percentile("heart_half_extent_norm", 90),
        "heart_longest_mm_median": percentile("heart_longest_mm", 50),
        "heart_cuberoot_mm_median": percentile("heart_cuberoot_mm", 50),
        "longest_over_cuberoot_median": percentile("ratio", 50),
        "scale_factor_median": percentile("scale_factor", 50),
    }
