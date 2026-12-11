"""Synthetic cases for the golden test of the rules on labels: masks of the common frame and point metadata.

Five cases built from the synthetic heart of ``rules_inputs.py``, one per dataset with the structures it annotates,
and one that annotates no imaging-derived structure.  Each case has the mask files of its structures and the
``metadata.json`` of the point data that the command reads (annotated structures, grid shape, voxel size).
"""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from tests.golden import rules_inputs

CASES = {  # case -> (annotated slots, voxel size)
    "imagecas__0001": ((3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15), 0.45),
    "whs3d__ct_01": ((3, 4, 5, 7, 9, 10, 11, 12, 14, 15), 0.9),
    "totalseg__s0001": ((1, 2, 6, 8, 14, 15), 1.5),
    "zenodo_hd__A01": ((4, 9, 10) + tuple(range(16, 32)), 0.6),
    "totalseg__s0002": ((14,), 1.5),  # no imaging-derived structure
    "imagecas__0003": ((3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15), 0.5),  # labels that break rules
}
SPLIT = {"train": ["imagecas__0001", "whs3d__ct_01", "totalseg__s0001", "zenodo_hd__A01", "totalseg__s0002",
                   "imagecas__0003"],
         "val": ["imagecas__0001", "zenodo_hd__A01", "whs3d__missing"]}  # fmt: skip
SCORED_VAL = {"val": ["imagecas__0001", "zenodo_hd__A01"]}  # the val cases that exist


def _broken_heart(heart: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """The LAA away from the LA, the PA in two pieces, an LV swollen into the RV, a coronary speck."""
    broken = dict(heart)
    broken[8] = np.roll(heart[8], 9, axis=0)
    broken[5] = heart[5].copy()
    broken[5][12:14] = False
    broken[9] = ndimage.binary_dilation(heart[9], iterations=5)
    broken[13] = np.zeros_like(heart[13])
    broken[13][30:33, 30:33, 30:33] = True
    return broken


def write_tree(root: Path) -> None:
    """``points/<case>/metadata.json``, ``masks/<dataset>/<case>/class_XX.nii.gz``, two split files."""
    heart = rules_inputs.heart()
    heart[13][2, 2, 2] = True  # a coronary crumb far from the tree
    for case, (slots, voxel_mm) in CASES.items():
        masks = _broken_heart(heart) if case == "imagecas__0003" else heart
        dataset, case_id = case.split("__", 1)
        metadata = {
            "visible_class_ids": list(slots),
            "volume_shape": [rules_inputs.SIZE] * 3,
            "voxel_mm": voxel_mm,
            "shifts": [23.5, 24.0, 22.75],
            "scale_factor": 0.04,
        }
        (root / "points" / case).mkdir(parents=True)
        (root / "points" / case / "metadata.json").write_text(json.dumps(metadata))
        directory = root / "masks" / dataset / case_id
        directory.mkdir(parents=True)
        for slot in slots:
            image = nib.Nifti1Image(masks[slot].astype(np.uint8), np.diag([voxel_mm] * 3 + [1.0]))
            image.to_filename(str(directory / f"class_{slot:02d}.nii.gz"))
    (root / "split.json").write_text(json.dumps(SPLIT))
    (root / "scored_val.json").write_text(json.dumps(SCORED_VAL))
