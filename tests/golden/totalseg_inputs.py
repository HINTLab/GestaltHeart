"""Synthetic TotalSeg cases for ``record_totalseg.py`` and ``test_golden_totalseg.py``: a crop tree (the output of
the crop of the scans) and the chamber labels of the TotalSegmentator dataset v1 on the grid of the whole scans.

    s0001  the aorta runs far below the heart: cut; all six labels; the v1 chambers
    s0002  the aorta stops close below the heart: no cut; no IVC file, an empty LAA; no v1 chambers
    s0003  the aorta lies wholly below the cut plane: no cut, and the case is set aside
    s0004  cut; the v1 chambers without the myocardium file

Shapes in millimetres of the crop, axis 2 from inferior to superior; the pulmonary veins are thinner than a voxel.
"""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np

from tests.golden import synthetic

VOXEL = (1.5, 1.5, 2.0)
SHAPE = (24, 22, 80)  # the crop
SCAN_SHAPE = (30, 27, 90)  # the whole scan
START = (3, 2, 6)  # where the crop starts in the scan
AFFINE = np.array([[-1.5, 0, 0, 120.0], [0, -1.5, 0, 95.0], [0, 0, 2.0, -310.0], [0, 0, 0, 1]])
FILES = {
    14: "heart.nii.gz",
    15: "aorta.nii.gz",
    1: "superior_vena_cava.nii.gz",
    2: "inferior_vena_cava.nii.gz",
    6: "pulmonary_vein.nii.gz",
    8: "atrial_appendage_left.nii.gz",
}
CHAMBERS = (  # v1 file, centre and radii in millimetres of the crop
    ("heart_atrium_right.nii.gz", (14, 16, 104), (6, 5, 12)),
    ("heart_ventricle_right.nii.gz", (13, 21, 88), (6, 5, 12)),
    ("pulmonary_artery.nii.gz", (18, 24, 122), (4, 4, 10)),
    ("heart_atrium_left.nii.gz", (20, 12, 108), (5, 5, 10)),
    ("heart_ventricle_left.nii.gz", (22, 16, 86), (6, 6, 13)),
    ("heart_myocardium.nii.gz", (19, 17, 92), (9, 9, 18)),
)
AORTA = {  # case -> the aorta as a polyline, from superior to inferior
    "s0001": [(17, 14, 150), (16, 12, 110), (15, 10, 8)],
    "s0002": [(17, 14, 150), (16, 12, 110), (15, 10, 66)],
    "s0003": [(4, 4, 30), (4, 5, 8)],
    "s0004": [(17, 14, 150), (16, 12, 110), (15, 10, 20)],
}
CASES = tuple(AORTA)


def labels(case: str) -> dict[int, np.ndarray]:
    """The labels of a case on the grid of the crop, by slot."""
    points = synthetic.voxel_centres(SHAPE, VOXEL)
    found = {
        14: synthetic.ellipsoid(points, (18, 16, 96), (11, 10, 26)),
        15: synthetic.tube(points, AORTA[case], 2.6),
        1: synthetic.tube(points, [(8, 18, 150), (9, 17, 116)], 2.0),
        2: synthetic.tube(points, [(10, 15, 66), (11, 16, 4)], 2.2),
        6: synthetic.tube(points, [(24, 10, 110), (30, 6, 116)], 0.7)
        | synthetic.tube(points, [(24, 22, 108), (30, 26, 112)], 0.7),
        8: synthetic.ellipsoid(points, (26, 14, 104), (2.5, 2.5, 3)),
    }
    if case == "s0002":
        found[8] = np.zeros(SHAPE, dtype=bool)
        del found[2]
    return found


def write(root: Path) -> None:
    """The crop tree under ``root/crop`` and the v1 dataset under ``root/v1``."""
    for case in CASES:
        case_dir = root / "crop" / case
        case_dir.mkdir(parents=True)
        case_labels = labels(case)
        union = np.zeros(SHAPE, dtype=bool)
        for slot, name in FILES.items():
            if slot in case_labels:
                union |= case_labels[slot]
                _save(case_dir / name, case_labels[slot].astype(np.int16))
        _save(case_dir / "union_mask.nii.gz", union.astype(np.int16))
        ct = (np.arange(np.prod(SHAPE), dtype=np.int64) % 1700 - 1000).reshape(SHAPE).astype(np.int16)
        _save(case_dir / "ct_crop.nii.gz", ct)
        (case_dir / "crop_params.json").write_text(json.dumps(_params(case, case_labels, union), indent=2))
    _write_chambers(root / "v1" / "s0001" / "segmentations", skip="")
    _write_chambers(root / "v1" / "s0004" / "segmentations", skip="heart_myocardium.nii.gz")


def _params(case: str, case_labels: dict[int, np.ndarray], union: np.ndarray) -> dict:
    return {
        "case_id": case,
        "ct_path": f"<scans>/{case}/ct.nii.gz",
        "seg_dir": f"<scans>/{case}/segmentations",
        "margin": 10,
        "original_shape": list(SCAN_SHAPE),
        "cropped_shape": list(SHAPE),
        "bbox_start": list(START),
        "bbox_end": [s + n for s, n in zip(START, SHAPE, strict=True)],
        "loaded_masks": [name for slot, name in FILES.items() if slot in case_labels],
        "missing_or_empty": [
            name for slot, name in FILES.items() if slot not in case_labels or not case_labels[slot].any()
        ],
        "union_voxels": int(union.sum()),
    }


def _write_chambers(segmentations: Path, skip: str) -> None:
    segmentations.mkdir(parents=True)
    points = synthetic.voxel_centres(SCAN_SHAPE, VOXEL) - np.asarray(START) * np.asarray(VOXEL)
    for name, centre, radii in CHAMBERS:
        if name != skip:
            _save(segmentations / name, synthetic.ellipsoid(points, centre, radii).astype(np.uint8))


def _save(path: Path, array: np.ndarray) -> None:
    nib.save(nib.Nifti1Image(array, AFFINE), str(path))
