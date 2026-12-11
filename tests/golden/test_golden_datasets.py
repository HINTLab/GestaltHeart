"""The dataset steps give what the reference gave on the synthetic files of ``record_datasets.py``.

The inputs are rebuilt with ``synthetic.py``; the masks, metadata and JSON are written with the rewritten code, which
the goldens of the common frame show to write the same files as the reference.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from gestaltheart import structures
from gestaltheart.data import io, masks, normalization, parents
from gestaltheart.data.datasets import whs3d
from tests.golden import golden, synthetic
from tests.golden.record_datasets import MASKED, NORMALIZATION_CASES, SMALL_CASES, WHS3D_FILES

TABLES = golden.load_json("datasets")


def _tree(root: Path, tmp: Path) -> dict:
    found = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file() or p.is_symlink()):
        key = str(path.relative_to(root))
        if path.is_symlink():
            found[key] = {"link": os.readlink(path)}
        elif path.suffix == ".json":
            found[key] = {"text": path.read_text(encoding="utf-8").replace(str(tmp), "<tmp>")}
        else:
            found[key] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return found


def _assert_same_tree(actual: dict, expected: dict) -> None:
    assert sorted(actual) == sorted(expected)
    for name, content in expected.items():
        assert actual[name] == content, f"{name} differs from the reference"


def _normalized(value, tmp: Path):
    return json.loads(json.dumps(io.to_json(value)).replace(str(tmp), "<tmp>"))


def _orient_all(tmp: Path) -> list[dict]:
    for relative, layout, flip_ap, flip_lr, with_pa, as_float in WHS3D_FILES:
        labels = synthetic.whs3d_volume((22, 24, 26), flip_ap, flip_lr, with_pa)
        path = tmp / "input" / "WHS3D" / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        nib.save(
            nib.Nifti1Image(labels.astype(np.float32) if as_float else labels, synthetic.AFFINES[layout]), str(path)
        )
    return [
        whs3d.orient_case(subset, path, tmp / "input", tmp / "oriented")
        for subset, path in whs3d.find_cases(tmp / "input")
    ]


def test_whs3d_orientation_matches_reference(tmp_path: Path) -> None:
    rows = _orient_all(tmp_path)
    expected = TABLES["whs3d_orientation"]
    for row, reference in zip(rows, expected["rows"], strict=True):
        ap, lr, si = row["signs_before"]
        ap_after, lr_after, si_after = row["signs_after"]
        assert {
            "case_id": row["case"],
            "subset": row["subset"],
            "axcodes": row["axcodes"],
            "layout_ok": row["layout_ok"],
            "flip_ap": row["flip_ap"],
            "flip_lr": row["flip_lr"],
            "ap_before": ap,
            "lr_before": lr,
            "si_before": si,
            "ap_after": ap_after,
            "lr_after": lr_after,
            "si_after": si_after,
            "la_lv_on_si": row["la_lv_on_si"],
        } == reference
    _assert_same_tree(_tree(tmp_path / "oriented", tmp_path), expected["files"])
    assert whs3d.orientation_problems(rows, full_run=False) == []


@pytest.mark.slow
def test_whs3d_masks_match_reference(tmp_path: Path) -> None:
    _orient_all(tmp_path)
    expected = TABLES["whs3d_masks"]
    for subset, path in whs3d.find_cases(tmp_path / "oriented"):
        relative = str(path.relative_to(tmp_path / "oriented" / "WHS3D"))
        if relative in MASKED:
            row = whs3d.process(subset, path, output_root=tmp_path / "masks")
            assert _normalized(row, tmp_path) == expected["rows"][relative]
    _assert_same_tree(_tree(tmp_path / "masks", tmp_path), expected["files"])


def test_parents_match_reference(tmp_path: Path) -> None:
    rows = []
    for dataset, case_id, kind in SMALL_CASES:
        case_dir = tmp_path / "parents" / dataset / case_id
        case_masks = synthetic.small_case_masks(kind)
        for slot, mask in case_masks.items():
            io.write_mask(case_dir / masks.mask_file(slot), mask, 0.6)
        observed = sorted(case_masks)
        extra = {
            "pipeline_version": masks.PIPELINE_VERSION,
            "canonical_mask_dir": "<masks>",
            "written_class_ids": observed,
            "written_class_names": {str(slot): structures.NAMES[slot] for slot in observed},
            "voxel_mm": 0.6,
            "derived_classes": {},
            "after": [1, 2],
        }
        io.write_json(case_dir / masks.METADATA_FILE, masks.case_metadata(case_id, dataset, observed, extra))
        rows.append(parents.add_parents(case_dir, dataset, 1.0))
    expected = TABLES["parents"]
    assert _normalized(rows, tmp_path) == expected["rows"]
    _assert_same_tree(_tree(tmp_path / "parents", tmp_path), expected["files"])


def test_normalization_matches_reference(tmp_path: Path) -> None:
    root = tmp_path / "normalization"
    split = {"train": [], "val": [], "test": []}
    points = synthetic.voxel_centres((36, 36, 36), (1.0, 1.0, 1.0))
    for name, (part, radii, voxel) in NORMALIZATION_CASES.items():
        split[part].append(name)
        dataset, case_id = name.split("__", 1)
        io.write_mask(
            root / dataset / case_id / masks.HEART_MASK_FILE, synthetic.ellipsoid(points, (17.5, 18, 17), radii), voxel
        )
        io.write_json(root / dataset / case_id / masks.METADATA_FILE, {"voxel_mm": voxel, "case_id": case_id})
    io.write_json(root / "split_v1.json", split)
    normalization.write(root, root / "split_v1.json", tmp_path / "constants.json", workers=2)
    assert (tmp_path / "constants.json").read_text(encoding="utf-8") == TABLES["normalization"]
