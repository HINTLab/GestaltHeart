"""The common frame returns, bit for bit, what the reference returned (``record_common_frame.py``).

Orientation and voxel indices, resampling, the masks of three synthetic cases on the full grid with their checks,
thin repairs and written files, and the shared part of every ``metadata.json``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from gestaltheart.data import frame, masks, resample, thin
from tests.golden import golden

ARRAYS = golden.load("common_frame")
TABLES = golden.load_json("common_frame")
TMP = "<tmp>"


def _normalized(value, root: Path):
    return json.loads(json.dumps(value).replace(str(root), TMP))


def _digests(case_masks: dict) -> dict:
    return {str(slot): golden.digest(mask) for slot, mask in case_masks.items()}


def _transform_fields(transform: resample.GridTransform) -> dict:
    return {
        "input_voxel_mm": list(transform.input_voxel_mm),
        "input_shape": list(transform.input_shape),
        "centre_mm": list(transform.centre_mm),
        "extent_mm": list(transform.extent_mm),
        "cube_mm": transform.cube_mm,
        "voxel_mm": transform.voxel_mm,
        "size": transform.size,
    }


# ---- frame


@pytest.mark.parametrize("operation", frame.ORIENTATIONS)
def test_orientation_and_indices_match_reference(operation: str) -> None:
    volume, indices = ARRAYS["frame__volume"], ARRAYS["frame__indices"]
    golden.assert_same_bits(frame.orient(volume, operation), ARRAYS[f"frame__oriented__{operation}"], "orient")
    golden.assert_same_bits(
        frame.frame_to_grid_index(indices, operation), ARRAYS[f"frame__to_grid__{operation}"], "frame to grid"
    )
    golden.assert_same_bits(
        frame.grid_to_frame_index(indices, operation), ARRAYS[f"frame__to_frame__{operation}"], "grid to frame"
    )


def test_millimetres_and_texts_match_reference() -> None:
    centre, voxel = ARRAYS["frame__centre"], float(ARRAYS["frame__voxel"])
    to_mm = frame.grid_index_to_mm(ARRAYS["frame__indices"], centre, voxel)
    golden.assert_same_bits(to_mm, ARRAYS["frame__to_mm"], "grid index to mm")
    golden.assert_same_bits(frame.mm_to_grid_index(to_mm * 1.01, centre, voxel), ARRAYS["frame__from_mm"], "mm")
    assert frame.FRAME_TO_GRID == TABLES["frame_texts"]


def test_support_boxes_match_reference() -> None:
    for case in TABLES["frame_support_boxes"]:
        box = frame.support_box(case["lo"], case["hi"], case["centre"], case["voxel"], case["op"])
        assert box == case["box"], case


def test_orientation_of_each_dataset_matches_reference() -> None:
    for dataset, case_id, subset, expected in TABLES["frame_orientations"]:
        assert frame.orientation(dataset, case_id, subset) == expected, (dataset, case_id, subset)


# ---- resampling on a small grid


@pytest.mark.parametrize("name", ["exclusive", "overlapping"])
def test_small_resampling_matches_reference(name: str) -> None:
    labels = ARRAYS["C__labels"]
    case = masks.split_labels(labels, dict(TABLES["label_maps"]["whs3d"]))
    if name == "overlapping":
        case[14] = ARRAYS["small__overlapping__input_14"]
    transform = resample.grid_transform(resample.union(case.values()), ARRAYS["C__voxel_mm"], size=40, margin_voxels=4)
    assert _transform_fields(transform) == TABLES[f"small__{name}__transform"]
    out = resample.resample_masks(case, transform, exclusive=name == "exclusive")
    assert list(out) == TABLES[f"small__{name}__slots"]
    for slot, mask in out.items():
        golden.assert_same_bits(mask, ARRAYS[f"small__{name}__{slot}"], f"{name} slot {slot}")


# ---- cases on the full grid


def _inputs(name: str, tmp_path: Path) -> dict:
    run = TABLES[f"run__{name}"]
    if name == "A":
        labels = ARRAYS["A__labels"]
        return dict(
            run=run,
            labels=labels,
            voxel=ARRAYS["A__voxel_mm"].tolist(),
            masks=masks.split_labels(labels, dict(TABLES["label_maps"]["imagecas"])),
        )
    if name == "B":
        return dict(
            run=run,
            labels=None,
            voxel=ARRAYS["B__voxel_mm"].tolist(),
            masks={slot: ARRAYS[f"B__mask_{slot}"] for slot in TABLES["B__slots"]},
        )
    labels = ARRAYS["C__labels"]
    return dict(
        run=run,
        labels=labels,
        voxel=ARRAYS["C__voxel_mm"].tolist(),
        masks=masks.split_labels(labels, dict(TABLES["label_maps"]["whs3d"])),
    )


@pytest.mark.slow
@pytest.mark.parametrize("name", ["A", "B", "C"])
def test_case_matches_reference(name: str, tmp_path: Path) -> None:
    expected = TABLES["results"][name]
    given = _inputs(name, tmp_path)
    run, case_masks, voxel = given["run"], given["masks"], given["voxel"]
    assert list(case_masks) == expected["split_slots"]
    assert _digests(case_masks) == expected["split"]

    resampled, transform, report, geometry = masks.resample_case(case_masks, voxel, exclusive=run["exclusive"])
    assert _transform_fields(transform) == expected["transform"]
    assert _digests(resampled) == expected["resampled"]
    assert report == expected["checks"]
    assert geometry == expected["geometry"]

    record = None
    if run["repair"] == "imagecas":
        original_path = tmp_path / "original_a.nii.gz"
        ct_zooms = ARRAYS["A__ct_zooms"].tolist()
        nib.save(nib.Nifti1Image(ARRAYS["A__original"], np.diag([*ct_zooms, 1.0])), str(original_path))
        resampled, record = thin.repair_imagecas(
            resampled,
            case_masks,
            voxel,
            transform,
            given["labels"],
            original_path,
            ARRAYS["A__original"].shape,
            ct_zooms,
        )
    elif run["repair"] == "totalseg":
        resampled, record = thin.repair_totalseg(resampled, case_masks, voxel, transform)
    if record is not None:
        assert _digests(resampled) == expected["repaired"]
        assert _normalized(record, tmp_path) == expected["repair_record"]

    extra = json.loads(run["extra_json"])  # stored as text, which keeps the order of the keys
    if record is not None:
        extra["thin_repair"] = record
    writes = {run["case_id"]: resampled}
    if name == "B":
        writes["s9002"] = {slot: mask for slot, mask in resampled.items() if slot != 14}
    output_root = tmp_path / "masks"
    for case_id, written in writes.items():
        info = masks.write_case(
            output_root=output_root,
            dataset=run["dataset"],
            case_id=case_id,
            resampled=written,
            geometry=geometry,
            orientation=run["orientation"],
            input_box_mm=run["input_box"],
            scan_box_mm=run["scan_box"],
            extra=extra,
        )
        assert info == expected["written"][case_id]["info"]
        case_dir = output_root / run["dataset"] / case_id
        files = {}
        for path in sorted(case_dir.iterdir()):
            if path.name == masks.METADATA_FILE:
                files[path.name] = path.read_text(encoding="utf-8").replace(str(tmp_path), TMP)
            else:
                files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        reference_files = expected["written"][case_id]["files"]
        assert sorted(files) == sorted(reference_files)
        for file_name, content in reference_files.items():
            assert files[file_name] == content, f"{case_id}/{file_name} differs from the reference"


def test_orientation_of_each_run_matches_reference() -> None:
    for name in ("A", "B", "C"):
        run = TABLES[f"run__{name}"]
        assert frame.orientation(run["dataset"], run["case_id"]) == run["orientation"]


# ---- metadata


def test_case_metadata_matches_reference() -> None:
    for i, (dataset, observed, expected) in enumerate(TABLES["case_metadata"]):
        extra = {"after": i} if i % 2 else None
        assert masks.case_metadata(f"c{i}", dataset, observed, extra) == expected, (dataset, observed)
