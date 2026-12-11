"""Masks of a case: splitting a label map, the files of a case, and its metadata."""

from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np

from gestaltheart.data import frame, io, masks


def test_split_labels_merges_labels_of_one_slot_and_skips_absent_ones() -> None:
    labels = np.array([[[0, 1, 2, 7]]])
    split = masks.split_labels(labels, {1: 10, 2: 10, 3: 5, 7: 3})
    assert list(split) == [10, 3]
    assert split[10].tolist() == [[[False, True, True, False]]]


def test_written_mask_is_uint8_with_the_frame_affine(tmp_path: Path) -> None:
    path = tmp_path / "case" / "class_03.nii.gz"
    io.write_mask(path, np.ones((2, 3, 4), dtype=bool), 0.25)
    image = nib.load(str(path))
    assert image.get_data_dtype() == np.uint8
    assert np.allclose(image.affine, np.diag([0.25, 0.25, 0.25, 1.0]))
    assert image.header.get_xyzt_units()[0] == "mm"
    assert sorted(p.name for p in path.parent.iterdir()) == ["class_03.nii.gz"]


def test_to_json_converts_numpy_values_and_paths(tmp_path: Path) -> None:
    payload = {1: np.float32(0.5), "a": np.arange(3), "b": (np.int64(2), np.bool_(True)), "c": Path("/x")}
    io.write_json(tmp_path / "x.json", payload)
    assert json.loads((tmp_path / "x.json").read_text()) == {"1": 0.5, "a": [0, 1, 2], "b": [2, True], "c": "/x"}


def test_case_metadata_of_a_totalseg_case_without_its_ivc() -> None:
    meta = masks.case_metadata("s0001", "TotalSeg", [15, 6, 1, 8, 14, 6])
    assert meta["source_dataset"] == "totalseg"
    assert meta["observed_class_ids"] == [1, 6, 8, 14, 15]
    assert meta["visible_class_ids"] == [1, 6, 8] and meta["aux_class_ids"] == [14, 15]
    assert meta["loss_class_ids"] == meta["input_class_ids"] == [1, 6, 8, 14, 15]
    assert 2 in meta["missing_class_ids"] and len(meta["missing_class_ids"]) == 31 - 5
    assert meta["class_names"]["13"] == "Coronary"


def _geometry(voxel_mm: float) -> dict:
    keys = ("voxel_mm_source", "cube_mm", "centre_mm", "extent_mm", "bbox_mm", "bbox_index_source", "source_shape")
    return {**{key: 0 for key in keys}, "voxel_mm": voxel_mm, "centre_mm": [0.0, 0.0, 0.0], "pad_voxels": 10}


def test_write_case_writes_the_present_slots_the_heart_and_the_metadata(tmp_path: Path) -> None:
    shape = (6, 5, 4)
    resampled = {slot: np.zeros(shape, dtype=bool) for slot in (3, 9, 13)}
    resampled[3][1, 1, 1] = resampled[9][2, 2, 2] = True  # 13 stays empty: it vanished
    info = masks.write_case(
        output_root=tmp_path,
        dataset="imagecas",
        case_id="1_mask",
        resampled=resampled,
        geometry=_geometry(0.2),
        orientation=frame.IDENTITY,
        input_box_mm=([-1, -1, -1], [1, 1, 1]),
        scan_box_mm=([-1, -1, -1], [1, 1, 1]),
        extra={"source_to_canonical": {"input_to_patient": {}}},
    )
    case_dir = tmp_path / "imagecas" / "1_mask"
    assert info == {"observed": [3, 9], "d5_heart_voxels": 2}
    assert sorted(p.name for p in case_dir.iterdir()) == [
        "class_03.nii.gz",
        "class_09.nii.gz",
        "d5_heart_mask.nii.gz",
        "metadata.json",
    ]
    meta = json.loads((case_dir / "metadata.json").read_text())
    assert meta["vanished_class_ids"] == [13] and meta["written_class_ids"] == [3, 9]
    assert meta["icframe_op"] == "identity" and meta["d5_heart"]["voxels"] == 2
    assert list(meta["source_to_canonical"]) == ["input_to_patient", "canonical_to_input"]
