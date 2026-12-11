"""The tokenizer dataset on a synthetic point data tree (ported from the reference, ``test_tokenizer_dataset.py``).

Checked: the split file (given, or ``split_v1.json`` at the root), the present slots and the shared signed-distance
columns of the 31 slots, the exclusion of slots per dataset, the repetition of training cases per dataset.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from gestaltheart.tokenizer.data import PointDataset, collate, dataset_index


def _write_case(root: Path, name: str, slots: list[int], *, num_slots: int = 31) -> None:
    case = root / name
    case.mkdir(parents=True)
    rng = np.random.default_rng(len(name))
    for slot in slots:
        directory = case / f"class_{slot}"
        directory.mkdir()
        for file_name in ("surface_pts", "near_pts", "vol_pts"):
            np.save(directory / f"{file_name}.npy", rng.normal(size=(64, 3)).astype(np.float32))
        for file_name in ("near_sdf", "vol_sdf"):
            np.save(directory / f"{file_name}.npy", rng.normal(size=(64, 1)).astype(np.float32))
    np.save(case / "uniform_pts.npy", rng.normal(size=(128, 3)).astype(np.float32))
    sdf = np.full((128, num_slots), 9.0, dtype=np.float32)
    for slot in slots:
        sdf[:, slot - 1] = float(slot)  # column slot - 1 carries the value slot
    np.save(case / "uniform_sdf.npy", sdf)
    (case / "metadata.json").write_text(json.dumps({"loss_class_ids": sorted(slots)}))


@pytest.fixture
def root(tmp_path: Path) -> Path:
    _write_case(tmp_path, "imagecas__1_mask", [3, 9, 14, 15])
    _write_case(tmp_path, "totalseg__s0001", [1, 14, 15])
    _write_case(tmp_path, "zenodo_hd__CASE", [4, 9, 10, 16, 31])
    _write_case(tmp_path, "whs3d__whs_x", [3, 11, 12, 14, 15])
    (tmp_path / "orphan_dir").mkdir()  # no metadata, no slot directories: ignored
    split = {"train": ["imagecas__1_mask", "totalseg__s0001"], "val": ["zenodo_hd__CASE"], "test": ["whs3d__whs_x"]}
    (tmp_path / "split_v1.json").write_text(json.dumps(split))
    return tmp_path


SLOTS = tuple(range(1, 32))
OPTIONS = dict(
    slot_ids=SLOTS,
    surface_count=16,
    query_count=12,
    shared_count=10,
    near_fraction=[0.5] * 31,
    volume_fraction=[0.25] * 31,
)


def _present(item: dict) -> list[int]:
    return [SLOTS[i] for i, present in enumerate(item["present"].tolist()) if present]


def test_split_file_and_present_slots(root: Path) -> None:
    train = PointDataset(root, split="train", **OPTIONS)
    val = PointDataset(root, split="val", **OPTIONS)
    test = PointDataset(root, split="test", **OPTIONS)
    assert train.case_names == ["imagecas__1_mask", "totalseg__s0001"]
    assert val.case_names == ["zenodo_hd__CASE"] and test.case_names == ["whs3d__whs_x"]
    item = val[0]
    assert _present(item) == [4, 9, 10, 16, 31]
    assert item["shared_sdf"].shape == (10, 31)
    for slot in (4, 9, 16, 31):
        assert float(item["shared_sdf"][0, slot - 1]) == float(slot)
    assert int(item["dataset"]) == 3 == dataset_index("zenodo_hd__CASE")
    batch = collate([val[0], test[0]])
    assert batch["points"].shape == (2, 31, 16, 3) and batch["case_names"] == ["zenodo_hd__CASE", "whs3d__whs_x"]


def test_excluded_slots(root: Path) -> None:
    excluded = PointDataset(root, split="train", excluded_slots={"imagecas": [14]}, **OPTIONS)
    assert _present(excluded[0]) == [3, 9, 15]
    assert _present(excluded[1]) == [1, 14, 15]
    # the same exclusion for callers that read only the metadata
    metadata = json.loads((root / "imagecas__1_mask" / "metadata.json").read_text())
    assert excluded.present_slots("imagecas__1_mask", metadata) == {3, 9, 15}
    assert PointDataset(root, split="train", **OPTIONS).present_slots("imagecas__1_mask", metadata) == {3, 9, 14, 15}


def test_split_file_at_the_root_and_repetition(root: Path) -> None:
    default = PointDataset(root, split="test", slot_ids=SLOTS, surface_count=16, query_count=12)
    assert default.split_file == str(root / "split_v1.json") and default.case_names == ["whs3d__whs_x"]
    repeated = PointDataset(root, split="train", repeat={"totalseg": 3}, **OPTIONS)
    assert repeated.case_names == ["imagecas__1_mask"] + ["totalseg__s0001"] * 3
    assert PointDataset(root, split="val", repeat={"zenodo_hd": 4}, **OPTIONS).case_names == ["zenodo_hd__CASE"]
    with pytest.raises(ValueError):
        PointDataset(root, split="train", repeat={"totalseg": 0}, **OPTIONS)


def test_a_split_file_naming_a_missing_case_fails(root: Path) -> None:
    bad = root / "bad_split.json"
    bad.write_text(json.dumps({"train": ["imagecas__1_mask", "nope__x"], "val": [], "test": []}))
    with pytest.raises(RuntimeError):
        PointDataset(root, split="train", slot_ids=SLOTS, split_file=bad)
