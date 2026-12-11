"""``gestaltheart.structures`` holds the tables of the reference code (``record_structures.py``)."""

from __future__ import annotations

import pytest

from gestaltheart import structures
from tests.golden import golden

GOLDEN = golden.load_json("structures")


def test_slots_and_names_match_reference() -> None:
    assert {str(slot_id): name for slot_id, name in structures.NAMES.items()} == GOLDEN["names"]
    assert list(structures.SLOT_IDS) == GOLDEN["slot_ids"]
    assert list(structures.STRUCTURE_IDS) == GOLDEN["structure_ids"] == GOLDEN["structure_ids_in_stage2"]
    assert list(structures.PARENT_IDS) == GOLDEN["parent_ids"]
    assert list(structures.IMAGING_STRUCTURE_IDS) == GOLDEN["imaging_structure_ids"]
    assert list(structures.HD50_ONLY_STRUCTURE_IDS) == GOLDEN["hd50_only_structure_ids"]


def test_dataset_order_matches_reference() -> None:
    assert list(structures.DATASET_KEYS) == GOLDEN["dataset_keys"]


@pytest.mark.parametrize("key", structures.DATASET_KEYS)
def test_dataset_matches_reference(key: str) -> None:
    dataset, reference = structures.dataset(key), GOLDEN["datasets"][key]
    derived = {str(parent): list(parts) for parent, parts in dataset.derived_parents.items()}
    assert list(dataset.annotated) == reference["annotated"]
    assert list(dataset.parents) == reference["parents"]
    assert list(dataset.slots) == reference["slots"] == reference["slots_in_stage2"]
    assert derived == reference["derived_parents"] == reference["derived_parents_in_stage2"]
    assert list(dataset.missing) == reference["missing"]
