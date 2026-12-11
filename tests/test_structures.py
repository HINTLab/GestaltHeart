"""The structure tables say what the paper says (Supp. A.2)."""

from __future__ import annotations

from gestaltheart import structures as s


def test_29_structures_and_two_parents_fill_31_slots() -> None:
    assert len(s.STRUCTURE_IDS) == 29
    assert len(s.IMAGING_STRUCTURE_IDS) == 13 and len(s.HD50_ONLY_STRUCTURE_IDS) == 16
    assert sorted(s.STRUCTURE_IDS + s.PARENT_IDS) == list(s.SLOT_IDS) == list(range(1, 32))
    assert set(s.NAMES) == set(s.FULL_NAMES) == set(s.SLOT_IDS)
    assert len(set(s.NAMES.values())) == s.NUM_SLOTS


def test_each_dataset_annotates_a_fragment() -> None:
    annotated = {d.name: len(d.annotated) for d in s.DATASETS}
    completed = {d.name: len(d.missing) for d in s.DATASETS}
    assert annotated == {"ImageCAS": 9, "WHS3D": 8, "TotalSeg": 4, "HD50": 19}
    assert completed == {"ImageCAS": 20, "WHS3D": 21, "TotalSeg": 25, "HD50": 10}


def test_every_structure_is_annotated_by_some_dataset_and_none_by_all() -> None:
    for structure_id in s.STRUCTURE_IDS:
        count = sum(structure_id in d.annotated for d in s.DATASETS)
        assert 1 <= count < len(s.DATASETS), s.NAMES[structure_id]


def test_parents_are_not_structures_and_derived_parents_are_built_from_annotated_parts() -> None:
    for d in s.DATASETS:
        assert set(d.annotated) <= set(s.STRUCTURE_IDS)
        assert set(d.parents) <= set(s.PARENT_IDS)
        for parent, parts in d.derived_parents.items():
            assert parent in d.parents and set(parts) <= set(d.annotated)


def test_dataset_lookup() -> None:
    assert s.dataset("zenodo_hd").name == "HD50"
    assert [s.dataset(key) for key in s.DATASET_KEYS] == list(s.DATASETS)
