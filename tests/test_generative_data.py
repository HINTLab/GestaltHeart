"""The latents of training: the holdout of ImageCAS structures, repetition, the cases of checkpoint selection.

Ported from the reference (``test_holdout_masks.py``, ``test_latent_datamodule.py``), with the assertions of the
reference, on synthetic latents of the 31 slots in which every dataset annotates exactly its slots.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from gestaltheart import structures
from gestaltheart.generative import selection
from gestaltheart.generative.data import (
    DATASET_KEYS,
    HOLDOUT_GROUPS,
    HOLDOUT_PROTOCOLS,
    HoldoutView,
    LatentDataModule,
    LatentDataset,
    RepeatView,
    VisibilityView,
    annotated_by_dataset,
    check_annotated,
    collate,
    expected_annotated,
    gate_indices,
    repeat_factors,
)
from gestaltheart.generative.examples import ExamplePolicy, draw_examples

NAME = {"imagecas": "imagecas__{i}_mask", "whs3d": "whs3d__whs_{i}", "totalseg": "totalseg__s{i:04d}"}
NAME["zenodo_hd"] = "zenodo_hd__H{i:02d}"


def write_latents(root: Path, cases: dict[str, dict[str, int]], *, parents: bool = True, num_slots: int = 31) -> None:
    """``cases[split][dataset key] = n``: latents of 2 x 2 under ``root``, each case with the slots of its dataset."""
    table = expected_annotated(derived_parents=parents)
    rng = np.random.default_rng(0)
    for split, per_dataset in cases.items():
        for key, n in per_dataset.items():
            for i in range(int(n)):
                directory = root / split / NAME[key].format(i=i)
                directory.mkdir(parents=True)
                for slot in table[DATASET_KEYS.index(key)]:
                    if slot <= num_slots:
                        array = rng.normal(0.0, 1.0, size=(2, 2)).astype(np.float16)
                        np.save(directory / f"class_{slot:02d}.npy", array)
    manifest = {
        "cache_schema_version": 1,
        "stage1_checkpoint_sha256": "synthetic",
        "stage1_source_sha256": "synthetic",
        "class_ids": list(range(1, num_slots + 1)),
        "tokens_per_part": 2,
        "channels": 2,
        "stage2_source": "latent_cache_per_part",
        "processor_depth": 0,
        "latent_std": 1.0,
        "split_case_counts": {split: sum(n.values()) for split, n in cases.items()},
        "exclude_source_class_ids": None if parents else {"imagecas": [14], "whs3d": [14, 15]},
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


TWO_EACH = {split: dict.fromkeys(DATASET_KEYS, 2) for split in ("train", "val")}


@pytest.fixture(scope="module")
def roots(tmp_path_factory) -> dict[bool, Path]:
    found = {}
    for parents in (True, False):
        root = tmp_path_factory.mktemp(f"latents_{parents}")
        write_latents(root, TWO_EACH, parents=parents)
        found[parents] = root
    return found


def _module(root: Path, holdout: str | None, **options) -> LatentDataModule:
    module = LatentDataModule(root, batch_size=2, holdout=holdout, num_workers=0, pin_memory=False, **options)
    module.setup("fit")
    return module


# ---------------------------------------------------------------- test_holdout_masks.py


def test_excluded_sets(roots) -> None:
    def hidden(group: str, parents: bool) -> tuple[int, ...]:
        return HoldoutView(LatentDataset(roots[parents], "train"), group, derived_parents=parents).hidden_slots

    assert hidden("chambers", True) == (3, 4, 5, 7, 9, 10, 14)
    assert hidden("chambers", False) == (3, 4, 5, 7, 9, 10)
    assert hidden("pv_laa", True) == (6, 8)
    assert hidden("pv_laa", False) == (6, 8)
    on = expected_annotated(derived_parents=True, holdout_slots=hidden("chambers", True))
    full = expected_annotated(derived_parents=True)
    assert on[0] == (6, 8, 13, 15) and on[1] == full[1] and on[3] == full[3]
    assert expected_annotated(derived_parents=True, holdout_slots=(6, 8))[0] == (3, 4, 5, 7, 9, 10, 13, 14, 15)


def test_a_holdout_needs_every_slot_not_a_hub() -> None:
    # without the derived parents, the holdout of the chambers leaves no dataset overlapping all the others
    # (ImageCAS and WHS3D share nothing): the reference trains it all the same (``assert_holdout_structure``)
    expected = expected_annotated(derived_parents=False, holdout_slots=HOLDOUT_GROUPS["chambers"])
    overlaps = check_annotated(expected, expected, holdout=True)
    assert overlaps["0|1"] == [] and overlaps["_hubs"] == []
    with pytest.raises(ValueError, match="no dataset overlaps every other"):
        check_annotated(expected, expected)
    lost = {**expected, 1: ()}
    with pytest.raises(ValueError, match="do not annotate every slot"):
        check_annotated(lost, lost, holdout=True)
    with pytest.raises(ValueError, match="dataset 1"):
        check_annotated(lost, expected, holdout=True)


def test_views(roots) -> None:
    for parents, root in roots.items():
        for group, slots in HOLDOUT_GROUPS.items():
            module = _module(root, group)
            excluded = module.train_dataset.hidden_slots
            positions = [s - 1 for s in excluded]
            for split, dataset in (("train", module.train_dataset), ("val", module.val_dataset)):
                original = LatentDataset(root, split)
                assert dataset.cases == original.cases and len(dataset) == 8
                assert dataset.counts()[0] == dict.fromkeys(DATASET_KEYS, 2)
                for index, case in enumerate(dataset.cases):
                    item, raw = dataset[index], original[index]
                    if case.startswith("imagecas"):
                        assert not item["observed"][positions].any()
                        assert not item["latents"][positions].any()
                        assert raw["observed"][positions].all()
                        kept = item["observed"]
                        assert torch.equal(item["latents"][kept], raw["latents"][kept])
                    else:
                        assert torch.equal(item["observed"], raw["observed"])
                        assert torch.equal(item["latents"], raw["latents"])
            assert set().union(*map(set, module.annotated.values())) == set(range(1, 32))
            record = module.holdout_record
            assert record["protocol"] == HOLDOUT_PROTOCOLS[group]
            assert record["group_class_ids"]["imagecas"] == list(slots)
            assert record["excluded_class_ids"]["imagecas"] == list(excluded)
            assert record["d11_derived_parents_blocked"] == ([14] if (parents and group == "chambers") else [])
            for slot in excluded:
                assert record["train_class_counts"]["imagecas"][str(slot)] == 0
                assert record["val_class_counts"]["imagecas"][str(slot)] == 0


def test_mask_modes_never_touch_blocked_ic_slots(roots) -> None:
    for parents, root in roots.items():
        mixtures = [{"single": 0.7, "random_k": 0.3}, {"varlen_joint": 1.0}, {"joint": 1.0}]
        if parents:
            mixtures += [{"varlen_joint": 0.8, "coarse_to_fine": 0.2}, {"coarse_to_fine": 1.0}]
        for group in HOLDOUT_GROUPS:
            module = _module(root, group)
            batch = collate([module.train_dataset[i] for i in range(len(module.train_dataset))])
            imagecas = batch["dataset"] == 0
            positions = [s - 1 for s in module.train_dataset.hidden_slots]
            for mixture in mixtures:
                policy = ExamplePolicy(mixture, pi_joint=0.5, parent_rules=parents)
                for seed in range(16):
                    condition, target, _ = draw_examples(
                        policy,
                        batch["observed"],
                        batch["dataset"],
                        module.annotated,
                        torch.Generator().manual_seed(seed),
                    )
                    assert not condition[imagecas][:, positions].any(), (group, mixture)
                    assert not target[imagecas][:, positions].any(), (group, mixture)


def test_gate_reads_no_blocked_ic_slot(roots, monkeypatch) -> None:
    for group, slots in HOLDOUT_GROUPS.items():
        module = _module(roots[True], group)
        positions = [s - 1 for s in module.train_dataset.hidden_slots]
        scored: list[int] = []

        def sample_stub(model, latents, condition, target, scored=scored, **options):
            scored.append(int(torch.nonzero(target[0]).flatten()[0]))
            return latents.clone()

        monkeypatch.setattr(selection, "sample", sample_stub)
        loader = DataLoader(module.val_dataset, batch_size=8, collate_fn=collate)
        scores = selection.selection_scores(
            torch.nn.Identity(), loader, device=torch.device("cpu"), num_steps=2, max_cases=203,
            target_slots=list(slots), parent_rules=True,
        )  # fmt: skip
        assert scored, group
        assert {s + 1 for s in scored} <= set(slots)
        # the ImageCAS validation cases observe none of the group: every scored case comes from another dataset
        rows = [i for i, case in enumerate(module.val_dataset.cases) if case.startswith("imagecas")]
        batch = collate([module.val_dataset[i] for i in rows])
        assert not batch["observed"][:, positions].any()
        assert scores["gen_cases"] >= 2


def test_wrong_layout_is_rejected(roots, tmp_path) -> None:
    write_latents(tmp_path, TWO_EACH, num_slots=15)
    with pytest.raises(ValueError, match="31 slots"):
        _module(tmp_path, "chambers")
    with pytest.raises(ValueError):
        _module(roots[True], "chambers_and_more")


# ---------------------------------------------------------------- test_latent_datamodule.py


def test_normalise() -> None:
    assert repeat_factors(None) == {} and repeat_factors({}) == {}
    assert repeat_factors({"zenodo_hd": 4, "whs3d": 2.0}) == {"zenodo_hd": 4, "whs3d": 2}
    for bad in ({"hd50": 4}, {"zenodo_hd": 0}, {"zenodo_hd": 1.5}, {"zenodo_hd": True}, [("zenodo_hd", 4)]):
        with pytest.raises(ValueError):  # a typo must not be a no-op
            repeat_factors(bad)


def test_repeat_on_four_sources(tmp_path) -> None:
    write_latents(tmp_path, {
        "train": {"imagecas": 3, "whs3d": 2, "totalseg": 2, "zenodo_hd": 2},
        "val": {"imagecas": 1, "whs3d": 1, "totalseg": 1, "zenodo_hd": 1},
    })  # fmt: skip
    plain = _module(tmp_path, None)
    assert len(plain.train_dataset) == 9 and not isinstance(plain.train_dataset, RepeatView)
    module = _module(tmp_path, None, repeat={"zenodo_hd": 4, "whs3d": 2})
    train = module.train_dataset
    assert isinstance(train, RepeatView)
    assert len(train) == 3 + 2 * 2 + 2 + 2 * 4 == 17
    counts = {key: sum(case.startswith(key) for case in train.cases) for key in DATASET_KEYS}
    assert counts == {"imagecas": 3, "whs3d": 4, "totalseg": 2, "zenodo_hd": 8}
    assert len(train.unique_cases) == 9 and train.cases.count("zenodo_hd__H01") == 4
    assert len(module.val_dataset) == 4  # validation is never repeated
    # the annotated slots were counted with each case once and match the table of the four datasets
    assert module.annotated == expected_annotated(derived_parents=True)
    index = {case: i for i, case in enumerate(plain.train_dataset.cases)}
    for i, case in enumerate(train.cases):  # a repeat is the same item
        got, want = train[i], plain.train_dataset[index[case]]
        assert got["case_name"] == case
        assert torch.equal(got["latents"], want["latents"])
        assert torch.equal(got["observed"], want["observed"])
    # one epoch visits every repeated item once (the last incomplete batch is dropped)
    seen = [case for batch in module.train_dataloader() for case in batch["case_names"]]
    assert len(seen) == 16 and seen.count("zenodo_hd__H00") + seen.count("zenodo_hd__H01") >= 7


def test_repeat_of_a_dataset_without_training_case(tmp_path) -> None:
    write_latents(tmp_path, {"train": {"imagecas": 2, "whs3d": 1, "totalseg": 1}, "val": TWO_EACH["val"]})
    with pytest.raises(ValueError):  # a configuration error, not a silent no-op
        _module(tmp_path, None, repeat={"zenodo_hd": 2})


def test_gate_subset_is_source_stratified(tmp_path) -> None:
    cases = ["imagecas__0", "imagecas__1", "imagecas__2", "totalseg__0", "whs3d__0", "whs3d__1", "zenodo_hd__0"]
    assert gate_indices(cases, 2) == [0, 4, 3, 6, 1, 5]  # rank 0 of every dataset (in dataset order), then rank 1
    assert gate_indices(cases, 1) == [0, 4, 3, 6]
    with pytest.raises(ValueError):
        gate_indices(cases, 0)
    write_latents(tmp_path, {
        "train": {"imagecas": 2, "whs3d": 1, "totalseg": 1, "zenodo_hd": 1},
        "val": {"imagecas": 5, "whs3d": 3, "totalseg": 3, "zenodo_hd": 2},
    })  # fmt: skip
    module = LatentDataModule(tmp_path, batch_size=3, num_workers=0, pin_memory=False)
    module.setup("fit")
    first = [case for batch in module.val_dataloader() for case in batch["case_names"]][:8]
    assert all(case.startswith("imagecas") for case in first[:5])  # the first rows: ImageCAS only
    gate = [case for batch in module.gate_dataloader(2) for case in batch["case_names"]]
    assert len(gate) == 8 and [c.split("__")[0] for c in gate[:4]] == ["imagecas", "whs3d", "totalseg", "zenodo_hd"]
    assert sum(case.startswith("zenodo_hd") for case in gate) == 2


def test_listing_and_items_agree(roots) -> None:
    """The observed slots listed from the files (``observed_slots``) are those of the items: the annotated slots of
    a dataset come from the listing, so that a run does not read every latent to find them (``test_source_masks.py``
    of the reference, ``test_fast_path_and_getitem_path_agree``)."""
    for parents, root in roots.items():
        base = LatentDataset(root, "train")
        rows = dict(zip(base.cases, base.observed_slots(), strict=True))
        visible = {case: [6, 8] for case in base.cases if case.startswith("imagecas")}
        visible[base.cases[-1]] = list(rows[base.cases[-1]][1][:3])  # three slots of another case
        views = [base, *(HoldoutView(base, group, derived_parents=parents) for group in HOLDOUT_GROUPS)]
        views.append(VisibilityView(base, visible))
        for view in views:
            from_items = [
                (int(view[i]["dataset"]), tuple(int(p) + 1 for p in torch.nonzero(view[i]["observed"]).flatten()))
                for i in range(len(view))
            ]
            assert view.observed_slots() == from_items, type(view).__name__
            assert annotated_by_dataset(view) == annotated_by_dataset(
                SimpleNamespace(observed_slots=lambda r=from_items: r)
            )


def test_dataset_table_is_the_one_of_structures() -> None:
    assert expected_annotated(derived_parents=True) == {
        d: tuple(sorted(x.slots)) for d, x in enumerate(structures.DATASETS)
    }
