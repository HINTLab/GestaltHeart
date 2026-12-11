"""The latents of the training and validation cases, as the generative model reads them.

The files of ``python -m gestaltheart.tokenizer.encode latents``::

    <latents>/manifest.json
    <latents>/<split>/<case>/class_NN.npy      [tokens, channels] float16, one file per observed slot NN

A case observes the slots that have a file; the latents of the others are zero.  An item of ``LatentDataset`` is
``{"latents": [S, N, C] float32, "observed": [S] bool, "dataset": dataset index, "case_name": str}``.

Views change what a case observes without editing the files, or repeat cases:

    HoldoutView      withholds a group of structures from the ImageCAS cases: ``chambers`` (RA, RV, PA, LA, LV, Myo,
                     and the derived heart, which is built from them) or ``pv_laa`` (PV, LAA)
    VisibilityView   a visibility file fixes the cases and the slots each case shows (cutting co-occurrence, VecHeart
                     (complete cases)): ``{"experiment", "groups", "train": {case: [slot ids]}, "val": {...}}``
    RepeatView       repeats the training cases of some datasets (HD50 four times in the paper)

``LatentDataModule`` gives the loaders of training, validation and checkpoint selection, and counts the slots that
each dataset annotates in the training cases (``annotated_by_dataset``), which coarse-to-fine examples read.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from gestaltheart import structures
from gestaltheart.tokenizer.data import DATASET_KEYS, dataset_index

MANIFEST_KEYS = (
    "cache_schema_version",
    "stage1_checkpoint_sha256",
    "stage1_source_sha256",
    "class_ids",
    "tokens_per_part",
    "channels",
    "stage2_source",
    "processor_depth",
    "latent_std",
    "split_case_counts",
)
# A dataset annotates a slot when at least this share of its training cases observe it: SVC is in about 82% of the
# TotalSeg training cases and LAA in 81%, so requiring every case would drop the structures completion is about.
ANNOTATED_SHARE = 0.5
# The groups of ImageCAS structures that a holdout withholds, and their name in the checkpoints of the paper.
HOLDOUT_GROUPS = {"chambers": (3, 4, 5, 7, 9, 10), "pv_laa": (6, 8)}
HOLDOUT_PROTOCOLS = {"chambers": "MM_G6", "pv_laa": "MM_G2"}
IMAGECAS = 0  # dataset index


def read_manifest(root: str | Path) -> dict[str, Any]:
    """The manifest of the latents, checked for the keys that training reads."""
    path = Path(root) / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"no manifest at {path}: encode the latents first (gestaltheart.tokenizer.encode)")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in MANIFEST_KEYS if key not in manifest]
    if missing:
        raise ValueError(f"{path} lacks {missing}")
    if int(manifest["cache_schema_version"]) != 1 or float(manifest["latent_std"]) <= 0:
        raise ValueError(f"{path}: unsupported schema or non-positive latent_std")
    if tuple(manifest["class_ids"]) != structures.SLOT_IDS:
        raise ValueError(f"{path}: the generative model needs the latents of the {structures.NUM_SLOTS} slots")
    return manifest


def keeps_derived_parents(manifest: Mapping[str, Any]) -> bool:
    """True for latents written without exclusions: they keep the derived parents, and the parent rules apply."""
    return not manifest.get("exclude_source_class_ids")


class LatentDataset(torch.utils.data.Dataset):
    """The cases of one split; cases with fewer than ``min_observed`` slots are dropped (``dropped``)."""

    def __init__(
        self, root: str | Path, split: str, *, min_observed: int = 2, cases: Sequence[str] | None = None
    ) -> None:
        self.root, self.split = Path(root), str(split)
        manifest = read_manifest(root)
        self.tokens, self.channels = int(manifest["tokens_per_part"]), int(manifest["channels"])
        directory = self.root / self.split
        if not directory.is_dir():
            raise FileNotFoundError(f"no split directory {directory}")
        found = sorted(p.name for p in directory.iterdir() if p.is_dir()) if cases is None else [str(c) for c in cases]
        self.cases, self.dropped, self._observed = [], [], []
        for case in found:
            slots = self._files(case)
            if len(slots) >= int(min_observed):
                self.cases.append(case)
                self._observed.append((dataset_index(case), tuple(slots)))
            else:
                self.dropped.append(case)
        if not self.cases:
            raise ValueError(f"no case of {directory} observes {min_observed} slots")
        self.min_observed = int(min_observed)

    def _files(self, case: str) -> list[int]:
        directory = self.root / self.split / case
        if not directory.is_dir():
            return []
        return [slot for slot in structures.SLOT_IDS if (directory / f"class_{slot:02d}.npy").is_file()]

    def __len__(self) -> int:
        return len(self.cases)

    def observed_slots(self) -> list[tuple[int, tuple[int, ...]]]:
        """``(dataset index, observed slot ids)`` of every case, from the files alone."""
        return list(self._observed)

    def __getitem__(self, index: int) -> dict[str, Any]:
        case = self.cases[int(index)]
        latents = np.zeros((structures.NUM_SLOTS, self.tokens, self.channels), dtype=np.float32)
        observed = np.zeros(structures.NUM_SLOTS, dtype=bool)
        for slot in self._observed[int(index)][1]:
            array = np.asarray(np.load(self.root / self.split / case / f"class_{slot:02d}.npy"), dtype=np.float32)
            if array.shape != (self.tokens, self.channels):
                raise ValueError(f"{case} slot {slot}: shape {array.shape} instead of {(self.tokens, self.channels)}")
            latents[slot - 1] = array
            observed[slot - 1] = True
        return {
            "latents": torch.from_numpy(latents),
            "observed": torch.from_numpy(observed),
            "dataset": torch.tensor(dataset_index(case), dtype=torch.long),
            "case_name": case,
        }


class _HidingView(torch.utils.data.Dataset):
    """A view that hides some slots of some cases: not observed, latents zero."""

    def __init__(self, base, cases: list[str], hidden: dict[str, list[int]], observed: list) -> None:
        self.base, self.cases, self._hidden, self._observed = base, cases, hidden, observed
        index_of = {case: i for i, case in enumerate(base.cases)}
        self._base_index = [index_of[case] for case in cases]
        self.min_observed = base.min_observed

    def __len__(self) -> int:
        return len(self.cases)

    def observed_slots(self) -> list[tuple[int, tuple[int, ...]]]:
        return list(self._observed)

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = dict(self.base[self._base_index[int(index)]])
        positions = [slot - 1 for slot in self._hidden.get(item["case_name"], ())]
        if positions:
            item["observed"] = item["observed"].clone()
            item["observed"][positions] = False
            item["latents"] = item["latents"].clone()
            item["latents"][positions] = 0  # no clean latent left in a hidden slot
        return item

    def counts(self) -> tuple[dict[str, int], dict]:
        """Cases per dataset key, and observed slots per dataset key."""
        cases = Counter(d for d, _ in self._observed)
        slots = {d: Counter() for d in range(len(DATASET_KEYS))}
        for d, present in self._observed:
            slots[d].update(present)
        return {key: int(cases[d]) for d, key in enumerate(DATASET_KEYS)}, slots


class HoldoutView(_HidingView):
    """Every case of ``base``; on ImageCAS cases the slots of the group (``HOLDOUT_GROUPS``) are hidden.

    With latents that keep the derived parents, a derived parent with a part in the group is hidden too (the heart for
    ``chambers``).  The files stay as they are, for the evaluation of the withheld structures.
    """

    def __init__(self, base: LatentDataset, group: str, *, derived_parents: bool) -> None:
        self.group = group
        self.group_slots = HOLDOUT_GROUPS[group]
        hidden = set(self.group_slots)
        if derived_parents:
            for parent, parts in structures.DATASETS[IMAGECAS].derived_parents.items():
                if hidden & set(parts):
                    hidden.add(parent)
        self.hidden_slots = tuple(sorted(hidden))
        observed = []
        for case, (d, present) in zip(base.cases, base.observed_slots(), strict=True):
            if d < 0:
                raise ValueError(f"{case}: unknown dataset")
            kept = tuple(s for s in present if d != IMAGECAS or s not in hidden)
            if len(kept) < base.min_observed:
                raise ValueError(f"the holdout leaves {case} with {len(kept)} observed slots")
            observed.append((d, kept))
        cases = list(base.cases)
        names = {case: list(self.hidden_slots) for case, (d, _) in zip(cases, observed, strict=True) if d == IMAGECAS}
        super().__init__(base, cases, names, observed)
        self.dropped = list(base.dropped)  # every case is kept


class VisibilityView(_HidingView):
    """The cases listed in ``visible`` ({case: slot ids}), each showing only its listed slots."""

    def __init__(self, base: LatentDataset, visible: Mapping[str, Sequence[int]]) -> None:
        visible = {str(case): tuple(sorted(int(s) for s in slots)) for case, slots in visible.items()}
        unknown = sorted({s for slots in visible.values() for s in slots} - set(structures.SLOT_IDS))
        if unknown:
            raise ValueError(f"the visibility file lists slots {unknown}")
        missing = sorted(set(visible) - set(base.cases))
        if missing:
            raise ValueError(f"the visibility file lists {len(missing)} cases without latents, e.g. {missing[:3]}")
        rows = dict(zip(base.cases, base.observed_slots(), strict=True))
        cases = [case for case in base.cases if case in visible]
        observed = []
        for case in cases:
            d, present = rows[case]
            lost = sorted(set(visible[case]) - set(present))
            if lost:
                raise ValueError(f"{case}: visible slots {lost} have no latent")
            kept = tuple(s for s in present if s in visible[case])
            if len(kept) < base.min_observed:
                raise ValueError(f"{case} shows {len(kept)} slots, fewer than {base.min_observed}")
            observed.append((d, kept))
        hidden = {case: [s for s in structures.SLOT_IDS if s not in visible[case]] for case in cases}
        super().__init__(base, cases, hidden, observed)
        self.dropped = [case for case in base.cases if case not in visible]  # as the paper's runs count them


class RepeatView(torch.utils.data.Dataset):
    """Each case of a dataset in ``repeat`` ({dataset key: factor}) appears ``factor`` times per epoch.

    The latents are fixed, so a repeat is the same item again; its conditions, targets and noise are drawn anew.
    """

    def __init__(self, base, repeat: Mapping[str, int]) -> None:
        self.base, self.unique_cases, self.dropped = base, list(base.cases), list(base.dropped)
        self._index = []
        for index, case in enumerate(self.unique_cases):
            d = dataset_index(case)
            self._index.extend([index] * (int(repeat.get(DATASET_KEYS[d], 1)) if d >= 0 else 1))
        self.cases = [self.unique_cases[i] for i in self._index]

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.base[self._index[int(index)]]


def annotated_by_dataset(view) -> dict[int, tuple[int, ...]]:
    """{dataset index: the slot ids that at least ``ANNOTATED_SHARE`` of its cases observe}."""
    totals: Counter = Counter()
    counts: dict[int, Counter] = {}
    for d, present in view.observed_slots():
        totals[d] += 1
        counts.setdefault(d, Counter()).update(present)
    return {
        d: tuple(sorted(s for s, n in counts.get(d, {}).items() if n / total >= ANNOTATED_SHARE))
        for d, total in sorted(totals.items())
    }


def expected_annotated(*, derived_parents: bool, holdout_slots: Sequence[int] = ()) -> dict[int, tuple[int, ...]]:
    """What ``annotated_by_dataset`` must find on the training cases of the paper's data (``structures.DATASETS``)."""
    expected = {}
    for d, dataset in enumerate(structures.DATASETS):
        slots = set(dataset.slots) - (set() if derived_parents else set(dataset.derived_parents))
        if d == IMAGECAS:
            slots -= set(holdout_slots)
        expected[d] = tuple(sorted(slots))
    return expected


def check_annotated(
    found: Mapping[int, Sequence[int]], expected: Mapping[int, Sequence[int]], *, holdout: bool = False
) -> dict[str, list]:
    """Refuse training data whose datasets annotate other slots than expected.  Without a holdout, also refuse data in
    which no dataset overlaps all the others (without one, no example asks across datasets).  With a holdout, refuse
    data that leaves a slot unannotated instead, and only record the datasets overlapping all the others, which may be
    none (the holdout of the chambers on latents without derived parents).  Returns the overlaps, for the provenance."""
    found = {int(d): tuple(sorted(slots)) for d, slots in found.items()}
    expected = {int(d): tuple(sorted(slots)) for d, slots in expected.items()}
    problems = [
        f"dataset {d} ({DATASET_KEYS[d] if 0 <= d < len(DATASET_KEYS) else '?'}): {found.get(d, ())}, expected "
        f"{expected.get(d, ())}"
        for d in sorted(set(found) | set(expected))
        if found.get(d, ()) != expected.get(d, ())
    ]
    if problems:
        raise ValueError("the training cases annotate other slots than expected: " + "; ".join(problems))
    sets = {d: set(slots) for d, slots in found.items()}
    if holdout:
        covered = set().union(*sets.values())
        if covered != set(range(1, structures.NUM_SLOTS + 1)):
            raise ValueError(f"the training cases with the holdout do not annotate every slot: {sorted(covered)}")
    overlaps: dict[str, list] = {
        f"{a}|{b}": sorted(sets[a] & sets[b]) for a in sorted(sets) for b in sorted(sets) if a < b
    }
    hubs = [d for d in sorted(sets) if all(sets[d] & sets[o] for o in sets if o != d)]
    if not hubs and not holdout:
        raise ValueError(f"no dataset overlaps every other: {overlaps}")
    overlaps["_hubs"] = hubs
    return overlaps


def repeat_factors(value: Mapping[str, int] | None) -> dict[str, int]:
    """``data.repeat`` checked: {dataset key: integer factor of at least 1}; empty for no repetition."""
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"repeat must map dataset keys to factors, got {value!r}")
    factors = {}
    for key, factor in value.items():
        if str(key) not in DATASET_KEYS:
            raise ValueError(f"repeat: unknown dataset {key!r}; the keys are {DATASET_KEYS}")
        if isinstance(factor, bool) or int(factor) != factor or int(factor) < 1:
            raise ValueError(f"repeat: the factor of {key} must be an integer of at least 1, got {factor!r}")
        factors[str(key)] = int(factor)
    return factors


def gate_indices(cases: Sequence[str], per_dataset: int) -> list[int]:
    """Validation indices of checkpoint selection: the first ``per_dataset`` cases of each dataset, interleaved
    dataset by dataset, so that ``max_cases`` cuts evenly (the validation cases sort by dataset)."""
    if int(per_dataset) < 1:
        raise ValueError("cases_per_dataset must be at least 1")
    by_dataset: dict[int, list[int]] = {}
    for index, case in enumerate(cases):
        by_dataset.setdefault(dataset_index(case), []).append(index)
    picked = [rows[: int(per_dataset)] for _, rows in sorted(by_dataset.items())]
    return [rows[rank] for rank in range(int(per_dataset)) for rows in picked if rank < len(rows)]


def collate(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "latents": torch.stack([item["latents"] for item in items]),
        "observed": torch.stack([item["observed"] for item in items]),
        "dataset": torch.stack([item["dataset"] for item in items]),
        "case_names": [item["case_name"] for item in items],
    }


class LatentDataModule(pl.LightningDataModule):
    """The loaders of training (shuffled, last incomplete batch dropped), validation and checkpoint selection.

    ``holdout``: a key of ``HOLDOUT_GROUPS``.  ``visibility``: a visibility file (not with ``holdout`` or
    ``repeat``).  ``repeat``: {dataset key: factor} for the training cases.
    """

    def __init__(
        self,
        latents: str | Path,
        *,
        batch_size: int,
        min_observed: int = 2,
        holdout: str | None = None,
        visibility: str | Path | None = None,
        repeat: Mapping[str, int] | None = None,
        num_workers: int = 4,
        pin_memory: bool = True,
    ) -> None:
        super().__init__()
        self.latents = Path(latents)
        self.manifest = read_manifest(self.latents)
        self.derived_parents = keeps_derived_parents(self.manifest)
        self.batch_size, self.min_observed = int(batch_size), int(min_observed)
        self.num_workers, self.pin_memory = int(num_workers), bool(pin_memory)
        self.repeat = repeat_factors(repeat)
        if holdout is not None and holdout not in HOLDOUT_GROUPS:
            raise ValueError(f"holdout must be one of {sorted(HOLDOUT_GROUPS)}, got {holdout!r}")
        if visibility is not None and (holdout is not None or self.repeat):
            raise ValueError("a visibility file fixes the cases itself: no holdout and no repeat with it")
        self.holdout, self.visibility = holdout, None if visibility is None else Path(visibility)
        self.train_dataset = self.val_dataset = None
        self.annotated: dict[int, tuple[int, ...]] = {}
        self.overlaps: dict[str, list] = {}
        self.holdout_record: dict[str, Any] = {}
        self.visibility_record: dict[str, Any] = {}

    def setup(self, stage: str | None = None) -> None:
        if self.train_dataset is not None:
            return
        if self.visibility is not None:
            design = read_visibility(self.visibility)
            train = LatentDataset(self.latents, "train", min_observed=self.min_observed, cases=sorted(design["train"]))
            val = LatentDataset(self.latents, "val", min_observed=self.min_observed, cases=sorted(design["val"]))
            self.train_dataset, self.val_dataset = (
                VisibilityView(train, design["train"]),
                VisibilityView(val, design["val"]),
            )
            self.annotated = annotated_by_dataset(self.train_dataset)
            self.visibility_record = visibility_record(self.visibility, design, self.train_dataset, self.val_dataset)
            return
        train = LatentDataset(self.latents, "train", min_observed=self.min_observed)
        val = LatentDataset(self.latents, "val", min_observed=self.min_observed)
        holdout_slots: tuple[int, ...] = ()
        if self.holdout is not None:
            train = HoldoutView(train, self.holdout, derived_parents=self.derived_parents)
            val = HoldoutView(val, self.holdout, derived_parents=self.derived_parents)
            holdout_slots = train.hidden_slots
            self.holdout_record = holdout_record(train, val)
        self.annotated = annotated_by_dataset(train)
        expected = expected_annotated(derived_parents=self.derived_parents, holdout_slots=holdout_slots)
        self.overlaps = check_annotated(self.annotated, expected, holdout=self.holdout is not None)
        if self.repeat:  # after counting the annotated slots, which counts each case once
            absent = sorted(set(self.repeat) - {DATASET_KEYS[d] for d, _ in train.observed_slots() if d >= 0})
            if absent:
                raise ValueError(f"repeat names {absent}, which have no training case")
            train = RepeatView(train, self.repeat)
        self.train_dataset, self.val_dataset = train, val

    def _loader(self, dataset, *, shuffle: bool) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            collate_fn=collate,
            drop_last=shuffle,
            pin_memory=self.pin_memory,
        )

    def train_dataloader(self) -> DataLoader:
        return self._loader(self.train_dataset, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        return self._loader(self.val_dataset, shuffle=False)

    def gate_dataloader(self, per_dataset: int) -> DataLoader:
        """The validation cases of checkpoint selection (``gate_indices``)."""
        return self._loader(Subset(self.val_dataset, gate_indices(self.val_dataset.cases, per_dataset)), shuffle=False)


def read_visibility(path: str | Path) -> dict[str, Any]:
    design = json.loads(Path(path).read_text(encoding="utf-8"))
    for split in ("train", "val"):
        table = design.get(split)
        if not isinstance(table, Mapping) or not table or not all(table.values()):
            raise ValueError(f"{path}: the visibility file needs cases with visible slots under {split!r}")
    return design


def holdout_record(train: HoldoutView, val: HoldoutView) -> dict[str, Any]:
    """The holdout as the checkpoints record it (``provenance.source_holdout``; the completion commands read
    ``protocol``).  Keys and texts are those of the paper's checkpoints."""
    train_cases, train_slots = train.counts()
    val_cases, val_slots = val.counts()
    slot_counts = lambda slots: {  # noqa: E731
        key: {str(s): int(slots[d][s]) for s in structures.SLOT_IDS} for d, key in enumerate(DATASET_KEYS)
    }
    return {
        "protocol": HOLDOUT_PROTOCOLS[train.group],
        "scope": "stage2_only_fixed_pretrained_representation_and_original_frame",
        "excluded_class_ids": {"imagecas": list(train.hidden_slots)},
        "group_class_ids": {"imagecas": list(train.group_slots)},
        "d11_derived_parents_blocked": sorted(set(train.hidden_slots) - set(train.group_slots)),
        "mask_applies_to": ["train_input", "train_target", "val_input", "val_target", "best_gen_selection"],
        "train_source_counts": train_cases,
        "val_source_counts": val_cases,
        "train_class_counts": slot_counts(train_slots),
        "val_class_counts": slot_counts(val_slots),
        "evaluation_gt": "Read original cache separately; never restore held-out classes in training val.",
        "limitations": [
            "The reused Stage1 tokenizer may have seen ImageCAS held-out target shapes.",
            "Original cache frames and empirical latent statistics are reused, not target-blind.",
            "The existing validation split is a development split, not a new independent test set.",
        ],
    }


def visibility_record(path: Path, design: Mapping, train: VisibilityView, val: VisibilityView) -> dict[str, Any]:
    """The visibility design as the checkpoints record it (``provenance.case_visibility``; the co-occurrence
    commands read ``experiment``).  Keys and texts are those of the paper's checkpoints."""
    slot_counts = lambda view: {  # noqa: E731
        str(s): n for s, n in ((s, sum(s in p for _, p in view.observed_slots())) for s in structures.SLOT_IDS) if n
    }
    datasets = sorted({d for d, _ in train.observed_slots()})
    return {
        "file": str(path),
        "experiment": design.get("experiment"),
        "groups": design.get("groups"),
        "scope": "stage2_only; fixed four-source Stage1 tokenizer and latent cache; frames unchanged",
        "train_cases": len(train),
        "val_cases": len(val),
        "train_sources": [DATASET_KEYS[d] for d in datasets if 0 <= d < len(DATASET_KEYS)],
        "train_class_counts": slot_counts(train),
        "val_class_counts": slot_counts(val),
        "mask_applies_to": ["train_input", "train_target", "val_input", "val_target"],
    }
