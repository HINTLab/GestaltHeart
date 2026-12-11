"""Training data of the tokenizer: the surface points and signed-distance queries of every slot of a case.

A case is a directory ``<dataset>__<case>`` of the point data (``gestaltheart.data.points``): ``metadata.json``, a
directory ``class_<id>`` per annotated slot (``surface_pts.npy``; near-surface queries ``near_pts.npy``,
``near_sdf.npy``; volume queries ``vol_pts.npy``, ``vol_sdf.npy``) and a pool of points shared by all slots with the
signed distance to each (``uniform_pts.npy``, ``uniform_sdf.npy``, column ``slot - 1``).  The slots of a case are its
``loss_class_ids`` in ``metadata.json``; the other slots are zeros and not ``present``.

Random numbers: a validation or test case draws its points from a generator seeded by its name and ``seed``, the
same in every epoch.  A training case draws new points and a new augmentation on every access, from an unseeded
generator (``reproducible`` seeds it from the case, epoch and draw, for tests).  The order of the draws is part of
the result: per slot the surface points, then the surface, near and volume queries; then the rotation, the flips and
the scale; then the shared points.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, get_worker_info

from gestaltheart.structures import DATASETS

# The index of a dataset in batches and checkpoints: its position in this tuple.
DATASET_KEYS = tuple(dataset.key for dataset in DATASETS)
SURFACE, NEAR, VOLUME = 2, 1, 0  # query kinds


def dataset_index(case_name: str) -> int:
    """The index of the dataset of ``<dataset>__<case>`` in ``DATASET_KEYS``; -1 if unknown."""
    name = str(case_name).lower()
    return next((index for index, key in enumerate(DATASET_KEYS) if name.startswith(key)), -1)


def _fnv1a(text: str, value: int = 2166136261) -> int:
    for byte in text.encode("utf-8"):
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return value


def case_generator(case_name: str, seed: int) -> np.random.Generator:
    """The generator of a validation or test case: FNV-1a of the name, plus the seed."""
    return np.random.default_rng((_fnv1a(case_name) + int(seed)) & 0xFFFFFFFF)


class PointDataset(Dataset):
    """One item per case, with the points and queries of every slot.

    Args:
        root: the point data.
        split: ``train``, ``val``, ``test`` or ``all``; the cases are those of ``split_file``.
        split_file: the split; ``split_v1.json`` at ``root`` when omitted.
        slot_ids: the slots, in order.
        surface_count: surface points per slot (the encoder input).
        query_count: queries per slot: surface, near and volume, in the proportions of ``near_fraction`` and
            ``volume_fraction`` (per slot, in the order of ``slot_ids`` or as 31 values indexed by slot - 1).
            Without them: a quarter surface, a half near, a quarter volume.
        shared_count: points of the shared pool (0: none).
        seed: seeds the points of the validation and test cases.
        datasets: keep the cases of these datasets only (after the split).
        excluded_slots: per dataset, slots taken out of the supervised slots of its cases.
        repeat: per dataset, how many times each of its training cases appears per epoch.
        augment: random rotation, flips and scale of the training cases, within ``scale_range``.
        epoch_state: a shared ``multiprocessing.Value`` holding the epoch (``set_epoch``).
        reproducible: seed the training cases too (from case, seed, epoch, index, rank, worker and draw).
    """

    def __init__(
        self,
        root: str | Path,
        *,
        split: str = "train",
        split_file: str | Path | None = None,
        slot_ids: Sequence[int] | None = None,
        surface_count: int = 1024,
        query_count: int = 2048,
        shared_count: int = 0,
        near_fraction: Sequence[float] | None = None,
        volume_fraction: Sequence[float] | None = None,
        seed: int = 42,
        datasets: Sequence[str] | None = None,
        excluded_slots: Mapping[str, Sequence[int]] | None = None,
        repeat: Mapping[str, int] | None = None,
        augment: bool = False,
        scale_range: tuple[float, float] = (0.95, 1.05),
        epoch_state=None,
        reproducible: bool = False,
    ) -> None:
        super().__init__()
        if split not in {"train", "val", "test", "all"}:
            raise ValueError("split must be train, val, test or all")
        self.root = Path(root)
        self.split = split
        self.split_file = str(split_file if split_file is not None else self.root / "split_v1.json")
        self.slot_ids = tuple(range(1, 16) if slot_ids is None else (int(value) for value in slot_ids))
        if not self.slot_ids or len(set(self.slot_ids)) != len(self.slot_ids):
            raise ValueError("slot_ids must be unique and not empty")
        self.surface_count, self.query_count, self.shared_count = (
            int(surface_count),
            int(query_count),
            int(shared_count),
        )
        if self.surface_count < 1 or self.query_count < 3 or self.shared_count < 0:
            raise ValueError("too few points")
        self.near_fraction, self.volume_fraction = self._fractions(near_fraction, volume_fraction)
        self.seed = int(seed)
        self.augment = bool(augment and split == "train")
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))
        if self.scale_range[0] <= 0.0 or self.scale_range[1] < self.scale_range[0]:
            raise ValueError("scale_range must be positive and ordered")
        self.excluded_slots = {
            str(key): frozenset(int(v) for v in values) for key, values in (excluded_slots or {}).items()
        }
        self.reproducible = bool(reproducible)
        self._epoch_state = epoch_state if epoch_state is not None else mp.Value("q", 0)
        self._draw_epoch: int | None = None
        self._draws: dict[int, int] = {}
        self.case_names = self._cases(split, datasets, repeat)

    def _cases(self, split: str, datasets: Sequence[str] | None, repeat: Mapping[str, int] | None) -> list[str]:
        complete = {path.name for path in self.root.iterdir() if self._complete(path)}
        if not complete:
            raise RuntimeError(f"no complete case under {self.root}")
        listed = json.loads(Path(self.split_file).read_text(encoding="utf-8"))
        cases = {key: [str(name) for name in listed[key]] for key in ("train", "val", "test")}
        missing = {key: sorted(set(names) - complete) for key, names in cases.items()}
        if any(missing.values()):
            raise RuntimeError(f"the split lists cases that are missing or incomplete under {self.root}: {missing}")
        cases["all"] = sorted(cases["train"] + cases["val"] + cases["test"])
        if datasets is not None:
            prefixes = tuple(f"{key}__" for key in datasets)
            cases = {key: [name for name in names if name.startswith(prefixes)] for key, names in cases.items()}
            if not cases["train"] or not cases["val"]:
                raise RuntimeError(f"no train or validation case of {list(datasets)} under {self.root}")
        names = cases[split]
        if split == "train" and repeat:
            if any(int(value) < 1 for value in repeat.values()):
                raise ValueError(f"repeat factors must be at least 1, got {dict(repeat)}")
            names = [name for name in names for _ in range(int(repeat.get(name.split("__", 1)[0], 1)))]
        return names

    def _complete(self, path: Path) -> bool:
        """Every slot has its directory, or every supervised slot of ``metadata.json`` (at least one) has one."""
        if not path.is_dir():
            return False
        if all((path / f"class_{slot}").is_dir() for slot in self.slot_ids):
            return True
        metadata = _metadata(path)
        if "loss_class_ids" not in metadata:
            return False
        wanted = [int(value) for value in metadata["loss_class_ids"] if int(value) in self.slot_ids]
        return bool(wanted) and all((path / f"class_{slot}").is_dir() for slot in wanted)

    def _fractions(self, near, volume) -> tuple[np.ndarray | None, np.ndarray | None]:
        if near is None and volume is None:
            return None, None
        if near is None or volume is None:
            raise ValueError("near_fraction and volume_fraction go together")
        near, volume = np.asarray(near, dtype=np.float32), np.asarray(volume, dtype=np.float32)
        if near.ndim != 1 or near.shape != volume.shape:
            raise ValueError("near_fraction and volume_fraction must be vectors of one length")
        if near.size in (15, 31) and all(1 <= slot <= near.size for slot in self.slot_ids):
            indices = np.asarray([slot - 1 for slot in self.slot_ids])  # indexed by slot - 1
            near, volume = near[indices], volume[indices]
        elif near.size != len(self.slot_ids):
            raise ValueError(f"the fractions need {len(self.slot_ids)} values, or 15 or 31 indexed by slot")
        surface = 1.0 - near - volume
        finite = np.all(np.isfinite(near)) and np.all(np.isfinite(volume))
        if not finite or np.any(near <= 0.0) or np.any(volume <= 0.0) or np.any(surface <= 0.0):
            raise ValueError("the near, volume and surface fractions must be positive")
        return near, volume

    def __len__(self) -> int:
        return len(self.case_names)

    def set_epoch(self, epoch: int) -> None:
        with self._epoch_state.get_lock():
            self._epoch_state.value = int(epoch)

    def present_slots(self, case_name: str, metadata: dict) -> set[int]:
        """The supervised slots of a case: ``loss_class_ids`` without the excluded slots of its dataset."""
        if "loss_class_ids" not in metadata:
            raise ValueError("metadata.json must define loss_class_ids")
        present = {int(value) for value in metadata["loss_class_ids"]}
        excluded = self.excluded_slots.get(case_name.split("__", 1)[0])
        if excluded:
            present -= excluded
            if not present:
                raise ValueError(f"{case_name}: excluded_slots removed every supervised slot")
        unknown = present.difference(self.slot_ids)
        if unknown:
            raise ValueError(f"loss_class_ids has slots outside slot_ids: {sorted(unknown)}")
        if not present:
            raise ValueError("loss_class_ids must have at least one slot")
        return present

    def _generator(self, case_name: str, index: int) -> np.random.Generator:
        if self.split != "train":
            return case_generator(case_name, self.seed)
        if not self.reproducible:
            return np.random.default_rng()
        worker = get_worker_info()
        epoch = int(self._epoch_state.value)
        if epoch != self._draw_epoch:
            self._draw_epoch, self._draws = epoch, {}
        draw = self._draws.get(index, 0)
        self._draws[index] = draw + 1
        rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
        value = _fnv1a(case_name)
        for item in (self.seed, epoch, index, rank, 0 if worker is None else int(worker.id), draw):
            value = ((value ^ (int(item) & 0xFFFFFFFF)) * 16777619) & 0xFFFFFFFF
        return np.random.default_rng(value)

    def _query_counts(self, position: int) -> tuple[int, int, int]:
        """``(surface, near, volume)`` queries of the slot at ``position``."""
        quarter = max(1, self.query_count // 4)
        if self.near_fraction is None:
            return quarter, self.query_count - 2 * quarter, quarter
        near = int(round(self.query_count * float(self.near_fraction[position])))
        volume = int(round(self.query_count * float(self.volume_fraction[position])))
        surface = self.query_count - near - volume
        if min(surface, near, volume) < 1:  # too few queries for the fractions: keep all three kinds
            return quarter, self.query_count - 2 * quarter, quarter
        return surface, near, volume

    def _slot_queries(self, part: dict[str, np.ndarray], position: int, rng: np.random.Generator):
        """Points, signed distances and kinds of the queries of one slot: surface (distance 0), near, volume."""
        surface_count, near_count, volume_count = self._query_counts(position)
        surface = _sample_rows(part["surface"], surface_count, rng)
        near, near_sdf = _sample_balanced(part["near_points"], part["near_sdf"], near_count, rng)
        volume, volume_sdf = _sample_balanced(part["volume_points"], part["volume_sdf"], volume_count, rng)
        points = np.concatenate((surface, near, volume), axis=0)
        sdf = np.concatenate((np.zeros((surface_count,), dtype=np.float32), near_sdf, volume_sdf), axis=0)
        kinds = np.concatenate(
            (
                np.full((surface_count,), SURFACE, dtype=np.int64),
                np.full((near_count,), NEAR, dtype=np.int64),
                np.full((volume_count,), VOLUME, dtype=np.int64),
            )
        )
        return points, sdf, kinds

    def __getitem__(self, index: int) -> dict:
        """One case, with S slots and Q queries per slot.

        ``points`` [S, surface_count, 3], ``queries`` [S, Q, 3], ``query_sdf`` [S, Q], ``query_kind`` [S, Q]
        (2 surface, 1 near, 0 volume), ``present`` [S], ``slot_ids`` [S], ``case_name``, ``dataset``; with
        ``shared_count`` also ``shared_points`` [U, 3] and ``shared_sdf`` [U, S].  The slots that are not present are
        zeros.  The augmentation (Euler angles uniform in [0, 2 pi), each axis flipped with probability 0.5, one scale
        in ``scale_range``) is the same for all slots; the signed distances scale with the points.
        """
        case_name = self.case_names[index]
        case = self.root / case_name
        present_slots = self.present_slots(case_name, _metadata(case))
        rng = self._generator(case_name, int(index))
        points, queries, sdf, kinds, present = [], [], [], [], []
        for position, slot in enumerate(self.slot_ids):
            present.append(slot in present_slots)
            if slot not in present_slots:
                points.append(np.zeros((self.surface_count, 3), dtype=np.float32))
                queries.append(np.zeros((self.query_count, 3), dtype=np.float32))
                sdf.append(np.zeros((self.query_count,), dtype=np.float32))
                kinds.append(np.zeros((self.query_count,), dtype=np.int64))
                continue
            part = _load_slot(case / f"class_{slot}")
            points.append(_sample_rows(part["surface"], self.surface_count, rng))
            slot_queries, slot_sdf, slot_kinds = self._slot_queries(part, position, rng)
            queries.append(slot_queries)
            sdf.append(slot_sdf)
            kinds.append(slot_kinds)

        rotation, flip, scale = np.eye(3, dtype=np.float32), np.ones((3,), dtype=np.float32), 1.0
        if self.augment:
            rotation = _rotation(rng)
            flip[rng.random(3) < 0.5] = -1.0
            scale = float(rng.uniform(self.scale_range[0], self.scale_range[1]))
            for position in range(len(self.slot_ids)):
                points[position] = points[position] @ rotation.T * flip * scale
                queries[position] = queries[position] @ rotation.T * flip * scale
                sdf[position] = sdf[position] * scale

        item = {
            "points": torch.from_numpy(np.stack(points)).float(),
            "queries": torch.from_numpy(np.stack(queries)).float(),
            "query_sdf": torch.from_numpy(np.stack(sdf)).float(),
            "query_kind": torch.from_numpy(np.stack(kinds)).long(),
            "present": torch.tensor(present, dtype=torch.bool),
            "slot_ids": torch.tensor(self.slot_ids, dtype=torch.long),
            "case_name": case_name,
            "dataset": torch.tensor(dataset_index(case_name), dtype=torch.long),
        }
        if self.shared_count > 0:
            shared_points, shared_sdf = self._shared(case, present_slots, rng)
            if self.augment:
                shared_points = shared_points @ rotation.T * flip * scale
                shared_sdf = shared_sdf * scale
            item["shared_points"] = torch.from_numpy(shared_points).float()
            item["shared_sdf"] = torch.from_numpy(shared_sdf).float()
        return item

    def _shared(self, case: Path, present_slots: set[int], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """``shared_count`` points of the case's pool and the signed distance of every slot there."""
        pool = np.load(case / "uniform_pts.npy", mmap_mode="r")
        pool_sdf = np.load(case / "uniform_sdf.npy", mmap_mode="r")
        if pool.ndim != 2 or pool.shape[-1] != 3 or pool_sdf.ndim != 2 or pool_sdf.shape[0] != pool.shape[0]:
            raise ValueError(f"{case}: uniform_pts.npy and uniform_sdf.npy do not match")
        if any(slot > pool_sdf.shape[1] for slot in present_slots):
            raise ValueError(f"{case}: uniform_sdf.npy has no column for some supervised slots")
        if pool.shape[0] == 0:
            raise ValueError(f"{case}: the shared pool is empty")
        choice = rng.choice(pool.shape[0], size=self.shared_count, replace=pool.shape[0] < self.shared_count)
        points = np.asarray(pool[choice], dtype=np.float32).copy()
        drawn = pool_sdf[choice]
        sdf = np.zeros((self.shared_count, len(self.slot_ids)), dtype=np.float32)
        for position, slot in enumerate(self.slot_ids):
            if slot <= drawn.shape[1]:
                sdf[:, position] = np.asarray(drawn[:, slot - 1], dtype=np.float32)
        return points, sdf


def _metadata(case: Path) -> dict:
    path = case / "metadata.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _load_slot(path: Path) -> dict[str, np.ndarray]:
    """The arrays of one slot, memory-mapped, so that a worker reads only the rows it draws."""
    return {
        "surface": np.asarray(np.load(path / "surface_pts.npy", mmap_mode="r"), dtype=np.float32),
        "near_points": np.asarray(np.load(path / "near_pts.npy", mmap_mode="r"), dtype=np.float32),
        "near_sdf": np.asarray(np.load(path / "near_sdf.npy", mmap_mode="r").reshape(-1), dtype=np.float32),
        "volume_points": np.asarray(np.load(path / "vol_pts.npy", mmap_mode="r"), dtype=np.float32),
        "volume_sdf": np.asarray(np.load(path / "vol_sdf.npy", mmap_mode="r").reshape(-1), dtype=np.float32),
    }


def _rotation(rng: np.random.Generator) -> np.ndarray:
    """``Rz Ry Rx`` with three angles uniform in [0, 2 pi)."""
    angles = rng.uniform(0.0, 2.0 * np.pi, size=3)
    sx, cx = np.sin(angles[0]), np.cos(angles[0])
    sy, cy = np.sin(angles[1]), np.cos(angles[1])
    sz, cz = np.sin(angles[2]), np.cos(angles[2])
    rx = np.asarray(((1.0, 0.0, 0.0), (0.0, cx, -sx), (0.0, sx, cx)))
    ry = np.asarray(((cy, 0.0, sy), (0.0, 1.0, 0.0), (-sy, 0.0, cy)))
    rz = np.asarray(((cz, -sz, 0.0), (sz, cz, 0.0), (0.0, 0.0, 1.0)))
    return (rz @ ry @ rx).astype(np.float32)


def _sample_rows(points: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """``count`` rows drawn uniformly, with replacement only when there are fewer rows."""
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[-1] != 3:
        raise ValueError(f"point arrays must be [N, 3], got {points.shape}")
    if points.shape[0] == 0:
        points = np.zeros((1, 3), dtype=np.float32)
    indices = rng.choice(points.shape[0], size=int(count), replace=points.shape[0] < int(count))
    return points[indices].copy()


def _sample_balanced(
    points: np.ndarray, values: np.ndarray, count: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """``count // 2`` rows inside (signed distance < 0), the rest outside; a missing side is drawn from all rows."""
    points = np.asarray(points, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32).reshape(-1)
    if points.ndim != 2 or points.shape[-1] != 3 or values.shape[0] != points.shape[0]:
        raise ValueError(f"points {points.shape} and values {values.shape} do not match")
    count = int(count)
    if count < 0:
        raise ValueError("count must not be negative")
    if count == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    if points.shape[0] == 0:
        points, values = np.zeros((1, 3), dtype=np.float32), np.ones((1,), dtype=np.float32)

    def choose(pool: np.ndarray, size: int) -> np.ndarray:
        source = pool if pool.size else np.arange(points.shape[0], dtype=np.int64)
        return rng.choice(source, size=size, replace=source.size < size)

    inside_count = count // 2
    indices = np.concatenate(
        (
            choose(np.flatnonzero(values < 0.0), inside_count),
            choose(np.flatnonzero(values >= 0.0), count - inside_count),
        )
    )
    return points[indices].copy(), values[indices].copy()


def collate(items: list[dict]) -> dict:
    """Stack the items of a batch; ``slot_ids`` is shared and the case names stay a list (``case_names``)."""
    if not items:
        raise ValueError("cannot collate an empty batch")
    batch = {
        key: torch.stack([item[key] for item in items]) for key in ("points", "queries", "query_sdf", "query_kind")
    }
    batch["present"] = torch.stack([item["present"] for item in items])
    batch["slot_ids"] = items[0]["slot_ids"]
    batch["case_names"] = [item["case_name"] for item in items]
    batch["dataset"] = torch.stack([item["dataset"] for item in items])
    if "shared_points" in items[0]:
        batch["shared_points"] = torch.stack([item["shared_points"] for item in items])
        batch["shared_sdf"] = torch.stack([item["shared_sdf"] for item in items])
    return batch


class PointDataModule(pl.LightningDataModule):
    """Training and validation loaders of ``PointDataset``; the arguments are the ``data`` section of a configuration.

    The training cases are repeated per dataset (``repeat``) and augmented; the validation cases are neither.
    ``set_epoch`` passes the epoch to persistent workers.
    """

    def __init__(
        self,
        root: str,
        *,
        split_file: str | None = None,
        slot_ids: Sequence[int] | None = None,
        surface_count: int = 1024,
        query_count: int = 2048,
        shared_count: int = 0,
        near_fraction: Sequence[float] | None = None,
        volume_fraction: Sequence[float] | None = None,
        seed: int = 42,
        datasets: Sequence[str] | None = None,
        excluded_slots: Mapping[str, Sequence[int]] | None = None,
        repeat: Mapping[str, int] | None = None,
        augment: bool = True,
        scale_range: tuple[float, float] = (0.95, 1.05),
        batch_size: int = 2,
        num_workers: int = 0,
        prefetch_factor: int = 2,
        persistent_workers: bool = True,
        pin_memory: bool = True,
        reproducible: bool = False,
    ) -> None:
        super().__init__()
        self.dataset_options = {
            "split_file": split_file,
            "slot_ids": slot_ids,
            "surface_count": surface_count,
            "query_count": query_count,
            "shared_count": shared_count,
            "near_fraction": near_fraction,
            "volume_fraction": volume_fraction,
            "seed": seed,
            "datasets": datasets,
            "excluded_slots": None if not excluded_slots else dict(excluded_slots),
            "scale_range": tuple(scale_range),
        }
        self.root, self.repeat, self.augment = root, None if not repeat else dict(repeat), bool(augment)
        self.batch_size, self.num_workers = int(batch_size), int(num_workers)
        self.prefetch_factor, self.persistent_workers = max(int(prefetch_factor), 1), bool(persistent_workers)
        self.pin_memory, self.reproducible, self.seed = bool(pin_memory), bool(reproducible), int(seed)
        self.train_dataset: PointDataset | None = None
        self.val_dataset: PointDataset | None = None
        self._epoch_state = mp.Value("q", 0)

    def set_epoch(self, epoch: int) -> None:
        with self._epoch_state.get_lock():
            self._epoch_state.value = int(epoch)

    def setup(self, stage: str | None = None) -> None:
        if stage not in (None, "fit"):
            return
        self.train_dataset = PointDataset(
            self.root,
            split="train",
            repeat=self.repeat,
            augment=self.augment,
            epoch_state=self._epoch_state,
            reproducible=self.reproducible,
            **self.dataset_options,
        )
        self.val_dataset = PointDataset(self.root, split="val", epoch_state=self._epoch_state, **self.dataset_options)

    def _loader(self, dataset: PointDataset, *, shuffle: bool, seed_offset: int) -> DataLoader:
        workers = self.num_workers > 0
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            prefetch_factor=self.prefetch_factor if workers else None,
            persistent_workers=self.persistent_workers if workers else False,
            pin_memory=self.pin_memory,
            collate_fn=collate,
            generator=torch.Generator().manual_seed(self.seed + seed_offset) if self.reproducible else None,
        )

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            self.setup("fit")
        return self._loader(self.train_dataset, shuffle=True, seed_offset=1009)

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            self.setup("fit")
        return self._loader(self.val_dataset, shuffle=False, seed_offset=1013)
