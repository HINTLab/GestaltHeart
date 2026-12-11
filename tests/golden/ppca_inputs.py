"""Synthetic latents for the golden tests of PPCA-EM: a small low-rank population with whole slots missing.

``samples`` gives in-memory latents for the core (seven slots of shape (3, 4), 40 cases, each carrying a subset);
``latent_tree`` writes a latent tree of 31 slots of shape (2, 3) in the layout of the real one (``manifest.json``,
``<split>/<case>/class_XX.npy``, a split file), the cases of each dataset carrying the slots that the dataset gives.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CORE_SLOTS = (1, 3, 4, 7, 9, 14, 16)
CORE_SHAPE = (3, 4)
DATASET_SLOTS = {
    "imagecas": (3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15),
    "whs3d": (3, 4, 5, 7, 9, 10, 11, 12, 14, 15),
    "totalseg": (1, 2, 6, 8, 14, 15),
    "zenodo_hd": (4, 9, 10) + tuple(range(16, 32)),
}
TREE_SHAPE = (2, 3)


def _population(rng: np.random.Generator, n: int, d: int, rank: int) -> np.ndarray:
    basis = rng.normal(size=(rank, d)) * np.linspace(2.0, 0.3, rank)[:, None]
    return (rng.normal(size=(n, rank)) @ basis + 0.2 * rng.normal(size=(n, d)) + 0.5).astype(np.float32)


def samples() -> dict[str, dict[int, np.ndarray]]:
    rng = np.random.default_rng(31)
    width = int(np.prod(CORE_SHAPE))
    full = _population(rng, 40, len(CORE_SLOTS) * width, 4)
    found = {}
    for i in range(40):
        carried = [s for s in CORE_SLOTS if rng.random() < 0.6] or [CORE_SLOTS[i % len(CORE_SLOTS)]]
        found[f"case_{i:02d}"] = {
            s: full[i, k * width : (k + 1) * width].reshape(CORE_SHAPE)
            for k, s in enumerate(CORE_SLOTS)
            if s in carried
        }
    for k, s in enumerate(CORE_SLOTS):  # every slot keeps carriers
        found[f"case_{k:02d}"][s] = full[k, k * width : (k + 1) * width].reshape(CORE_SHAPE)
    return found


def latent_tree(root: Path) -> None:
    rng = np.random.default_rng(37)
    width = int(np.prod(TREE_SHAPE))
    counts = {"train": (12, 6, 8, 4), "val": (3, 1, 2, 1), "test": (2, 1, 1, 1)}
    split: dict[str, list[str]] = {}
    for name, numbers in counts.items():
        split[name] = []
        population = _population(rng, sum(numbers), 31 * width, 5)
        row = 0
        for dataset, number in zip(DATASET_SLOTS, numbers, strict=True):
            for j in range(number):
                case = f"{dataset}__{name}{j:02d}"
                split[name].append(case)
                (root / name / case).mkdir(parents=True)
                for s in DATASET_SLOTS[dataset]:
                    if dataset == "totalseg" and s == 1 and j == 0:
                        continue  # a TotalSeg case without SVC
                    latent = population[row, (s - 1) * width : s * width].reshape(TREE_SHAPE)
                    np.save(root / name / case / f"class_{s:02d}.npy", latent.astype(np.float16))
                row += 1
    manifest = {"class_ids": list(range(1, 32)), "tokens_per_part": TREE_SHAPE[0], "channels": TREE_SHAPE[1],
                "exclude_source_class_ids": None, "latent_mean": 0.5, "latent_std": 1.25}  # fmt: skip
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "split.json").write_text(json.dumps({k: v[::-1] for k, v in split.items()}))
