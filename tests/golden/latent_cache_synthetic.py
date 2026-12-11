"""A small synthetic set of latents on disk, for the goldens of the latent statistics and of the view.

Six cases of three datasets, float16 ``[4, 6]`` latents, slots 1 to 4 with a few missing; the training cases come
first in the split file, as in the point data.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SLOTS = [1, 2, 3, 4]
CASES = {
    "train": ["imagecas__a", "whs3d__b", "zenodo_hd__c", "imagecas__d"],
    "val": ["whs3d__e"],
    "test": ["imagecas__f"],
}
MISSING = {"whs3d__b": [2], "zenodo_hd__c": [1, 4], "imagecas__f": [3]}
EXCLUDE = {"imagecas": [4], "whs3d": [1, 3]}


def write(root: Path) -> list[tuple[str, str, int, np.ndarray]]:
    """Write the latents and the split file under ``root``; return ``(split, case, slot, array)`` in encoding order."""
    rng = np.random.default_rng(7)
    written = []
    for split, names in CASES.items():
        for name in names:
            (root / split / name).mkdir(parents=True)
            for slot in SLOTS:
                if slot in MISSING.get(name, []):
                    continue
                array = (rng.standard_normal((4, 6)) * (0.5 + slot) + slot).astype(np.float16)
                np.save(root / split / name / f"class_{slot:02d}.npy", array, allow_pickle=False)
                written.append((split, name, slot, array))
    (root / "split_v1.json").write_text(json.dumps(CASES))
    return written


def base_manifest(root: Path) -> dict:
    """The keys of a manifest that the statistics do not set."""
    return {"class_ids": SLOTS, "split_file": str(root / "split_v1.json"), "exclude_source_class_ids": None}
