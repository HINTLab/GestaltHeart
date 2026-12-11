"""The settings of the tokenizer data golden, shared by ``record_tokenizer_data.py`` and its test.

Each setting names the arguments of the reference dataset and of ``gestaltheart.tokenizer.data.PointDataset``.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ALL_SLOTS = list(range(1, 32))
# The query fractions of the paper's configuration, indexed by slot - 1.
NEAR = [0.5, 0.5, 0.5, 0.5, 0.5, 0.58, 0.5, 0.58, 0.5, 0.5, 0.5, 0.5, 0.7, 0.5, 0.5] + [0.58] * 16
VOLUME = [0.25, 0.25, 0.25, 0.25, 0.25, 0.18, 0.25, 0.18, 0.25, 0.25, 0.25, 0.25, 0.1, 0.25, 0.25] + [0.18] * 16
SIMULATED_SLOTS = [3, 4, 5, 6, 7, 8, 9, 10, 13, 15]

# name -> (split, reference arguments, rewrite arguments)
SETTINGS = {
    # Validation and test items as in training: few points, the paper's query fractions, shared points.
    **{
        f"{split}_queries": (
            split,
            {
                "class_ids": ALL_SLOTS,
                "points_per_part": 64,
                "query_points_per_part": 40,
                "uniform_size": 50,
                "class_near_ratio": NEAR,
                "class_vol_ratio": VOLUME,
            },
            {
                "slot_ids": ALL_SLOTS,
                "surface_count": 64,
                "query_count": 40,
                "shared_count": 50,
                "near_fraction": NEAR,
                "volume_fraction": VOLUME,
            },
        )
        for split in ("val", "test")
    },
    # The items that encoding reads (the latents of the paper): 16,384 surface points and three queries.
    **{
        f"{split}_encoding": (
            split,
            {"class_ids": ALL_SLOTS, "points_per_part": 16384, "query_points_per_part": 3, "uniform_size": 0},
            {"slot_ids": ALL_SLOTS, "surface_count": 16384, "query_count": 3, "shared_count": 0},
        )
        for split in ("val", "test")
    },
    # Training items with augmentation and the repetition of HD50, seeded for the test.
    "train_augmented": (
        "train",
        {
            "class_ids": ALL_SLOTS,
            "points_per_part": 32,
            "query_points_per_part": 24,
            "uniform_size": 20,
            "class_near_ratio": NEAR,
            "class_vol_ratio": VOLUME,
            "augment": True,
            "scale_range": (0.9, 1.1),
            "train_source_repeat": {"zenodo_hd": 4},
            "reproducible_train_rng": True,
        },
        {
            "slot_ids": ALL_SLOTS,
            "surface_count": 32,
            "query_count": 24,
            "shared_count": 20,
            "near_fraction": NEAR,
            "volume_fraction": VOLUME,
            "augment": True,
            "scale_range": (0.9, 1.1),
            "repeat": {"zenodo_hd": 4},
            "reproducible": True,
        },
    ),
    # The simulated-fragment tokenizer: ten slots, ImageCAS only, without its derived heart.
    "val_simulated_fragments": (
        "val",
        {
            "class_ids": SIMULATED_SLOTS,
            "points_per_part": 32,
            "query_points_per_part": 24,
            "uniform_size": 20,
            "class_near_ratio": [0.5, 0.5, 0.5, 0.58, 0.5, 0.58, 0.5, 0.5, 0.7, 0.5],
            "class_vol_ratio": [0.25, 0.25, 0.25, 0.18, 0.25, 0.18, 0.25, 0.25, 0.1, 0.25],
            "include_sources": ["imagecas"],
            "exclude_source_class_ids": {"imagecas": [14]},
        },
        {
            "slot_ids": SIMULATED_SLOTS,
            "surface_count": 32,
            "query_count": 24,
            "shared_count": 20,
            "near_fraction": [0.5, 0.5, 0.5, 0.58, 0.5, 0.58, 0.5, 0.5, 0.7, 0.5],
            "volume_fraction": [0.25, 0.25, 0.25, 0.18, 0.25, 0.18, 0.25, 0.25, 0.1, 0.25],
            "datasets": ["imagecas"],
            "excluded_slots": {"imagecas": [14]},
        },
    ),
}
TRAIN_DRAWS = 6  # items of the training setting: the first three, the last, a case of HD50 twice


def golden_cases() -> list[str]:
    return [entry["case"] for entry in json.loads((HERE / "cases.json").read_text())["cases"]]


def train_indices(case_names: list[str]) -> list[int]:
    hd50 = next(index for index, name in enumerate(case_names) if name.startswith("zenodo_hd__"))
    return [0, 1, 2, len(case_names) - 1, hd50, hd50]


ITEM_KEYS = {  # reference key -> rewrite key
    "surface_points": "points",
    "query_points": "queries",
    "target_sdf": "query_sdf",
    "query_type": "query_kind",
    "present_mask": "present",
    "class_ids": "slot_ids",
    "source_id": "dataset",
    "uniform_points": "shared_points",
    "uniform_sdf": "shared_sdf",
}
