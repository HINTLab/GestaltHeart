"""A synthetic workspace for the golden of training (``record_generative_training.py``): latents of the 31 slots on
disk, the same latents without the derived parents, a visibility design, and the configurations of a few short runs,
in the format of the reference and here.

38 cases of the four datasets (26 training, 12 validation), ``[4, 3]`` float16 latents of the slots each dataset
annotates, a few slots missing.  The model is small (width 16) and the runs last two or three epochs on a CPU.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SLOTS = {  # dataset key -> slot ids of its cases (with the derived parents)
    "imagecas": (3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15),
    "whs3d": (3, 4, 5, 7, 9, 10, 11, 12, 14, 15),
    "totalseg": (1, 2, 6, 8, 14, 15),
    "zenodo_hd": (4, 9, 10) + tuple(range(16, 32)),
}
CASES = {"train": {"imagecas": 10, "whs3d": 6, "totalseg": 6, "zenodo_hd": 4}, "val": dict.fromkeys(SLOTS, 3)}
MISSING = {"imagecas__c01": (8,), "imagecas__c04": (13,), "totalseg__c02": (1,), "whs3d__c04": (11,)}
DERIVED_PARENTS = {"imagecas": [14], "whs3d": [14, 15]}  # left out of the latents without derived parents
TOKENS, CHANNELS = 4, 3

MODEL_REFERENCE = {
    "num_parts": 31,
    "tokens_per_part": TOKENS,
    "channels": CHANNELS,
    "model_dim": 16,
    "heads": 2,
    "dim_head": 8,
    "mlp_ratio": 2,
    "within_depth": 1,
    "summary_tokens": 2,
    "global_depth": 1,
    "decoder_depth": 1,
    "dropout": 0.0,
    "sigma_data": 1.0,
    "condition_sigma_scale": 0.0,
    "isolate_inactive": True,
}
MODEL = {
    "dim": 16,
    "heads": 2,
    "dim_head": 8,
    "mlp_ratio": 2,
    "within_depth": 1,
    "summary_tokens": 2,
    "global_depth": 1,
    "decoder_depth": 1,
    "isolate_inactive": True,
}
NOISE_REFERENCE = {
    "P_mean": -1.2,
    "P_std": 1.2,
    "high_sigma_probability": 0.2,
    "high_sigma_P_mean": 0.5,
    "high_sigma_P_std": 1.0,
    "sigma_data_tolerance": 0.25,
    "condition_policy": "all_remaining",
    "min_conditions": 0,
    "max_conditions": None,
}
TRAINER_REFERENCE = {
    "max_epochs": 3,
    "batch_size": 4,
    "lr": 1.0e-3,
    "weight_decay": 0.0,
    "grad_clip": 1.0,
    "ema_decay": 0.9,
    "precision": "32-true",
    "devices": 1,
}
TRAINER = {
    key: TRAINER_REFERENCE[key] for key in ("max_epochs", "batch_size", "lr", "weight_decay", "grad_clip", "ema_decay")
}
GATE_REFERENCE = {"every_n_epochs": 1, "num_steps": 4, "max_cases": 6, "cases_per_source": 1, "seed": 1234}
SELECTION = {"every_n_epochs": 1, "num_steps": 4, "max_cases": 6, "cases_per_dataset": 1, "seed": 1234}
VARLEN = {
    "mask_policy": {"varlen_joint": 0.8, "coarse_to_fine": 0.2},
    "p_keep": 0.75,
    "pi_single": 0.25,
    "pi_joint": 0.5,
}
EXAMPLES = {"mixture": {"varlen_joint": 0.8, "coarse_to_fine": 0.2}, "p_keep": 0.75, "pi_single": 0.25, "pi_joint": 0.5}

# name -> (reference configuration, configuration here); the runs named in NO_PARENTS train on the latents without
# derived parents
RUNS = {
    "gestaltheart": (
        {"loss": {**NOISE_REFERENCE, **VARLEN}, "cache": {"train_source_repeat": {"zenodo_hd": 2}}},
        {"loss": {"objective": "diffusion"}, "examples": EXAMPLES, "data": {"repeat": {"zenodo_hd": 2}}},
    ),
    "regression": (
        {"loss": {**NOISE_REFERENCE, **VARLEN, "objective": "target_mse"}, "trainer": {"max_epochs": 2}},
        {"loss": {"objective": "regression"}, "examples": EXAMPLES, "trainer": {**TRAINER, "max_epochs": 2}},
    ),
    "holdout_chambers_single_target": (
        {
            "loss": {**NOISE_REFERENCE, "mask_policy": {"single": 0.8, "coarse_to_fine": 0.2}},
            "cache": {"source_holdout": "MM_G6"},
            "generation_gate": {**GATE_REFERENCE, "cases_per_source": None, "target_class_ids": [3, 4, 5, 7, 9, 10]},
            "trainer": {"max_epochs": 2},
        },
        {
            "loss": {"objective": "diffusion"},
            "examples": {"mixture": {"single": 0.8, "coarse_to_fine": 0.2}},
            "data": {"holdout": "chambers"},
            "selection": {**SELECTION, "cases_per_dataset": None, "target_slots": [3, 4, 5, 7, 9, 10]},
            "trainer": {**TRAINER, "max_epochs": 2},
        },
    ),
    "holdout_chambers_no_derived_parents": (
        {
            "loss": {**NOISE_REFERENCE, **VARLEN, "mask_policy": {"varlen_joint": 1.0}},
            "cache": {"source_holdout": "MM_G6"},
            "generation_gate": {**GATE_REFERENCE, "cases_per_source": None, "target_class_ids": [3, 4, 5, 7, 9, 10]},
            "trainer": {"max_epochs": 2},
        },
        {
            "loss": {"objective": "diffusion"},
            "examples": {**EXAMPLES, "mixture": {"varlen_joint": 1.0}, "parent_rules": False},
            "data": {"holdout": "chambers"},
            "selection": {**SELECTION, "cases_per_dataset": None, "target_slots": [3, 4, 5, 7, 9, 10]},
            "trainer": {**TRAINER, "max_epochs": 2},
        },
    ),
    "missing_as_background": (
        {"loss": {**NOISE_REFERENCE, **VARLEN, "unavailable_as_background": True}, "trainer": {"max_epochs": 2}},
        {
            "loss": {"objective": "diffusion", "missing_as_background": True},
            "examples": EXAMPLES,
            "trainer": {**TRAINER, "max_epochs": 2},
        },
    ),
    "cooccurrence_one_slot_cases": (
        {
            "loss": {**NOISE_REFERENCE, **VARLEN, "min_available": 1},
            "cache": {"min_available": 1, "case_visibility": "<visibility>"},
            "generation_gate": {"every_n_epochs": 0},
            "trainer": {"max_epochs": 2},
        },
        {
            "loss": {"objective": "diffusion"},
            "examples": EXAMPLES,
            "data": {"min_observed": 1, "visibility": "<visibility>"},
            "selection": {"every_n_epochs": 0},
            "trainer": {**TRAINER, "max_epochs": 2},
        },
    ),
}
NO_PARENTS = ("holdout_chambers_no_derived_parents",)
VISIBILITY = {  # imagecas cases: some with one slot, some without the bridge
    "experiment": "cooccurrence_synthetic",
    "groups": {"A": [4, 9, 10]},
    "train": {f"imagecas__c{i:02d}": ([13] if i % 3 == 0 else [4, 6, 9, 10, 15]) for i in range(10) if i != 1},
    "val": {f"imagecas__v{i:02d}": [3, 4, 5, 7, 9, 10] for i in range(3)},
}


def case_names(split: str) -> list[tuple[str, str]]:
    prefix = "c" if split == "train" else "v"
    return [(key, f"{key}__{prefix}{i:02d}") for key, count in CASES[split].items() for i in range(count)]


def write(root: Path) -> dict[str, Path]:
    """Write the latents, the same latents without the derived parents (as the encoder writes them with
    ``exclude_source_class_ids``) and the visibility design under ``root``; return their paths."""
    rng = np.random.default_rng(20261206)
    latents, without = root / "latents", root / "latents_no_parents"
    values, kept = [], []
    for split in ("train", "val"):
        for key, name in case_names(split):
            (latents / split / name).mkdir(parents=True)
            (without / split / name).mkdir(parents=True)
            for slot in SLOTS[key]:
                if slot in MISSING.get(name, ()):
                    continue
                array = (rng.standard_normal((TOKENS, CHANNELS)) * 0.07 + 0.01 * slot).astype(np.float16)
                np.save(latents / split / name / f"class_{slot:02d}.npy", array, allow_pickle=False)
                values.append(array.astype(np.float64))
                if slot not in DERIVED_PARENTS.get(key, ()):
                    np.save(without / split / name / f"class_{slot:02d}.npy", array, allow_pickle=False)
                    kept.append(array.astype(np.float64))
    manifest = {
        "cache_schema_version": 1,
        "stage1_checkpoint_sha256": "0" * 64,
        "stage1_source_sha256": "0" * 64,
        "class_ids": list(range(1, 32)),
        "tokens_per_part": TOKENS,
        "channels": CHANNELS,
        "stage2_source": "latent_cache_per_part",
        "processor_depth": 0,
        "latent_std": float(np.concatenate([v.ravel() for v in values]).std()),
        "split_case_counts": {split: len(case_names(split)) for split in ("train", "val")},
        "exclude_source_class_ids": None,
    }
    (latents / "manifest.json").write_text(json.dumps(manifest))
    manifest = {
        **manifest,
        "latent_std": float(np.concatenate([v.ravel() for v in kept]).std()),
        "exclude_source_class_ids": DERIVED_PARENTS,
    }
    (without / "manifest.json").write_text(json.dumps(manifest))
    visibility = root / "visibility.json"
    visibility.write_text(json.dumps(VISIBILITY))
    return {"latents": latents, "latents_no_parents": without, "visibility": visibility}


def latents_of(name: str, paths: dict[str, Path]) -> Path:
    """The latents a run trains on."""
    return paths["latents_no_parents"] if name in NO_PARENTS else paths["latents"]


def reference_config(name: str, paths: dict[str, Path]) -> dict:
    """The configuration of a run in the format of the reference."""
    special = RUNS[name][0]
    cache = {"latent_cache_root": str(latents_of(name, paths)), "min_available": 2, **special.get("cache", {})}
    if cache.get("case_visibility") == "<visibility>":
        cache["case_visibility"] = str(paths["visibility"])
    return {
        "seed": 42,
        "route": "conditional_single_target",
        "wandb": {"enabled": False, "name": name},
        "cache": cache,
        "model": MODEL_REFERENCE,
        "loss": special["loss"],
        "generation_gate": special.get("generation_gate", GATE_REFERENCE),
        "trainer": {**TRAINER_REFERENCE, **special.get("trainer", {})},
    }


def config(name: str, paths: dict[str, Path]) -> dict:
    """The configuration of a run here."""
    special = RUNS[name][1]
    data = dict(special.get("data", {}))
    if data.get("visibility") == "<visibility>":
        data["visibility"] = str(paths["visibility"])
    return {
        "seed": 42,
        "model": MODEL,
        "examples": special["examples"],
        "loss": special["loss"],
        "data": data,
        "selection": special.get("selection", SELECTION),
        "trainer": special.get("trainer", TRAINER),
    }


def summary(run: Path) -> dict:
    """What the golden compares of a run: the metrics of every epoch but the time, the files, and of last.pt the
    epoch, the records, the weights, the EMA weights and the optimizer state as digests, and the provenance."""
    import torch

    from tests.golden import golden

    rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
    for row in rows:
        row.pop("seconds")
    state = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
    digests = {
        f"{part}/{key}": golden.digest(value.numpy())["sha256"]
        for part in ("model", "ema")
        for key, value in state[part].items()
    }
    for index, values in state["optimizer"]["state"].items():
        for key, value in values.items():
            digests[f"optimizer/{index}/{key}"] = golden.digest(value.numpy())["sha256"]
    provenance = state["provenance"]
    keys = (
        "train_cases",
        "train_items_per_epoch",
        "train_source_repeat",
        "val_cases",
        "dropped_train_cases",
        "source_class_sets",
        "source_overlaps",
        "source_holdout",
        "sigma_data_used",
        "cache_latent_std",
    )
    return {
        "metrics": rows,
        "files": sorted(p.name for p in run.iterdir() if p.suffix == ".pt"),
        "epoch": state["epoch"],
        "records": {key: state[key] for key in ("best_val", "best_gen", "best_rho")},
        "weights": digests,
        "provenance": json.loads(json.dumps({key: provenance[key] for key in keys})),
        "optimizer_groups": json.loads(json.dumps(state["optimizer"]["param_groups"])),
    }
