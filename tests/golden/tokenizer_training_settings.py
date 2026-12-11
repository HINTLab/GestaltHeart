"""The settings of the tokenizer training golden, shared by ``record_tokenizer_training.py`` and its test.

A small tokenizer over six slots: 3 (RA), the three thin structures 6, 8 and 13, the parent 14 (heart) and one
HD50 structure, 17.  The loss settings are those of ``configs/tokenizer/tokenizer.yaml`` for these slots; the caps on
the hard and focus points are scaled to the few shared points, so that training draws random subsets and validation
takes evenly spaced ones.  The batches are spheres: every case has inside and outside points, surface, near and
volume queries, shared points, and some slots that it does not annotate (with garbage at their shared points).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import lightning.pytorch as pl
import torch

SLOTS = [3, 6, 8, 13, 14, 17]
TOKENIZER = {  # names of the reference
    "num_classes": len(SLOTS),
    "class_ids": SLOTS,
    "latents_per_part": 8,
    "dim": 16,
    "latent_dim": 8,
    "num_heads": 2,
    "dim_head": 8,
    "encoder_depth": 3,
    "processor_depth": 0,
    "decoder_depth": 2,
    "decoder_use_self_attn": False,
    "grad_checkpointing": True,
    "point_embed_hidden_dim": 12,
    "output_head_hidden_dim": 8,
    "use_per_class_output_heads": False,
    "encoder_adapter_class_ids": [6, 8, 13],
    "encoder_adapter_hidden_dim": 8,
    "small_decoder_adapter_class_ids": [6, 8, 13],
    "small_decoder_adapter_hidden_dim": 40,
    "decoder_adapter_per_block": False,
    "latent_cache_enabled": True,
    "cache_tokens": 4,
    "cache_dim": 6,
    "bottleneck_type": "normalized",
}
CONFIGS = {
    "paper": TOKENIZER,
    "cross_structure": {**TOKENIZER, "encoder_depth": 2, "processor_depth": 2, "processor_mask_absent": True},
}


def _per_slot(values_by_slot: dict[int, float]) -> list[float]:
    return [values_by_slot[slot] for slot in SLOTS]


# The arguments of the reference module: the paper's values (configs/tokenizer/tokenizer.yaml) for these slots.
MODULE = {
    "learning_rate": 3.0e-05,
    "weight_decay": 0.05,
    "warmup_epochs": 240,
    "max_epochs": 3600,
    "min_lr": 2.0e-06,
    "surface_weight": 1.0,
    "near_weight": 5.0,
    "volume_weight": 1.0,
    "inter_weight": 0.1,
    "uniform_weight": 1.0,
    "occ_weight": 0.05,
    "uniform_occ_weight": 0.02,
    "multiclass_ce_weight": 0.03,
    "occ_tau": 0.03,
    "occ_ignore_surface": True,
    "occ_ignore_band": 0.01,
    "occ_boundary_alpha": 1.5,
    "occ_boundary_delta": 0.05,
    "uniform_occ_tau": 0.03,
    "uniform_occ_ignore_band": 0.01,
    "uniform_occ_boundary_alpha": 1.0,
    "uniform_occ_boundary_delta": 0.05,
    "uniform_occ_class_ids": [6, 8, 13],
    "multiclass_ce_tau": 0.25,
    "multiclass_ce_ignore_surface": True,
    "multiclass_ce_ignore_band": 0.01,
    "multiclass_ce_max_points": 12,  # 2048 in the paper, for 8,192 shared points
    "uniform_focus_class_ids": [13],
    "uniform_focus_max_points": 6,  # 2048 in the paper
    "uniform_focus_ignore_band": 0.0,
    "uniform_focus_boundary_band": 0.04,
    "uniform_focus_focal_weight": 0.008,
    "uniform_focus_focal_tau": 0.03,
    "uniform_focus_focal_gamma": 2.0,
    "uniform_focus_focal_alpha": 0.7,
    "uniform_focus_tversky_weight": 0.015,
    "uniform_focus_tversky_tau": 0.03,
    "uniform_focus_tversky_alpha": 0.3,
    "uniform_focus_tversky_beta": 0.7,
    "uniform_inside_weight": 1.0,
    "uniform_boundary_alpha": 0.0,
    "uniform_boundary_delta": 0.05,
    "uniform_sign_mismatch_alpha": 1.0,
    "uniform_sign_mismatch_class_ids": [6, 8, 13],
    "boundary_focus_weight": 1.5,
    "boundary_focus_band": 0.05,
    "boundary_focus_class_ids": [13],
    "uniform_balance_inside_outside": False,
    "use_class_sdf_clamp": True,
    "class_sdf_clamp": _per_slot({3: 0.9, 6: 0.38, 8: 0.38, 13: 0.42, 14: 0.95, 17: 0.38}),
    "class_loss_weight": _per_slot({3: 1.0, 6: 2.5, 8: 2.5, 13: 5.0, 14: 0.5, 17: 1.0}),
    "class_asymmetric_alpha": _per_slot({3: 0.0, 6: 0.25, 8: 0.25, 13: 0.8, 14: 0.0, 17: 0.0}),
    "inter_class_ids": [3, 6, 8, 13, 17],
    "argmin_scope": "inter",
    "sdf_reduction": "phase4",
    "split_seed": 42,
    "kl_weight": 0.0,
}
# The 20 optimizer steps: two batches per epoch for ten epochs, a learning rate that moves the small model, two
# warm-up epochs (the first epoch runs at learning rate 0) and the cosine decay over the ten.
SCHEDULE = {"learning_rate": 1.0e-3, "warmup_epochs": 2, "max_epochs": 10, "min_lr": 1.0e-5}
STEPS = 20

# Reference argument of the training module -> argument of TokenizerModule.
MODULE_NAMES = {
    "learning_rate": "learning_rate",
    "weight_decay": "weight_decay",
    "warmup_epochs": "warmup_epochs",
    "max_epochs": "max_epochs",
    "min_lr": "min_lr",
    "surface_weight": "surface_weight",
    "near_weight": "near_weight",
    "volume_weight": "volume_weight",
    "class_sdf_clamp": "sdf_clamp",
    "class_loss_weight": "slot_weight",
    "class_asymmetric_alpha": "asymmetric_alpha",
    "occ_weight": "occupancy_weight",
    "occ_tau": "occupancy_tau",
    "occ_ignore_band": "occupancy_ignore_band",
    "occ_boundary_alpha": "occupancy_boundary_alpha",
    "occ_boundary_delta": "occupancy_boundary_delta",
    "inter_weight": "overlap_weight",
    "inter_class_ids": "structure_ids",
    "uniform_weight": "shared_weight",
    "uniform_sign_mismatch_alpha": "sign_mismatch_alpha",
    "uniform_sign_mismatch_class_ids": "sign_mismatch_slot_ids",
    "boundary_focus_weight": "boundary_weight",
    "boundary_focus_band": "boundary_band",
    "boundary_focus_class_ids": "boundary_slot_ids",
    "uniform_occ_weight": "shared_occupancy_weight",
    "uniform_occ_tau": "shared_occupancy_tau",
    "uniform_occ_ignore_band": "shared_occupancy_ignore_band",
    "uniform_occ_boundary_alpha": "shared_occupancy_boundary_alpha",
    "uniform_occ_boundary_delta": "shared_occupancy_boundary_delta",
    "uniform_occ_class_ids": "shared_occupancy_slot_ids",
    "multiclass_ce_weight": "ce_weight",
    "multiclass_ce_tau": "ce_tau",
    "multiclass_ce_ignore_band": "ce_ignore_band",
    "multiclass_ce_max_points": "max_hard_points",
    "uniform_focus_class_ids": "focus_slot_ids",
    "uniform_focus_max_points": "max_focus_points",
    "uniform_focus_boundary_band": "focus_boundary_band",
    "uniform_focus_focal_weight": "focal_weight",
    "uniform_focus_focal_tau": "focal_tau",
    "uniform_focus_focal_gamma": "focal_gamma",
    "uniform_focus_focal_alpha": "focal_alpha",
    "uniform_focus_tversky_weight": "tversky_weight",
    "uniform_focus_tversky_tau": "tversky_tau",
    "uniform_focus_tversky_alpha": "tversky_alpha",
    "uniform_focus_tversky_beta": "tversky_beta",
}
# Reference arguments without a counterpart, with the only value that the configurations of the paper give them.
# ``split_seed`` was only written into the checkpoint; ``uniform_boundary_delta`` is read only when
# ``uniform_boundary_alpha`` is positive.
REMOVED = {
    "occ_ignore_surface": True,
    "multiclass_ce_ignore_surface": True,
    "uniform_focus_ignore_band": 0.0,
    "uniform_inside_weight": 1.0,
    "uniform_boundary_alpha": 0.0,
    "uniform_boundary_delta": None,
    "uniform_balance_inside_outside": False,
    "use_class_sdf_clamp": True,
    "argmin_scope": "inter",
    "sdf_reduction": "phase4",
    "split_seed": None,
    "kl_weight": 0.0,
    "init_weights_from": None,
}
# Reference arguments that no configuration sets, with the default that the runs of the paper had.  ``argmin_scope``
# is the one whose default the paper did not run: every configuration sets "inter", now the only behaviour.
REMOVED_DEFAULTS = {
    "occ_ignore_surface": True,
    "multiclass_ce_ignore_surface": True,
    "uniform_focus_ignore_band": 0.0,
    "uniform_inside_weight": 1.0,
    "uniform_boundary_alpha": 0.0,
    "uniform_boundary_delta": 0.05,
    "uniform_balance_inside_outside": False,
    "uniform_balance_class_ids": None,
    "use_class_sdf_clamp": True,
    "argmin_scope": "all_present",
    "exclusive_iou_scope": None,
    "sdf_reduction": "phase4",
    "local_sdf_reduction": "presence_fraction",
    "split_seed": 42,
    "kl_weight": 0.0,
    "slot_dropout_prob": 0.0,
    "slot_dropout_max": 0,
    "slot_dropout_min_visible": 2,
    "latent_stats_enabled": True,
    "latent_stats_min_half_count": 5,
    "init_weights_from": None,
    "freeze_encode_stage2": False,
    "experiment_arm": "",
    "cache_migration": None,
    "record_source_hash": True,
}
# Data arguments: reference -> rewrite (gestaltheart.tokenizer.data.PointDataModule).  The paths (data_path,
# split_file) are compared apart.  The three augmentations are one switch; the split file makes val_ratio unused.
DATA_NAMES = {
    "class_ids": "slot_ids",
    "points_per_part": "surface_count",
    "query_points_per_part": "query_count",
    "uniform_size": "shared_count",
    "class_near_ratio": "near_fraction",
    "class_vol_ratio": "volume_fraction",
    "seed": "seed",
    "batch_size": "batch_size",
    "num_workers": "num_workers",
    "augment": "augment",
    "scale_range": "scale_range",
    "prefetch_factor": "prefetch_factor",
    "persistent_workers": "persistent_workers",
    "pin_memory": "pin_memory",
    "train_source_repeat": "repeat",
    "include_sources": "datasets",
    "exclude_source_class_ids": "excluded_slots",
}
DATA_REMOVED = {"aug_rotation": True, "aug_flip": True, "aug_scale": True, "preload_to_ram": False, "val_ratio": None}
DATA_PATHS = ("data_path", "split_file")
# Configuration files: reference -> the files of the rewrite, in the order of their --config.
CONFIG_FILES = {
    "configs/tokenizer/tokenizer.yaml": ("configs/tokenizer/tokenizer.yaml",),
    "configs/tokenizer/ablation_cross_structure_300ep.yaml": (
        "configs/tokenizer/tokenizer.yaml",
        "configs/tokenizer/ablation_cross_structure.yaml",
    ),
    "configs/tokenizer/ablation_per_structure_300ep.yaml": (
        "configs/tokenizer/tokenizer.yaml",
        "configs/tokenizer/ablation_per_structure.yaml",
    ),
    "simulated_fragments/configs/tokenizer_imagecas10.yaml": (
        "configs/tokenizer/tokenizer.yaml",
        "configs/tokenizer/simulated_fragments.yaml",
    ),
}
# Logged by the reference only: the KL term (0 with the normalized bottleneck), the slots hidden by slot dropout (none)
# and the diagnostics of the latents per dataset.
REMOVED_METRICS = ("kl", "slot_dropout_classes")
REMOVED_METRIC_PREFIX = "xsrc_"


def module_arguments(reference: dict[str, Any]) -> dict[str, Any]:
    """The arguments of ``TokenizerModule`` for the arguments of the reference module (without ``tokenizer``)."""
    unknown = sorted(set(reference) - set(MODULE_NAMES) - set(REMOVED))
    if unknown:
        raise ValueError(f"reference arguments without a translation: {unknown}")
    for name, value in REMOVED.items():
        if value is not None and name in reference and reference[name] != value:
            raise ValueError(f"{name}={reference[name]!r}: the rewrite supports only {value!r}")
    return {MODULE_NAMES[name]: value for name, value in reference.items() if name in MODULE_NAMES}


# Batch keys: reference -> rewrite (as tests/golden/tokenizer_data_settings.ITEM_KEYS).
BATCH_KEYS = {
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
SURFACE_POINTS, QUERIES_PER_KIND, SHARED_POINTS = 24, 6, 96
# name -> (seed, dataset index of each case, slots that each case annotates)
BATCHES = {
    "train_0": (11, [0, 2, 3], [[3, 6, 8, 13, 14], [6, 8, 14], [3, 13, 17]]),
    "train_1": (12, [1, 0, 3], [[3, 8, 13, 14], [3, 6, 8, 13, 14], [6, 13, 17]]),
    "val_0": (21, [0, 1], [[3, 6, 8, 13, 14], [3, 13, 14]]),
    "val_1": (22, [2, 3, 0], [[6, 8, 14], [3, 13, 17], [3, 6, 8, 13, 14, 17]]),
}
TRAIN_BATCHES, VAL_BATCHES = ("train_0", "train_1"), ("val_0", "val_1")


def batch(name: str) -> dict[str, Any]:
    """A batch with the keys of the reference: one sphere per case and slot, in normalized coordinates."""
    seed, datasets, annotated = BATCHES[name]
    generator = torch.Generator().manual_seed(seed)
    cases, slots = len(datasets), len(SLOTS)
    centres = torch.rand(cases, slots, 3, generator=generator) * 0.5 - 0.25
    radii = torch.rand(cases, slots, generator=generator) * 0.25 + 0.3
    present = torch.tensor([[slot in case for slot in SLOTS] for case in annotated])

    def on_sphere(count: int) -> torch.Tensor:
        directions = torch.randn(cases, slots, count, 3, generator=generator)
        directions = directions / directions.norm(dim=-1, keepdim=True)
        return centres[:, :, None] + radii[:, :, None, None] * directions

    def distance(points: torch.Tensor) -> torch.Tensor:  # points [B, S, n, 3] -> [B, S, n]
        return (points - centres[:, :, None]).norm(dim=-1) - radii[:, :, None]

    surface = on_sphere(SURFACE_POINTS)
    near = on_sphere(QUERIES_PER_KIND) + torch.randn(cases, slots, QUERIES_PER_KIND, 3, generator=generator) * 0.04
    volume = torch.rand(cases, slots, QUERIES_PER_KIND, 3, generator=generator) * 1.2 - 0.6
    queries = torch.cat((on_sphere(QUERIES_PER_KIND), near, volume), dim=2)
    sdf = torch.cat((torch.zeros(cases, slots, QUERIES_PER_KIND), distance(near), distance(volume)), dim=2)
    kind = torch.cat([torch.full((cases, slots, QUERIES_PER_KIND), value) for value in (2, 1, 0)], dim=2)
    shared = torch.rand(cases, SHARED_POINTS, 3, generator=generator) * 1.2 - 0.6
    shared_sdf = distance(shared[:, None].expand(-1, slots, -1, -1)).permute(0, 2, 1).contiguous()
    garbage = torch.rand(cases, SHARED_POINTS, slots, generator=generator) - 0.5
    shared_sdf = torch.where(present[:, None, :], shared_sdf, garbage)
    keep = present[:, :, None]
    return {
        "surface_points": (surface * keep[..., None]).float(),
        "query_points": (queries * keep[..., None]).float(),
        "target_sdf": (sdf * keep).float(),
        "query_type": (kind * keep).long(),
        "present_mask": present,
        "class_ids": torch.tensor(SLOTS),
        "case_names": [f"case_{name}_{index}" for index in range(cases)],
        "source_id": torch.tensor(datasets),
        "uniform_points": shared.float(),
        "uniform_sdf": shared_sdf.float(),
    }


def reference_batch(batch: dict[str, Any]) -> dict[str, Any]:
    return batch


def rewrite_batch(reference: dict[str, Any]) -> dict[str, Any]:
    """The same batch with the keys of ``gestaltheart.tokenizer.data.collate``."""
    return {BATCH_KEYS.get(key, key): value for key, value in reference.items()}


class FixedBatches(torch.utils.data.Dataset):
    """A dataset whose items are whole batches (load with ``batch_size=None``)."""

    def __init__(self, batches: list[dict[str, Any]]) -> None:
        self.batches = batches

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.batches[index]


def loader(names: tuple[str, ...], convert: Callable[[dict], dict]) -> torch.utils.data.DataLoader:
    """The batches ``names``, in this order, with the keys given by ``convert``."""
    batches = [convert(batch(name)) for name in names]
    return torch.utils.data.DataLoader(FixedBatches(batches), batch_size=None, shuffle=False)


def capture_logs(module: pl.LightningModule) -> dict[str, torch.Tensor]:
    """Replace ``module.log`` (to call a step outside a Trainer) by a recorder; returns the dict that it fills."""
    logged: dict[str, torch.Tensor] = {}

    def log(name: str, value: Any, **kwargs: Any) -> None:
        logged[name] = torch.as_tensor(value).detach().clone()

    module.log = log
    return logged


class Record(pl.Callback):
    """The learning rates at the start of each step (the schedule steps after the last batch of an epoch, before
    ``on_train_batch_end``) and the loss of each step."""

    def __init__(self) -> None:
        self.losses: list[torch.Tensor] = []
        self.rates: list[list[float]] = []

    def on_train_batch_start(self, trainer: pl.Trainer, module: pl.LightningModule, batch: Any, index: int) -> None:
        self.rates.append([group["lr"] for group in trainer.optimizers[0].param_groups])

    def on_train_batch_end(
        self, trainer: pl.Trainer, module: pl.LightningModule, outputs: Any, batch: Any, index: int
    ) -> None:
        self.losses.append(outputs["loss"].detach().clone())


def trainer(root: str, callbacks: list[pl.Callback] | None = None, *, validation: bool = False) -> pl.Trainer:
    """The Trainer of the 20 steps (CPU, float32, clipping at 50, no validation), or of a validation pass."""
    return pl.Trainer(
        accelerator="cpu",
        devices=1,
        precision="32-true",
        gradient_clip_val=50.0,
        max_steps=STEPS,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=None if validation else 0,
        default_root_dir=root,
        callbacks=callbacks,
    )
