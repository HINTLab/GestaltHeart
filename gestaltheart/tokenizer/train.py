"""Training of the tokenizer (Stage 1): the Lightning module, its learning-rate schedule and its command.

    python -m gestaltheart.tokenizer.train fit --config configs/tokenizer/tokenizer.yaml

The configuration has three sections: ``trainer`` (Lightning), ``model`` (the arguments of ``TokenizerModule``, with
those of ``Tokenizer`` under ``tokenizer``) and ``data`` (``gestaltheart.tokenizer.data.PointDataModule``).  A variant
is a second ``--config`` that lists its differences; any key can be overridden on the command line.  ``--ckpt_path``
resumes a run; Lightning then takes the module arguments from the checkpoint.

The loss of a batch is the signed-distance L1 at the query points of each slot, plus weighted terms at those points
and at the points shared by the slots of a case (``gestaltheart.tokenizer.losses``).  Training and validation log
every term and the IoU of the occupancy (negative signed distance) at the shared points: per batch, and pooled over
the epoch per slot and per dataset.  These IoUs are agreement rates at sampled points, not voxel IoUs.  Three of them
select checkpoints in the configurations: ``val/exclusive_iou``, ``val/iou_small_mean`` (the paper's checkpoint)
and ``val/iou_hd50_mean_epoch``.
"""

from __future__ import annotations

import inspect
import math
import os
from collections.abc import Mapping, Sequence
from typing import Any

import lightning.pytorch as pl
import torch
from lightning.pytorch.cli import LightningCLI
from torch import Tensor
from torch.optim.lr_scheduler import LRScheduler

from gestaltheart.structures import HD50_ONLY_STRUCTURE_IDS, NAMES
from gestaltheart.tokenizer.data import DATASET_KEYS, PointDataModule
from gestaltheart.tokenizer.losses import (
    cross_entropy_loss,
    focus_losses,
    hard_subset,
    local_occupancy_loss,
    local_sdf_loss,
    overlap_loss,
    query_weights,
    shared_occupancy_loss,
    shared_sdf_loss,
)
from gestaltheart.tokenizer.model import Tokenizer, TokenizerOutput
from gestaltheart.tokenizer.weights import CONFIG_KEY

# The pulmonary veins, the appendage and the coronary arteries.  The mean of their IoU selects the checkpoint of the
# paper.  (The point sampler calls a different set "small".)
SMALL_SLOT_IDS = (6, 8, 13)
# Terms at the shared points, by their names in the logs.
SHARED_TERMS = (
    "inter",
    "uniform_sdf",
    "uniform_occ",
    "uniform_ce",
    "uniform_focus_focal",
    "uniform_focus_tversky",
    "uniform_focus_points",
)


class CosineWarmupScheduler(LRScheduler):
    """Linear warm-up over ``warmup_epochs`` from 0, then cosine decay to ``min_lr`` at ``max_epochs``; per epoch."""

    def __init__(self, optimizer, warmup_epochs: int, max_epochs: int, min_lr: float = 1e-6) -> None:
        self.warmup_epochs = max(int(warmup_epochs), 0)
        self.max_epochs = max(int(max_epochs), 1)
        self.min_lr = float(min_lr)
        super().__init__(optimizer)

    def get_lr(self) -> list[float]:
        if self.last_epoch < self.warmup_epochs:
            alpha = self.last_epoch / max(self.warmup_epochs, 1)
            return [base_lr * alpha for base_lr in self.base_lrs]
        progress = (self.last_epoch - self.warmup_epochs) / max(self.max_epochs - self.warmup_epochs, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [self.min_lr + (base_lr - self.min_lr) * cosine for base_lr in self.base_lrs]


def metric_name(slot: int) -> str:
    """The name of a slot in the logged metrics: its name for slots 1 to 15, ``class_<id>`` after."""
    return NAMES[int(slot)] if 1 <= int(slot) <= 15 else f"class_{int(slot)}"


def occupancy_iou(prediction: Tensor, target: Tensor, present: Tensor) -> Tensor:
    """Mean over the slots annotated in the batch of the occupancy IoU at the shared points ``[B, U, S]``."""
    if (
        prediction.shape != target.shape
        or prediction.ndim != 3
        or present.shape
        != (
            prediction.shape[0],
            prediction.shape[2],
        )
    ):
        raise ValueError("prediction and target must be [B, U, S] and present [B, S]")
    predicted, expected = prediction.float() < 0.0, target.float() < 0.0
    values = []
    for position in range(prediction.shape[-1]):
        valid = present[:, position].unsqueeze(1).expand_as(predicted[..., position])
        intersection = (predicted[..., position] & expected[..., position] & valid).sum()
        union = ((predicted[..., position] | expected[..., position]) & valid).sum()
        value = (intersection + 1e-6) / (union + 1e-6)
        values.append(torch.where(present[:, position].any(), value, value * 0.0))
    if not values:
        return prediction.sum() * 0.0
    active = present.any(dim=0).to(prediction.dtype)
    return (torch.stack(values) * active).sum() / active.sum().clamp_min(1.0)


def exclusive_iou(
    prediction: Tensor, target: Tensor, present: Tensor, positions: Sequence[int] | None = None
) -> Tensor:
    """Mean IoU of the labels by smallest signed distance (background where none is negative) at the shared points.

    Only the annotated slots of each case compete, and only those of ``positions`` (all when ``None``); the mean runs
    over the slots that occur in the labels.
    """
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError("prediction and target must be [B, U, S]")
    if positions is not None:
        keep = torch.as_tensor(list(positions), dtype=torch.long, device=prediction.device)
        prediction, target = prediction.index_select(-1, keep), target.index_select(-1, keep)
        present = present.index_select(-1, keep)
    valid = present.unsqueeze(1).expand_as(prediction)
    prediction = prediction.float().masked_fill(~valid, float("inf"))
    target = target.float().masked_fill(~valid, float("inf"))
    predicted_min, predicted_index = prediction.min(dim=-1)
    target_min, target_index = target.min(dim=-1)
    slots = prediction.shape[-1]
    predicted = torch.where(predicted_min < 0.0, predicted_index, torch.full_like(predicted_index, slots))
    expected = torch.where(target_min < 0.0, target_index, torch.full_like(target_index, slots))
    values, active = [], []
    for position in range(slots):
        valid_slot = present[:, position].unsqueeze(1).expand_as(predicted)
        is_predicted, is_expected = (predicted == position) & valid_slot, (expected == position) & valid_slot
        union = (is_predicted | is_expected).sum()
        values.append((is_predicted & is_expected).sum().float() / union.clamp_min(1).float())
        active.append(union > 0)
    if not values:
        return prediction.sum() * 0.0
    values_t = torch.stack(values)
    active_t = torch.stack(active).to(values_t.dtype)
    return (values_t * active_t).sum() / active_t.sum().clamp_min(1.0)


def slot_ious(prediction: Tensor, target: Tensor, present: Tensor, slot_ids: Sequence[int]) -> dict[str, Tensor]:
    """The occupancy IoU of each slot in the batch, by ``metric_name`` (0 for a slot that no case annotates)."""
    predicted, expected = prediction.float() < 0.0, target.float() < 0.0
    values = {}
    for position, slot in enumerate(slot_ids):
        valid = present[:, position].unsqueeze(1).expand_as(predicted[:, :, position])
        intersection = (predicted[:, :, position] & expected[:, :, position] & valid).sum()
        union = ((predicted[:, :, position] | expected[:, :, position]) & valid).sum()
        value = (intersection + 1e-6) / (union + 1e-6)
        values[metric_name(slot)] = torch.where(present[:, position].any(), value, value * 0.0)
    return values


def iou_groups(ious: Mapping[str, Tensor], slot_ids: Sequence[int], device: torch.device) -> tuple[Tensor, Tensor]:
    """Mean IoU of the slots of ``SMALL_SLOT_IDS``, and of the other slots among 1 to 13."""
    if not ious:
        zero = torch.zeros((), device=device, dtype=torch.float32)
        return zero, zero
    slot_ids = tuple(int(slot) for slot in slot_ids)
    small = [metric_name(slot) for slot in SMALL_SLOT_IDS if slot in slot_ids and metric_name(slot) in ious]
    large = [
        metric_name(slot)
        for slot in slot_ids
        if slot <= 13 and slot not in SMALL_SLOT_IDS and metric_name(slot) in ious
    ]
    zero = next(iter(ious.values())).sum() * 0.0
    small_mean = torch.stack([ious[name] for name in small]).mean() if small else zero
    large_mean = torch.stack([ious[name] for name in large]).mean() if large else zero
    return small_mean, large_mean


def _tokenizer_arguments(config: Mapping[str, Any]) -> dict[str, Any]:
    """``config`` completed with the defaults of ``Tokenizer``, so that a checkpoint does not depend on them."""
    parameters = inspect.signature(Tokenizer.__init__).parameters
    unknown = sorted(set(config) - set(parameters))
    if unknown:
        raise ValueError(f"unknown arguments of Tokenizer: {unknown}")
    defaults = {
        name: parameter.default
        for name, parameter in parameters.items()
        if name != "self" and parameter.default is not inspect.Parameter.empty
    }
    return {**defaults, **dict(config)}


class TokenizerModule(pl.LightningModule):
    """Trains ``Tokenizer`` by signed-distance reconstruction of the slots that each case annotates.

    ``tokenizer`` holds the arguments of ``Tokenizer``.  Options that name slots (``*_slot_ids``, ``structure_ids``)
    take slot ids; per-slot lists (``sdf_clamp``, ``slot_weight``, ``asymmetric_alpha``) follow the order of the
    tokenizer's slots.  The configuration files set the values of the paper.

    Terms (``gestaltheart.tokenizer.losses``), by their weights:

    * 1: the signed-distance L1 at the query points, by kind (``surface_weight``, ``near_weight``,
      ``volume_weight``) and slot (``slot_weight``), clamped (``sdf_clamp``), more where the prediction misses the
      inside (``asymmetric_alpha``);
    * ``occupancy_weight``: occupancy cross-entropy at the query points (``occupancy_*``);
    * ``overlap_weight``: points inside two of the ``structure_ids`` (default: the first 13 slots), which leave out
      the parents.  The labels of the cross-entropy, of the hard subsets and of the exclusive IoU are also taken among
      the ``structure_ids``;
    * ``shared_weight``: the signed-distance L1 at the shared points, times ``1 + sign_mismatch_alpha`` where a
      ``sign_mismatch_slot_ids`` slot misses the inside and times ``boundary_weight`` near the surface of a
      ``boundary_slot_ids`` slot;
    * ``shared_occupancy_weight`` (``shared_occupancy_*``) and ``ce_weight`` (``ce_*``): occupancy and multi-class
      cross-entropy at up to ``max_hard_points`` hard shared points per case, chosen with the
      ``sign_mismatch_slot_ids`` first and with the boundary band ``shared_occupancy_boundary_delta``;
    * ``focal_weight``, ``tversky_weight``: focal and Tversky terms of the ``focus_slot_ids``, at up to
      ``max_focus_points`` points per case.
    """

    def __init__(
        self,
        tokenizer: dict[str, Any],
        *,
        learning_rate: float = 3e-5,
        weight_decay: float = 0.05,
        warmup_epochs: int = 240,
        max_epochs: int = 3600,
        min_lr: float = 2e-6,
        surface_weight: float = 1.0,
        near_weight: float = 5.0,
        volume_weight: float = 1.0,
        sdf_clamp: Sequence[float] | None = None,
        slot_weight: Sequence[float] | None = None,
        asymmetric_alpha: Sequence[float] | None = None,
        occupancy_weight: float = 0.05,
        occupancy_tau: float = 0.03,
        occupancy_ignore_band: float = 0.01,
        occupancy_boundary_alpha: float = 1.5,
        occupancy_boundary_delta: float = 0.05,
        overlap_weight: float = 0.1,
        structure_ids: Sequence[int] | None = None,
        shared_weight: float = 1.0,
        sign_mismatch_alpha: float = 0.0,
        sign_mismatch_slot_ids: Sequence[int] | None = None,
        boundary_weight: float = 0.0,
        boundary_band: float = 0.05,
        boundary_slot_ids: Sequence[int] | None = None,
        shared_occupancy_weight: float = 0.02,
        shared_occupancy_tau: float = 0.03,
        shared_occupancy_ignore_band: float = 0.01,
        shared_occupancy_boundary_alpha: float = 1.0,
        shared_occupancy_boundary_delta: float = 0.05,
        shared_occupancy_slot_ids: Sequence[int] | None = None,
        ce_weight: float = 0.03,
        ce_tau: float = 0.25,
        ce_ignore_band: float = 0.01,
        max_hard_points: int = 2048,
        focus_slot_ids: Sequence[int] | None = None,
        max_focus_points: int = 2048,
        focus_boundary_band: float = 0.04,
        focal_weight: float = 0.0,
        focal_tau: float = 0.03,
        focal_gamma: float = 2.0,
        focal_alpha: float = 0.70,
        tversky_weight: float = 0.0,
        tversky_tau: float = 0.03,
        tversky_alpha: float = 0.30,
        tversky_beta: float = 0.70,
    ) -> None:
        super().__init__()
        self.tokenizer_config = _tokenizer_arguments(tokenizer)
        self.tokenizer = Tokenizer(**self.tokenizer_config)
        slots = self.tokenizer.num_slots
        self.learning_rate, self.weight_decay = float(learning_rate), float(weight_decay)
        self.warmup_epochs, self.max_epochs, self.min_lr = int(warmup_epochs), int(max_epochs), float(min_lr)
        self.surface_weight, self.near_weight = float(surface_weight), float(near_weight)
        self.volume_weight = float(volume_weight)
        self.sdf_clamp = self._per_slot(sdf_clamp, slots, 1.0)
        self.slot_weight = self._per_slot(slot_weight, slots, 1.0)
        self.asymmetric_alpha = self._per_slot(asymmetric_alpha, slots, 0.0)
        self.occupancy_weight, self.occupancy_tau = float(occupancy_weight), float(occupancy_tau)
        self.occupancy_ignore_band = float(occupancy_ignore_band)
        self.occupancy_boundary_alpha = float(occupancy_boundary_alpha)
        self.occupancy_boundary_delta = float(occupancy_boundary_delta)
        self.overlap_weight = float(overlap_weight)
        # The parents (heart 14, aorta 15) contain their parts: with them, the smallest signed distance would label
        # every point of a part with its parent.
        default_structures = self.tokenizer.slot_ids[: min(13, slots)]
        self.structure_positions = self._positions(default_structures if structure_ids is None else structure_ids)
        self.shared_weight, self.sign_mismatch_alpha = float(shared_weight), float(sign_mismatch_alpha)
        self.sign_mismatch_positions = self._positions(sign_mismatch_slot_ids)
        self.boundary_weight, self.boundary_band = float(boundary_weight), float(boundary_band)
        self.boundary_positions = self._positions(boundary_slot_ids)
        self.shared_occupancy_weight = float(shared_occupancy_weight)
        self.shared_occupancy_tau = float(shared_occupancy_tau)
        self.shared_occupancy_ignore_band = float(shared_occupancy_ignore_band)
        self.shared_occupancy_boundary_alpha = float(shared_occupancy_boundary_alpha)
        self.shared_occupancy_boundary_delta = float(shared_occupancy_boundary_delta)
        self.shared_occupancy_positions = self._positions(shared_occupancy_slot_ids)
        self.ce_weight, self.ce_tau, self.ce_ignore_band = float(ce_weight), float(ce_tau), float(ce_ignore_band)
        self.max_hard_points = int(max_hard_points)
        self.focus_positions = self._positions(focus_slot_ids)
        self.max_focus_points, self.focus_boundary_band = int(max_focus_points), float(focus_boundary_band)
        self.focal_weight, self.focal_tau = float(focal_weight), float(focal_tau)
        self.focal_gamma, self.focal_alpha = float(focal_gamma), float(focal_alpha)
        self.tversky_weight, self.tversky_tau = float(tversky_weight), float(tversky_tau)
        self.tversky_alpha, self.tversky_beta = float(tversky_alpha), float(tversky_beta)
        if self.max_hard_points < 0 or self.max_focus_points < 0:
            raise ValueError("max_hard_points and max_focus_points must not be negative")
        # Intersection and union of each dataset and slot, summed over the epoch: the per-batch IoU counts a slot
        # as 0 in every batch that lacks it.
        self._epoch_iou: dict[str, dict[str, Tensor]] = {}
        # The tokenizer's arguments go into the checkpoint under CONFIG_KEY (on_save_checkpoint).
        self.save_hyperparameters(ignore=["tokenizer"])

    @staticmethod
    def _per_slot(values: Sequence[float] | None, slots: int, default: float) -> tuple[float, ...]:
        if values is None:
            return (float(default),) * int(slots)
        result = tuple(float(value) for value in values)
        if len(result) != int(slots):
            raise ValueError(f"expected one value per slot ({slots}), got {len(result)}")
        return result

    def _positions(self, slot_ids: Sequence[int] | None) -> tuple[int, ...] | None:
        if slot_ids is None:
            return None
        unknown = sorted({int(slot) for slot in slot_ids} - set(self.tokenizer.slot_ids))
        if unknown:
            raise ValueError(f"slots that the tokenizer does not have: {unknown}")
        return tuple(self.tokenizer.slot_ids.index(int(slot)) for slot in slot_ids)

    def forward(
        self, points: Tensor, queries: Tensor, shared_points: Tensor | None = None, present: Tensor | None = None
    ) -> TokenizerOutput:
        return self.tokenizer(points, queries, shared_points, present)

    # ------------------------------------------------------------------------------------------------- the loss

    def shared_step(self, batch: Mapping[str, Any], stage: str) -> Tensor:
        """The loss of a batch of ``PointDataModule``; logs every term and metric under ``<stage>/``.

        ``stage`` is ``train`` (random hard subsets) or ``val`` (evenly spaced ones).
        """
        output = self(batch["points"], batch["queries"], batch.get("shared_points"), batch["present"])
        terms = self._local_terms(output["sdf"], batch)
        terms.update(self._shared_terms(output, batch, training=stage == "train"))
        loss = (
            terms["sdf_l1"]
            + self.occupancy_weight * terms["occ"]
            + self.overlap_weight * terms["inter"]
            + self.shared_weight * terms["uniform_sdf"]
            + self.shared_occupancy_weight * terms["uniform_occ"]
            + self.ce_weight * terms["uniform_ce"]
            + self.focal_weight * terms["uniform_focus_focal"]
            + self.tversky_weight * terms["uniform_focus_tversky"]
        )
        metrics, ious = self._metrics(output, batch, stage, loss)
        batch_size = batch["points"].shape[0]
        for name, value in {**terms, **metrics, "loss": loss}.items():
            self.log(
                f"{stage}/{name}",
                value,
                on_step=stage == "train",
                on_epoch=True,
                prog_bar=name == "loss" and stage == "val",
                sync_dist=True,
                batch_size=batch_size,
            )
        for name, value in ious.items():
            self.log(f"{stage}/iou_{name}", value, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        return loss

    def _local_terms(self, sdf: Tensor, batch: Mapping[str, Any]) -> dict[str, Tensor]:
        target, kind, present = batch["query_sdf"], batch["query_kind"], batch["present"]
        weights = dict(
            surface_weight=self.surface_weight, near_weight=self.near_weight, volume_weight=self.volume_weight
        )
        local_sdf = local_sdf_loss(
            sdf,
            target,
            kind,
            present,
            **weights,
            sdf_clamp=self.sdf_clamp,
            slot_weight=self.slot_weight,
            asymmetric_alpha=self.asymmetric_alpha,
        )
        occupancy = local_occupancy_loss(
            sdf,
            target,
            kind,
            present,
            query_weights=query_weights(kind, target, **weights),
            tau=self.occupancy_tau,
            ignore_band=self.occupancy_ignore_band,
            boundary_alpha=self.occupancy_boundary_alpha,
            boundary_delta=self.occupancy_boundary_delta,
        )
        return {"sdf_l1": local_sdf, "occ": occupancy}

    def _shared_terms(self, output: TokenizerOutput, batch: Mapping[str, Any], *, training: bool) -> dict[str, Tensor]:
        """The terms at the shared points, in the order of their random draws; zeros without shared points."""
        terms = {name: output["sdf"].sum() * 0.0 for name in SHARED_TERMS}
        prediction, target, present = output["shared_sdf"], batch.get("shared_sdf"), batch["present"]
        if prediction is None or target is None:
            return terms
        if self.shared_weight > 0.0:
            terms["uniform_sdf"] = shared_sdf_loss(
                prediction,
                target,
                present,
                sdf_clamp=self.sdf_clamp,
                slot_weight=self.slot_weight,
                sign_mismatch_alpha=self.sign_mismatch_alpha,
                sign_mismatch_positions=self.sign_mismatch_positions,
                boundary_weight=self.boundary_weight,
                boundary_band=self.boundary_band,
                boundary_positions=self.boundary_positions,
            )
        if self.overlap_weight > 0.0:
            terms["inter"] = overlap_loss(prediction, present, self.structure_positions)
        if self.shared_occupancy_weight > 0.0:
            terms["uniform_occ"] = self._shared_occupancy(prediction, target, present, training=training)
        if self.ce_weight > 0.0:
            terms["uniform_ce"] = cross_entropy_loss(
                prediction,
                target,
                self._structures_only(present),
                slot_weight=self.slot_weight,
                tau=self.ce_tau,
                ignore_band=self.ce_ignore_band,
                limit=self.max_hard_points,
                focus_positions=self.sign_mismatch_positions,
                boundary_band=self.shared_occupancy_boundary_delta,
                training=training,
            )
        focal, tversky, points = focus_losses(
            prediction,
            target,
            present,
            positions=self.focus_positions,
            limit=self.max_focus_points,
            boundary_band=self.focus_boundary_band,
            focal_weight=self.focal_weight,
            focal_tau=self.focal_tau,
            focal_gamma=self.focal_gamma,
            focal_alpha=self.focal_alpha,
            tversky_weight=self.tversky_weight,
            tversky_tau=self.tversky_tau,
            tversky_alpha=self.tversky_alpha,
            tversky_beta=self.tversky_beta,
            training=training,
        )
        terms.update(uniform_focus_focal=focal, uniform_focus_tversky=tversky, uniform_focus_points=points)
        return terms

    def _shared_occupancy(self, prediction: Tensor, target: Tensor, present: Tensor, *, training: bool) -> Tensor:
        hard, _ = hard_subset(
            prediction,
            target,
            self._structures_only(present),
            focus_positions=self.sign_mismatch_positions,
            ignore_band=self.shared_occupancy_ignore_band,
            boundary_band=self.shared_occupancy_boundary_delta,
            limit=self.max_hard_points,
            training=training,
        )
        return shared_occupancy_loss(
            prediction,
            target,
            present,
            slot_weight=self.slot_weight,
            point_mask=hard,
            positions=self.shared_occupancy_positions,
            tau=self.shared_occupancy_tau,
            ignore_band=self.shared_occupancy_ignore_band,
            boundary_alpha=self.shared_occupancy_boundary_alpha,
            boundary_delta=self.shared_occupancy_boundary_delta,
        )

    def _structures_only(self, present: Tensor) -> Tensor:
        """``present`` without the slots outside ``structure_ids``."""
        keep = torch.zeros(present.shape[-1], dtype=torch.bool, device=present.device)
        keep[list(self.structure_positions)] = True
        return present & keep

    # ---------------------------------------------------------------------------------------------- the metrics

    def _metrics(
        self, output: TokenizerOutput, batch: Mapping[str, Any], stage: str, loss: Tensor
    ) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
        """The IoUs of the batch at the shared points, and of each slot; also adds the batch to the epoch sums."""
        metrics = {"uniform_iou": loss * 0.0, "exclusive_iou": loss * 0.0}
        ious: dict[str, Tensor] = {}
        prediction, target, present = output["shared_sdf"], batch.get("shared_sdf"), batch["present"]
        if prediction is not None and target is not None:
            metrics["uniform_iou"] = occupancy_iou(prediction, target, present)
            metrics["exclusive_iou"] = exclusive_iou(prediction, target, present, self.structure_positions)
            ious = slot_ious(prediction, target, present, self.tokenizer.slot_ids)
            self._accumulate_epoch_iou(stage, prediction, target, present, batch.get("dataset"))
        metrics["iou_small_mean"], metrics["iou_large_mean"] = iou_groups(ious, self.tokenizer.slot_ids, self.device)
        return metrics, ious

    def _allocate_epoch_iou(self, stage: str, device: torch.device) -> None:
        # The same shape on every rank, so that the all-reduce at the end of the epoch never waits for a missing one.
        shape = (len(DATASET_KEYS), self.tokenizer.num_slots)
        self._epoch_iou[stage] = {
            "inter": torch.zeros(shape, device=device, dtype=torch.float64),
            "union": torch.zeros(shape, device=device, dtype=torch.float64),
        }

    @torch.no_grad()
    def _accumulate_epoch_iou(
        self, stage: str, prediction: Tensor, target: Tensor, present: Tensor, dataset: Tensor | None
    ) -> None:
        if stage not in self._epoch_iou:
            self._allocate_epoch_iou(stage, prediction.device)
        predicted, expected = prediction.detach().float() < 0.0, target.float() < 0.0
        weights = present.to(torch.float64)
        inter = (predicted & expected).sum(dim=1).to(torch.float64) * weights
        union = (predicted | expected).sum(dim=1).to(torch.float64) * weights
        if dataset is None:
            index = torch.zeros(inter.shape[0], dtype=torch.long, device=inter.device)
        else:  # an unknown dataset (-1) counts as the first
            index = dataset.to(device=inter.device, dtype=torch.long).clamp(0, len(DATASET_KEYS) - 1)
        self._epoch_iou[stage]["inter"].index_add_(0, index, inter)
        self._epoch_iou[stage]["union"].index_add_(0, index, union)

    def _log_epoch_iou(self, stage: str) -> None:
        """Log the IoU of each slot pooled over the epoch, of the small and HD50 slots, and of each dataset."""
        if stage not in self._epoch_iou:
            self._allocate_epoch_iou(stage, self.device)
        inter, union = self._epoch_iou[stage]["inter"], self._epoch_iou[stage]["union"]
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(inter, op=torch.distributed.ReduceOp.SUM)
            torch.distributed.all_reduce(union, op=torch.distributed.ReduceOp.SUM)
        pooled_inter, pooled_union = inter.sum(dim=0), union.sum(dim=0)
        slot_ids = [int(slot) for slot in self.tokenizer.slot_ids]
        per_slot: dict[int, float] = {}
        for position, slot in enumerate(slot_ids):
            if float(pooled_union[position]) > 0.0:
                per_slot[slot] = float(pooled_inter[position] / pooled_union[position])
                self._log_epoch_value(f"{stage}/iou_epoch_{metric_name(slot)}", per_slot[slot])

        def group_mean(group: Sequence[int]) -> float:
            values = [per_slot[slot] for slot in group if slot in per_slot]
            return float(sum(values) / len(values)) if values else 0.0

        self._log_epoch_value(f"{stage}/iou_small_mean_epoch", group_mean(SMALL_SLOT_IDS))
        self._log_epoch_value(f"{stage}/iou_hd50_mean_epoch", group_mean(HD50_ONLY_STRUCTURE_IDS))
        for index, key in enumerate(DATASET_KEYS):
            ratios = [
                float(inter[index, position] / union[index, position])
                for position in range(len(slot_ids))
                if float(union[index, position]) > 0.0
            ]
            self._log_epoch_value(f"{stage}/iou_epoch_src_{key}", float(sum(ratios) / len(ratios)) if ratios else 0.0)
        self._epoch_iou.pop(stage, None)

    def _log_epoch_value(self, name: str, value: float) -> None:
        # Already summed over the ranks: every rank logs the same value, so no second reduction (sync_dist=False).
        self.log(name, value, on_step=False, on_epoch=True, sync_dist=False)

    # ------------------------------------------------------------------------------------------------ the hooks

    def training_step(self, batch: Mapping[str, Any], batch_idx: int) -> Tensor:
        return self.shared_step(batch, "train")

    def validation_step(self, batch: Mapping[str, Any], batch_idx: int) -> Tensor:
        return self.shared_step(batch, "val")

    def on_train_epoch_start(self) -> None:
        datamodule = getattr(self.trainer, "datamodule", None)
        if getattr(datamodule, "reproducible", False):
            datamodule.set_epoch(int(self.current_epoch))
        self._allocate_epoch_iou("train", self.device)

    def on_train_epoch_end(self) -> None:
        self._log_epoch_iou("train")
        # Before the iterator of the next epoch lets the workers prefetch.
        datamodule = getattr(self.trainer, "datamodule", None)
        if getattr(datamodule, "reproducible", False):
            datamodule.set_epoch(int(self.current_epoch) + 1)

    def on_validation_epoch_start(self) -> None:
        self._allocate_epoch_iou("val", self.device)

    def on_validation_epoch_end(self) -> None:
        self._log_epoch_iou("val")

    def configure_optimizers(self) -> dict[str, Any]:
        """AdamW without weight decay on vectors, biases and parameters named ``embedding``; the schedule per epoch."""
        decay, no_decay = [], []
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            if parameter.ndim == 1 or name.endswith(".bias") or "embedding" in name:
                no_decay.append(parameter)
            else:
                decay.append(parameter)
        if not decay and not no_decay:
            raise RuntimeError("no trainable parameters")
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": self.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=self.learning_rate,
            betas=(0.9, 0.95),
        )
        scheduler = CosineWarmupScheduler(
            optimizer, warmup_epochs=self.warmup_epochs, max_epochs=self.max_epochs, min_lr=self.min_lr
        )
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        # The arguments of the tokenizer, so that gestaltheart.tokenizer.weights rebuilds it without the configuration.
        checkpoint[CONFIG_KEY] = dict(self.tokenizer_config)


def main() -> None:
    torch.set_float32_matmul_precision("high")
    trainer_defaults = {
        "precision": "32-true",
        "log_every_n_steps": 10,
        "enable_progress_bar": os.environ.get("WORLD_SIZE", "1") == "1",
    }
    # Checkpoint callbacks come from the configuration only: LightningCLI appends trainer_defaults["callbacks"] to
    # those of the configuration, and two ModelCheckpoint callbacks with the same state stop the Trainer.
    LightningCLI(
        TokenizerModule,
        PointDataModule,
        seed_everything_default=42,
        save_config_kwargs={"overwrite": True},
        trainer_defaults=trainer_defaults,
    )


if __name__ == "__main__":
    main()
