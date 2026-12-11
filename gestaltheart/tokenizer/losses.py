"""Loss terms of the tokenizer (Stage 1).

Shapes: B cases, S slots, Q query points per slot, U shared points.  ``present`` ``[B, S]`` marks the slots that a
case annotates; the other slots hold zero placeholders and enter no term.  A *position* is an index along the slot
axis (not a slot id).

At the query points of each slot ``[B, S, Q]``:

* ``local_sdf_loss``: L1 of the clamped signed distance, weighted by the kind of query point and by slot;
* ``local_occupancy_loss``: binary cross-entropy of the occupancy, with logits ``-sdf / tau``.

At the shared points of a case, decoded for every slot ``[B, U, S]``:

* ``shared_sdf_loss``: L1 of the clamped signed distance, with a sign-mismatch and a boundary factor;
* ``overlap_loss``: points inside two structures;
* ``shared_occupancy_loss`` and ``cross_entropy_loss``: occupancy and multi-class cross-entropy at a hard subset of
  the points (``hard_subset``);
* ``focus_losses``: focal and Tversky terms of a few thin structures.

In training the hard subsets are drawn with ``torch.randperm``, one draw for each case (and focus slot) whose
candidates exceed the cap, in the order of the code; in validation they are evenly spaced.  The order and the number
of the draws are part of the result.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

SURFACE, NEAR = 2, 1  # kinds of query point; 0 is a volume point (gestaltheart.tokenizer.data)


def query_weights(
    query_kind: Tensor, like: Tensor, *, surface_weight: float, near_weight: float, volume_weight: float
) -> Tensor:
    """The weight of each query point by its kind, with the shape and dtype of ``like``."""
    weights = torch.full_like(like, float(volume_weight))
    weights = torch.where(query_kind == NEAR, torch.full_like(weights, float(near_weight)), weights)
    return torch.where(query_kind == SURFACE, torch.full_like(weights, float(surface_weight)), weights)


def _clamped(prediction: Tensor, target: Tensor, limit: float) -> tuple[Tensor, Tensor]:
    limit = float(limit)
    return prediction.clamp(-limit, limit), target.clamp(-limit, limit)


def _check_per_slot(slots: int, **values: Sequence[float]) -> None:
    for name, value in values.items():
        if len(value) != slots:
            raise ValueError(f"{name} needs one value per slot ({slots}), got {len(value)}")


def local_sdf_loss(
    prediction: Tensor,
    target: Tensor,
    query_kind: Tensor,
    present: Tensor,
    *,
    surface_weight: float,
    near_weight: float,
    volume_weight: float,
    sdf_clamp: Sequence[float],
    slot_weight: Sequence[float],
    asymmetric_alpha: Sequence[float] | None = None,
) -> Tensor:
    """L1 of the signed distance at the query points of each slot, ``[B, S, Q]``.

    Per slot, prediction and target are clamped to ``sdf_clamp``, and where the prediction is outside and the
    target inside the L1 is multiplied by ``1 + asymmetric_alpha`` (none when ``None``).  The term of a slot is the
    mean over the points of the cases that annotate it, weighted by ``query_weights``; the slots are averaged with
    weights ``slot_weight`` times the fraction of the cases that annotate them.
    """
    if prediction.shape != target.shape or query_kind.shape != target.shape or present.shape != target.shape[:2]:
        raise ValueError("prediction, target and query_kind must be [B, S, Q] and present [B, S]")
    slots = prediction.shape[1]
    asymmetric_alpha = (0.0,) * slots if asymmetric_alpha is None else asymmetric_alpha
    _check_per_slot(slots, sdf_clamp=sdf_clamp, slot_weight=slot_weight, asymmetric_alpha=asymmetric_alpha)
    weights = query_weights(
        query_kind, target, surface_weight=surface_weight, near_weight=near_weight, volume_weight=volume_weight
    )
    present_slots = present.to(device=target.device, dtype=target.dtype)
    slot_losses, slot_weights = [], []
    for position in range(slots):
        pred, true = _clamped(prediction[:, position], target[:, position], sdf_clamp[position])
        l1 = (pred - true).abs()
        alpha = float(asymmetric_alpha[position])
        if alpha > 0.0:
            l1 = l1 * (1.0 + alpha * ((pred > 0.0) & (true < 0.0)).to(l1.dtype))
        point_weights = weights[:, position]
        valid = present[:, position].unsqueeze(-1).to(l1.dtype)
        denominator = (point_weights * valid).sum().clamp_min(1.0)
        slot_losses.append((l1 * point_weights * valid).sum() / denominator)
        slot_weights.append(present_slots[:, position].mean() * float(slot_weight[position]))
    losses = torch.stack(slot_losses)
    stacked = torch.stack(slot_weights).to(losses.dtype)
    return (losses * stacked).sum() / stacked.sum().clamp_min(1.0)


def local_occupancy_loss(
    prediction: Tensor,
    target: Tensor,
    query_kind: Tensor,
    present: Tensor,
    *,
    query_weights: Tensor,
    tau: float = 0.03,
    ignore_band: float = 0.01,
    boundary_alpha: float = 1.5,
    boundary_delta: float = 0.05,
) -> Tensor:
    """Binary cross-entropy of the occupancy at the query points, ``[B, S, Q]``, with logits ``-sdf / tau``.

    Surface points (their target is 0) and points closer than ``ignore_band`` to the surface are left out; points
    near the surface weigh ``1 + boundary_alpha * exp(-|target| / boundary_delta)``, times ``query_weights``.
    """
    if prediction.shape != target.shape or query_kind.shape != target.shape:
        raise ValueError("prediction, target and query_kind must have the same shape")
    valid = present.unsqueeze(-1).expand_as(target) & (query_kind != SURFACE)
    if ignore_band > 0:
        valid = valid & (target.abs() >= float(ignore_band))
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    logits = -prediction.float() / max(float(tau), 1e-6)
    labels = (target < 0).to(logits.dtype)
    values = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    if boundary_alpha > 0:
        values = values * (1.0 + float(boundary_alpha) * torch.exp(-target.abs() / max(float(boundary_delta), 1e-6)))
    weights = query_weights.to(values.dtype) * valid.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def _check_shared(prediction: Tensor, target: Tensor | None, present: Tensor) -> None:
    if prediction.ndim != 3 or (target is not None and target.shape != prediction.shape):
        raise ValueError("shared-point prediction and target must both be [B, U, S]")
    if present.shape != (prediction.shape[0], prediction.shape[2]):
        raise ValueError("present must be [B, S]")


def shared_sdf_loss(
    prediction: Tensor,
    target: Tensor,
    present: Tensor,
    *,
    sdf_clamp: Sequence[float],
    slot_weight: Sequence[float],
    sign_mismatch_alpha: float = 0.0,
    sign_mismatch_positions: Sequence[int] | None = None,
    boundary_weight: float = 0.0,
    boundary_band: float = 0.05,
    boundary_positions: Sequence[int] | None = None,
) -> Tensor:
    """L1 of the clamped signed distance at the shared points, ``[B, U, S]``.

    Where the prediction is outside and the target inside, the L1 of the ``sign_mismatch_positions`` is multiplied
    by ``1 + sign_mismatch_alpha``; closer than ``boundary_band`` to the surface, the L1 of the
    ``boundary_positions`` is multiplied by ``boundary_weight`` (``None``: every slot).  The term of a slot is the mean
    over the points of the cases that annotate it; the slots are averaged as in ``local_sdf_loss``.
    """
    _check_shared(prediction, target, present)
    slots = prediction.shape[-1]
    _check_per_slot(slots, sdf_clamp=sdf_clamp, slot_weight=slot_weight)
    mismatch_slots = None if sign_mismatch_positions is None else {int(p) for p in sign_mismatch_positions}
    boundary_slots = None if boundary_positions is None else {int(p) for p in boundary_positions}
    losses, weights = [], []
    for position in range(slots):
        pred, true = _clamped(prediction[..., position], target[..., position], sdf_clamp[position])
        valid = present[:, position].unsqueeze(-1).expand_as(pred).to(pred.dtype)
        diff = (pred - true).abs()
        if float(sign_mismatch_alpha) > 0.0 and (mismatch_slots is None or position in mismatch_slots):
            mismatch = (pred > 0.0) & (true < 0.0)
            diff = diff * (1.0 + float(sign_mismatch_alpha) * mismatch.to(diff.dtype))
        if float(boundary_weight) > 0.0 and (boundary_slots is None or position in boundary_slots):
            factor = torch.as_tensor(float(boundary_weight), device=diff.device, dtype=diff.dtype)
            diff = diff * torch.where(true.abs() < float(boundary_band), factor, torch.ones_like(diff))
        # A mean over every point of every annotating case: dividing by the cases alone would scale the term by U.
        losses.append((diff * valid).sum() / valid.sum().clamp_min(1.0))
        weights.append(valid.mean() * float(slot_weight[position]))
    losses_t = torch.stack(losses)
    weights_t = torch.stack(weights).to(losses_t.dtype)
    return (losses_t * weights_t).sum() / weights_t.sum().clamp_min(1.0)


def overlap_loss(prediction: Tensor, present: Tensor, positions: Sequence[int]) -> Tensor:
    """``relu(-d2)``: d2 is the second smallest predicted signed distance among the annotated ``positions``.

    It penalizes a shared point inside two structures.  The caller leaves out the parents (heart, aorta), which
    contain their parts.  Only cases that annotate two of the ``positions`` count.
    """
    _check_shared(prediction, None, present)
    positions = [int(position) for position in positions]
    if len(positions) < 2:
        return prediction.sum() * 0.0
    valid_slots = present[:, positions].unsqueeze(1)
    selected = prediction[..., positions].masked_fill(~valid_slots, float("inf"))
    second = selected.sort(dim=-1)[0][..., 1]
    valid_cases = valid_slots.squeeze(1).sum(dim=-1) >= 2
    if not bool(valid_cases.any()):
        return prediction.sum() * 0.0
    return F.relu(-second)[valid_cases].mean()


def select_subset(candidates: Tensor, *, limit: int, training: bool) -> Tensor:
    """At most ``limit`` of the candidate point indices of one case, sorted.

    The candidates are sorted first, so their order does not matter.  Training keeps a random subset (one
    ``torch.randperm``); validation keeps evenly spaced candidates, so that its loss does not jitter.
    """
    if candidates.numel() == 0:
        return candidates
    candidates = candidates.sort().values
    if limit <= 0 or candidates.numel() <= limit:
        return candidates
    if training:
        selected = candidates[torch.randperm(candidates.numel(), device=candidates.device)[:limit]]
    else:
        spaced = torch.linspace(0, candidates.numel() - 1, steps=limit, device=candidates.device)
        selected = candidates[spaced.round().long()]
    return selected.sort().values


def hard_subset(
    prediction: Tensor,
    target: Tensor,
    present: Tensor,
    *,
    focus_positions: Sequence[int] | None,
    ignore_band: float,
    boundary_band: float,
    limit: int,
    training: bool,
) -> tuple[Tensor, Tensor]:
    """The hard shared points of each case ``[B, U]`` and the label of every point ``[B, U]``.

    The label is the position of the slot with the smallest target signed distance if it is negative, else ``S``
    (background); slots that a case does not annotate are left out first.  The candidates are the points inside a
    focus slot, labelled wrongly by the prediction, inside any slot or closer than ``boundary_band`` to a surface,
    among the points at least ``ignore_band`` from every annotated surface; without any, every such point is one.
    At most ``limit`` are kept (``select_subset``).  ``focus_positions`` ``None`` or empty: every slot is a focus slot.
    """
    _check_shared(prediction, target, present)
    batch, points, slots = prediction.shape
    valid_slot = present[:, None, :].expand(batch, points, slots)
    target_for_label = target.masked_fill(~valid_slot, float("inf"))
    prediction_for_label = prediction.masked_fill(~valid_slot, float("inf"))

    target_min, target_index = target_for_label.min(dim=-1)
    background = torch.full_like(target_index, slots)
    labels = torch.where(target_min < 0, target_index, background)
    prediction_min, prediction_index = prediction_for_label.min(dim=-1)
    predicted_labels = torch.where(prediction_min < 0, prediction_index, background)

    valid_points = valid_slot.any(dim=-1)
    nearest_surface = target_for_label.abs().amin(dim=-1)
    if ignore_band > 0:
        valid_points = valid_points & (nearest_surface >= float(ignore_band))
    foreground = target_min < 0
    mismatch = predicted_labels != labels
    near_boundary = nearest_surface < float(boundary_band)
    focus = tuple(int(position) for position in focus_positions or ())
    if focus:
        focus_foreground = (target[..., list(focus)] < 0).any(dim=-1) & valid_slot[..., list(focus)].any(dim=-1)
    else:
        focus_foreground = foreground

    hard = valid_points & (focus_foreground | mismatch | foreground | near_boundary)
    selected = torch.zeros_like(valid_points)
    for row in range(batch):
        candidates = torch.nonzero(hard[row] if bool(hard[row].any()) else valid_points[row], as_tuple=False)
        chosen = select_subset(candidates.squeeze(-1), limit=int(limit), training=training)
        if chosen.numel() > 0:
            selected[row, chosen] = True
    return selected, labels


def shared_occupancy_loss(
    prediction: Tensor,
    target: Tensor,
    present: Tensor,
    *,
    slot_weight: Sequence[float],
    point_mask: Tensor,
    positions: Sequence[int] | None = None,
    tau: float = 0.03,
    ignore_band: float = 0.01,
    boundary_alpha: float = 1.0,
    boundary_delta: float = 0.05,
) -> Tensor:
    """Binary cross-entropy of the occupancy at the shared points of ``point_mask`` ``[B, U]``, for ``positions``.

    As ``local_occupancy_loss``, with the points weighted by ``slot_weight``; ``positions`` ``None``: every slot.
    """
    _check_shared(prediction, target, present)
    slots = prediction.shape[-1]
    _check_per_slot(slots, slot_weight=slot_weight)
    if point_mask.shape != prediction.shape[:2]:
        raise ValueError("point_mask must be [B, U]")
    if positions is None:
        positions = tuple(range(slots))
    else:
        positions = tuple(int(position) for position in positions)
        if not positions:
            return prediction.sum() * 0.0
        if min(positions) < 0 or max(positions) >= slots:
            raise ValueError("positions out of range")
    prediction = prediction[..., list(positions)]
    target = target[..., list(positions)]
    weights_per_slot = torch.tensor(
        [slot_weight[position] for position in positions], device=prediction.device, dtype=prediction.dtype
    )
    valid = present[:, list(positions)].unsqueeze(1).expand_as(target) & point_mask.unsqueeze(-1)
    if ignore_band > 0:
        valid = valid & (target.abs() >= float(ignore_band))
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    logits = -prediction.float() / max(float(tau), 1e-6)
    labels = (target < 0).to(logits.dtype)
    values = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    if boundary_alpha > 0:
        values = values * (1.0 + float(boundary_alpha) * torch.exp(-target.abs() / max(float(boundary_delta), 1e-6)))
    weights = weights_per_slot.to(values.dtype).view(1, 1, -1) * valid.to(values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def cross_entropy_loss(
    prediction: Tensor,
    target: Tensor,
    present: Tensor,
    *,
    slot_weight: Sequence[float],
    tau: float = 0.25,
    ignore_band: float = 0.01,
    limit: int = 2048,
    focus_positions: Sequence[int] | None = None,
    boundary_band: float = 0.05,
    training: bool = True,
) -> Tensor:
    """Multi-class cross-entropy (slots and background) at the hard shared points, with the labels of ``hard_subset``.

    The logit of a slot is ``-sdf / tau`` (slots that the case does not annotate are masked), the logit of the
    background 0; a point weighs the ``slot_weight`` of its label, 1 for the background.
    """
    _check_shared(prediction, target, present)
    slots = prediction.shape[-1]
    _check_per_slot(slots, slot_weight=slot_weight)
    selected, labels = hard_subset(
        prediction,
        target,
        present,
        focus_positions=focus_positions,
        ignore_band=ignore_band,
        boundary_band=boundary_band,
        limit=limit,
        training=training,
    )
    if not bool(selected.any()):
        return prediction.sum() * 0.0
    valid_slot = present.unsqueeze(1).expand(-1, prediction.shape[1], -1)
    logits = (-prediction.float() / max(float(tau), 1e-6)).masked_fill(~valid_slot, -1e4)
    logits = torch.cat((logits, torch.zeros_like(logits[..., :1])), dim=-1)
    values = F.cross_entropy(logits.reshape(-1, slots + 1), labels.reshape(-1), reduction="none").reshape_as(labels)
    label_weights = torch.tensor(list(slot_weight) + [1.0], device=prediction.device, dtype=values.dtype)
    point_weights = label_weights[labels]
    mask = selected.to(values.dtype)
    return (values * point_weights * mask).sum() / (point_weights * mask).sum().clamp_min(1.0)


def _focus_points(
    gt_inside: Tensor, mismatch: Tensor, valid: Tensor, near_boundary: Tensor, *, limit: int, training: bool
) -> Tensor:
    """The points ``[B, U]`` of one focus slot: inside, wrongly predicted or near the surface, among the points of
    the cases that annotate the slot; at most ``limit`` per case.  A case without an inside point has none."""
    inside = gt_inside & valid
    candidates_mask = inside | (mismatch & valid) | (near_boundary & valid)
    selected = torch.zeros_like(valid)
    for row in range(valid.shape[0]):
        if not bool(inside[row].any()):
            continue
        candidates = torch.nonzero(candidates_mask[row], as_tuple=False).squeeze(-1)
        chosen = select_subset(candidates, limit=int(limit), training=training)
        if chosen.numel() > 0:
            selected[row, chosen] = True
    return selected


def _focal(logits: Tensor, targets: Tensor, *, gamma: float, alpha: float) -> Tensor:
    """Mean focal loss of selected points (logits and 0/1 targets in float32)."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    alpha_factor = torch.where(targets > 0.5, torch.full_like(targets, alpha), torch.full_like(targets, 1.0 - alpha))
    gamma = max(float(gamma), 0.0)
    if gamma > 0:
        probabilities = torch.sigmoid(logits)
        pt = torch.where(targets > 0.5, probabilities, 1.0 - probabilities)
        bce = bce * (1.0 - pt).clamp_min(1e-6).pow(gamma)
    return (bce * alpha_factor).mean()


def _tversky(probabilities: Tensor, targets: Tensor, selected: Tensor, *, alpha: float, beta: float) -> Tensor | None:
    """Mean over the cases with selected points of ``1 - TP / (TP + alpha FP + beta FN)``; ``None`` without any."""
    per_case = []
    for row in range(probabilities.shape[0]):
        if not bool(selected[row].any()):
            continue
        probs = probabilities[row, selected[row]]
        truth = targets[row, selected[row]].float()
        true_positive = (probs * truth).sum()
        false_positive = (probs * (1.0 - truth)).sum()
        false_negative = ((1.0 - probs) * truth).sum()
        denominator = true_positive + float(alpha) * false_positive + float(beta) * false_negative
        per_case.append(1.0 - (true_positive + 1e-6) / (denominator + 1e-6))
    return torch.stack(per_case).mean() if per_case else None


def focus_losses(
    prediction: Tensor,
    target: Tensor,
    present: Tensor,
    *,
    positions: Sequence[int] | None,
    limit: int = 2048,
    boundary_band: float = 0.04,
    focal_weight: float = 0.0,
    focal_tau: float = 0.03,
    focal_gamma: float = 2.0,
    focal_alpha: float = 0.70,
    tversky_weight: float = 0.0,
    tversky_tau: float = 0.03,
    tversky_alpha: float = 0.30,
    tversky_beta: float = 0.70,
    training: bool = True,
) -> tuple[Tensor, Tensor, Tensor]:
    """Focal and Tversky losses of the focus slots ``positions`` at their shared points (``_focus_points``).

    Returns ``(focal, tversky, points)``, unweighted: the means over the focus slots that have points, and the mean
    number of selected points per case and focus slot.  A term whose weight is 0 is not computed (it stays 0), but the
    points are selected all the same.  Slots that a case does not annotate add neither points nor gradients.
    """
    zero = prediction.sum() * 0.0
    _check_shared(prediction, target, present)
    focus = tuple(int(position) for position in positions or ())
    if not focus:
        return zero, zero, zero
    if min(focus) < 0 or max(focus) >= prediction.shape[-1]:
        raise ValueError("focus position out of range")
    if focal_tau <= 0 or tversky_tau <= 0:
        raise ValueError("the temperatures must be positive")

    focal_total, tversky_total, point_total = zero, zero, zero
    focal_count, tversky_count = 0, 0
    for position in focus:
        pred = prediction[..., position]
        gt_inside = target[..., position] < 0
        valid = present[:, position].unsqueeze(-1).expand_as(gt_inside)
        near_boundary = target[..., position].abs() < float(boundary_band)
        mismatch = gt_inside != (pred < 0)
        selected = _focus_points(gt_inside, mismatch, valid, near_boundary, limit=limit, training=training)
        point_total = point_total + selected.float().sum(dim=1).mean()
        if not bool(selected.any()):
            continue
        targets = gt_inside.to(prediction.dtype)
        if focal_weight > 0:
            logits = (-pred / max(float(focal_tau), 1e-6)).float()
            focal_total = focal_total + _focal(
                logits[selected], targets[selected].float(), gamma=focal_gamma, alpha=float(focal_alpha)
            )
            focal_count += 1
        if tversky_weight > 0:
            probabilities = torch.sigmoid((-pred / max(float(tversky_tau), 1e-6)).float())
            value = _tversky(probabilities, targets, selected, alpha=tversky_alpha, beta=tversky_beta)
            if value is not None:
                tversky_total = tversky_total + value
                tversky_count += 1
    focal_total = zero if focal_count == 0 else focal_total / focal_count
    tversky_total = zero if tversky_count == 0 else tversky_total / tversky_count
    return focal_total, tversky_total, point_total / max(len(focus), 1)
