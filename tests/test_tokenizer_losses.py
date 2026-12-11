"""Small numerical tests of the loss terms and metrics of the tokenizer training.

A structure that the case does not annotate never enters the IoU, a label or a loss denominator; the signed-distance
loss at the shared points averages the points once; the hard subset of shared points respects its cap; the
occupancy, focal, Tversky and cross-entropy terms are finite and have gradients; the signed-distance loss at the
query points weighs the slots by the fraction of cases that annotate them.
"""

import torch

from gestaltheart.tokenizer.losses import (
    cross_entropy_loss,
    focus_losses,
    hard_subset,
    local_sdf_loss,
    shared_occupancy_loss,
    shared_sdf_loss,
)
from gestaltheart.tokenizer.train import exclusive_iou, occupancy_iou


def test_iou_ignores_slots_that_the_case_does_not_annotate() -> None:
    prediction = torch.tensor([[[-1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]])
    target = torch.tensor([[[-1.0, 1.0], [1.0, 1.0], [1.0, -1.0]]])
    present_mask = torch.tensor([[True, False]])

    uniform_iou = occupancy_iou(prediction, target, present_mask)
    exclusive = exclusive_iou(prediction, target, present_mask)
    assert torch.allclose(uniform_iou, torch.tensor(1.0))
    assert torch.allclose(exclusive, torch.tensor(1.0))


def test_shared_sdf_loss_averages_the_points_once() -> None:
    prediction = torch.zeros(2, 3, 2)
    target = torch.ones_like(prediction)
    present_mask = torch.tensor([[True, False], [True, True]])

    value = shared_sdf_loss(prediction, target, present_mask, sdf_clamp=(2.0, 2.0), slot_weight=(1.0, 1.0))

    # Both slots have a mean absolute error of 1.0.  The second is annotated by one of the two cases, but that must
    # not multiply its mean over the points by the number of shared points.
    assert torch.allclose(value, torch.tensor(1.0))


def test_hard_subset_caps_and_masks_slots_that_are_not_annotated() -> None:
    prediction = torch.zeros(1, 8, 3)
    target = torch.ones_like(prediction)
    target[:, 0, 0] = -0.5
    # This negative column belongs to a structure the case does not annotate and must not become a label.
    target[:, :, 2] = -0.5
    present_mask = torch.tensor([[True, True, False]])

    selected, labels = hard_subset(
        prediction,
        target,
        present_mask,
        focus_positions=(2,),
        ignore_band=0.0,
        boundary_band=0.05,
        limit=2,
        training=False,
    )
    assert int(selected.sum()) <= 2
    assert labels[0, 0].item() == 0
    assert not bool((labels[selected] == 2).any())


def test_shared_occupancy_uses_the_selected_slots_and_points() -> None:
    prediction = torch.zeros(1, 4, 3)
    target = torch.ones_like(prediction)
    target[:, :, 1] = -0.2
    present_mask = torch.ones(1, 3, dtype=torch.bool)
    point_mask = torch.tensor([[True, True, False, False]])
    options = dict(slot_weight=(1.0, 2.0, 3.0), positions=(1,), point_mask=point_mask, ignore_band=0.0)
    reference = shared_occupancy_loss(prediction, target, present_mask, **options)
    changed = prediction.clone()
    changed[:, 2:, 1] = 100.0
    changed[:, :, 0] = 100.0
    changed_value = shared_occupancy_loss(changed, target, present_mask, **options)
    assert torch.allclose(reference, changed_value)


def test_focus_losses_are_finite_and_have_gradients() -> None:
    prediction = torch.tensor(
        [[[-0.02, 0.4], [0.2, 0.3], [-0.01, 0.2], [0.5, 0.1]]],
        requires_grad=True,
    )
    target = torch.tensor([[[-0.2, 0.4], [-0.2, 0.3], [0.2, 0.2], [0.3, 0.1]]])
    present_mask = torch.tensor([[True, True]])
    focal, tversky, points = focus_losses(
        prediction,
        target,
        present_mask,
        positions=(0,),
        limit=3,
        focal_weight=0.008,
        tversky_weight=0.015,
        training=False,
    )
    assert torch.isfinite(focal) and torch.isfinite(tversky)
    assert points.item() > 0
    (focal + tversky).backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


def test_cross_entropy_has_gradients_on_the_hard_subset() -> None:
    prediction = torch.zeros(1, 6, 3, requires_grad=True)
    target = torch.ones_like(prediction)
    target[:, :2, 0] = -0.4
    target[:, 2:4, 1] = -0.3
    present_mask = torch.tensor([[True, True, False]])
    loss = cross_entropy_loss(
        prediction,
        target,
        present_mask,
        slot_weight=(1.0, 2.0, 3.0),
        limit=3,
        ignore_band=0.0,
        focus_positions=(0, 1),
        training=False,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert prediction.grad is not None
    assert torch.isfinite(prediction.grad).all()


def test_local_sdf_presence_fraction_reduction_matches_formula() -> None:
    # The presence-fraction half of the reference test; the active-class reduction was never used and is gone.
    prediction = torch.zeros(4, 2, 2, requires_grad=True)
    target = torch.tensor(
        [
            [[-1.0, 1.0], [0.0, 0.0]],
            [[-1.0, 1.0], [0.0, 0.0]],
            [[-1.0, 1.0], [0.0, 0.0]],
            [[0.0, 0.0], [2.0, 2.0]],
        ]
    )
    query_type = torch.zeros_like(target, dtype=torch.long)
    present = torch.tensor([[True, False], [True, False], [True, False], [False, True]])
    common = dict(
        surface_weight=1.0,
        near_weight=1.0,
        volume_weight=1.0,
        sdf_clamp=(10.0, 10.0),
        slot_weight=(2.0, 1.0),
        asymmetric_alpha=(0.0, 0.0),
    )
    value = local_sdf_loss(prediction, target, query_type, present, **common)
    # Presence-fraction weights are 1.5 and 0.25.
    assert torch.allclose(value, torch.tensor(8.0 / 7.0))
    value.backward()
    assert prediction.grad is not None and torch.isfinite(prediction.grad).all()


def test_local_sdf_slots_not_annotated_do_not_enter_the_denominator() -> None:
    prediction = torch.zeros(1, 3, 2, requires_grad=True)
    target = torch.ones_like(prediction)
    query_type = torch.zeros_like(target, dtype=torch.long)
    present = torch.tensor([[False, True, False]])
    value = local_sdf_loss(
        prediction,
        target,
        query_type,
        present,
        surface_weight=2.0,
        near_weight=2.0,
        volume_weight=1.0,
        sdf_clamp=(2.0, 2.0, 2.0),
        slot_weight=(20.0, 1.0, 30.0),
    )
    assert torch.allclose(value, torch.tensor(1.0))
    value.backward()
    assert torch.allclose(prediction.grad[:, 0], torch.zeros_like(prediction.grad[:, 0]))
    assert torch.allclose(prediction.grad[:, 2], torch.zeros_like(prediction.grad[:, 2]))
