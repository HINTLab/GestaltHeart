"""The regression objective (``loss.objective: regression``, ``loss.RegressionLoss``).

Ported from the reference (``test_regression_loss.py``), with the assertions of the reference.  The regression
variants use the backbone of the generative model without diffusion: one forward pass from the clean condition
latents, trained with the squared error on the target slots, on the same examples and parent rules as the diffusion
model.  Checked here: the configuration resolves to this model and loss, the examples obey the parent rules, the
loss is the mean over rows of the per-row mean squared error, slots outside condition and target do not change it,
inference sees the same input as training, and a background or a key of another objective is refused.

The reference read the masks and the prediction from ``return_details``; the loss here does not return them, so the
tests read them from the drawn examples and from the model.  The reference completed through
``feedforward_acm_complete`` and ``sample_single_target``; here inference is ``selection.complete_slot`` (checkpoint
selection) and ``completion.complete`` (the experiments and the entry point), compared at the slots they return.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from gestaltheart import structures
from gestaltheart.generative import loss as loss_module
from gestaltheart.generative import train
from gestaltheart.generative.completion import complete
from gestaltheart.generative.data import expected_annotated
from gestaltheart.generative.loss import RegressionLoss
from gestaltheart.generative.model import Regressor
from gestaltheart.generative.selection import complete_slot

MODEL = dict(
    dim=16, heads=2, dim_head=8, mlp_ratio=2, within_depth=1, summary_tokens=1, global_depth=1, decoder_depth=1
)  # fmt: skip
# the single-target examples on four datasets, with the regression objective, on latents with derived parents
CONFIG = {
    "model": MODEL,
    "examples": {"mixture": {"single": 0.8, "coarse_to_fine": 0.2}},
    "loss": {"objective": "regression"},
}
MANIFEST = {"class_ids": list(range(1, 32)), "tokens_per_part": 2, "channels": 3, "latent_std": 0.07}
ANNOTATED = expected_annotated(derived_parents=True)


def _build(config: dict = CONFIG) -> tuple[Regressor, RegressionLoss, str]:
    datamodule = SimpleNamespace(manifest=MANIFEST, derived_parents=True)
    return train.build(train.with_defaults(config), datamodule)


def _batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    datasets = [0, 1, 2, 3, 0, 1, 2, 3]
    observed = torch.zeros(len(datasets), 31, dtype=torch.bool)
    for row, d in enumerate(datasets):
        for slot in ANNOTATED[d]:
            observed[row, slot - 1] = True
    latents = torch.randn(len(datasets), 31, 2, 3, generator=torch.Generator().manual_seed(0))
    latents = torch.where(observed[:, :, None, None], latents, torch.zeros_like(latents))
    return latents, observed, torch.tensor(datasets)


class Recording(torch.nn.Module):
    """The model, keeping its last output."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__()
        self.model, self.output = model, None

    def forward(self, *args):
        self.output = self.model(*args)
        return self.output


@pytest.fixture
def resolved() -> tuple[Regressor, RegressionLoss]:
    torch.manual_seed(0)
    model, loss_fn, kind = _build()
    torch.nn.init.normal_(model.backbone.output_projection.weight, std=0.05)
    return model, loss_fn


def _given_roles(monkeypatch, condition: torch.Tensor, target: torch.Tensor) -> None:
    monkeypatch.setattr(loss_module, "draw_examples", lambda *args: (condition, target, {}))


def test_resolve(resolved) -> None:
    model, loss_fn = resolved
    assert isinstance(model, Regressor) and isinstance(loss_fn, RegressionLoss)
    assert _build()[2] == "regression"
    assert loss_fn.examples.parent_rules is True
    assert loss_fn.examples.mixture["single"] == 0.8 and loss_fn.examples.mixture["coarse_to_fine"] == 0.2


def test_masks_and_loss(resolved, monkeypatch) -> None:
    model, loss_fn = resolved
    latents, observed, datasets = _batch()
    parent_slots = {row: {p - 1 for p in structures.DATASETS[int(d)].derived_parents} for row, d in enumerate(datasets)}
    drawn = []
    real = loss_module.draw_examples

    def recording(*args):
        drawn.append(real(*args))
        return drawn[-1]

    monkeypatch.setattr(loss_module, "draw_examples", recording)
    recorded = Recording(model)
    shares = []
    for seed in range(20):
        loss, metrics = loss_fn(recorded, latents, observed, datasets, ANNOTATED, torch.Generator().manual_seed(seed))
        assert torch.isfinite(loss)
        condition, target, _ = drawn[-1]
        assert not (condition & target).any()
        assert not ((condition | target) & ~observed).any()
        assert target.sum(dim=1).ge(1).all()
        for row, parents in parent_slots.items():
            assert not any(bool(target[row, p]) for p in parents)  # a derived parent is never a target
        shares.append(metrics.get("mask_share/coarse_to_fine", 0.0))
        # the loss is the per-row mean squared error over the target slots, averaged over rows
        pred = recorded.output
        manual = []
        for row in range(latents.shape[0]):
            t = target[row]
            manual.append((pred[row, t] - latents[row, t]).square().mean())
        assert torch.allclose(loss, torch.stack(manual).mean(), atol=1e-6)
    assert max(shares) > 0.0, "coarse_to_fine never realised"


def test_only_targets_and_conditions_matter(resolved, monkeypatch) -> None:
    model, loss_fn = resolved
    latents, observed, datasets = _batch()
    condition = torch.zeros_like(observed)
    target = torch.zeros_like(observed)
    condition[0, [5, 7]] = True  # ImageCAS row: PV, LAA as condition
    target[0, 2] = True  # RA target
    condition[1:, :] = observed[1:]  # other rows: one target each, the rest condition
    for row in range(1, latents.shape[0]):
        slot = int(torch.nonzero(observed[row])[0])
        condition[row, slot] = False
        target[row, slot] = True
        for p in structures.DATASETS[int(datasets[row])].derived_parents:
            condition[row, p - 1] = False
    _given_roles(monkeypatch, condition, target)
    loss_a, _ = loss_fn(model, latents, observed, datasets, ANNOTATED)
    changed = latents.clone()
    changed[0, 3] += 5.0  # ImageCAS RV: observed, but neither condition nor target in row 0
    loss_b, _ = loss_fn(model, changed, observed, datasets, ANNOTATED)
    assert torch.allclose(loss_a, loss_b), "a slot outside condition and target changed the loss"
    model.zero_grad()
    loss_a.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_inference_matches_training_input(resolved, monkeypatch) -> None:
    model, loss_fn = resolved
    latents, observed, datasets = _batch()
    condition = observed.clone()
    target = torch.zeros_like(observed)
    condition[0, 2] = False
    target[0, 2] = True
    condition[0, 13] = False  # the derived ImageCAS heart (14) leaves the condition: its child RA is the target
    row = slice(0, 1)
    _given_roles(monkeypatch, condition[row], target[row])
    recorded = Recording(model)
    loss_fn(recorded, latents[row], observed[row], datasets[row], ANNOTATED)
    pred = recorded.output
    model.eval()
    out = complete(model, latents[row], condition[row], target[row])
    dispatched = complete_slot(model, latents[row], condition[row], target[row], 16, torch.Generator().manual_seed(1))
    assert torch.allclose(out[0, 2], pred[0, 2], atol=1e-6)
    assert torch.allclose(dispatched[0, 2], out[0, 2])
    assert torch.equal(out[0, condition[0]], latents[0, condition[0]])


def test_rejects() -> None:
    with pytest.raises(ValueError, match="background"):
        _build({**CONFIG, "loss": {"objective": "regression", "missing_as_background": True}})
    with pytest.raises(ValueError, match="acm_mask_parts"):
        _build({**CONFIG, "loss": {"objective": "regression", "acm_mask_parts": 2}})
