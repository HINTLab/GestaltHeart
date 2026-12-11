"""The generative model: roles of the slots, clean conditions, isolation of the inactive slots.

Ported from the reference (``test_model_contract.py``, ``test_condition_noise.py``, ``test_isolation.py``,
``test_mask_contract.py``), with the assertions of the reference.  An inactive slot carries no clean signal and gets
no supervision; a condition enters the network clean and at unit scale; with isolation, an inactive slot changes
nothing in the active slots, its output is zero and its input gets no gradient.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from gestaltheart.generative import loss as loss_module
from gestaltheart.generative.examples import ExamplePolicy, _single, _varlen_joint
from gestaltheart.generative.loss import DiffusionLoss, training_input
from gestaltheart.generative.model import (
    CONDITION,
    INACTIVE,
    TARGET,
    Denoiser,
    ModelConfig,
    check_roles,
    config_from_reference,
)

TINY = dict(
    num_slots=6, tokens=8, channels=4, dim=32, heads=2, dim_head=16, mlp_ratio=2, within_depth=1, summary_tokens=2,
    global_depth=1, decoder_depth=1,
)  # fmt: skip
SIGMA_DATA = 0.0756369913104566  # measured standard deviation of the latents (a realistic sigma_data)
# Outputs of the reference model at a fixed seed without isolation (test_isolation.py of the reference)
GOLD_FORWARD16 = [
    0.07918283, 0.96357805, 0.75326586, -1.19530797, -0.63186544, -0.16044705, 0.68865323, -0.79992157,
    1.04086852, 0.60171598, 0.93187076, 0.45237944, -0.0076933, -0.49852774, -0.50557923, 0.02226454,
]  # fmt: skip


def _model(*, isolate: bool = False, seed: int = 0, **overrides) -> Denoiser:
    torch.manual_seed(seed)
    model = Denoiser(ModelConfig(**{**TINY, "isolate_inactive": isolate, **overrides}))
    nn.init.normal_(model.model.output_projection.weight, std=0.05)  # the zero-initialized head would hide everything
    nn.init.zeros_(model.model.output_projection.bias)
    return model


def _slots(rows: list[list[int]], num_slots: int = 6) -> torch.Tensor:
    mask = torch.zeros(len(rows), num_slots, dtype=torch.bool)
    for index, ids in enumerate(rows):
        mask[index, ids] = True
    return mask


def _fixed_roles(monkeypatch, condition: torch.Tensor, target: torch.Tensor, sigma: torch.Tensor) -> None:
    """The diffusion loss with given roles and noise levels instead of drawn ones."""
    monkeypatch.setattr(loss_module, "draw_examples", lambda *args: (condition, target, {}))
    monkeypatch.setattr(DiffusionLoss, "noise_levels", lambda self, *args: sigma)


# ---------------------------------------------------------------- test_model_contract.py


def test_variable_condition_counts_are_accepted() -> None:
    """A single-target row accepts any number of conditions."""
    for ids in ([0, 1, 2, 3, 4, 5], [0, 2, 4], [1, 3]):
        observed = _slots([ids])
        condition_ids, target_ids, _ = _single(torch.tensor(ids), torch.Generator().manual_seed(0))
        condition, target = _slots([condition_ids.tolist()]), _slots([target_ids.tolist()])
        assert int(target.sum()) == 1
        assert int(condition.sum()) == len(ids) - 1
        assert not bool((condition & target).any())
        assert bool(((condition | target) == observed).all())


def test_unavailable_parts_carry_no_clean_signal() -> None:
    observed = _slots([[0, 1, 2]])
    latents = torch.randn(1, 6, 8, 4)
    condition, target = _slots([[0, 1]]), _slots([[2]])
    noisy, safe = training_input(latents, observed, condition, target, torch.zeros(1), torch.zeros_like(latents))
    missing = ~observed[0]
    assert float(safe[0][missing].abs().max()) == 0.0, "an unlabelled part must be zeroed"
    assert float(noisy[0][missing].abs().max()) == 0.0
    assert torch.allclose(safe[0][observed[0]], latents[0][observed[0]])


def test_loss_gradient_reaches_only_through_the_target(monkeypatch) -> None:
    torch.manual_seed(0)
    model = Denoiser(ModelConfig(**TINY)).train()
    nn.init.normal_(model.model.output_projection.weight, std=0.02)
    latents = torch.randn(2, 6, 8, 4)
    observed = _slots([[0, 1, 2, 3], [0, 2, 4, 5]])
    target = torch.zeros_like(observed)
    target[0, 3] = True
    target[1, 4] = True
    condition = observed & ~target
    _fixed_roles(monkeypatch, condition, target, torch.full((2,), 0.5))
    loss_fn = DiffusionLoss(ExamplePolicy({"varlen_joint": 1.0}), sigma_data=1.0)
    loss, metrics = loss_fn(model, latents, observed, torch.zeros(2, dtype=torch.long), {})
    loss.backward()
    assert torch.isfinite(loss)
    assert float(metrics["condition_parts"]) == 3.0
    grad = model.model.part_embedding.grad
    assert grad is not None and torch.isfinite(grad).all()


def test_status_embedding_has_three_states() -> None:
    model = _model()
    assert model.model.status_embedding.num_embeddings == 3
    assert (INACTIVE, CONDITION, TARGET) == (0, 1, 2)


# ---------------------------------------------------------------- test_condition_noise.py


def _roles(batch: int, slots: int):
    observed = torch.zeros(batch, slots, dtype=torch.bool)
    observed[:, :3] = True
    condition = torch.zeros(batch, slots, dtype=torch.bool)
    condition[:, :2] = True
    target = torch.zeros(batch, slots, dtype=torch.bool)
    target[:, 2] = True
    return observed, condition, target


def test_zero_scale_leaves_conditions_clean() -> None:
    torch.manual_seed(1)
    latents = torch.randn(2, 4, 6, 8) * SIGMA_DATA
    noise = torch.randn(2, 4, 6, 8)
    sigma = torch.tensor([80.0, 80.0])
    observed, condition, target = _roles(2, 4)
    noisy, safe = training_input(latents, observed, condition, target, sigma, noise)
    assert torch.equal(noisy[:, :2], safe[:, :2]), "condition slots are not clean"
    other = ~condition  # everything else is still corrupted at the full sigma
    assert torch.allclose(noisy[other], (safe + sigma[:, None, None, None] * noise)[other])


def test_per_slot_c_in_rescues_a_clean_condition() -> None:
    """c_in = 1 / sqrt(sigma_data^2 + sigma^2) of the slot's own noise level: a clean condition enters at unit scale."""
    torch.manual_seed(2)
    config = dict(num_slots=4, tokens=6, channels=8, dim=16, heads=2, dim_head=8, within_depth=1, summary_tokens=2)
    model = Denoiser(ModelConfig(**config, global_depth=1, decoder_depth=1, sigma_data=SIGMA_DATA))
    observed, condition, target = _roles(1, 4)
    latents = torch.randn(1, 4, 6, 8) * SIGMA_DATA
    noise = torch.randn(1, 4, 6, 8)
    sigma = torch.tensor([80.0])
    noisy, _ = training_input(latents, observed, condition, target, sigma, noise)
    seen: dict[str, torch.Tensor] = {}
    original = model.model.forward

    def spy(value, c_noise, cond, tgt):
        seen["value"] = value.detach().clone()
        return original(value, c_noise, cond, tgt)

    model.model.forward = spy
    model(noisy, sigma, condition, target)
    scaled = seen["value"]
    condition_rms = float(scaled[:, :2].square().mean().sqrt())
    target_rms = float(scaled[:, 2:3].square().mean().sqrt())
    assert 0.3 < condition_rms < 3.0, f"clean condition entered at rms {condition_rms:.4f}"
    assert 0.3 < target_rms < 3.0, f"noisy target entered at rms {target_rms:.4f}"


def test_noise_on_the_conditions_is_refused() -> None:
    """The paper samples with clean conditions (``condition_sigma_scale`` 0.0); a configuration of the reference that
    sets another value, or omits it (the reference default was 1.0), does not load."""
    reference = {"num_parts": 6, "tokens_per_part": 8, "channels": 4, "model_dim": 32, "heads": 2, "dim_head": 16}
    reference["condition_sigma_scale"] = 0.0
    assert config_from_reference(reference).num_slots == 6
    for bad in ({**reference, "condition_sigma_scale": 1.0}, {k: v for k, v in reference.items() if "sigma" not in k}):
        with pytest.raises(ValueError):
            config_from_reference(bad)


# ---------------------------------------------------------------- test_isolation.py


def test_1_inactive_noise_does_not_change_active_output() -> None:
    model = _model(isolate=True).eval()
    condition = torch.zeros(2, 6, dtype=torch.bool)
    target = torch.zeros(2, 6, dtype=torch.bool)
    condition[0, :2] = True
    target[0, 2] = True
    target[1, :2] = True  # row 1: no condition
    active = condition | target
    torch.manual_seed(3)
    x1 = torch.randn(2, 6, 8, 4)
    x2 = x1.clone()
    for row in range(2):
        inactive = ~active[row]
        x2[row, inactive] = torch.randn(int(inactive.sum()), 8, 4)
    t = torch.zeros(2)
    with torch.no_grad():
        y1 = model.model(x1, t, condition, target)
        y2 = model.model(x2, t, condition, target)
    for row in range(2):
        delta = (y1[row, active[row]] - y2[row, active[row]]).abs().max()
        assert float(delta) == 0.0, float(delta)


def test_2_inactive_output_is_zero() -> None:
    model = _model(isolate=True).eval()
    condition = torch.zeros(1, 6, dtype=torch.bool)
    target = torch.zeros(1, 6, dtype=torch.bool)
    condition[0, 0] = True
    target[0, 1] = True
    torch.manual_seed(4)
    x = torch.randn(1, 6, 8, 4)
    with torch.no_grad():
        y = model.model(x, torch.zeros(1), condition, target)
    inactive = ~(condition | target)
    assert float(y[0, inactive[0]].abs().max()) == 0.0


def test_3_inactive_input_has_zero_grad(monkeypatch) -> None:
    model = _model(isolate=True).train()
    observed = torch.zeros(1, 6, dtype=torch.bool)
    observed[0, :4] = True
    condition = torch.zeros(1, 6, dtype=torch.bool)
    target = torch.zeros(1, 6, dtype=torch.bool)
    condition[0, :2] = True
    target[0, 2] = True
    x = torch.randn(1, 6, 8, 4, requires_grad=True)
    _fixed_roles(monkeypatch, condition, target, torch.tensor([1.0]))
    loss_fn = DiffusionLoss(ExamplePolicy({"varlen_joint": 1.0}), sigma_data=1.0)
    loss, _ = loss_fn(model, x, observed, torch.zeros(1, dtype=torch.long), {})
    loss.backward()
    assert x.grad is not None
    inactive = ~(condition | target)
    assert float(x.grad[0, inactive[0]].abs().max()) == 0.0, float(x.grad[0, inactive[0]].abs().max())


def test_4_singleton_zero_condition_is_finite() -> None:
    model = _model(isolate=True).train()
    condition = torch.zeros(1, 6, dtype=torch.bool)
    target = torch.zeros(1, 6, dtype=torch.bool)
    target[0, 0] = True
    x = torch.randn(1, 6, 8, 4, requires_grad=True)
    y = model.model(x, torch.zeros(1), condition, target)
    assert torch.isfinite(y).all()
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for param in model.parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), param.shape


def test_5_zero_condition_skips_condition_context() -> None:
    model = _model(isolate=True, seed=5).eval()
    condition = torch.zeros(2, 6, dtype=torch.bool)
    target = torch.zeros(2, 6, dtype=torch.bool)
    target[:, :2] = True
    torch.manual_seed(6)
    x = torch.randn(2, 6, 8, 4)
    t = torch.zeros(2)
    with torch.no_grad():
        y_skip = model.model(x, t, condition, target)

    class _Bomb(nn.Module):
        def forward(self, value: torch.Tensor) -> torch.Tensor:
            return torch.full_like(value, 1.0e3)

    model.model.observed_context_projection = _Bomb()
    with torch.no_grad():
        y_bomb = model.model(x, t, condition, target)
    assert torch.equal(y_skip, y_bomb)


def test_6_default_config_matches_prechange_goldens() -> None:
    config = ModelConfig(**TINY)
    assert config.isolate_inactive is False
    torch.manual_seed(0)
    model = Denoiser(config).eval()
    x = torch.randn(2, 6, 8, 4)
    sigma = torch.tensor([0.5, 1.2])
    cond = torch.zeros(2, 6, dtype=torch.bool)
    cond[:, :3] = True
    tgt = torch.zeros(2, 6, dtype=torch.bool)
    tgt[0, 3] = True
    tgt[1, 4] = True
    cond = cond & ~tgt
    with torch.no_grad():
        y = model(x, sigma, cond, tgt)
    got = y.reshape(-1)[:16].detach().cpu()
    gold = torch.tensor(GOLD_FORWARD16, dtype=got.dtype)
    assert torch.allclose(got, gold, rtol=0.0, atol=1e-6), (got - gold).abs().max()
    # The second half of the reference test (GOLD_NOISY8) noised the conditions, the default of the reference that
    # no configuration used; it went with condition_sigma_scale.


def test_7_varlen_joint_shares_and_multi_target() -> None:
    n = 30000
    ids = torch.tensor([2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 14])  # the slots of an ImageCAS case
    policy = ExamplePolicy({"varlen_joint": 1.0}, p_keep=0.75, pi_single=0.25, pi_joint=0.25)
    generator = torch.Generator().manual_seed(0)
    condition = torch.zeros(n, 31, dtype=torch.bool)
    target = torch.zeros(n, 31, dtype=torch.bool)
    counts = dict.fromkeys(("varlen_sub_single", "varlen_sub_joint", "varlen_sub_b"), 0)
    for row in range(n):
        row_condition, row_target, kind = _varlen_joint(ids, policy, generator)
        condition[row, row_condition] = True
        target[row, row_target] = True
        counts[kind] += 1
    observed = torch.zeros(31, dtype=torch.bool)
    observed[ids] = True
    assert not bool((condition & ~observed).any())
    assert not bool((target & ~observed).any())
    assert not bool((condition & target).any())
    for key, want in (("varlen_sub_single", 0.25), ("varlen_sub_joint", 0.25), ("varlen_sub_b", 0.50)):
        got = counts[key] / n
        assert abs(got - want) <= 0.01, f"{key}: got {got}, want {want} ±0.01 ({counts})"
    a = (condition.sum(dim=1) == 0) & (target.sum(dim=1) > 1)
    b = (condition.sum(dim=1) >= 1) & (target.sum(dim=1) > 1)
    # single-target rows have one target; a: joint rows (no condition), b: random splits with several targets
    assert int(a.sum()) > 0 and int(b.sum()) > 0
    assert float(target[a].sum(dim=1).float().mean()) > 1.0
    assert float(target[b].sum(dim=1).float().mean()) > 1.0


# ---------------------------------------------------------------- test_mask_contract.py


def test_several_targets_and_no_condition_are_accepted() -> None:
    check_roles(_slots([[0]]), _slots([[1, 2, 3]]), batch=1, num_slots=6)
    check_roles(_slots([[]]), _slots([[0, 1, 2]]), batch=1, num_slots=6)


def test_zero_targets_always_rejected() -> None:
    with pytest.raises(ValueError):
        check_roles(_slots([[0, 1]]), _slots([[]]), batch=1, num_slots=6)


def test_overlap_always_rejected() -> None:
    with pytest.raises(ValueError):
        check_roles(_slots([[0, 1]]), _slots([[1]]), batch=1, num_slots=6)


def test_model_forward_accepts_joint_and_multi_target() -> None:
    model = Denoiser(ModelConfig(**TINY)).eval()
    x = torch.randn(1, 6, 8, 4)
    out = model(x, torch.tensor([1.0]), torch.zeros(1, 6, dtype=torch.bool), torch.ones(1, 6, dtype=torch.bool))
    assert out.shape == x.shape and torch.isfinite(out).all()
    out2 = model(x, torch.tensor([1.0]), _slots([[0]]), _slots([[1, 2, 3]]))
    assert out2.shape == x.shape and torch.isfinite(out2).all()
