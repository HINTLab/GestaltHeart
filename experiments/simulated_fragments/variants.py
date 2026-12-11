"""The generative variants trained on the simulated fragments: model, training examples and loss of each.

    variant                    paper (Table 2, Supp. D.2)
    gestaltheart               GestaltHeart
    all_labels                 GH (all labels): the training of GestaltHeart, every label shown
    missing_as_background      GH (missing as background)
    single_target              GH (single-target)
    regression_single_target   GH (regression, single-target)
    regression                 GH (regression)

The model, the training examples and the losses are those of ``gestaltheart.generative``, on ten slots
(``structures.STRUCTURE_IDS``) and without derived parents.  Two things differ from the four datasets: the
conditions and targets of a batch are drawn with a generator of their own (``Generators``), and the moving average
of the weights is a linear interpolation with rate 0.001 (``EMA``).

GH (regression) is trained with the inactive slots isolated but was sampled, for the paper, with the network built
as GH (regression, single-target), without isolation (``isolate_when_predicting``).  The weights are the same; only
the forward pass differs.  The paper reports these predictions, so they are kept.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from experiments.simulated_fragments.structures import CHANNELS, NUM_SLOTS, TOKENS
from gestaltheart.generative.examples import ExamplePolicy, draw_examples
from gestaltheart.generative.loss import DiffusionLoss, RegressionLoss
from gestaltheart.generative.model import Denoiser, ModelConfig, Regressor

EMA_RATE = 0.001
# The training examples of GestaltHeart on the simulated fragments: varlen_joint alone, with twice the share of joint
# rows of the four datasets (pi_joint 0.5 instead of 0.25).
VARLEN_JOINT = ExamplePolicy(mixture={"varlen_joint": 1.0}, p_keep=0.75, pi_single=0.25, pi_joint=0.5)
SINGLE = ExamplePolicy(mixture={"single": 1.0})


@dataclass(frozen=True)
class Variant:
    name: str
    paper_name: str
    regression: bool  # one forward pass instead of sampling
    isolate_inactive: bool  # the network of training
    isolate_when_predicting: bool  # the network of the paper's predictions
    examples: ExamplePolicy
    joint_sampling: bool  # sample the targets of a request group together (else one request at a time)
    missing_as_background: bool = False  # training: an unshown structure is an empty one (a zero latent)
    all_labels: bool = False  # training: every case shows every structure

    @property
    def single_target(self) -> bool:
        return self.examples is SINGLE


VARIANTS: dict[str, Variant] = {
    variant.name: variant
    for variant in (
        Variant("gestaltheart", "GestaltHeart", False, True, True, VARLEN_JOINT, True),
        Variant("all_labels", "GH (all labels)", False, True, True, VARLEN_JOINT, True, all_labels=True),
        Variant(
            "missing_as_background",
            "GH (missing as background)",
            False,
            True,
            True,
            VARLEN_JOINT,
            True,
            missing_as_background=True,
        ),
        Variant("single_target", "GH (single-target)", False, False, False, SINGLE, False),
        Variant("regression_single_target", "GH (regression, single-target)", True, False, False, SINGLE, False),
        Variant("regression", "GH (regression)", True, True, False, VARLEN_JOINT, False),
    )
}


def variant(name: str) -> Variant:
    if name not in VARIANTS:
        raise ValueError(f"unknown variant {name!r}; the variants are {sorted(VARIANTS)}")
    return VARIANTS[name]


def model_config(sigma_data: float, isolate_inactive: bool) -> ModelConfig:
    """The architecture of every variant: that of the four datasets on ten slots."""
    return ModelConfig(
        num_slots=NUM_SLOTS,
        tokens=TOKENS,
        channels=CHANNELS,
        sigma_data=float(sigma_data),
        isolate_inactive=isolate_inactive,
    )


def build_model(spec: Variant, sigma_data: float, *, predicting: bool = False) -> torch.nn.Module:
    """The untrained model of a variant: the network of training, or with ``predicting`` that of the predictions."""
    isolate = spec.isolate_when_predicting if predicting else spec.isolate_inactive
    model_class = Regressor if spec.regression else Denoiser
    return model_class(model_config(sigma_data, isolate))


def build_loss(spec: Variant, sigma_data: float) -> DiffusionLoss | RegressionLoss:
    if spec.regression:
        return RegressionLoss(spec.examples)
    return DiffusionLoss(spec.examples, sigma_data)


def load_model(path: Path | str, spec: Variant, device: torch.device | str = "cpu") -> torch.nn.Module:
    """The EMA weights of a training checkpoint (of ``train.py`` or of the paper's runs) in the network of the
    predictions, in eval mode and frozen."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(spec, checkpoint["std"], predicting=True)
    model.load_state_dict(checkpoint["ema"], strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


class Generators:
    """The four random generators of training, seeded from the training seed.

    ``order`` (CPU) shuffles the cases of every epoch; ``target`` draws the single-target examples and ``condition``
    the varlen_joint examples (every rank draws the examples of the whole batch); ``noise`` draws the noise levels
    and the noise, one stream per rank.
    """

    def __init__(self, seed: int, device: torch.device | str = "cpu", rank: int = 0) -> None:
        seeds = {"order": seed, "target": seed + 1009, "condition": seed + 1021, "noise": seed + 1045 + rank * 1000003}
        self.by_name = {
            name: torch.Generator(device="cpu" if name == "order" else device).manual_seed(value)
            for name, value in seeds.items()
        }

    def __getitem__(self, name: str) -> torch.Generator:
        return self.by_name[name]


def training_examples(spec: Variant, observed: Tensor, generators: Generators) -> tuple[Tensor, Tensor]:
    """``(condition, target)`` ``[B, 10]`` of a batch."""
    generator = generators["target"] if spec.single_target else generators["condition"]
    unknown = torch.full((observed.shape[0],), -1, dtype=torch.long)  # no dataset: no parent rules
    condition, target, _ = draw_examples(spec.examples, observed, unknown, None, generator)
    return condition, target


class EMA:
    """The moving average of the weights: ``average += 0.001 * (weights - average)``; buffers are copied."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.shadow = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        torch._foreach_lerp_(list(self.shadow.parameters()), [p.detach() for p in model.parameters()], EMA_RATE)
        for average, live in zip(self.shadow.buffers(), model.buffers(), strict=True):
            average.copy_(live)
