"""The fixed configurations and inputs of the golden of the generative model (``record_generative_model.py``).

The configurations are in the names of the reference (``record_*`` builds the reference model from them; the test
translates them with ``model.config_from_reference``).
"""

from __future__ import annotations

import torch

INIT_SEED, PERTURB_SEED, INPUT_SEED = 1234, 99, 20261206
SAMPLE_STEPS, SAMPLE_SEED = 4, 42  # sampling with the paper's weights: a few steps, on a CPU

SMALL = {
    "num_parts": 5,
    "tokens_per_part": 6,
    "channels": 4,
    "model_dim": 16,
    "heads": 2,
    "dim_head": 8,
    "mlp_ratio": 2,
    "within_depth": 1,
    "summary_tokens": 2,
    "global_depth": 2,
    "decoder_depth": 1,
    "sigma_data": 0.7,
    "condition_sigma_scale": 0.0,
}
CONFIGS = {"isolated": {**SMALL, "isolate_inactive": True}, "shared": {**SMALL, "isolate_inactive": False}}

# The configuration of the paper's model (``provenance.model_config`` of GestaltHeart, seed 42).
PAPER = {
    "num_parts": 31,
    "tokens_per_part": 96,
    "channels": 96,
    "model_dim": 512,
    "heads": 8,
    "dim_head": 64,
    "mlp_ratio": 4,
    "within_depth": 2,
    "summary_tokens": 4,
    "global_depth": 4,
    "decoder_depth": 4,
    "sigma_data": 0.06965829286220844,
    "condition_sigma_scale": 0.0,
    "isolate_inactive": True,
}

# Roles of the five slots in the rows of the batch "mixed": C condition, T target, - inactive.
MIXED = ("CT---", "TTTTT", "T--TC", "-CCCT")
# A batch in which no row has a condition (with isolation, the condition context is skipped for the whole batch).
NO_CONDITION = ("T-T--", "-T---")


def roles(rows: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor]:
    condition = torch.tensor([[c == "C" for c in row] for row in rows])
    target = torch.tensor([[c == "T" for c in row] for row in rows])
    return condition, target


def batches(num_slots: int, tokens: int, channels: int) -> dict[str, dict[str, torch.Tensor]]:
    generator = torch.Generator().manual_seed(INPUT_SEED)
    found = {}
    for name, rows, sigma in (("mixed", MIXED, [0.01, 0.5, 3.0, 80.0]), ("no_condition", NO_CONDITION, [1.3, 0.2])):
        condition, target = roles(rows)
        x = torch.randn(len(rows), num_slots, tokens, channels, generator=generator)
        found[name] = {"x": x, "sigma": torch.tensor(sigma), "condition": condition, "target": target}
    return found


def loss(output: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """A fixed loss on the target slots, for the gradients."""
    weight = batch["target"].to(output.dtype)[:, :, None, None]
    return (output * weight).square().mean() + output.mean()


def paper_batch(num_slots: int, tokens: int, channels: int) -> dict[str, torch.Tensor]:
    """Two rows at the paper's size: a completion (13 conditions, two targets) and an unconditional sample."""
    generator = torch.Generator().manual_seed(INPUT_SEED)
    condition = torch.zeros(2, num_slots, dtype=torch.bool)
    target = torch.zeros(2, num_slots, dtype=torch.bool)
    condition[0, :13] = True
    condition[0, [2, 3]] = False
    target[0, [2, 3]] = True
    target[1] = True
    x = torch.randn(2, num_slots, tokens, channels, generator=generator) * 0.07
    return {"x": x, "sigma": torch.tensor([0.5, 80.0]), "condition": condition, "target": target}
