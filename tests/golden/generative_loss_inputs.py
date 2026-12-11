"""The model, batch and kinds of loss of the golden ``record_generative_loss.py``.

The kinds are in the reference names of the loss configuration (``loss`` block of the paper's configurations).
"""

from __future__ import annotations

import torch

INIT_SEED, PERTURB_SEED, INPUT_SEED, LOSS_SEED = 1234, 99, 20261206, 777

MODEL = {
    "num_parts": 31,
    "tokens_per_part": 4,
    "channels": 3,
    "model_dim": 16,
    "heads": 2,
    "dim_head": 8,
    "mlp_ratio": 2,
    "within_depth": 1,
    "summary_tokens": 2,
    "global_depth": 1,
    "decoder_depth": 1,
    "sigma_data": 0.07,
    "condition_sigma_scale": 0.0,
    "isolate_inactive": True,
}
# The slot ids that each dataset annotates in the training cases (read by coarse_to_fine).
ANNOTATED = {
    0: (3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15),
    1: (3, 4, 5, 7, 9, 10, 11, 12, 14, 15),
    2: (1, 2, 6, 8, 14, 15),
    3: (4, 9, 10) + tuple(range(16, 32)),
}
NOISE = {
    "P_mean": -1.2,
    "P_std": 1.2,
    "high_sigma_probability": 0.2,
    "high_sigma_P_mean": 0.5,
    "high_sigma_P_std": 1.0,
}
VARLEN = {"mask_policy": {"varlen_joint": 0.8, "coarse_to_fine": 0.2}, "pi_joint": 0.5, "d11_rules": True}
LOSSES = {
    "gestaltheart": {"objective": "edm", "loss": {**NOISE, **VARLEN}},
    "single_target": {
        "objective": "edm",
        "loss": {**NOISE, "mask_policy": {"single": 0.8, "coarse_to_fine": 0.2}, "d11_rules": True},
    },
    "background": {"objective": "edm", "loss": {**NOISE, **VARLEN, "unavailable_as_background": True}},
    "one_slot_rows": {"objective": "edm", "loss": {**NOISE, **VARLEN, "min_available": 1}},
    "no_high_sigma": {"objective": "edm", "loss": {**NOISE, **VARLEN, "high_sigma_probability": 0.0}},
    "regression": {"objective": "target_mse", "loss": VARLEN},
    "regression_complete_cases": {
        "objective": "target_mse",
        "loss": {"mask_policy": {"single": 0.5, "random_k": 0.5}, "random_k_max": 2, "d11_rules": True},
    },
}

_ROWS = [  # (dataset index, observed slot ids)
    (0, (3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15)),
    (0, (3, 4, 5, 6, 7, 9, 10, 14, 15)),
    (1, (3, 4, 5, 7, 9, 10, 11, 12, 14, 15)),
    (1, (3, 4, 7, 9, 10, 11, 12, 14, 15)),
    (2, (1, 2, 6, 8, 14, 15)),
    (2, (2, 6, 8, 14, 15)),
    (3, (4, 9, 10) + tuple(range(16, 32))),
    (0, (6, 8, 13, 15)),
]


def batch() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(INPUT_SEED)
    observed = torch.zeros(len(_ROWS), 31, dtype=torch.bool)
    for row, (_, slots) in enumerate(_ROWS):
        observed[row, [s - 1 for s in slots]] = True
    latents = torch.randn(len(_ROWS), 31, MODEL["tokens_per_part"], MODEL["channels"], generator=generator) * 0.07
    latents = torch.where(observed[:, :, None, None], latents, torch.zeros_like(latents))
    return {
        "latents": latents,
        "observed": observed,
        "dataset": torch.tensor([d for d, _ in _ROWS], dtype=torch.long),
    }
