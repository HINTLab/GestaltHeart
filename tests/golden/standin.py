"""A stand-in for the denoiser: a fixed, cheap function with the same call signature.

It lets the sampler be compared with the reference before the model is rewritten.  Every slot reads every other
slot, the noise level and both masks, so a wrong model input or a wrong noise level changes the output.  It uses
only additions, multiplications and divisions in float32, which round the same way on every machine.
"""

from __future__ import annotations

import torch
from torch import Tensor


class StandInDenoiser(torch.nn.Module):
    """``weight`` has the shape of one case, ``[S, N, C]``."""

    def __init__(self, weight: Tensor) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(weight.to(torch.float32), requires_grad=False)

    def forward(self, x: Tensor, sigma: Tensor, condition: Tensor, target: Tensor) -> Tensor:
        x = x.to(torch.float32)
        sigma = sigma.to(torch.float32)[:, None, None, None]
        others = torch.zeros_like(x)
        for shift in range(1, x.shape[1]):
            others = others + x.roll(shift, dims=1) / (shift + 1.0)
        role = condition[:, :, None, None].to(torch.float32) - 0.5 * target[:, :, None, None].to(torch.float32)
        return (x + self.weight * others) / (1.0 + sigma * sigma) + 0.1 * role * self.weight / (1.0 + sigma)
