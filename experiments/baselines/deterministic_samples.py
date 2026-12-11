r"""Unconditional generation by deterministic methods (Table 5, the generation columns of Table 6, Supp. C.4): one
heart, copied 200 times, in the ``samples.npz`` format of ``experiments.generation.sample``.

A deterministic method can be asked for a heart without any condition although it is not trained to generate.  The
copies are scored like the samples of any other method; their diversity is zero by construction.

    python -m experiments.baselines.deterministic_samples class_mean --latents <latents> --output samples.npz
        Class mean (CPU): the mean training latent of every slot, over the training cases that carry it.
    python -m experiments.baselines.deterministic_samples regression --model <run>/best_gen.pt --latents <latents> \
        --output samples.npz
        GH (regression) (GPU): one forward pass with no condition and every slot requested, a request of the kind it
        is trained on (its joint examples).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.generation.sample import COUNT, latent_layout
from gestaltheart.generative.weights import load_generative


def class_mean_heart(latents: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """``[S, N, C]`` float64: the mean of the training latents of each slot (zeros for a slot without any), and the
    description of the method."""
    slots, shape = latent_layout(latents)
    sums, counts = {}, {}
    for case in sorted(p for p in (Path(latents) / "train").iterdir() if p.is_dir()):
        for path in case.glob("class_*.npy"):
            slot = int(path.stem.split("_")[1])
            sums[slot] = sums.get(slot, 0.0) + np.load(path).astype(np.float64)
            counts[slot] = counts.get(slot, 0) + 1
    first = next(iter(sums.values())).shape
    heart = np.stack([sums[s] / counts[s] if s in sums else np.zeros(first) for s in slots])
    meta = {"method": "class mean latent", "cache": str(latents), "split": "train"}
    meta["cases_per_class"] = {str(s): counts.get(s, 0) for s in slots}
    return heart.reshape(len(slots), -1).reshape(len(slots), *shape), meta


@torch.no_grad()
def regression_heart(model, num_slots: int, shape: tuple[int, int], path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    """``[S, N, C]`` float32: the output of a regression model asked for every slot with no condition.

    The model is called directly: a request with no condition is not a completion request.
    """
    device = next(model.parameters()).device
    zeros = torch.zeros(1, int(num_slots), *shape, device=device)
    condition = torch.zeros(1, int(num_slots), dtype=torch.bool, device=device)
    heart = model(zeros, condition, ~condition).to(torch.float32)[0].cpu().numpy()
    if not np.abs(heart).sum() > 0:
        raise SystemExit("the regression model returned zeros")
    meta = {"method": "deterministic regression, one forward, no condition, every slot requested"}
    meta.update(stage2_checkpoint=str(path), mean_abs_latent=float(np.abs(heart).mean()))
    return heart, meta


def write(output: Path, heart: np.ndarray, slots: list[int], count: int, meta: dict[str, Any]) -> None:
    """``count`` copies of one heart, as ``samples.npz``."""
    output.parent.mkdir(parents=True, exist_ok=True)
    copies = np.repeat(heart[None].astype(np.float32), int(count), axis=0)
    np.savez(output, latents=copies, class_ids=np.asarray(slots), seeds=np.arange(int(count)), meta=json.dumps(meta))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=("class_mean", "regression"))
    parser.add_argument("--latents", required=True, type=Path, help="the latents of the cases: slots and shape")
    parser.add_argument("--model", type=Path, default=None, help="regression: the model (best_gen.pt)")
    parser.add_argument("--output", required=True, type=Path, help="samples.npz")
    parser.add_argument("--count", type=int, default=COUNT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    slots, shape = latent_layout(args.latents)
    if args.method == "class_mean":
        heart, meta = class_mean_heart(args.latents)
    else:
        if args.model is None:
            parser.error("regression needs --model")
        model = load_generative(args.model, args.device)
        if not getattr(model, "regression", False):
            raise SystemExit(f"{args.model} is not a regression model")
        heart, meta = regression_heart(model, len(slots), shape, args.model)
    write(args.output, heart, slots, args.count, meta)


if __name__ == "__main__":
    main()
