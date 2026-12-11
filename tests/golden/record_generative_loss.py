#!/usr/bin/env python3
"""Record the golden losses of the generative model with the reference code.

    python tests/golden/record_generative_loss.py --reference <checkout of the tag `reference`> [--out <directory>]

A small model over the 31 slots (seeded, then perturbed) and a fixed batch of 8 rows; for each kind of
``LOSSES`` (the diffusion loss and the regression loss with the mixtures of the paper), one call with a seeded
generator.  Stored: the loss, the metrics, the gradients, and the state of the generator after the call.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generative_loss_inputs as inputs  # noqa: E402
import golden  # noqa: E402


def perturb(model: torch.nn.Module) -> None:
    generator = torch.Generator().manual_seed(inputs.PERTURB_SEED)
    with torch.no_grad():
        for _, parameter in model.named_parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()

    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    import gestaltheart
    from gestaltheart.generative.feedforward import FeedforwardACM
    from gestaltheart.generative.losses import SingleTargetEDMLoss
    from gestaltheart.generative.models import HierarchicalTargetAwareEDM, Stage2ModelConfig
    from gestaltheart.generative.regression_loss import FeedforwardTargetMSELoss

    if not Path(gestaltheart.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {gestaltheart.__file__}, not from {reference}")
    torch.set_num_threads(1)
    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    arrays = {"meta": np.asarray(json.dumps({"reference": commit, "torch": torch.__version__}))}
    batch = inputs.batch()
    arrays.update({f"input__{key}": value.numpy() for key, value in batch.items()})
    for index, (name, kind) in enumerate(inputs.LOSSES.items()):
        config = Stage2ModelConfig(**inputs.MODEL)
        torch.manual_seed(inputs.INIT_SEED)
        if kind["objective"] == "edm":
            model = HierarchicalTargetAwareEDM(config)
            loss_fn = SingleTargetEDMLoss(sigma_data=inputs.MODEL["sigma_data"], **kind["loss"])
        else:
            model = FeedforwardACM(config)
            loss_fn = FeedforwardTargetMSELoss(**kind["loss"])
        perturb(model)
        model.train()
        generator = torch.Generator().manual_seed(inputs.LOSS_SEED + index)
        loss, metrics = loss_fn(
            model,
            batch["latents"],
            batch["observed"],
            generator=generator,
            source_ids=batch["dataset"],
            class_ids=list(range(1, 32)),
            source_class_sets=inputs.ANNOTATED,
        )
        loss.backward()
        arrays[f"{name}__loss"] = loss.detach().numpy()
        arrays[f"{name}__metrics"] = np.asarray(
            json.dumps({key: float(value) for key, value in metrics.items()}, sort_keys=True)
        )
        for key, parameter in model.named_parameters():
            arrays[f"{name}__grad__{key}"] = parameter.grad.numpy().copy()
        arrays[f"{name}__after"] = torch.rand(4, generator=generator).numpy()
        print(f"{name}: loss {float(loss):.6f}")
    print(golden.save("generative_loss", arrays, args.out))


if __name__ == "__main__":
    main()
