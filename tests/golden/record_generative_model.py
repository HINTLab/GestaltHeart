#!/usr/bin/env python3
"""Record the golden outputs of the generative model with the reference code.

    python tests/golden/record_generative_model.py --reference <checkout of the tag `reference`> [--out <directory>]
        [--gestaltheart <best_gen.pt of GestaltHeart> --regression <best_gen.pt of GH (regression)>]

Two small configurations (with and without the isolation of inactive slots) are built with a fixed seed, as the
diffusion model and as the regression model.  Stored: the initial weights (they depend on the order in which the
layers are built), the weights after a fixed perturbation (the output head starts at zero, so the outputs at
initialization would show nothing), and with those weights the outputs on two batches (one with every kind of row,
one without any condition) and the gradients of a fixed loss.  The keys and shapes of the paper's configuration go
into ``generative_keys.json``.

With the two checkpoints of the paper, the outputs of their EMA weights on fixed inputs go into
``generative_paper.json`` as digests (``golden.digest``), and for GestaltHeart the latents that the sampler of the
reference draws with these weights in a few steps.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # reproducible matrix products; before torch is imported
os.environ.setdefault("OMP_NUM_THREADS", "1")  # reductions summed in one order (tests/conftest.py)

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generative_model_inputs as inputs  # noqa: E402
import golden  # noqa: E402


def perturb(model: torch.nn.Module) -> None:
    """Add fixed noise to every parameter, in the order of the state dict."""
    generator = torch.Generator().manual_seed(inputs.PERTURB_SEED)
    with torch.no_grad():
        for _, parameter in model.named_parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * 0.2)


def call(model, kind: str, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    if kind == "diffusion":
        return model(batch["x"], batch["sigma"], batch["condition"], batch["target"])
    return model(batch["x"], batch["condition"], batch["target"])


def record(model_class, kind: str, config: dict) -> dict[str, np.ndarray]:
    torch.manual_seed(inputs.INIT_SEED)
    model = model_class(config)
    out = {f"init__{key}": value.numpy().copy() for key, value in model.state_dict().items()}
    perturb(model)
    out.update({f"state__{key}": value.numpy().copy() for key, value in model.state_dict().items()})
    batches = inputs.batches(config["num_parts"], config["tokens_per_part"], config["channels"])
    model.eval()
    with torch.no_grad():
        for name, batch in batches.items():
            out[f"eval__{name}"] = call(model, kind, batch).numpy()
    model.train()
    loss = inputs.loss(call(model, kind, batches["mixed"]), batches["mixed"])
    loss.backward()
    out["train__loss"] = loss.detach().numpy()
    for key, parameter in model.named_parameters():
        out[f"grad__{key}"] = parameter.grad.numpy().copy()
    return out


def record_paper(reference: Path, checkpoints: dict[str, Path]) -> dict:
    from gestaltheart.evaluation.sampling_common import load_denoiser
    from gestaltheart.generative.sampler import single_target_edm_sampler

    found = {}
    for kind, path in checkpoints.items():
        model = load_denoiser(path, torch.device("cpu"))
        config = torch.load(path, map_location="cpu", weights_only=False)["provenance"]["model_config"]
        batch = inputs.paper_batch(config["num_parts"], config["tokens_per_part"], config["channels"])
        with torch.no_grad():
            output = call(model, kind, batch).numpy()
        found[kind] = {"model_config": config, "output": golden.digest(output)}
        if kind == "diffusion":
            sampled = single_target_edm_sampler(
                model,
                condition_z=batch["x"],
                condition_mask=batch["condition"],
                target_mask=batch["target"],
                num_steps=inputs.SAMPLE_STEPS,
                generator=torch.Generator().manual_seed(inputs.SAMPLE_SEED),
                max_targets=None,
                min_conditions=0,
            )
            found[kind]["sampled"] = golden.digest(sampled.numpy())
        print(f"{kind}: {path.name}, output {found[kind]['output']['sha256'][:12]}")
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    parser.add_argument("--gestaltheart", type=Path, help="best_gen.pt of GestaltHeart (seed 42)")
    parser.add_argument("--regression", type=Path, help="best_gen.pt of GH (regression) (seed 42)")
    args = parser.parse_args()

    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    import gestaltheart
    from gestaltheart.generative.feedforward import FeedforwardACM
    from gestaltheart.generative.models import HierarchicalTargetAwareEDM

    if not Path(gestaltheart.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {gestaltheart.__file__}, not from {reference}")
    torch.set_num_threads(1)

    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    meta = {"reference": commit, "torch": torch.__version__, "device": "cpu"}
    models = {"diffusion": HierarchicalTargetAwareEDM, "regression": FeedforwardACM}
    for config_name, config in inputs.CONFIGS.items():
        for kind, model_class in models.items():
            arrays = record(model_class, kind, config)
            arrays["config"] = np.asarray(json.dumps(config))
            arrays["meta"] = np.asarray(json.dumps(meta))
            path = golden.save(f"generative_model_{kind}_{config_name}", arrays, args.out)
            print(f"{path}: {sum(k.startswith('state__') for k in arrays)} tensors")

    keys = {}
    for kind, model_class in models.items():
        with torch.device("meta"):
            paper = model_class(inputs.PAPER)
        keys[kind] = [[key, list(value.shape)] for key, value in paper.state_dict().items()]
    golden.save_json("generative_keys", {"config": inputs.PAPER, "keys": keys, **meta}, args.out)
    print(f"paper configuration: {len(keys['diffusion'])} tensors, {sum(np.prod(s) for _, s in keys['diffusion'])}")

    if args.gestaltheart or args.regression:
        checkpoints = {"diffusion": args.gestaltheart, "regression": args.regression}
        paper = record_paper(reference, {kind: path for kind, path in checkpoints.items() if path})
        golden.save_json("generative_paper", {**paper, **meta}, args.out)


if __name__ == "__main__":
    main()
