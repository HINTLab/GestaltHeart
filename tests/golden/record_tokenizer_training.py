#!/usr/bin/env python3
"""Record the golden outputs of the tokenizer training with the reference code.

    python tests/golden/record_tokenizer_training.py --reference <checkout of the tag `reference`> [--out <directory>]

For the paper's configuration and the cross-structure ablation, at small size (``tokenizer_training_settings.py``),
on CPU in float32.  Stored:

* the initial weights (seed ``INIT_SEED``) and the weights after a fixed perturbation, from which every run starts;
* one training step after ``torch.manual_seed(STEP_SEED)`` (random hard subsets): every logged term and metric, the
  loss, the gradient of every parameter; one validation step (evenly spaced subsets): every logged value;
* 20 optimizer steps through a Lightning ``Trainer`` (``32-true``, gradient clipping at 50, the optimizer and
  schedule of ``configure_optimizers``), after ``torch.manual_seed(RUN_SEED)``: the loss and the learning rates of
  each step, the final weights, and the metrics logged at the end;
* a validation pass of a ``Trainer`` over two batches: every logged metric.

The seeds, the four configuration files of the reference and the defaults of its training module go into
``tokenizer_training.json``; the arrays into ``tokenizer_training_<configuration>.npz``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # reproducible matrix products; before torch is imported
os.environ.setdefault("OMP_NUM_THREADS", "1")  # reductions summed in one order (tests/conftest.py)

import lightning.pytorch as pl  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402
import tokenizer_training_settings as settings  # noqa: E402

INIT_SEED, PERTURB_SEED, STEP_SEED, RUN_SEED = 1234, 99, 7, 2024
PERTURBATION = 0.05
# The output bias is then shifted so that the median signed distance predicted at the shared points of ``train_0``
# is this value: predictions of both signs, some beyond the clamps, both kinds of sign mismatch.
MEDIAN_PREDICTION = 0.1
REFERENCE_CONFIGS = (
    "configs/tokenizer/tokenizer.yaml",
    "configs/tokenizer/ablation_cross_structure_300ep.yaml",
    "configs/tokenizer/ablation_per_structure_300ep.yaml",
    "simulated_fragments/configs/tokenizer_imagecas10.yaml",
)


def perturb(module: pl.LightningModule) -> None:
    """Add fixed noise to every parameter, in the order of the state dict, then shift the output bias.

    The adapters and the output head start near zero: without the noise the outputs would not show a misplaced
    adapter, and the predictions would sit at one value.
    """
    generator = torch.Generator().manual_seed(PERTURB_SEED)
    with torch.no_grad():
        for _, parameter in module.named_parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * PERTURBATION)
        batch = settings.batch("train_0")
        module.eval()
        output = module(batch["surface_points"], batch["query_points"], batch["uniform_points"], batch["present_mask"])
        module.tokenizer.output_head[3].bias.add_(MEDIAN_PREDICTION - output["uniform_sdf"].median())


def metrics_arrays(prefix: str, metrics: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    return {f"{prefix}{name}": torch.as_tensor(value).detach().cpu().numpy().copy() for name, value in metrics.items()}


def record(module_class, tokenizer: dict, root: str) -> dict[str, np.ndarray]:
    def build() -> pl.LightningModule:
        return module_class(tokenizer=tokenizer, **settings.MODULE)

    torch.manual_seed(INIT_SEED)
    module = build()
    out = {f"init__{key}": value.numpy().copy() for key, value in module.tokenizer.state_dict().items()}
    perturb(module)
    state = {key: value.clone() for key, value in module.tokenizer.state_dict().items()}
    out.update({f"state__{key}": value.numpy().copy() for key, value in state.items()})

    # One training step and one validation step, outside a Trainer.
    logged = settings.capture_logs(module)
    module.train()
    torch.manual_seed(STEP_SEED)
    loss = module.training_step(settings.batch("train_0"), 0)
    loss.backward()
    out["step_loss"] = loss.detach().numpy().copy()
    out.update(metrics_arrays("step__", logged))
    out.update({f"grad__{key}": p.grad.numpy().copy() for key, p in module.tokenizer.named_parameters()})
    logged.clear()
    module.eval()
    with torch.no_grad():
        module.validation_step(settings.batch("val_1"), 0)
    out.update(metrics_arrays("valstep__", logged))

    # 20 optimizer steps.
    module = module_class(tokenizer=tokenizer, **{**settings.MODULE, **settings.SCHEDULE})
    module.tokenizer.load_state_dict(state, strict=True)
    steps = settings.Record()
    run = settings.trainer(root, [steps])
    torch.manual_seed(RUN_SEED)
    run.fit(module, train_dataloaders=settings.loader(settings.TRAIN_BATCHES, settings.reference_batch))
    out["run__loss"] = torch.stack(steps.losses).numpy()
    out["run__lr"] = np.asarray(steps.rates, dtype=np.float64)
    out.update({f"final__{key}": value.numpy().copy() for key, value in module.tokenizer.state_dict().items()})
    out.update(metrics_arrays("runlog__", dict(run.callback_metrics)))

    # A validation pass.
    module = build()
    module.tokenizer.load_state_dict(state, strict=True)
    check = settings.trainer(root, validation=True)
    check.validate(module, dataloaders=settings.loader(settings.VAL_BATCHES, settings.reference_batch), verbose=False)
    out.update(metrics_arrays("val__", dict(check.callback_metrics)))
    return out


def count_draws(function, *args) -> int:
    """How many times ``torch.randperm`` runs in ``function(*args)``."""
    original, calls = torch.randperm, []

    def counted(*a, **k):
        calls.append(1)
        return original(*a, **k)

    torch.randperm = counted
    try:
        function(*args)
    finally:
        torch.randperm = original
    return len(calls)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()

    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    import gestaltheart
    from gestaltheart.tokenizer.lightning_module import PureTokenizerLightningModule

    if not Path(gestaltheart.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {gestaltheart.__file__}, not from {reference}")
    torch.set_num_threads(1)
    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    meta = {"reference": commit, "torch": torch.__version__, "lightning": pl.__version__, "device": "cpu"}

    with tempfile.TemporaryDirectory(prefix="tokenizer_training_") as root:
        for name, tokenizer in settings.CONFIGS.items():
            arrays = record(PureTokenizerLightningModule, tokenizer, root)
            arrays["meta"] = np.asarray(json.dumps(meta))
            path = golden.save(f"tokenizer_training_{name}", arrays, args.out)
            print(f"{path}: loss of the 20 steps {arrays['run__loss'].round(4).tolist()}")

    module = PureTokenizerLightningModule(tokenizer=settings.TOKENIZER, **settings.MODULE)
    module.log = lambda *a, **k: None
    draws = count_draws(module.training_step, settings.batch("train_0"), 0)
    configs = {path: yaml.safe_load((reference / path).read_text()) for path in REFERENCE_CONFIGS}
    parameters = inspect.signature(PureTokenizerLightningModule.__init__).parameters
    defaults = {key: value.default for key, value in parameters.items() if key not in ("self", "tokenizer")}
    seeds = {"init": INIT_SEED, "perturb": PERTURB_SEED, "step": STEP_SEED, "run": RUN_SEED}
    perturbation = {"noise": PERTURBATION, "median_prediction": MEDIAN_PREDICTION}
    content = {**meta, "seeds": seeds, "perturbation": perturbation, "randperm_draws_per_step": draws}
    content.update(reference_configs=configs, reference_defaults=defaults)
    golden.save_json("tokenizer_training", content, args.out)
    print(f"torch.randperm draws in the training step of train_0: {draws}")


if __name__ == "__main__":
    main()
