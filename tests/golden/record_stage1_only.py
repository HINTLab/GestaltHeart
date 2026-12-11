#!/usr/bin/env python3
"""Record the golden of GH (Stage 1 only) with the reference code (``simulated_fragments/s1c/model.py``).

    python tests/golden/record_stage1_only.py --reference <checkout of the tag `reference`> [--out <directory>]

For the small ten-slot tokenizer of ``stage1_only_settings.py``, on CPU in float32.  Stored
(``stage1_only.json`` and ``.npz``):

* ``labeled_union`` on the draws of ``UNIONS``, and the next numbers of its generator;
* the initial weights with the label embedding (seed ``INIT_SEED``), and the weights after a fixed perturbation
  (the label embedding is no longer zero), from which every run starts;
* the completion batches: of each training batch after ``torch.manual_seed``, with the next numbers of the global
  generator, and of each validation batch;
* one training step after ``torch.manual_seed(STEP_SEED)``: the loss, every logged value, the gradient of every
  parameter; one validation step: every logged value;
* the parameter groups of ``configure_optimizers`` (names, learning rates, weight decay);
* ``STEPS`` optimizer steps through a Lightning ``Trainer`` after ``torch.manual_seed(RUN_SEED)``: the loss and the
  learning rate of each group at each step, the final weights, the last logged values; a validation pass.
"""

from __future__ import annotations

import argparse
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

sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import golden  # noqa: E402

from tests.golden import stage1_only_settings as settings  # noqa: E402
from tests.golden import tokenizer_training_settings as base  # noqa: E402

INIT_SEED, PERTURB_SEED, BATCH_SEED, STEP_SEED, RUN_SEED = 1234, 99, 5, 7, 2024
PERTURBATION = 0.05


def perturb(module: pl.LightningModule) -> None:
    """Add fixed noise to every parameter, in the order of the state dict."""
    generator = torch.Generator().manual_seed(PERTURB_SEED)
    with torch.no_grad():
        for _, parameter in module.named_parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * PERTURBATION)


def arrays_of(prefix: str, values: dict) -> dict[str, np.ndarray]:
    return {f"{prefix}{name}": torch.as_tensor(v).detach().cpu().numpy().copy() for name, v in values.items()}


def trainer(root: str, callbacks: list[pl.Callback] | None = None, *, validation: bool = False) -> pl.Trainer:
    """The Trainer of the ``STEPS`` steps (CPU, float32, clipping at 50, no validation), or of a validation pass."""
    return pl.Trainer(
        accelerator="cpu",
        devices=1,
        precision="32-true",
        gradient_clip_val=50.0,
        max_steps=settings.STEPS,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=None if validation else 0,
        default_root_dir=root,
        callbacks=callbacks,
    )


def loader(names: tuple[str, ...]) -> torch.utils.data.DataLoader:
    batches = base.FixedBatches([settings.batch(name) for name in names])
    return torch.utils.data.DataLoader(batches, batch_size=None, shuffle=False)


def record(model, root: str) -> tuple[dict[str, np.ndarray], dict]:
    def build(**schedule) -> pl.LightningModule:
        module = model.CompletionModule(tokenizer=settings.TOKENIZER, **{**settings.MODULE, **schedule})
        model.add_labels(module.tokenizer)
        module.setup_completion(settings.SHOWN, settings.LABEL_LEARNING_RATE)
        return module

    out: dict[str, np.ndarray] = {}
    for index, (seed, sizes, known, count) in enumerate(settings.UNIONS):
        generator = torch.Generator().manual_seed(seed)
        out[f"union_{index}"] = model.labeled_union(settings.union_points(seed, sizes), known, count, generator).numpy()
        out[f"union_{index}__after"] = torch.rand(3, generator=generator).numpy()

    torch.manual_seed(INIT_SEED)
    module = build()
    out.update(arrays_of("init__", module.tokenizer.state_dict()))
    perturb(module)
    state = {key: value.clone() for key, value in module.tokenizer.state_dict().items()}
    out.update(arrays_of("state__", state))

    for index, name in enumerate(settings.TRAIN_BATCHES):
        torch.manual_seed(BATCH_SEED + index)
        made = module.completion_batch(settings.batch(name), "train")
        out[f"batch__{name}__points"] = made["surface_points"].numpy()
        out[f"batch__{name}__present"] = made["present_mask"].numpy()
        out[f"batch__{name}__after"] = torch.rand(3).numpy()
    for name in settings.VAL_BATCHES:
        made = module.completion_batch(settings.batch(name), "val")
        out[f"batch__{name}__points"] = made["surface_points"].numpy()
        out[f"batch__{name}__present"] = made["present_mask"].numpy()

    # One training step and one validation step, outside a Trainer.
    logged = base.capture_logs(module)
    module.train()
    torch.manual_seed(STEP_SEED)
    loss = module.training_step(settings.batch("train_0"), 0)
    loss.backward()
    out["step_loss"] = loss.detach().numpy().copy()
    out.update(arrays_of("step__", logged))
    out.update({f"grad__{key}": p.grad.numpy().copy() for key, p in module.tokenizer.named_parameters()})
    logged.clear()
    module.eval()
    with torch.no_grad():
        module.validation_step(settings.batch("val_1"), 0)
    out.update(arrays_of("valstep__", logged))

    # The parameter groups.
    module = build(**settings.SCHEDULE)
    names = {id(p): name for name, p in module.named_parameters()}
    optimizer = module.configure_optimizers()["optimizer"]
    groups = [
        {
            "names": [names[id(p)] for p in group["params"]],
            "lr": group["lr"],
            "initial_lr": group.get("initial_lr"),
            "weight_decay": group["weight_decay"],
            "betas": list(group["betas"]),
        }
        for group in optimizer.param_groups
    ]

    # STEPS optimizer steps.
    module.tokenizer.load_state_dict(state, strict=True)
    steps = base.Record()
    run = trainer(root, [steps])
    torch.manual_seed(RUN_SEED)
    run.fit(module, train_dataloaders=loader(settings.TRAIN_BATCHES))
    out["run__loss"] = torch.stack(steps.losses).numpy()
    out["run__lr"] = np.asarray(steps.rates, dtype=np.float64)
    out.update(arrays_of("final__", module.tokenizer.state_dict()))
    out.update(arrays_of("runlog__", dict(run.callback_metrics)))

    # A validation pass.
    module = build()
    module.tokenizer.load_state_dict(state, strict=True)
    check = trainer(root, validation=True)
    check.validate(module, dataloaders=loader(settings.VAL_BATCHES), verbose=False)
    out.update(arrays_of("val__", dict(check.callback_metrics)))
    return out, {"groups": groups}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()

    reference = args.reference.resolve()
    sys.path[:0] = [str(reference), str(reference / "simulated_fragments")]
    os.environ["GESTALTHEART_WORKSPACE"] = tempfile.mkdtemp()
    from s1c import model

    import gestaltheart

    for module in (gestaltheart, model):
        if not Path(module.__file__).resolve().is_relative_to(reference):
            raise SystemExit(f"{module.__name__} was imported from {module.__file__}, not from {reference}")
    torch.set_num_threads(1)
    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    meta = {"reference": commit, "torch": torch.__version__, "lightning": pl.__version__, "device": "cpu"}

    with tempfile.TemporaryDirectory(prefix="stage1_only_") as root:
        arrays, tables = record(model, root)
    arrays["meta"] = np.asarray(json.dumps(meta))
    path = golden.save("stage1_only", arrays, args.out)
    seeds = {"init": INIT_SEED, "perturb": PERTURB_SEED, "batch": BATCH_SEED, "step": STEP_SEED, "run": RUN_SEED}
    golden.save_json("stage1_only", {**meta, "seeds": seeds, "perturbation": PERTURBATION, **tables}, args.out)
    print(f"{path}: loss of the {settings.STEPS} steps {arrays['run__loss'].round(4).tolist()}")
    print("learning rates of the steps", arrays["run__lr"].tolist())


if __name__ == "__main__":
    main()
