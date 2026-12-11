r"""Fine-tune the tokenizer of the simulated fragments into GH (Stage 1 only): one stage, final weights.

    torchrun --nproc-per-node=4 -m experiments.simulated_fragments.stage1_only.train \
        --config configs/tokenizer/tokenizer.yaml --config configs/tokenizer/simulated_fragments.yaml \
        --data.root <point data> --tokenizer <tokenizer checkpoint> --epochs 120 \
        --out <workdir>/train/stage1_only/seed42/e120 [--init <previous stage>/stage1_only.pt] \
        [--seed_everything 43] [--mode smoke]

The paper trains three stages on four GPUs: 120 epochs from the tokenizer, then 360 and 360 more, each started from
the weights of the stage before (``--init``) with a fresh optimizer and schedule.  The weights after the third stage
(840 epochs) are those of Table S16.  Seeds 43 and 44 set ``seed_everything``.  Learning rate 3e-5 after five
warm-up epochs, 1e-3 for the label embedding, validation and a checkpoint every 20 epochs; the loss, data and model
are those of the configuration of the tokenizer, whose ``trainer`` section is not used.  A stage that stops early is
resumed from ``<out>/checkpoints/last.ckpt``.  Writes ``<out>/stage1_only.pt`` (``tokenizer_state``: the weights of
the labelled tokenizer) and ``<out>/COMPLETE.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from experiments.simulated_fragments.stage1_only.model import CompletionModule, add_labels
from experiments.simulated_fragments.structures import POSITION, read_visibility
from experiments.simulated_fragments.tokenizer import FragmentPointDataModule, ddp_strategy, read_config, write_json
from gestaltheart.tokenizer.weights import read_weights


class ValidationRecord(Callback):
    """``val_history.json``: the validation metrics after each validation."""

    def __init__(self, out: Path) -> None:
        self.out, self.started = out, time.monotonic()

    def on_validation_end(self, trainer: pl.Trainer, module: pl.LightningModule) -> None:
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        metrics = {k: float(v) for k, v in trainer.callback_metrics.items() if k.startswith("val/") and v.numel() == 1}
        path = self.out / "val_history.json"
        rows = json.loads(path.read_text()) if path.exists() else []
        rows.append({"epoch": trainer.current_epoch, "step": trainer.global_step, "metrics": metrics})
        write_json(path, rows)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True, type=Path, help="checkpoint of the tokenizer to fine-tune")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--init", type=Path, default=None, help="stage1_only.pt of the stage before")
    parser.add_argument("--learning_rate", type=float, default=3e-5)
    parser.add_argument("--label_learning_rate", type=float, default=1e-3)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--every", type=int, default=20, help="epochs between validations and checkpoints")
    parser.add_argument("--mode", choices=("smoke", "train"), default="train")
    args, rest = parser.parse_known_args(argv)
    config = read_config(rest)
    pl.seed_everything(config["seed_everything"], workers=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    smoke = args.mode == "smoke"
    epochs = 1 if smoke else args.epochs

    model_config = dict(config["model"])
    model_config.update(learning_rate=args.learning_rate, warmup_epochs=0 if smoke else args.warmup_epochs)
    model_config.update(max_epochs=epochs)
    tokenizer_config, state, _ = read_weights(args.tokenizer)
    if dict(tokenizer_config) != dict(model_config["tokenizer"]):
        raise ValueError("the checkpoint is not a tokenizer of this configuration")
    module = CompletionModule(**model_config)
    module.tokenizer.load_state_dict(state, strict=True)
    add_labels(module.tokenizer)
    if args.init is not None:
        module.tokenizer.load_state_dict(torch.load(args.init, map_location="cpu")["tokenizer_state"], strict=True)
    shown = {case: [POSITION[slot] for slot in slots] for case, slots in read_visibility().items()}
    module.setup_completion(shown, args.label_learning_rate)
    data = FragmentPointDataModule(**config["data"])

    world = int(os.environ.get("WORLD_SIZE", "1"))
    checkpoints = args.out / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=world,
        num_nodes=1,
        precision="bf16-mixed",
        max_epochs=epochs,
        limit_train_batches=2 if smoke else 1.0,
        limit_val_batches=2 if smoke else 1.0,
        check_val_every_n_epoch=1 if smoke else args.every,
        num_sanity_val_steps=0,
        gradient_clip_val=50.0,
        use_distributed_sampler=False,
        enable_progress_bar=False,
        log_every_n_steps=20,
        strategy=ddp_strategy() if world > 1 else "auto",
        callbacks=[
            ModelCheckpoint(
                dirpath=checkpoints, filename="resume-{epoch:04d}", save_last=True, every_n_epochs=args.every
            ),
            ValidationRecord(args.out),
        ],
        logger=CSVLogger(str(args.out), name="metrics", version=f"job-{os.environ.get('SLURM_JOB_ID', 'manual')}"),
    )
    last = checkpoints / "last.ckpt"
    started = time.monotonic()
    trainer.fit(module, datamodule=data, ckpt_path=str(last) if last.exists() else None)
    if trainer.is_global_zero:
        record = {"tokenizer": str(args.tokenizer), "init": None if args.init is None else str(args.init)}
        record |= {"epochs": epochs, "global_step": trainer.global_step, "seed": config["seed_everything"]}
        torch.save({"tokenizer_state": module.tokenizer.state_dict(), **record}, args.out / "stage1_only.pt")
        label_norm = float(module.tokenizer.point_embed.label.weight.norm())
        complete = record | {"seconds": time.monotonic() - started, "label_embedding_norm": label_norm}
        write_json(args.out / "COMPLETE.json", complete)


if __name__ == "__main__":
    main()
