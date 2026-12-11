r"""Stage 1 of the simulated fragments: the tokenizer of the ten ImageCAS structures, trained from random
initialization on eight GPUs (``configs/tokenizer/simulated_fragments.yaml``).

    torchrun --nproc-per-node=8 -m experiments.simulated_fragments.tokenizer \
        --config configs/tokenizer/tokenizer.yaml --config configs/tokenizer/simulated_fragments.yaml \
        --data.root <point data> [--mode smoke] [--resume <output>/checkpoints/last.ckpt]

The configuration is parsed as ``gestaltheart.tokenizer.train`` parses it, and any key can be overridden on the
command line.  The training then differs from that command as the paper's run did:

- each GPU reads its own shard of the training cases, and the validation batches are fixed, each evaluated once by
  one GPU (``FragmentPointDataModule``);
- DDP finds unused parameters and does not broadcast buffers;
- two checkpoints: the best on ``val/exclusive_iou`` (the tokenizer of the paper is ``best-epoch=7611-iou=0.86723``)
  and the latest every 550 steps (``last.ckpt``);
- ``trainer.max_time`` applies to each allocation.  A run that stops before ``trainer.max_steps`` is resumed with
  ``--resume``.

Outputs go to ``<trainer.default_root_dir>/<mode>``.  ``--mode smoke`` trains two batches of one epoch.  The latents
of the selected checkpoint are written by ``python -m experiments.simulated_fragments.latents``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import torch
import torch.distributed as dist
from lightning.pytorch.callbacks import Callback, ModelCheckpoint, Timer
from lightning.pytorch.cli import LightningCLI
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.plugins.environments import TorchElasticEnvironment
from lightning.pytorch.strategies import DDPStrategy
from torch.utils.data import BatchSampler, DataLoader, DistributedSampler

from gestaltheart.tokenizer.data import PointDataModule, collate
from gestaltheart.tokenizer.train import TokenizerModule

ROLLING_EVERY = 550  # optimizer steps between two resumable checkpoints


class ExactValidationBatches(BatchSampler):
    """Fixed validation batches dealt to the GPUs in turn: each batch is evaluated once, whatever the GPU count."""

    def __init__(self, count: int, batch_size: int, rank: int, world_size: int) -> None:
        super().__init__(range(count), batch_size, drop_last=False)
        batches = [list(range(start, min(start + batch_size, count))) for start in range(0, count, batch_size)]
        self.batches = batches[rank::world_size]
        if not self.batches:
            raise ValueError("every GPU must receive at least one validation batch")

    def __iter__(self):
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


def rank_and_size() -> tuple[int, int]:
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


class FragmentPointDataModule(PointDataModule):
    """``PointDataModule`` whose loaders shard the cases over the GPUs.  Training: a ``DistributedSampler`` shuffled
    with the seed of the data and the epoch, the last shard padded with repeated cases.  Validation:
    ``ExactValidationBatches``."""

    def _options(self) -> dict[str, Any]:
        workers = self.num_workers > 0
        return {
            "num_workers": self.num_workers,
            "prefetch_factor": self.prefetch_factor if workers else None,
            "persistent_workers": self.persistent_workers if workers else False,
            "pin_memory": self.pin_memory,
            "collate_fn": collate,
        }

    def train_dataloader(self) -> DataLoader:
        if self.train_dataset is None:
            self.setup("fit")
        rank, size = rank_and_size()
        sampler = DistributedSampler(
            self.train_dataset, num_replicas=size, rank=rank, shuffle=True, seed=self.seed, drop_last=False
        )
        return DataLoader(self.train_dataset, batch_size=self.batch_size, sampler=sampler, **self._options())

    def val_dataloader(self) -> DataLoader:
        if self.val_dataset is None:
            self.setup("fit")
        rank, size = rank_and_size()
        batches = ExactValidationBatches(len(self.val_dataset), self.batch_size, rank, size)
        return DataLoader(self.val_dataset, batch_sampler=batches, **self._options())


class AllocationTimer(Timer):
    """``Timer`` whose allowance starts again with every allocation: a resumed run does not inherit the time used."""

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict({})


def ddp_strategy() -> DDPStrategy:
    return DDPStrategy(
        find_unused_parameters=True,
        broadcast_buffers=False,
        timeout=datetime.timedelta(minutes=10),
        cluster_environment=TorchElasticEnvironment(),
    )


class _ParseOnly(LightningCLI):
    """The parser of ``gestaltheart.tokenizer.train``, without building the model, the data or the trainer."""

    def instantiate_classes(self) -> None:
        pass


def read_config(arguments: Sequence[str]) -> dict[str, Any]:
    """The configuration of ``--config`` files and overrides, as ``gestaltheart.tokenizer.train`` reads it."""
    parsed = _ParseOnly(TokenizerModule, FragmentPointDataModule, run=False, args=list(arguments))
    return parsed.config.as_dict()


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1) + "\n")
    temporary.replace(path)


class RunRecord(Callback):
    """``environment.json``, ``progress.json`` after each validation, and on the end of training ``final.ckpt`` and
    ``COMPLETE.json`` (or ``interrupted.ckpt`` and ``INCOMPLETE.json`` before ``max_steps``)."""

    def __init__(self, output: Path, config: dict[str, Any], max_steps: int) -> None:
        self.output, self.config, self.max_steps, self.started = output, config, max_steps, time.monotonic()

    def on_train_start(self, trainer: pl.Trainer, module: pl.LightningModule) -> None:
        if trainer.is_global_zero:
            write_json(self.output / "environment.json", {"config": self.config, "torch": torch.__version__})

    def on_validation_end(self, trainer: pl.Trainer, module: pl.LightningModule) -> None:
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        metrics = {k: float(v) for k, v in trainer.callback_metrics.items() if k.startswith("val/") and v.numel() == 1}
        if not math.isfinite(metrics.get("val/exclusive_iou", math.nan)):
            raise RuntimeError("validation gave no finite val/exclusive_iou")
        progress = {"epoch": trainer.current_epoch, "global_step": trainer.global_step, "metrics": metrics}
        write_json(self.output / "progress.json", progress | {"seconds": time.monotonic() - self.started})

    def on_train_end(self, trainer: pl.Trainer, module: pl.LightningModule) -> None:
        complete = trainer.global_step == self.max_steps
        best = next(c for c in trainer.checkpoint_callbacks if c.monitor == "val/exclusive_iou")
        name = "final.ckpt" if complete else "interrupted.ckpt"
        trainer.save_checkpoint(self.output / "checkpoints" / name)
        if trainer.is_global_zero:
            record = {"complete": complete, "global_step": trainer.global_step, "epoch": trainer.current_epoch}
            record |= {"best_checkpoint": best.best_model_path, "best_score": float(best.best_model_score or math.nan)}
            write_json(self.output / ("COMPLETE.json" if complete else "INCOMPLETE.json"), record)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("smoke", "train"), default="train")
    parser.add_argument("--resume", type=Path, default=None, help="last.ckpt of this run")
    args, rest = parser.parse_known_args(argv)
    config = read_config(rest)
    trainer_config = dict(config["trainer"])
    world = int(trainer_config["devices"]) * int(trainer_config["num_nodes"])
    if int(os.environ.get("WORLD_SIZE", "1")) != world:
        raise RuntimeError(f"launch with torchrun --nproc-per-node={world} (trainer.devices)")
    pl.seed_everything(config["seed_everything"], workers=True)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")

    output = Path(trainer_config["default_root_dir"]) / args.mode
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    if args.resume is None and any(checkpoints.glob("*.ckpt")):
        raise RuntimeError(f"{checkpoints} has checkpoints: start a new run or pass --resume")
    if args.resume is not None:
        if args.mode != "train" or args.resume.resolve().parent != checkpoints.resolve():
            raise ValueError("--resume takes a checkpoint of this run's training")
        if json.loads((output / "environment.json").read_text())["config"] != config:
            raise ValueError("the configuration differs from that of the run")

    model_config = dict(config["model"])
    for key in ("callbacks", "logger", "strategy"):
        trainer_config.pop(key, None)
    max_time = trainer_config.pop("max_time", None)
    if args.mode == "smoke":
        model_config.update(warmup_epochs=0, max_epochs=1)
        trainer_config.update(max_epochs=1, max_steps=-1, limit_train_batches=2, check_val_every_n_epoch=1)
        max_time = None
    best = ModelCheckpoint(
        dirpath=checkpoints,
        filename="best-epoch={epoch:04d}-iou={val/exclusive_iou:.5f}",
        monitor="val/exclusive_iou",
        mode="max",
        save_top_k=1,
        save_last=False,
        auto_insert_metric_name=False,
        save_on_train_epoch_end=False,
    )
    rolling = ModelCheckpoint(  # unmonitored: it keeps advancing after the best stops improving
        dirpath=checkpoints,
        filename="resume-step={step:08d}",
        monitor=None,
        save_top_k=1,
        save_last="link",
        auto_insert_metric_name=False,
        every_n_train_steps=ROLLING_EVERY,
        save_on_train_epoch_end=False,
    )
    max_steps = 2 if args.mode == "smoke" else int(trainer_config["max_steps"])
    callbacks = [best, rolling, AllocationTimer(duration=max_time), RunRecord(output, config, max_steps)]
    logger = CSVLogger(str(output), name="metrics", version=f"job-{os.environ.get('SLURM_JOB_ID', 'manual')}")
    trainer = pl.Trainer(**trainer_config, strategy=ddp_strategy(), callbacks=callbacks, logger=logger)
    model = TokenizerModule(**model_config)
    data = FragmentPointDataModule(**config["data"])
    trainer.fit(model, datamodule=data, ckpt_path=None if args.resume is None else str(args.resume))
    if trainer.global_step != max_steps:
        raise RuntimeError(f"stopped at step {trainer.global_step} of {max_steps}: resume with --resume")


if __name__ == "__main__":
    main()
