"""Training of the generative model (Stage 2), and of its regression variants, on the latents of the tokenizer.

    python -m gestaltheart.generative.train --config configs/generative/gestaltheart.yaml [--config <variant>.yaml]
        --latents <latents> --output_dir <run> [--seed 43] [--visibility <design>.json] [--resume <run>/last.ckpt]

A variant file lists only what differs from the main configuration: a key of a block replaces the value of that key
(``examples.mixture`` is replaced whole).  The blocks, with the defaults of a key that no file gives (``DEFAULTS``):

    model       the architecture (``model.ModelConfig``; the slots and the latent shape come from the latents)
    examples    the mixture of training examples (``examples.ExamplePolicy``); ``parent_rules``, when given, must
                agree with the latents
    loss        objective (diffusion or regression); the noise levels of the diffusion loss, which the regression
                loss does not use; missing_as_background
    data        min_observed, repeat, holdout (chambers or pv_laa), visibility
    selection   checkpoint selection (``selection.py``): every_n_epochs (0: none), num_steps, max_cases,
                cases_per_dataset, target_slots, seed
    trainer     max_epochs, batch_size, lr, weight_decay, grad_clip, ema_decay

``sigma_data`` is the measured standard deviation of the latents (``latent_std`` of their manifest), and the parent
rules apply when the latents keep the derived parents.  One generator, seeded with the seed of the run, draws the
examples and the noise of training and validation; validation and checkpoint selection use the EMA weights.

Written to ``--output_dir``: ``provenance.json``; after every epoch ``metrics.jsonl`` (one line), ``last.pt`` and
``last.ckpt`` (to resume); ``best_gen.pt`` (lowest ``gen_relmse`` of checkpoint selection: the checkpoint of the
evaluations), ``best_rho.pt`` (highest ``gen_rho``), ``best.pt`` and ``best_loss.pt`` (lowest validation loss) when
they improve.  A ``.pt`` file holds the weights (``model``, ``ema``), the optimizer, ``generative_config`` (read by
``weights.load_generative``), ``provenance`` (with the holdout, ``provenance.source_holdout``) and ``config``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Any

import lightning.pytorch as pl
import torch
import yaml
from lightning.pytorch.callbacks import Callback

from gestaltheart.generative.data import LatentDataModule
from gestaltheart.generative.examples import ExamplePolicy
from gestaltheart.generative.loss import DiffusionLoss, RegressionLoss
from gestaltheart.generative.model import Denoiser, ModelConfig, Regressor
from gestaltheart.generative.selection import selection_scores
from gestaltheart.generative.weights import CONFIG_KEY, generative_config

BLOCKS = ("model", "examples", "loss", "data", "selection", "trainer")
NOISE_KEYS = ("log_sigma_mean", "log_sigma_std", "high_sigma_share", "high_log_sigma_mean", "high_log_sigma_std")
# The defaults of the reference command, for a key that no configuration file gives.
DEFAULTS: dict[str, Any] = {
    "seed": 42,
    "model": {},
    "examples": {},
    "loss": {"objective": "diffusion", "missing_as_background": False},
    "data": {"min_observed": 2, "repeat": None, "holdout": None, "visibility": None},
    "selection": {
        "every_n_epochs": 0,
        "num_steps": 16,
        "max_cases": 32,
        "cases_per_dataset": None,
        "target_slots": None,
        "seed": 1234,
    },
    "trainer": {
        "max_epochs": 200,
        "batch_size": 2,
        "lr": 1.0e-4,
        "weight_decay": 0.0,
        "grad_clip": 1.0,
        "ema_decay": 0.999,
    },
}
# The keys a block may have; those of ``model`` and ``examples`` are checked by the classes they build.
KEYS = {
    "loss": {"objective", "missing_as_background", *NOISE_KEYS},
    "data": set(DEFAULTS["data"]),
    "selection": set(DEFAULTS["selection"]),
    "trainer": set(DEFAULTS["trainer"]),
}


def read_config(paths: list[str | Path]) -> dict[str, Any]:
    """The main configuration with the variants applied, in order."""
    config: dict[str, Any] = {}
    for path in paths:
        variant = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        unknown = sorted(set(variant) - set(BLOCKS) - {"seed"})
        if unknown:
            raise ValueError(f"{path}: unknown blocks {unknown}; the blocks are {BLOCKS} and seed")
        for key, value in variant.items():
            if isinstance(value, dict):
                config.setdefault(key, {}).update(value)
            else:
                config[key] = value
    return config


def with_defaults(config: dict[str, Any]) -> dict[str, Any]:
    """``config`` with ``DEFAULTS`` for the keys it does not give; an unknown key is an error."""
    resolved: dict[str, Any] = {"seed": int(config.get("seed", DEFAULTS["seed"]))}
    for block in BLOCKS:
        given = dict(config.get(block) or {})
        unknown = sorted(set(given) - KEYS[block]) if block in KEYS else []
        if unknown:
            raise ValueError(f"unknown keys {unknown} in {block}; the keys are {sorted(KEYS[block])}")
        resolved[block] = {**DEFAULTS[block], **given}
    return resolved


class EMA:
    """Exponential moving average of the weights, the weights that sampling uses."""

    def __init__(self, model: torch.nn.Module, decay: float) -> None:
        self.decay = float(decay)
        self.shadow = copy.deepcopy(model).eval()
        for parameter in self.shadow.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        for shadow, live in zip(self.shadow.parameters(), model.parameters(), strict=True):
            shadow.mul_(self.decay).add_(live.detach(), alpha=1.0 - self.decay)
        for shadow, live in zip(self.shadow.buffers(), model.buffers(), strict=True):
            shadow.copy_(live)


class GenerativeModule(pl.LightningModule):
    """Trains ``model`` with ``objective``; validation and checkpoint selection use the EMA weights.

    ``selection``: the block of the configuration (``with_defaults``).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        objective,
        *,
        lr: float,
        weight_decay: float,
        ema_decay: float,
        seed: int,
        selection: dict[str, Any],
    ) -> None:
        super().__init__()
        self.model = model
        self.objective = objective
        self.ema = EMA(model, ema_decay)
        self.lr, self.weight_decay, self.seed = float(lr), float(weight_decay), int(seed)
        self.selection = dict(selection)
        self.annotated: dict[int, tuple[int, ...]] = {}
        self.generator: torch.Generator | None = None
        self.selection_this_epoch: dict[str, float] = {}

    def on_fit_start(self) -> None:
        self.annotated = dict(self.trainer.datamodule.annotated)
        self.generator = torch.Generator(device=self.device) if self.device.type == "cuda" else torch.Generator()
        self.generator.manual_seed(self.seed)
        self.ema.shadow.to(self.device).eval()

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)
        self.ema.update(self.model)  # after each optimizer step

    def _step(self, batch: dict[str, Any], stage: str) -> torch.Tensor:
        model = self.model if stage == "train" else self.ema.shadow
        loss, metrics = self.objective(
            model, batch["latents"], batch["observed"], batch["dataset"], self.annotated, self.generator
        )
        for name, value in metrics.items():
            if not torch.is_tensor(value) and value != value:
                continue
            value = value if torch.is_tensor(value) else torch.tensor(float(value), device=loss.device)
            self.log(
                f"{stage}/{name}",
                value,
                on_step=stage == "train",
                on_epoch=True,
                prog_bar=name == "loss",
                batch_size=int(batch["latents"].shape[0]),
            )
        return loss

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        return self._step(batch, "val")

    def on_validation_epoch_end(self) -> None:
        self.selection_this_epoch = {}
        every = int(self.selection["every_n_epochs"])
        if self.trainer.sanity_checking or every <= 0 or (int(self.current_epoch) + 1) % every != 0:
            return
        datamodule = self.trainer.datamodule
        per_dataset = self.selection["cases_per_dataset"]
        loader = datamodule.gate_dataloader(int(per_dataset)) if per_dataset else datamodule.val_dataloader()
        scores = selection_scores(
            self.ema.shadow,
            loader,
            device=self.device,
            num_steps=int(self.selection["num_steps"]),
            max_cases=int(self.selection["max_cases"]),
            target_slots=self.selection["target_slots"],
            seed=int(self.selection["seed"]),
            parent_rules=self.objective.examples.parent_rules,
        )
        self.selection_this_epoch = {key: float(value) for key, value in scores.items()}
        for key, value in scores.items():
            if value == value:
                self.log(f"val/{key}", float(value), on_step=False, on_epoch=True)

    def on_save_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        checkpoint["ema"] = self.ema.shadow.state_dict()  # not a submodule: Lightning does not save it

    def on_load_checkpoint(self, checkpoint: dict[str, Any]) -> None:
        if "ema" in checkpoint:
            self.ema.shadow.load_state_dict(checkpoint["ema"])


class CheckpointFiles(Callback):
    """After every training epoch: ``metrics.jsonl``, ``last.pt``, ``last.ckpt``, and the best files that improved.

    Written at the end of the training epoch, after validation and checkpoint selection of that epoch.
    """

    def __init__(self, output_dir: Path, config: dict[str, Any], generative: dict[str, Any], provenance: dict) -> None:
        super().__init__()
        self.output_dir, self.config = Path(output_dir), config
        self.generative, self.provenance = generative, provenance
        self.best = {"best_val": math.inf, "best_gen": math.inf, "best_rho": -math.inf}
        self._started = 0.0

    def state_dict(self) -> dict[str, float]:
        return dict(self.best)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.best.update({key: float(state_dict[key]) for key in self.best if key in state_dict})

    def on_train_epoch_start(self, trainer: pl.Trainer, module: GenerativeModule) -> None:
        self._started = time.time()

    def on_train_epoch_end(self, trainer: pl.Trainer, module: GenerativeModule) -> None:
        if trainer.sanity_checking:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        metrics = {
            key: float(value.item() if torch.is_tensor(value) else value)
            for key, value in trainer.callback_metrics.items()
            if torch.is_tensor(value) or isinstance(value, (int, float))
        }
        selected = dict(module.selection_this_epoch)
        # the scores of selection are those of this epoch: callback_metrics keeps the last logged ones
        metrics = {key: value for key, value in metrics.items() if not key.startswith("val/gen_")}
        metrics.update({f"val/{key}": value for key, value in selected.items()})
        metrics = {  # the epoch value only, not Lightning's _step / _epoch duplicates
            key: value
            for key, value in metrics.items()
            if not (key.endswith("_step") or key.endswith("_epoch"))
            or key.removesuffix("_step").removesuffix("_epoch") not in metrics
        }
        improved = self._improved(metrics.get("val/loss"), selected)
        state = self._state(trainer, module)
        names = {"best_val": ("best_loss.pt", "best.pt"), "best_gen": ("best_gen.pt",), "best_rho": ("best_rho.pt",)}
        for key, files in names.items():
            for name in files if key in improved else ():
                torch.save(state, self.output_dir / name)
        torch.save(state, self.output_dir / "last.pt")  # after the best files, so that it holds the current records
        trainer.save_checkpoint(self.output_dir / "last.ckpt")
        logged = {"best_val": "best/val_loss", "best_gen": "best/gen_relmse", "best_rho": "best/gen_rho"}
        for key, name in logged.items():
            if math.isfinite(self.best[key]):
                module.log(name, self.best[key], on_step=False, on_epoch=True)
        row = {
            "epoch": int(trainer.current_epoch),
            "seconds": round(time.time() - self._started, 1),
            **metrics,
            "best/val_loss": self.best["best_val"],
        }
        row.update({logged[key]: self.best[key] for key in ("best_gen", "best_rho") if math.isfinite(self.best[key])})
        with (self.output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        print(json.dumps(row, sort_keys=True), flush=True)

    def _improved(self, val_loss: float | None, selected: dict[str, float]) -> set[str]:
        improved = set()
        if val_loss is not None and val_loss < self.best["best_val"]:
            improved.add("best_val")
            self.best["best_val"] = float(val_loss)
        if selected and float(selected.get("gen_relmse", math.inf)) < self.best["best_gen"]:
            improved.add("best_gen")
            self.best["best_gen"] = float(selected["gen_relmse"])
        rho = float(selected.get("gen_rho", math.nan)) if selected else math.nan
        if rho == rho and rho > self.best["best_rho"]:
            improved.add("best_rho")
            self.best["best_rho"] = rho
        return improved

    def _state(self, trainer: pl.Trainer, module: GenerativeModule) -> dict[str, Any]:
        optimizer = trainer.optimizers[0] if trainer.optimizers else None
        return {
            "epoch": int(trainer.current_epoch),
            "model": module.model.state_dict(),
            "ema": module.ema.shadow.state_dict(),
            "optimizer": None if optimizer is None else optimizer.state_dict(),
            **self.best,
            CONFIG_KEY: self.generative,
            "provenance": self.provenance,
            "config": self.config,
        }


def build(config: dict[str, Any], datamodule: LatentDataModule) -> tuple[torch.nn.Module, Any, str]:
    """``(model, objective, kind)`` of a configuration (``with_defaults``), on the latents of ``datamodule``."""
    manifest = datamodule.manifest
    model_config = ModelConfig(
        num_slots=len(manifest["class_ids"]),
        tokens=int(manifest["tokens_per_part"]),
        channels=int(manifest["channels"]),
        sigma_data=float(manifest["latent_std"]),
        **config["model"],
    )
    examples = example_policy(config, datamodule.derived_parents)
    options = dict(config["loss"])
    kind = options.pop("objective")
    if kind == "diffusion":
        return Denoiser(model_config), DiffusionLoss(examples, model_config.sigma_data, **options), kind
    if kind == "regression":
        if options["missing_as_background"]:
            raise ValueError("the regression loss does not train missing slots as background")
        return Regressor(model_config), RegressionLoss(examples), kind
    raise ValueError(f"loss.objective must be diffusion or regression, got {kind!r}")


def example_policy(config: dict[str, Any], derived_parents: bool) -> ExamplePolicy:
    """The examples of a configuration, on latents that keep the derived parents or not."""
    options = dict(config["examples"])
    parent_rules = options.pop("parent_rules", None)
    if parent_rules is not None and bool(parent_rules) != bool(derived_parents):
        state = "keep" if derived_parents else "do not keep"
        raise ValueError(f"examples.parent_rules is {parent_rules}, but the latents {state} the derived parents")
    return ExamplePolicy(
        **options, parent_rules=bool(derived_parents), min_observed=int(config["data"]["min_observed"])
    )


def provenance(kind: str, model: torch.nn.Module, datamodule: LatentDataModule) -> dict[str, Any]:
    """What a checkpoint records of its training data (``provenance``), with the keys of the paper's checkpoints."""
    manifest, train = datamodule.manifest, datamodule.train_dataset
    return {
        "model_kind": kind,
        "sigma_data_used": float(model.config.sigma_data),
        "cache_latent_std": float(manifest["latent_std"]),
        "train_cases": len(getattr(train, "unique_cases", train.cases)),
        "train_items_per_epoch": len(train),
        "train_source_repeat": datamodule.repeat or None,
        "val_cases": len(datamodule.val_dataset),
        "dropped_train_cases": len(train.dropped),
        "source_class_sets": {str(d): list(slots) for d, slots in datamodule.annotated.items()},
        "source_overlaps": dict(datamodule.overlaps),
        "source_holdout": datamodule.holdout_record or None,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "stage1_checkpoint_sha256": manifest.get("stage1_checkpoint_sha256"),
        "stage2_source": manifest.get("stage2_source"),
        "processor_depth": manifest.get("processor_depth"),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", action="append", required=True, help="the main configuration, then variants")
    parser.add_argument("--latents", required=True, help="the latents (with manifest.json)")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=None, help="overrides the seed of the configuration")
    parser.add_argument("--visibility", default=None, help="a visibility design (overrides data.visibility)")
    parser.add_argument("--max_epochs", type=int, default=None)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--resume", default=None, help="last.ckpt of this run")
    return parser.parse_args(argv)


def configuration(args: argparse.Namespace) -> dict[str, Any]:
    """The configuration of a run: the files of ``--config``, the options that override them, the defaults."""
    config = read_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.visibility is not None:
        config.setdefault("data", {})["visibility"] = str(Path(args.visibility).resolve())
    if args.max_epochs is not None:
        config.setdefault("trainer", {})["max_epochs"] = args.max_epochs
    return with_defaults(config)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config = configuration(args)
    trainer_config, data, seed = config["trainer"], config["data"], config["seed"]
    pl.seed_everything(seed, workers=False)
    torch.manual_seed(seed)

    gpu = args.device == "cuda"
    datamodule = LatentDataModule(
        args.latents,
        batch_size=int(trainer_config["batch_size"]),
        min_observed=int(data["min_observed"]),
        holdout=data["holdout"],
        visibility=data["visibility"],
        repeat=data["repeat"],
        num_workers=args.num_workers,
        pin_memory=gpu,
    )
    datamodule.setup("fit")
    model, objective, kind = build(config, datamodule)  # the initial weights: after the seed and the data
    module = GenerativeModule(
        model,
        objective,
        lr=float(trainer_config["lr"]),
        weight_decay=float(trainer_config["weight_decay"]),
        ema_decay=float(trainer_config["ema_decay"]),
        seed=seed,
        selection=config["selection"],
    )
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.resume is not None:
        resumed = torch.load(args.resume, map_location="cpu", weights_only=False)
        if (resumed.get("config") or {}).get("data", {}).get("holdout") != data.get("holdout"):
            raise SystemExit(f"{args.resume} was trained with another holdout")
    recorded = provenance(kind, model, datamodule)
    generative = generative_config(kind, model.config)
    (out / "provenance.json").write_text(
        json.dumps(
            {**recorded, "case_visibility": datamodule.visibility_record or None, CONFIG_KEY: generative},
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    trainer = pl.Trainer(
        accelerator="gpu" if gpu else "cpu",
        devices=1,
        precision="32-true",
        max_epochs=int(trainer_config["max_epochs"]),
        gradient_clip_val=float(trainer_config["grad_clip"]),
        num_sanity_val_steps=0,
        enable_progress_bar=False,
        enable_checkpointing=False,
        default_root_dir=str(out),
        logger=False,
        callbacks=[CheckpointFiles(out, config, generative, recorded)],
        log_every_n_steps=1,
    )
    trainer.fit(module, datamodule=datamodule, ckpt_path=args.resume)


if __name__ == "__main__":
    main()
