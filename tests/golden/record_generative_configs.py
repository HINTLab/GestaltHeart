#!/usr/bin/env python3
"""Record the golden of the configurations: what the reference trains with, for each of its 42 configurations.

    python tests/golden/record_generative_configs.py --reference <checkout of the tag `reference`> [--out <directory>]

For every file of ``configs/generative/`` of the reference, the settings its training command resolves, with the
reference code and its defaults: the model configuration, the loss as built (its type and attributes, the mixture
normalized, the parent rules of the latents), the arguments of the data module, the generation gate and the trainer.
Stored in ``generative_configs.json``; ``test_golden_generative_configs.py`` checks that ``scripts/04_generative.sh``
with ``configs/generative/`` gives the same for each.
"""

from __future__ import annotations

import argparse
import dataclasses
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import golden  # noqa: E402

# The latents of the paper: with the derived parents, and the view without them
LATENTS = {
    "phase4_E_latent_cache_c96_mm": {"class_ids": list(range(1, 32)), "exclude_source_class_ids": None},
    "phase4_E_latent_cache_c96_mm_d11off_from_on": {
        "class_ids": list(range(1, 32)),
        "exclude_source_class_ids": {"imagecas": [14], "whs3d": [14, 15]},
    },
}
SMALL_MODEL = {"num_parts": 31, "tokens_per_part": 2, "channels": 2, "model_dim": 16, "heads": 2, "dim_head": 8}


def resolve(config: dict[str, Any]) -> dict[str, Any]:
    """The settings of a configuration as the training command of the reference resolves them."""
    from gestaltheart.generative.data.source_holdout import normalise_source_holdout
    from gestaltheart.generative.lightning_module import resolve_model_and_loss
    from gestaltheart.generative.models import Stage2ModelConfig
    from gestaltheart.generative.train import resolve_d11_loss

    cache = dict(config.get("cache") or {})
    latents = Path(cache["latent_cache_root"]).name
    model = dataclasses.asdict(Stage2ModelConfig(**config["model"]))
    loss_config = resolve_d11_loss(dict(config.get("loss") or {}), LATENTS[latents])
    auto_sigma_data = bool(config.get("auto_sigma_data", True))
    # the loss alone: a small network instead of the model of the configuration, which only gives sigma_data
    _, loss = resolve_model_and_loss(SMALL_MODEL, loss_config, latent_std=1.0, auto_sigma_data=auto_sigma_data)
    attributes = {key: value for key, value in vars(loss).items() if key != "derived_parents"}
    attributes["parent_rules"] = loss.derived_parents is not None
    trainer = dict(config.get("trainer") or {})
    gate = dict(config.get("generation_gate") or {})
    visibility = cache.get("case_visibility")
    return {
        "seed": int(config.get("seed", 42)),
        "route": config.get("route", "conditional_single_target"),
        "auto_sigma_data": auto_sigma_data,
        "model": model,
        "loss_type": type(loss).__name__,
        "loss": attributes,
        "latents": latents,
        "data": {  # the arguments of Stage2DataModule in the reference command, with its defaults
            "train_split": str(cache.get("train_split", "train")),
            "val_split": str(cache.get("val_split", "val")),
            "min_available": int(cache.get("min_available", 2)),
            "require_class_ids": cache.get("require_class_ids"),
            "train_fraction": float(cache.get("train_fraction", 1.0)),
            "pseudo_hetero_variant": cache.get("pseudo_hetero_variant"),
            "source_holdout": normalise_source_holdout(cache.get("source_holdout")),
            "train_source_repeat": cache.get("train_source_repeat"),
            "case_visibility": None if visibility is None else Path(visibility).name,
        },
        "gate": {  # with the defaults of Stage2LightningModule
            "every_n_epochs": int(gate.get("every_n_epochs", 0)),
            "cases_per_source": gate.get("cases_per_source"),
            "num_steps": int(gate.get("num_steps", 16)),
            "max_cases": int(gate.get("max_cases", 32)),
            "target_class_ids": gate.get("target_class_ids"),
            "seed": int(gate.get("seed", 1234)),
            "extra_num_steps": list(gate.get("extra_num_steps") or []),
        },
        "trainer": {  # with the defaults of the reference command
            "max_epochs": int(trainer.get("max_epochs", 200)),
            "batch_size": int(trainer.get("batch_size", 2)),
            "lr": float(trainer.get("lr", 1e-4)),
            "weight_decay": float(trainer.get("weight_decay", 0.0)),
            "ema_decay": float(trainer.get("ema_decay", 0.999)),
            "grad_clip": float(trainer.get("grad_clip", 1.0)),
            "accumulate_grad_batches": int(trainer.get("accumulate_grad_batches", 1)),
            "precision": str(trainer.get("precision", "32-true")),
            "devices": trainer.get("devices", 1),
        },
        "other_blocks": sorted(
            set(config) - {"seed", "route", "wandb", "cache", "model", "loss", "generation_gate", "trainer"}
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    reference = args.reference.resolve()
    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    sys.path.insert(0, str(reference))
    root = reference / "configs" / "generative"
    found = {}
    for path in sorted(root.rglob("*.yaml")):
        name = path.relative_to(root).as_posix()
        found[name] = resolve(yaml.safe_load(path.read_text(encoding="utf-8")))
        print(name, found[name]["loss_type"], found[name]["loss"]["mask_policy"])
    golden.save_json("generative_configs", {"configs": found, "reference": commit}, args.out)
    print(f"{len(found)} configurations")


if __name__ == "__main__":
    main()
