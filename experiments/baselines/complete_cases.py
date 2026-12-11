r"""VecHeart, complete cases (Table 3, oracle row): a regression model trained on the complete ImageCAS cases.

The model knows only the ten slots that ImageCAS annotates (``MODEL_SLOTS``), so every request is restricted to
them: the conditions are the slots of the case among them, the targets the six chambers.  This command scores the
silver chambers of TotalSeg as ``experiments.completion.silver`` does (one deterministic sample, raw and
scale_shift); ``silver table`` reads the run.  The holdout rows of this model are made by
``experiments.completion.holdout_controls sample --allow_unheld --num_samples 1`` (it saw the withheld structures
annotated in training: oracle scores).

    python -m experiments.baselines.complete_cases --tokenizer <weights> --model <best_gen.pt> \
        --points <point data> --latents <latents> --masks <masks> --silver <silver> --split_file <split> \
        --split test --shard i --n_shards N --output <silver results>/<run>
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import torch

from experiments.completion.holdout import now
from experiments.completion.requests import case_latents, decode, read_case
from experiments.completion.silver import (
    SIX,
    empty_scores,
    load_bool,
    score_chambers,
    silver_masks,
    totalseg_cases,
)
from gestaltheart import structures
from gestaltheart.evaluation.references import mask_directory
from gestaltheart.generative.completion import SEED, complete
from gestaltheart.generative.sampler import request_generator
from gestaltheart.generative.weights import load_generative
from gestaltheart.tokenizer.weights import load_tokenizer

IMAGECAS = structures.dataset("imagecas")
# the slots of the model: those of ImageCAS without the derived heart
MODEL_SLOTS = tuple(s for s in IMAGECAS.slots if s not in IMAGECAS.derived_parents)


@torch.no_grad()
def run(args: argparse.Namespace) -> None:
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    device = next(tokenizer.parameters()).device
    model = load_generative(args.model, args.device)
    if not getattr(model, "regression", False):
        raise SystemExit("expected the regression model of VecHeart, complete cases")
    slot_ids = list(tokenizer.slot_ids)
    targets = [slot_ids.index(s) for s in SIX]
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in totalseg_cases(args.split_file, args.split)[args.shard :: args.n_shards]:
        case = read_case(args.points, name)
        latents, present = case_latents(args.latents, args.split, name, tokenizer)
        condition = (present & torch.tensor([s in MODEL_SLOTS for s in slot_ids])).reshape(1, -1).to(device)
        target = torch.zeros_like(condition)
        target[0, targets] = True
        generator = request_generator(name, targets[0], SEED, 0, device=device)
        completed = complete(model, latents.to(device), condition, target, generator)
        masks = {s: decode(tokenizer, completed, case, [s])[..., 0] for s in SIX}
        silver = silver_masks(args.silver, name)
        per_class, extra = empty_scores(SIX, silver)
        score_chambers(
            masks, SIX, silver, load_bool(mask_directory(args.masks, name) / "class_14.nii.gz"), per_class, extra
        )
        conditions = [s for s, flag in zip(slot_ids, condition[0].tolist(), strict=True) if flag]
        row = {"case_id": name, "n_samples": 1, "chambers_generated": sorted(masks), "condition_class_ids": conditions}
        row.update(target_class_ids=list(SIX), per_class=per_class)
        rows.append(row)
    content = {"schema_version": "ts_silver_mm_score_v1", "variant": "vhs", "created_at": now()}
    content.update(stage2_checkpoint=str(args.model), deterministic=True, num_samples=1)
    content.update(model_classes=list(MODEL_SLOTS), n_rows=len(rows), rows=rows)
    (args.output / f"shard_{args.shard:02d}.json").write_text(json.dumps(content) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("tokenizer", "model", "points", "latents", "masks", "silver", "split_file"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n_shards", type=int, default=1)
    parser.add_argument("--output", required=True, type=Path, help="directory of the run")
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
