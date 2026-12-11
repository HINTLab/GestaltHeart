r"""Controls of the silver chambers on TotalSeg (Table 3 PPCA-EM row, Supp. D.6): swapped conditions, donor floor,
PPCA-EM.

Everything follows ``silver`` (the six chambers on the 256^3 grid of each TotalSeg case, raw IoU and scale_shift,
Mean@K), and every output is a run directory of it (``<run>/shard_XX.json``, the same rows), which
``silver table --runs ... --pairs A:B`` reads.  The donor of a validation case is another TotalSeg validation case
with the same annotated slots (``donors``, seed 42); a case without one is left out.

    python -m experiments.completion.silver_controls <command> [arguments]

  swap   GPU  the whole-heart completion of ``silver sample`` with the condition latents of the donor and the noise
              of the matched sample, decoded in the frame of the case and scored against its silver labels
              (validation cases).
  floor  CPU  the silver chambers of the donor moved into the frame of the case (voxel v of case c sits at
              (v - shifts_c) * scale_factor_c), linear, >= 0.5, against the silver labels of the case: the score of
              a model that reproduced the donor's chambers exactly (validation cases).
  em     GPU  the PPCA-EM conditional mean of the whole-heart request (``experiments.baselines.fit_ppca_em``), of
              the case or, with ``--swap``, of its donor, decoded and scored (one deterministic sample).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.completion.donors import donor_assignment
from experiments.completion.holdout import now
from experiments.completion.requests import case_latents, decode, read_case
from experiments.completion.scores import iou
from experiments.completion.silver import (
    SIX,
    empty_scores,
    load_bool,
    score_chambers,
    silver_masks,
    totalseg_cases,
    transform_mask,
)
from gestaltheart import structures
from gestaltheart.evaluation.references import mask_directory
from gestaltheart.generative.completion import SEED, complete, missing_structures
from gestaltheart.generative.sampler import request_generator
from gestaltheart.generative.weights import load_generative
from gestaltheart.tokenizer.weights import load_tokenizer


def donor_pairs(cases: Sequence[str], latents: Path, split: str = "val") -> dict[str, Any]:
    """The donor of every case: same dataset and the same annotated slots (the latent files of the case)."""
    records = []
    for case in cases:
        present = {int(path.stem.split("_")[1]) for path in (Path(latents) / split / case).glob("class_*.npy")}
        mask = [s in present for s in structures.SLOT_IDS]
        records.append({"case_name": case, "source": "totalseg", "visible_mask": mask})
    assignment = donor_assignment(records)
    return {
        "pairs": {row["case_name"]: row["donor_case"] for row in assignment["rows"]},
        "n_paired": assignment["n_paired"],
        "unpaired": [row["case_name"] for row in assignment["unpaired"]],
        "policy": "build_donor_assignment(seed 42, same_source_same_mask) over TotalSeg val",
    }


def write_run(output: Path, shard: int, header: dict[str, Any], rows: list[dict]) -> None:
    path = Path(output) / f"shard_{shard:02d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**header, "created_at": now(), "n_rows": len(rows), "rows": rows}) + "\n")


def heart_label(args, case: str) -> np.ndarray:
    return load_bool(mask_directory(args.masks, case) / "class_14.nii.gz")


@torch.no_grad()
def swap(args: argparse.Namespace) -> None:
    """``swap``: the chambers completed from the conditions of the donor, with the noise of the matched sample."""
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    device = next(tokenizer.parameters()).device
    model = load_generative(args.model, args.device)
    deterministic = bool(getattr(model, "regression", False))
    num_samples = 1 if deterministic else args.num_samples
    slot_ids = list(tokenizer.slot_ids)
    cases = totalseg_cases(args.split_file, "val")
    donors = donor_pairs(cases, args.latents)
    rows = []
    for name in cases[args.shard :: args.n_shards]:
        donor = donors["pairs"].get(name)
        if donor is None:
            continue
        case = read_case(args.points, name)
        latents, present = case_latents(args.latents, "val", name, tokenizer)
        donor_latents, donor_present = case_latents(args.latents, "val", donor, tokenizer)
        if not torch.equal(present, donor_present):
            raise SystemExit(f"{name} / {donor}: the donor has other annotated slots")
        swapped = latents.clone()
        observed = torch.nonzero(present).flatten().tolist()
        swapped[0, observed] = donor_latents[0, observed]
        targets = missing_structures(present, slot_ids)
        chambers = [s for s in SIX if slot_ids.index(s) in targets]
        silver = silver_masks(args.silver, name)
        heart = heart_label(args, name)
        per_class, extra = empty_scores(chambers, silver)
        condition = present.reshape(1, -1).to(device)
        target = torch.zeros_like(condition)
        target[0, targets] = True
        for k in range(num_samples):
            generator = request_generator(name, targets[0], SEED, k, device=device)
            completed = complete(model, swapped.to(device), condition, target, generator)
            masks = {s: decode(tokenizer, completed, case, [s])[..., 0] for s in chambers}
            score_chambers(masks, chambers, silver, heart, per_class, extra)
        row = {"case_id": name, "donor_case": donor, "n_samples": num_samples, "chambers_generated": chambers}
        row.update(target_class_ids=[slot_ids[i] for i in targets], per_class=per_class, **extra)
        rows.append(row)
    header = {"schema_version": "ts_silver_mm_score_v1", "variant_of": "extra condition shuffle"}
    header.update(stage2_checkpoint=str(args.model), deterministic=deterministic, num_samples=num_samples)
    header.update(num_steps=64, latent_cache_root=str(args.latents), stage1_checkpoint=str(args.tokenizer))
    header.update(donors=donors, seed_policy="the matched request's: paired_generator(case, first target slot, 42, k)")
    header.update(shard=args.shard, n_shards=args.n_shards)
    write_run(args.output, args.shard, header, rows)


def floor(args: argparse.Namespace) -> None:
    """``floor``: the silver chambers of the donor, moved into the frame of the case."""
    cases = totalseg_cases(args.split_file, "val")
    donors = donor_pairs(cases, args.latents)
    rows = []
    for name in cases:
        donor = donors["pairs"].get(name)
        if donor is None:
            continue
        case, donor_case = read_case(args.points, name), read_case(args.points, donor)
        s = float(donor_case.metadata["scale_factor"]) / float(case.metadata["scale_factor"])
        own, theirs = silver_masks(args.silver, name), silver_masks(args.silver, donor)
        per_class = {}
        for slot in SIX:
            if slot not in own:
                continue
            moved = None
            if slot in theirs:
                source = np.asarray(donor_case.metadata["shifts"], dtype=np.float64)
                moved = transform_mask(
                    theirs[slot], s=s, c_src=source, c_dst=np.asarray(case.metadata["shifts"], dtype=np.float64)
                )
            per_class[str(slot)] = {
                "silver_voxels": int(own[slot].sum()),
                "pred_voxels": [int(moved.sum()) if moved is not None else 0],
                "iou_raw": [iou(moved, own[slot]) if moved is not None else None],
                "iou_scale_shift": [None],
            }
        rows.append({"case_id": name, "donor_case": donor, "n_samples": 1, "per_class": per_class})
    header = {"schema_version": "ts_silver_mm_score_v1", "variant_of": "extra donor floor (donor silver in this frame)"}
    header.update(donors=donors, resample="silver.transform_mask: linear, >= 0.5; scale = sf_donor / sf_case")
    header.update(shard=0, n_shards=1)
    write_run(args.output, 0, header, rows)


@torch.no_grad()
def em(args: argparse.Namespace) -> None:
    """``em``: the PPCA-EM conditional means of the whole-heart requests, matched or swapped."""
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    device = next(tokenizer.parameters()).device
    slot_ids = list(tokenizer.slot_ids)
    cases = totalseg_cases(args.split_file, args.split)
    donors = donor_pairs(cases, args.latents, args.split) if args.swap else None
    predictions = args.ppca / (f"T{args.t}" if args.split == "val" else f"{args.split}/T{args.t}") / "natmiss"
    rows = []
    for name in cases[args.shard :: args.n_shards]:
        source = donors["pairs"].get(name) if donors else name
        if source is None:
            continue
        case = read_case(args.points, name)
        latents = case_latents(args.latents, args.split, name, tokenizer)[0].to(device)
        predicted = np.load(predictions / f"{source}.npz")
        chambers = [s for s in SIX if f"class_{s:02d}" in predicted.files]
        for s in chambers:
            latent = np.asarray(predicted[f"class_{s:02d}"], dtype=np.float32).reshape(latents.shape[2:])
            latents[0, slot_ids.index(s)] = torch.from_numpy(latent).to(device)
        masks = {s: decode(tokenizer, latents, case, [s])[..., 0] for s in chambers}
        silver = silver_masks(args.silver, name)
        per_class, extra = empty_scores(chambers, silver)
        score_chambers(masks, chambers, silver, heart_label(args, name), per_class, extra)
        row = {"case_id": name, "condition_from": source, "n_samples": 1, "chambers_generated": chambers}
        row.update(per_class=per_class, **extra)
        rows.append(row)
    header = {"schema_version": "ts_silver_mm_score_v1", "variant_of": f"extra EM (full-train fit) T={args.t}"}
    header.update(deterministic=True, num_samples=1, shuffle=bool(args.swap), donors=donors)
    header.update(predictions=str(predictions), shard=args.shard, n_shards=args.n_shards)
    write_run(args.output, args.shard, header, rows)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    swapped = commands.add_parser("swap", help="completions from the conditions of a donor (GPU)")
    floors = commands.add_parser("floor", help="the silver chambers of the donor in the frame of the case (CPU)")
    means = commands.add_parser("em", help="PPCA-EM rows, matched or swapped (GPU)")
    for command in (swapped, floors, means):
        command.add_argument("--points", required=True, type=Path)
        command.add_argument("--latents", required=True, type=Path)
        command.add_argument("--silver", required=True, type=Path)
        command.add_argument("--split_file", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path, help="directory of the run")
    for command in (swapped, means):
        command.add_argument("--tokenizer", required=True, type=Path)
        command.add_argument("--masks", required=True, type=Path)
        command.add_argument("--shard", type=int, default=0)
        command.add_argument("--n_shards", type=int, default=1)
        command.add_argument("--device", default="cuda")
    swapped.add_argument("--model", required=True, type=Path)
    swapped.add_argument("--num_samples", type=int, default=5)
    means.add_argument("--t", required=True, type=int)
    means.add_argument("--ppca", required=True, type=Path, help="the output of experiments.baselines.fit_ppca_em")
    means.add_argument("--split", choices=("val", "test"), default="val")
    means.add_argument("--swap", action="store_true", help="the conditional mean of the donor")
    args = parser.parse_args(argv)
    {"swap": swap, "floor": floor, "em": em}[args.command](args)


if __name__ == "__main__":
    main()
