r"""Generated hearts and real cases decoded on the shared 256^3 grid of generation: what the rules, the diversity and
the joint statistics take from each decoded heart (Table 5, Supp. C.4, D.7).

The grid is ``experiments.generation.rules.generation_grid``: centred on the origin, its voxel the median training
scale factor.  The samples are a ``samples.npz`` of ``experiments.generation.sample`` (or of a baseline) whose slots
are those of the tokenizer.  GPU; one command per call:

  rules      every slot of each sample of a shard, decoded at once and scored with the anatomical rules
             (``rules.score_sample``) -> ``<output_dir>/shard_XX.json``; ``--save_masks n`` keeps the masks of the
             samples below n, ``--sample_ids`` scores only the listed samples and keeps their masks (figures)
  diversity  one structure of 1 to 13, decoded for every sample, or for every case of a split that annotates it
             (``--latents``, the reference), and the pairwise 1 - IoU -> ``<output_dir>/class_XX.json``, ``_dist.npz``
  joint      per sample of a shard: the joint descriptors of the structures of each dataset (``--descriptors``) and
             the rules of the heart reassembled from other samples (``--reassembled``) -> ``<output_dir>/shard_XX.json``
             (Supp. D.7); with ``--latents``, the descriptors of the cases of a split (the reference)
             -> ``<output_dir>/<split>_shard_XX.json``

    python -m experiments.generation.shared_grid rules --tokenizer T --points P --samples S --output_dir D \
        [--shard i --shards k] [--save_masks 8 | --sample_ids 9 12 14]
    python -m experiments.generation.shared_grid diversity --tokenizer T --points P --structure c \
        (--samples S | --latents L --split val|test) --output_dir D
    python -m experiments.generation.shared_grid joint --tokenizer T --points P [--shard i --shards k] \
        (--samples S [--descriptors] [--reassembled] | --latents L [--split val]) --output_dir D

``experiments.generation.rules``, ``diversity`` and ``joint`` collect what these write.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import torch

from experiments.completion.requests import split_cases
from experiments.generation import diversity, joint
from experiments.generation import rules as generation_rules
from gestaltheart.evaluation.latents import read_latents, stack_latents
from gestaltheart.evaluation.rules import load_hd50_thresholds
from gestaltheart.structures import IMAGING_STRUCTURE_IDS
from gestaltheart.tokenizer.decode import decode_grid
from gestaltheart.tokenizer.weights import load_tokenizer

# The description of the reference of the diversity, in the words of the files of the paper's runs.
DIVERSITY_REFERENCE = "val cases carrying the class, cached Stage1 latents"


def _now() -> str:
    return datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds")


def read_samples(path: Path, slot_ids: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """``(latents [n, S, N, C], seeds [n])`` of a ``samples.npz`` whose slots are ``slot_ids``."""
    data = np.load(path)
    if [int(slot) for slot in data["class_ids"]] != [int(slot) for slot in slot_ids]:
        raise SystemExit(f"{path}: the slots of the samples are not those of the tokenizer")
    return data["latents"], data["seeds"]


def one_heart(latents: np.ndarray, device: torch.device) -> torch.Tensor:
    """``[1, S, N, C]`` float32 on the device."""
    return torch.from_numpy(np.asarray(latents, dtype=np.float32)).unsqueeze(0).to(device)


def decode_shared(tokenizer, latents: torch.Tensor, grid: dict[str, Any], slot_ids=None) -> np.ndarray:
    """Occupancy ``[D, H, W, k]`` of the listed slots (all by default) on the shared grid."""
    size = int(grid["size"])
    shifts = np.asarray(grid["shifts"], dtype=np.float32)
    return decode_grid(
        tokenizer,
        latents,
        volume_shape=(size,) * 3,
        shifts=shifts,
        scale_factor=grid["scale_factor"],
        slot_ids=slot_ids,
    )


def setup(args: argparse.Namespace) -> tuple[Any, list[int], dict[str, Any], torch.device]:
    """The tokenizer, its slots, the shared grid and the device of a command."""
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    grid = generation_rules.generation_grid(args.points, args.points / "split_v1.json")
    return tokenizer, [int(slot) for slot in tokenizer.slot_ids], grid, torch.device(args.device)


# --------------------------------------------------------------------------------------------------------- rules
def rules(args: argparse.Namespace) -> None:
    """The rule rows of the samples of one shard (or of ``--sample_ids``), and the masks to keep."""
    tokenizer, slot_ids, grid, device = setup(args)
    latents, seeds = read_samples(args.samples, slot_ids)
    thresholds = load_hd50_thresholds()
    indices = list(args.sample_ids) if args.sample_ids else list(range(len(latents)))[args.shard :: args.shards]
    masks = args.output_dir / "masks"
    masks.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in indices:
        occupancy = decode_shared(tokenizer, one_heart(latents[i], device), grid)
        rows.append(
            generation_rules.score_sample(occupancy, slot_ids, grid, thresholds, sample_index=i, seed=int(seeds[i]))
        )
        if i < args.save_masks or args.sample_ids:
            generation_rules.write_sample_masks(masks / f"sample_{i:04d}.npz", occupancy, slot_ids, grid)
        print(f"sample {i}: imaging structures pass {np.mean([r['all'] for r in rows[-1]['rules_old'].values()]):.3f}")
    text = generation_rules.shard_payload(
        rows, grid, samples=args.samples, checkpoint=args.tokenizer, shard=args.shard, n_shards=args.shards
    )
    (args.output_dir / f"shard_{args.shard:02d}.json").write_text(text)


# ----------------------------------------------------------------------------------------------------- diversity
def diversity_items(args: argparse.Namespace, slot_ids: list[int], tokenizer) -> tuple[list, dict[str, Any]]:
    """The latents to decode (``[S, N, C]`` arrays or ``[1, S, N, C]`` tensors) and what the summary records of
    them: the samples, or the cases of the split that annotate the structure."""
    if args.samples is not None:
        latents, _ = read_samples(args.samples, slot_ids)
        indices = list(range(len(latents)))
        return [latents[i] for i in indices], {"samples": str(args.samples), "sample_indices": indices}
    names = split_cases(args.points / "split_v1.json", args.split)
    file = f"class_{args.structure:02d}.npy"
    cases = sorted(c for c in names if (args.latents / args.split / c / file).is_file())
    stacked = [
        stack_latents(read_latents(args.latents, args.split, c), slot_ids, tokenizer.codec_tokens, tokenizer.codec_dim)
        for c in cases
    ]
    return [latents for latents, _ in stacked], {"reference": DIVERSITY_REFERENCE, "cases": cases}


def diversity_of_structure(args: argparse.Namespace) -> None:
    """The pairwise 1 - IoU of one structure over the samples, or over the cases of the reference."""
    tokenizer, slot_ids, grid, device = setup(args)
    items, extra = diversity_items(args, slot_ids, tokenizer)
    size = int(grid["size"])
    masks = torch.zeros(len(items), size, size, size, dtype=torch.bool, device=device)
    volumes = []
    for k, latents in enumerate(items):
        heart = latents.to(device) if torch.is_tensor(latents) else one_heart(latents, device)
        mask = decode_shared(tokenizer, heart, grid, [args.structure])[..., 0]
        masks[k] = torch.from_numpy(mask).to(device)
        volumes.append(int(mask.sum()))
    distance = diversity.pairwise_distance(masks)
    summary = diversity.structure_summary(distance, volumes, grid, args.structure, args.tokenizer, extra)
    diversity.write_structure(args.output_dir, args.structure, summary, distance)
    print(f"structure {args.structure}: mean pairwise 1 - IoU {summary['mean_pairwise_1_minus_iou']}")


# --------------------------------------------------------------------------------------------------------- joint
def joint_rows(args: argparse.Namespace, tokenizer, slot_ids: list[int], grid: dict, device) -> list[dict]:
    """The descriptors and the rules of the reassembled hearts of the samples of one shard."""
    latents, _ = read_samples(args.samples, slot_ids)
    thresholds = load_hd50_thresholds()
    step, center, n = float(grid["scale_factor"]), (int(grid["size"]) - 1) / 2.0, len(latents)
    rows = []
    for i in list(range(n))[args.shard :: args.shards]:
        row: dict[str, Any] = {"sample_index": int(i)}
        if args.descriptors:
            occupancy = decode_shared(tokenizer, one_heart(latents[i], device), grid, joint.DESCRIPTOR_SLOTS)
            row["descriptors"] = joint.descriptors(occupancy, joint.DESCRIPTOR_SLOTS, step, center)
        if args.reassembled:
            heart = one_heart(joint.reassembled_latents(latents, slot_ids, i), device)
            occupancy = decode_shared(tokenizer, heart, grid, slot_ids)
            row.update(joint.score_reassembled(occupancy, slot_ids, grid, thresholds, i, n))
        rows.append(row)
        print(f"sample {i}", flush=True)
    return rows


def joint_reference_rows(args: argparse.Namespace, tokenizer, slot_ids: list[int], grid: dict, device) -> list[dict]:
    """The descriptors of the cases of one shard of the split that carry every structure of their dataset's set."""
    names = split_cases(args.points / "split_v1.json", args.split)
    cases = sorted(c for c in names if c.split("__")[0] in joint.SETS)[args.shard :: args.shards]
    step, center = float(grid["scale_factor"]), (int(grid["size"]) - 1) / 2.0
    rows = []
    for case in cases:
        dataset = case.split("__")[0]
        found = read_latents(args.latents, args.split, case)
        if not set(joint.SETS[dataset]) <= set(found):
            continue
        stacked, _ = stack_latents(found, slot_ids, tokenizer.codec_tokens, tokenizer.codec_dim)
        members = list(joint.SETS[dataset])
        occupancy = decode_shared(tokenizer, stacked.to(device), grid, members)
        found = joint.descriptors(occupancy, members, step, center, sets={dataset: joint.SETS[dataset]})
        rows.append({"case_id": case, "source": dataset, "descriptor": found[dataset]})
    return rows


def joint_statistics(args: argparse.Namespace) -> None:
    tokenizer, slot_ids, grid, device = setup(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.latents is not None:
        rows = joint_reference_rows(args, tokenizer, slot_ids, grid, device)
        payload = {"created_at": _now(), "split": args.split, "grid": grid, "rows": rows}
        path = args.output_dir / f"{args.split}_shard_{args.shard:02d}.json"
        path.write_text(json.dumps(payload) + "\n")
    else:
        rows = joint_rows(args, tokenizer, slot_ids, grid, device)
        path = args.output_dir / f"shard_{args.shard:02d}.json"
        path.write_text(joint.shard_payload(rows, grid, args.samples))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    rules_parser = commands.add_parser("rules", help="rule rows of the samples (GPU)")
    diversity_parser = commands.add_parser("diversity", help="pairwise 1 - IoU of one structure (GPU)")
    joint_parser = commands.add_parser("joint", help="joint descriptors and reassembled hearts (GPU)")
    for command in (rules_parser, diversity_parser, joint_parser):
        command.add_argument("--tokenizer", required=True, type=Path)
        command.add_argument("--points", required=True, type=Path, help="the point data (metadata, split file)")
        command.add_argument("--output_dir", required=True, type=Path)
        command.add_argument("--device", default="cuda")
    rules_parser.add_argument("--samples", required=True, type=Path)
    for command in (diversity_parser, joint_parser):
        command.add_argument("--samples", type=Path, default=None)
        command.add_argument("--latents", type=Path, default=None, help="the latents of the cases: the reference")
    for command in (rules_parser, joint_parser):
        command.add_argument("--shard", type=int, default=0)
        command.add_argument("--shards", type=int, default=1)
    rules_parser.add_argument("--save_masks", type=int, default=0, help="keep the masks of the samples below n")
    rules_parser.add_argument("--sample_ids", type=int, nargs="*", default=None, help="only these samples, masks kept")
    diversity_parser.add_argument("--structure", required=True, type=int, choices=IMAGING_STRUCTURE_IDS)
    diversity_parser.add_argument("--split", choices=("val", "test"), default="val")
    joint_parser.add_argument("--split", default="val")
    joint_parser.add_argument("--descriptors", action="store_true")
    joint_parser.add_argument("--reassembled", action="store_true")
    args = parser.parse_args(argv)
    if args.command in ("diversity", "joint") and (args.samples is None) == (args.latents is None):
        parser.error("give --samples or --latents")
    if args.command == "joint" and args.samples is not None and not (args.descriptors or args.reassembled):
        parser.error("joint with --samples needs --descriptors and / or --reassembled")
    {"rules": rules, "diversity": diversity_of_structure, "joint": joint_statistics}[args.command](args)


if __name__ == "__main__":
    main()
