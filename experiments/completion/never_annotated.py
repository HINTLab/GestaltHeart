r"""Whole-heart completion of the cases of a split, scored with the anatomical rules (Tables 3 and 4, Supp. C.2).

Every structure that a case lacks is completed in one joint sample, conditioned on every slot that it has
(``requests``); the tokenizer decodes all slots on the 256^3 grid of the case, and the rules score the completed
structures (``gestaltheart.evaluation.rules.score_occupancy``).  These structures have no label: the scores are
plausibility checks, not accuracy.

    python -m experiments.completion.never_annotated --tokenizer <weights> --model <best_gen.pt> \
        --points <point data> --latents <latents> --masks <masks> --split test --cases <case> ... \
        --num_samples 5 --output <results>/<run>/N/shard_00/natmiss.json

``--num_samples 5`` (diffusion models) draws samples 0..4 of every case and writes ``<stem>_sample<k>.json`` with
the rows of sample k, ``<stem>_index.json`` and ``<stem>_diversity.json`` (per case and structure, the mean 1 - IoU
of the ten pairs of masks) next to ``--output``; ``--num_samples 1`` (regression models) writes ``--output`` itself.
``experiments.completion.rule_tables`` and ``whole_heart`` read these files.

``--exclusive A|B`` (Supp. table "Exclusive Labels") scores every sample after making its labels exclusive in visit
order A (chambers first) or B (valve planes, stumps and caps first) of ``experiments.completion.exclusive``; the
diversity is then that of the exclusive masks.  The paper's runs of it are ``<run>_excl`` (A) and ``<run>_exclB``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.completion.diversity import sample_diversity
from experiments.completion.exclusive import PRIORITY, TIERS_B, exclusive
from experiments.completion.requests import Case, case_latents, decode, decode_record, read_case
from gestaltheart import structures
from gestaltheart.evaluation.references import load_masks
from gestaltheart.evaluation.rules import score_occupancy
from gestaltheart.generative.completion import SEED, complete, missing_structures
from gestaltheart.generative.sampler import request_generator
from gestaltheart.generative.weights import load_generative
from gestaltheart.tokenizer.weights import load_tokenizer

INTERPRETATION = (
    "Structures the dataset does not annotate have no GT.  Do not report these numbers as IoU/Dice. "
    "They are anatomical-rule plausibility checks on a 256^3 occupancy grid."
)
NOISE_POLICY = "paired_generator: blake2b(split_seed|case|first target slot), plus |k for sample k > 0"
DIVERSITY_DEFINITION = (
    "per target class, sample_summaries.diversity of the five generated masks: mean of the ten pairwise 1 - IoU, "
    "empty/empty is IoU 1, null when a sample has no mask for the class"
)
# The (dataset, structure) pairs of whole-heart completion among the imaging-derived structures (a record of the
# result files).
IMAGING_PAIRS = [
    [d.key, slot]
    for d in structures.DATASETS[:3]
    for slot in structures.IMAGING_STRUCTURE_IDS
    if slot not in d.annotated
]


def abstained_row(row: dict[str, Any], abstained: Sequence[int]) -> dict[str, Any]:
    """``row`` with the structures that were not completed, because the case has no slot to condition on."""
    per_class = dict(row.get("per_class") or {})
    empty = dict.fromkeys(
        ("is_empty", "is_overfilled", "contained_fraction", "contained_fraction_gt_parent", "occupancy_voxels")
    )
    for slot in abstained:
        reason = "empty_in_distribution_condition"
        per_class[str(slot)] = {"is_abstained": True, "abstention_reason": reason, **empty, "volume_ratio": None}
    return {
        **row,
        "per_class": per_class,
        "abstentions": {str(slot): "empty_in_distribution_condition" for slot in sorted(abstained)},
        "n_abstained": len(abstained),
    }


def score_sample(
    tokenizer,
    model,
    case: Case,
    latents: torch.Tensor,
    present: torch.Tensor,
    labels,
    k: int,
    kept: dict | None,
    order: str | None = None,
) -> dict[str, Any]:
    """The row of sample k of a case; ``kept`` receives the packed mask of every completed structure.

    ``latents`` and ``present`` are those of ``case_latents``; ``labels`` the masks of the case (``load_masks``),
    read only when the case has a parent.  With ``order`` (A or B) the decoded labels are made exclusive first
    (``experiments.completion.exclusive``) and the row has ``exclusive_report``.
    """
    slot_ids = list(tokenizer.slot_ids)
    device = next(tokenizer.parameters()).device
    targets = missing_structures(present, slot_ids)
    if not targets:
        return {"case_id": case.name, "source": case.dataset, "skipped": "no_target", "not_accuracy": True}
    target_ids = [slot_ids[i] for i in targets]
    observed = [slot_ids[i] for i, flag in enumerate(present.tolist()) if flag]
    record = {"sample_index": int(k), "seed_slot": int(targets[0])}
    if not observed:
        empty = {"case_id": case.name, "source": case.dataset, "not_accuracy": True, "target_class_ids": target_ids}
        empty.update(observed_class_ids=[], generated_class_ids=[], per_class={}, **record)
        return abstained_row(empty, target_ids)
    condition = present.reshape(1, -1).to(device)
    target = torch.zeros_like(condition)
    target[0, targets] = True
    generator = request_generator(case.name, targets[0], SEED, k, device=device)
    occupancy = decode(tokenizer, complete(model, latents.to(device), condition, target, generator), case)
    report = None
    if order is not None:
        occupancy, report = exclusive(occupancy, slot_ids, observed, target_ids, inplace=True, order=order)
    if kept is not None:  # the diversity needs the masks of all five samples: kept as packed bits
        for slot in target_ids:
            kept[slot] = np.packbits(occupancy[..., slot_ids.index(slot)])
    row = score_occupancy(
        occupancy,
        slots=slot_ids,
        targets=target_ids,
        shifts=case.shifts,
        scale_factor=case.scale_factor,
        labels=labels,
        observed=observed,
        voxel_mm=case.voxel_mm,
        support_box=case.support_box,
    )
    scored = set(observed) | set(target_ids)
    row.update(
        case_id=case.name,
        source=case.dataset,
        target_class_ids=target_ids,
        generated_class_ids=target_ids,
        observed_class_ids=observed,
        decode_provenance=decode_record(case.volume_shape, device),
        structure_status={
            str(slot): "SUCCESS" if bool(occupancy[..., i].any()) else "EMPTY_TARGET"
            for i, slot in enumerate(slot_ids)
            if slot in scored
        },
        volume_shape=list(case.volume_shape),
        ood_slot_policy="condition",
        **record,
    )
    if report is not None:
        row["exclusive_report"] = report
    return abstained_row(row, [])


def case_diversity(samples: Sequence[dict[str, Any]], kept: Sequence[dict[int, np.ndarray]]) -> dict[str, Any]:
    """Per target structure of a case, the diversity of its five masks (None when a sample has none)."""
    targets = {}
    for slot in samples[0]["target_class_ids"]:
        masks = []
        for row, packed in zip(samples, kept, strict=True):
            if slot not in packed:
                masks.append(None)
                continue
            shape = tuple(int(n) for n in row["volume_shape"])
            masks.append(np.unpackbits(packed[slot], count=int(np.prod(shape))).reshape(shape).astype(bool))
        targets[str(slot)] = sample_diversity(masks)
    return {
        "case_id": samples[0]["case_id"],
        "seed_slot": int(samples[0]["seed_slot"]),
        "sample_index": [int(row["sample_index"]) for row in samples],
        "targets": targets,
    }


def payload(model_path: Path, sha256: str | None, rows: list[dict], skipped: int, abstained: int) -> dict[str, Any]:
    """The result file of sample 0, as one run with one sample writes it."""
    return {
        "not_accuracy": True,
        "interpretation": INTERPRETATION,
        "stage1_checkpoint_sha256": sha256,
        "stage2_checkpoint": str(Path(model_path).resolve()),
        "assembly": "simultaneous",
        "sample_index": 0,
        "noise_seed_policy": NOISE_POLICY,
        "split_seed": SEED,
        "ood_slot_policy": "condition",
        "target_class_ids_scope": None,
        "scored_on": "256^3 occupancy grid",
        "uniform_size": None,
        "deployment_pairs": IMAGING_PAIRS,
        "fine_class_ids": list(structures.IMAGING_STRUCTURE_IDS),
        "skipped_no_target": skipped,
        "n_all_abstained": abstained,
        "clip_parent": "none",
        "align_parent": "none",
        "cases": len(rows),
        "case_ids": [row["case_id"] for row in rows],
        "rows": rows,
    }


def write_samples(out: Path, first: dict[str, Any], rows_by_sample: list[list[dict]], diversity: list[dict]) -> None:
    """``<stem>_sample<k>.json`` per sample, ``<stem>_index.json`` and ``<stem>_diversity.json``."""
    index = []
    for k, rows in enumerate(rows_by_sample):
        path = out.with_name(f"{out.stem}_sample{k}{out.suffix}")
        abstained = sum(row.get("generated_class_ids") == [] for row in rows)
        content = dict(first, sample_index=k, cases=len(rows), case_ids=[row["case_id"] for row in rows])
        content.update(n_all_abstained=abstained, rows=list(rows))
        path.write_text(json.dumps(content, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        index.append({"sample_id": k, "raw_json": str(path)})
    out.with_name(f"{out.stem}_index{out.suffix}").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
    record = {
        "num_samples": len(rows_by_sample),
        "split_seed": first["split_seed"],
        "assembly": first["assembly"],
        "target_class_ids_scope": first["target_class_ids_scope"],
        "stage2_checkpoint": first["stage2_checkpoint"],
        "definition": DIVERSITY_DEFINITION,
        "cases": list(diversity),
    }
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    out.with_name(f"{out.stem}_diversity{out.suffix}").write_text(text, encoding="utf-8")


@torch.no_grad()
def run(args: argparse.Namespace) -> None:
    tokenizer, info = load_tokenizer(args.tokenizer, device=args.device, sha256=True)
    model = load_generative(args.model, args.device)
    cases = args.cases or sorted(path.name for path in (args.latents / args.split).iterdir() if path.is_dir())
    rows_by_sample: list[list[dict]] = [[] for _ in range(args.num_samples)]
    diversity, skipped, abstained = [], 0, 0
    for name in cases:
        case = read_case(args.points, name)
        latents, present = case_latents(args.latents, args.split, name, tokenizer)
        labels = None
        if any(bool(present[tokenizer.slot_ids.index(parent)]) for parent in structures.PARENT_IDS):
            labels = load_masks(args.masks, name, tokenizer.slot_ids, case.volume_shape)
        kept = [{} for _ in range(args.num_samples)] if args.num_samples > 1 else [None]
        samples = [
            score_sample(tokenizer, model, case, latents, present, labels, k, kept[k], args.exclusive)
            for k in range(args.num_samples)
        ]
        if samples[0].get("skipped") == "no_target":
            skipped += 1
            continue
        abstained += samples[0].get("generated_class_ids") == []
        for k, row in enumerate(samples):
            rows_by_sample[k].append(row)
        if args.num_samples > 1:
            diversity.append(case_diversity(samples, kept))
        print(f"{name}: {len(samples[0]['generated_class_ids'])} structures, {args.num_samples} samples", flush=True)
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    first = payload(args.model, info.get("sha256"), rows_by_sample[0], skipped, abstained)
    if args.exclusive is not None:  # as the runs of the Supp. table of exclusive labels record it
        first["scored_on"] += f", exclusive post-processing, order {args.exclusive}"
        first["postprocessing"] = {
            "name": "exclusive",
            "order": args.exclusive,
            "priority_A": list(PRIORITY),
            "tiers_B": [list(tier) for tier in TIERS_B],
            "parents_untouched": list(structures.PARENT_IDS),
        }
    if args.num_samples > 1:
        write_samples(out, first, rows_by_sample, diversity)
    else:
        out.write_text(json.dumps(first, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True, type=Path, help="checkpoint or exported weights")
    parser.add_argument("--model", required=True, type=Path, help="the generative model (best_gen.pt)")
    parser.add_argument("--points", required=True, type=Path, help="the point data (metadata of the cases)")
    parser.add_argument("--latents", required=True, type=Path)
    parser.add_argument("--masks", required=True, type=Path, help="the labels (for the parents of the rules)")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--cases", nargs="*", default=None, help="default: every case of the split")
    parser.add_argument("--num_samples", type=int, choices=(1, 5), default=5, help="1 for a regression model")
    parser.add_argument("--exclusive", choices=("A", "B"), default=None, help="exclusive labels in this order")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
