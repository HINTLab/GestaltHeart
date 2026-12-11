r"""Cutting co-occurrence (Table 7, Supp. D.5): a structure of X completed by the model of one design from A (direct)
or from B (indirect) on the ImageCAS validation cases.  GPU.

Every model answers the same requests with the same noise: sample k of a request draws from
``hidden_generator(case index in the validation split, target position, k)``; 64 steps of the sampler, the final
weights (``last.pt``).  The target slot is decoded on the case's 256^3 grid and scored against its label: IoU, Dice,
ASSD and HD95, the distance of the centroids, the volume ratio; their mean over the K samples and the pairwise
diversity.

    python -m experiments.cooccurrence.complete --model <run>/last.pt --structure 3 --condition indirect \
        --tokenizer T --points P --latents L --masks M --split_file S --output_dir <results>/score/<run>

writes ``<output_dir>/class_XX_<one_hop | two_hop>.json``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.completion.requests import (
    annotated_slots,
    case_latents,
    decode,
    hidden_generator,
    read_case,
    split_cases,
)
from experiments.completion.scores import pairwise_diversity
from experiments.cooccurrence.design import (
    CONDITIONS,
    PAPER_NAMES,
    X_GROUPS,
    imagecas_cases,
    now,
    over_samples,
    request_scores,
    write,
)
from gestaltheart.evaluation.references import load_masks
from gestaltheart.generative.completion import complete
from gestaltheart.generative.weights import load_generative
from gestaltheart.tokenizer.weights import load_tokenizer

NUM_STEPS = 64
SEED_POLICY = "request_generator('single', split_seed 42, val-split case index, slot, k)"  # as the files say


def checkpoint_visibility(path: Path) -> str | None:
    """The design that a checkpoint of the paper was trained with (``provenance.case_visibility.experiment``)."""
    state = torch.load(Path(path), map_location="cpu", weights_only=False)
    return ((state.get("provenance") or {}).get("case_visibility") or {}).get("experiment")


def sample_request(
    model,
    latents: torch.Tensor,
    condition: torch.Tensor,
    position: int,
    case_index: int,
    decode_target: Callable[[torch.Tensor], np.ndarray],
    label: np.ndarray,
    voxel_mm: float,
    num_samples: int,
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    """The scores and the masks of the K samples of one request; ``decode_target`` maps latents to the target mask."""
    target = torch.zeros_like(condition)
    target[0, position] = True
    scores, masks = [], []
    for k in range(num_samples):
        generator = hidden_generator(case_index, position, k, latents.device)
        masks.append(decode_target(complete(model, latents, condition, target, generator)))
        scores.append(request_scores(masks[-1], label, voxel_mm))
    return scores, masks


def condition_of(slot_ids: Sequence[int], givens: Sequence[int], device: torch.device) -> torch.Tensor:
    condition = torch.zeros(1, len(slot_ids), dtype=torch.bool, device=device)
    condition[0, [list(slot_ids).index(s) for s in givens]] = True
    return condition


def request_row(name: str, index: int, structure: int, condition: str, scores: list, masks: list) -> dict[str, Any]:
    row = {"case_id": name, "case_index": int(index), "class_id": structure, "condition": condition}
    row.update(condition_class_ids=list(CONDITIONS[condition]), n_samples=len(scores), **over_samples(scores))
    row["diversity_1_minus_iou"] = pairwise_diversity(masks)
    return row


@torch.no_grad()
def complete_structure(args: argparse.Namespace) -> None:
    condition_name = PAPER_NAMES[args.condition]
    givens = CONDITIONS[condition_name]
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    device = torch.device(args.device)
    slot_ids = list(tokenizer.slot_ids)
    position = slot_ids.index(args.structure)
    experiment = checkpoint_visibility(args.model)
    model = load_generative(args.model, args.device)
    wanted = set(imagecas_cases(args.split_file, "val"))
    rows = []
    for index, name in enumerate(split_cases(args.split_file, "val")):
        if name not in wanted:
            continue
        case = read_case(args.points, name)
        present = annotated_slots(case)
        if args.structure not in present or not set(givens) <= present:
            continue
        latents, has = case_latents(args.latents, "val", name, tokenizer)
        if {s for s, flag in zip(slot_ids, has.tolist(), strict=True) if flag} != present:
            raise ValueError(f"{name}: the latents and the metadata disagree on the annotated slots")
        label = load_masks(args.masks, name, [args.structure], case.volume_shape)[..., 0]
        scores, masks = sample_request(
            model,
            latents.to(device),
            condition_of(slot_ids, givens, device),
            position,
            index,
            lambda z, case=case: decode(tokenizer, z, case, [args.structure])[..., 0],
            label,
            float(case.metadata["voxel_mm"]),
            args.num_samples,
        )
        rows.append(request_row(name, index, args.structure, condition_name, scores, masks))
        print(f"{name}: structure {args.structure} {args.condition}, IoU {rows[-1]['iou']:.4f}", flush=True)
    content = {"schema_version": "extra_e3_score_v1", "created_at": now(), "checkpoint": str(args.model)}
    content.update(case_visibility=experiment, class_id=args.structure, condition=condition_name)
    content.update(condition_class_ids=list(givens), num_samples=args.num_samples, num_steps=NUM_STEPS)
    content.update(seed_policy=SEED_POLICY, n_rows=len(rows), rows=rows)
    write(args.output_dir / f"class_{args.structure:02d}_{condition_name}.json", content)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, type=Path, help="the model of a design (<run>/last.pt)")
    parser.add_argument("--structure", required=True, type=int, choices=X_GROUPS["all"])
    parser.add_argument("--condition", required=True, choices=tuple(PAPER_NAMES), help="direct: from A; indirect: B")
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--points", required=True, type=Path)
    parser.add_argument("--latents", required=True, type=Path)
    parser.add_argument("--masks", required=True, type=Path)
    parser.add_argument("--split_file", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path, help="<results>/score/<run>")
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--device", default="cuda")
    complete_structure(parser.parse_args(argv))


if __name__ == "__main__":
    main()
