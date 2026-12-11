r"""One annotated structure hidden at a time and completed from the others, scored against its label on the grid.

For every case of the split that annotates ``--structure``, the structure is hidden and completed from the other
slots of the case (``requests.hidden_condition``); the completion and the tokenizer reconstruction of the case (the
oracle) are decoded on the 256^3 grid and compared with the labels.  Each request is sampled ``--num_samples``
times (sample k from ``hidden_generator(case index, target position, k)``), each sample scored, and the scores
averaged over the samples.  Every request is also run with the conditions of a donor case (same dataset, same
condition slots, ``donors``) and the same noise, and scored against the label of its own case.

    python -m experiments.completion.per_structure --tokenizer <weights> --model <best_gen.pt> \
        --points <point data> --latents <latents> --masks <masks> --split val --structure 3 --num_samples 5 \
        --output <results>/<run>/B/class_03/fullres_b_a3.json

The output has one row per request for the hidden structure (``target_rows``) and for each condition structure of
the completed case (``observed_rows``, the reconstruction of a condition after the completion), with the oracle
scores, the matched and swapped rows (``shuffled_rows``) and the summaries; ``per_structure_summary`` merges the
outputs of all structures.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.completion.donors import SEED, donor_assignment, matched_versus_swapped
from experiments.completion.per_structure_summary import summarize_table
from experiments.completion.requests import (
    Case,
    annotated_slots,
    case_latents,
    decode,
    decode_record,
    hidden_condition,
    hidden_generator,
    read_case,
    split_cases,
)
from experiments.completion.scores import mask_scores, mean_over_samples, pairwise_diversity
from gestaltheart import structures
from gestaltheart.evaluation.references import load_masks
from gestaltheart.generative.completion import complete
from gestaltheart.generative.weights import load_generative
from gestaltheart.tokenizer.weights import load_tokenizer

DRAWS = 5000  # bootstrap draws of the summaries
TARGET_KEYS = ("generated_iou", "generated_dice", "generated_pred_voxels")
OBSERVED_KEYS = TARGET_KEYS + ("generated_oracle_disagreement_voxels",)
PAIR_KEYS = ("matched_iou", "shuffled_iou", "matched_dice", "shuffled_dice", "matched_pred_voxels")
PAIR_KEYS += ("shuffled_pred_voxels",)
AGGREGATION = (
    "Mean@K: each sample scored, averaged within the request before any class / case summary; "
    "diversity_1_minus_iou = mean pairwise 1 - IoU of the K target masks; per-sample rows in *_rows_per_sample"
)


class Setting:
    """What every request of a run shares: the models, the data and the latents' manifest."""

    def __init__(self, args: argparse.Namespace, tokenizer, model, manifest: dict[str, Any]) -> None:
        self.args, self.tokenizer, self.model, self.manifest = args, tokenizer, model, manifest
        self.slot_ids = list(tokenizer.slot_ids)
        self.device = next(tokenizer.parameters()).device
        self.excluded = manifest.get("exclude_source_class_ids")
        self.derived = tuple(manifest["class_ids"]) == structures.SLOT_IDS and not self.excluded

    def present(self, case: Case) -> torch.Tensor:
        slots = annotated_slots(case, self.excluded)
        return torch.tensor([slot in slots for slot in self.slot_ids], dtype=torch.bool)

    def latents(self, case: Case) -> torch.Tensor:
        """The latents of a case, which must have a latent for every annotated slot and no other."""
        latents, present = case_latents(self.args.latents, self.args.split, case.name, self.tokenizer)
        if not torch.equal(present, self.present(case)):
            raise ValueError(f"{case.name}: the latents and the metadata disagree on the annotated slots")
        return latents.to(self.device)

    def condition(self, case: Case, position: int) -> torch.Tensor | None:
        return hidden_condition(self.present(case), position, self.slot_ids, case.name, derived_parents=self.derived)


def requests(setting: Setting, cases: Sequence[str], position: int) -> list[tuple[int, Case]]:
    """(case index in the split, case) of the cases that annotate the target; the index seeds the noise."""
    order = split_cases(setting.args.split_file, setting.args.split)
    wanted = set(cases)
    found = []
    for index, name in enumerate(order):
        if name in wanted:
            case = read_case(setting.args.points, name)
            if bool(setting.present(case)[position]):
                found.append((index, case))
    return found


def donors(setting: Setting, found: list[tuple[int, Case]], position: int) -> dict[str, Any] | None:
    """The donor assignment of the requests of one target; None without a request."""
    records = []
    for _, case in found:
        condition = setting.condition(case, position)
        if condition is not None:
            records.append({"case_name": case.name, "source": case.dataset, "visible_mask": condition[0].tolist()})
    return donor_assignment(records) if records else None


def base_row(case: Case, index: int, slot: int, oracle: dict, scores: dict) -> dict:
    return {
        "case_id": case.name,
        "case_index": int(index),
        "source": case.dataset,
        "class_id": slot,
        "class_name": structures.NAMES[slot],
        "drop_mode": "single",
        "oracle_iou": oracle["iou"],
        "oracle_dice": oracle["dice"],
        "generated_iou": scores["iou"],
        "generated_dice": scores["dice"],
        "oracle_pred_voxels": oracle["pred_voxels"],
        "generated_pred_voxels": scores["pred_voxels"],
        "gt_voxels": scores["gt_voxels"],
    }


def score_request(setting: Setting, index: int, case: Case, position: int, donor: str | None) -> dict[str, list]:
    """The rows of one request: per sample, the hidden structure, the conditions and the swapped completion."""
    slot_ids, num_samples = setting.slot_ids, setting.args.num_samples
    if case.volume_shape != (256, 256, 256):
        raise ValueError(f"{case.name}: expected the full 256^3 grid")
    latents = setting.latents(case)
    record = decode_record(case.volume_shape, setting.device)
    oracle_grid = decode(setting.tokenizer, latents, case)
    labels = load_masks(setting.args.masks, case.name, slot_ids, case.volume_shape)
    present = setting.present(case)
    present_positions = [i for i in range(len(slot_ids)) if bool(present[i])]
    oracle = {i: mask_scores(oracle_grid[..., i], labels[..., i]) for i in present_positions}
    condition = setting.condition(case, position)
    if condition is None:
        return {"target": [], "observed": [], "pairs": [], "masks": []}
    condition = condition.to(setting.device)
    target = torch.zeros_like(condition)
    target[0, position] = True
    slot = slot_ids[position]
    condition_ids = [slot_ids[i] for i in present_positions if bool(condition[0, i])]
    common = {"target_set": [slot], "condition_class_ids": condition_ids}
    out: dict[str, list] = {"target": [], "observed": [], "pairs": [], "masks": []}
    swapped = None
    if donor is not None:  # the latents of the case with the condition slots of the donor
        donor_latents = case_latents(setting.args.latents, setting.args.split, donor, setting.tokenizer)[0]
        swapped = latents.clone()
        positions = [i for i in range(len(slot_ids)) if bool(condition[0, i])]
        swapped[0, positions] = donor_latents.to(setting.device)[0, positions]
    for k in range(num_samples):
        generator = hidden_generator(index, position, k, setting.device)
        completed = complete(setting.model, latents, condition, target, generator)
        grid = decode(setting.tokenizer, torch.where(target[:, :, None, None], completed, latents), case)
        for i in present_positions:
            if i != position and not bool(condition[0, i]):
                continue
            scores = mask_scores(grid[..., i], labels[..., i])
            if scores["gt_voxels"] == 0:
                raise ValueError(f"{case.name}: annotated slot {slot_ids[i]} has an empty label")
            row = {**base_row(case, index, slot_ids[i], oracle[i], scores), **common}
            row.update(oracle_provenance=record, generated_provenance=record)
            if num_samples > 1:
                row["sample_index"] = k
            if i == position:
                out["target"].append(row)
                if num_samples > 1:
                    out["masks"].append(np.array(grid[..., i], dtype=bool))
            else:
                row["generated_oracle_disagreement_voxels"] = int(np.count_nonzero(grid[..., i] != oracle_grid[..., i]))
                out["observed"].append(row)
        del grid
        if swapped is not None:
            pair = swapped_pair(setting, (index, case, position, k), latents, swapped, condition, labels)
            out["pairs"].append({**pair, "donor_case": donor, **_matched(out["target"][-1])})
            if num_samples > 1:
                out["pairs"][-1]["sample_index"] = k
    return out


def _matched(row: dict[str, Any]) -> dict[str, Any]:
    keys = {"generated_iou": "matched_iou", "generated_dice": "matched_dice", "oracle_iou": "oracle_iou"}
    keys.update(generated_pred_voxels="matched_pred_voxels", gt_voxels="gt_voxels")
    return {new: row[old] for old, new in keys.items()}


def swapped_pair(setting: Setting, request: tuple, latents, swapped, condition, labels) -> dict[str, Any]:
    """Sample k of a request with the condition latents of the donor (``swapped``) and the noise of the matched
    sample, scored against the label of the case."""
    index, case, position, k = request
    target = torch.zeros_like(condition)
    target[0, position] = True
    generator = hidden_generator(index, position, k, setting.device)
    completed = complete(setting.model, swapped, condition, target, generator)
    grid = decode(setting.tokenizer, torch.where(target[:, :, None, None], completed, latents), case)
    scores = mask_scores(grid[..., position], labels[..., position])
    slot = setting.slot_ids[position]
    return {
        "case_id": case.name,
        "case_index": int(index),
        "source": case.dataset,
        "class_id": slot,
        "class_name": structures.NAMES[slot],
        "target_class_id": slot,
        "drop_mode": "single",
        "target_set": [slot],
        "condition_class_ids": [s for i, s in enumerate(setting.slot_ids) if bool(condition[0, i])],
        "shuffled_iou": scores["iou"],
        "shuffled_dice": scores["dice"],
        "shuffled_pred_voxels": scores["pred_voxels"],
        "shuffled_provenance": decode_record(case.volume_shape, setting.device),
    }


def reduce_request(rows: dict[str, list], slot_ids: Sequence[int]) -> dict[str, list]:
    """The rows of a request averaged over its samples (Mean@K)."""
    target = mean_over_samples(rows["target"], TARGET_KEYS, ("generated_iou", "generated_dice"))
    target["diversity_1_minus_iou"] = pairwise_diversity(rows["masks"])
    observed = []
    for slot in slot_ids:
        found = [row for row in rows["observed"] if row["class_id"] == slot]
        if found:
            observed.append(mean_over_samples(found, OBSERVED_KEYS))
    pairs = [mean_over_samples(rows["pairs"], PAIR_KEYS, ("matched_iou", "shuffled_iou"))] if rows["pairs"] else []
    return {"target": [target], "observed": observed, "pairs": pairs}


def payload(setting: Setting, cases: list[str], rows: dict[str, list], per_sample: dict[str, list], locks) -> dict:
    args, manifest, k = setting.args, setting.manifest, setting.args.num_samples
    summary = {key: summarize_table(rows[name], seed=SEED, draws=DRAWS) for key, name in SUMMARIES}
    swap = {metric: matched_versus_swapped(rows["pairs"], metric=metric, seed=SEED, draws=DRAWS) for metric in METRICS}
    swap.update(donor_policy="same_source_same_mask", donor_seed=SEED, donor_assignment_locks=locks)
    swap["n_pairs"] = len(rows["pairs"])
    out = {
        "schema_version": "stage2_fullres_b_a3_v3",
        "drop_mode": "single",
        "latent_source": "frozen_cache",
        "latent_cache_root": str(Path(args.latents).resolve()),
        "data_path": str(Path(args.points).resolve()),
        "sampler_seed_policy": "sample_mean_eval_repeat0" if k == 1 else f"sample_mean_eval_repeat0..{k - 1}",
        "num_samples": k,
        "sample_aggregation": None if k == 1 else AGGREGATION,
        "criterion_b": True,
        "criterion_a3": True,
        "criterion_d": swap,
        "shuffled_rows": rows["pairs"],
        "not_accuracy": False,
        "stage1_checkpoint": str(Path(args.tokenizer).resolve()),
        "stage2_checkpoint": str(Path(args.model).resolve()),
        "stage1_checkpoint_sha256": None,
        "cache_manifest": {key: manifest.get(key) for key in MANIFEST_KEYS},
        "target_class_ids": [int(args.structure)],
        "condition_class_ids": None,
        "condition_pool_class_ids": None,
        "target_class_ids_meaning": MEANING,
        "split": args.split,
        "val_ratio": None,
        "split_seed": SEED,
        "cases": len(cases),
        "case_names": list(cases),
        "cases_with_targets": len({row["case_id"] for row in rows["target"]}),
        "points_per_part": manifest["points_per_part"],
        "num_steps": 64,
        "sampler": "default",
        "repaint_r": None,
        "chunk_size": 65536,
        "amp": True,
        "true_fullres": bool(rows["target"]),
        "target_rows": rows["target"],
        "observed_rows": rows["observed"],
        "summary": summary,
    }
    if k > 1:
        out.update({f"{name}_rows_per_sample": per_sample[key] for key, name in PER_SAMPLE})
    return out


SUMMARIES = (("criterion_b", "target"), ("criterion_a3", "observed"))
METRICS = ("iou", "dice")
MANIFEST_KEYS = ("latent_std", "split_case_counts", "class_ids", "tokens_per_part", "channels")
MEANING = "workload only: ONE target hidden at a time; all other GT-available classes are condition"
PER_SAMPLE = (("target", "target"), ("observed", "observed"), ("pairs", "shuffled"))


@torch.no_grad()
def run(args: argparse.Namespace, cases: Sequence[str] | None = None) -> dict[str, Any]:
    """Score every request of ``--structure``; ``cases`` restricts the cases of the split (the case index of the
    noise stays the index in the whole split)."""
    manifest = json.loads((args.latents / "manifest.json").read_text(encoding="utf-8"))
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    if manifest["class_ids"] != list(tokenizer.slot_ids) or tokenizer.processor_depth > 0:
        raise SystemExit("needs the latents of this tokenizer, which must encode every slot on its own")
    setting = Setting(args, tokenizer, load_generative(args.model, args.device), manifest)
    order = split_cases(args.split_file, args.split)
    cases = order if cases is None else [name for name in order if name in set(cases)]
    position = setting.slot_ids.index(int(args.structure))
    found = requests(setting, cases, position)
    assignment = donors(setting, found, position)
    donor_of = {row["case_name"]: row["donor_case"] for row in (assignment or {"rows": []})["rows"]}
    rows: dict[str, list] = {"target": [], "observed": [], "pairs": []}
    per_sample: dict[str, list] = {"target": [], "observed": [], "pairs": []}
    for index, case in found:
        found_rows = score_request(setting, index, case, position, donor_of.get(case.name))
        if not found_rows["target"]:
            continue
        if args.num_samples > 1:
            for key in per_sample:
                per_sample[key].extend(found_rows[key])
            found_rows = reduce_request(found_rows, setting.slot_ids)
        for key in rows:
            rows[key].extend(found_rows[key])
        print(f"{case.name}: structure {args.structure}, {len(rows['target'])} requests", flush=True)
    locks = {str(args.structure): assignment["lock_sha256"]} if assignment is not None else {}
    out = payload(setting, cases, rows, per_sample, locks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True, type=Path, help="checkpoint or exported weights")
    parser.add_argument("--model", required=True, type=Path, help="the generative model (best_gen.pt)")
    parser.add_argument("--points", required=True, type=Path, help="the point data (metadata of the cases)")
    parser.add_argument("--latents", required=True, type=Path)
    parser.add_argument("--masks", required=True, type=Path)
    parser.add_argument("--split_file", required=True, type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--structure", required=True, type=int, help="the structure hidden in every request")
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.output = args.output.resolve()
    run(args)


if __name__ == "__main__":
    main()
