r"""Completion of withheld ImageCAS structures (Table 3, holdout columns): GestaltHeart, the PPCA-EM refit, the table.

Two groups of ImageCAS labels are withheld from the training of the generative model and from its checkpoint
selection: the holdout chambers (RA, RV, PA, LA, LV, Myo, and the derived heart built from them) and the holdout PV
and LAA.  Each withheld structure is completed on the ImageCAS cases of the split, one structure per request,
conditioned on the ImageCAS structures that remain (the condition pool), and scored by IoU against its label on the
256^3 grid; only the target slot is decoded.

    python -m experiments.completion.holdout <command> --group chambers|pv_laa [arguments]

  sample    GPU  one withheld structure completed by a holdout model, ``--num_samples`` samples per request
                 (sample k from ``hidden_generator(case index in the split, target position, k)``); Mean@K, the
                 IoU of every sample, the diversity, and the tokenizer reconstruction (oracle).
  em_fit    CPU  PPCA-EM refitted on the training latents with the same ImageCAS labels removed (rank 384,
                 residual-variance scale 256, T in 0, 1, 3, 10, 30): the predicted latents of every request.
  em_score  GPU  one (T, structure) of the refit decoded and scored like ``sample``.
  table     CPU  per group, the class-equal macro mean of every run and paired case bootstraps of every model
                 against every T of PPCA-EM.

The result files keep the names of the paper's runs: groups ``G6`` (chambers) and ``G2`` (PV and LAA),
``<results>/em/<G>_T<t>/`` (validation) or ``<results>/em/test/<G>_T<t>/``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import torch

from experiments.baselines import ppca
from experiments.completion.requests import (
    Case,
    annotated_slots,
    case_latents,
    decode,
    hidden_condition,
    hidden_generator,
    read_case,
    split_cases,
)
from experiments.completion.scores import mask_scores, pairwise_diversity
from gestaltheart import structures
from gestaltheart.evaluation.latents import read_latents
from gestaltheart.evaluation.references import load_masks
from gestaltheart.generative.completion import complete
from gestaltheart.generative.weights import load_generative
from gestaltheart.tokenizer.weights import load_tokenizer

GROUPS = {"chambers": ("G6", (3, 4, 5, 7, 9, 10)), "pv_laa": ("G2", (6, 8))}  # name -> (key in the files, slots)
PROTOCOLS = {"G6": "MM_G6", "G2": "MM_G2"}  # as the checkpoints of the paper record the holdout
T_LIST = (0, 1, 3, 10, 30)
RANK, SIGMA_SCALE = 384, 256.0
DRAWS = 5000
IMAGECAS = structures.dataset("imagecas")
DECODE = "target slot only, 256^3, sdf < 0, bf16 autocast"


def now() -> str:
    return datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds")


def withheld(slots: Sequence[int], derived: bool = True) -> tuple[int, ...]:
    """The ImageCAS slots removed from training: the group and, with derived parents, each parent of a member."""
    removed = set(slots)
    if derived:
        removed |= {parent for parent, parts in IMAGECAS.derived_parents.items() if set(parts) & set(slots)}
    return tuple(sorted(removed))


def condition_pool(slots: Sequence[int], derived: bool = True) -> list[int]:
    """The ImageCAS slots that remain after the holdout: the conditions of every request."""
    kept = IMAGECAS.slots if derived else tuple(s for s in IMAGECAS.slots if s not in IMAGECAS.derived_parents)
    return [s for s in kept if s not in withheld(slots, derived)]


def imagecas_cases(split_file: Path, split: str) -> list[str]:
    return sorted(name for name in split_cases(split_file, split) if name.startswith("imagecas__"))


def em_root(results: Path, key: str, t: int, split: str) -> Path:
    return Path(results) / "em" / (f"{key}_T{t}" if split == "val" else f"{split}/{key}_T{t}")


def imagecas_requests(args, slot: int, excluded=None) -> list[tuple[int, Case, set[int]]]:
    """(case index in the split, case, present slots) of the ImageCAS cases of the split that annotate ``slot``."""
    wanted = set(imagecas_cases(args.split_file, args.split))
    found = []
    for index, name in enumerate(split_cases(args.split_file, args.split)):
        if name in wanted:
            case = read_case(args.points, name)
            present = annotated_slots(case, excluded)
            if slot in present:
                found.append((index, case, present))
    return found


def checked_latents(args, case: Case, present: set[int], tokenizer, device) -> torch.Tensor:
    latents, has = case_latents(args.latents, args.split, case.name, tokenizer)
    if {s for s, flag in zip(tokenizer.slot_ids, has.tolist(), strict=True) if flag} != present:
        raise ValueError(f"{case.name}: the latents and the metadata disagree on the annotated slots")
    return latents.to(device)


def checkpoint_holdout(path: Path) -> dict[str, Any]:
    """The holdout that a checkpoint of the paper records (``provenance.source_holdout``), or {}."""
    state = torch.load(Path(path), map_location="cpu", weights_only=False)
    return dict((state.get("provenance") or {}).get("source_holdout") or {})


@torch.no_grad()
def sample_group(args: argparse.Namespace) -> None:
    """``sample``: the requests of one withheld structure, completed by a holdout model."""
    key, slots = GROUPS[args.group]
    manifest = json.loads((args.latents / "manifest.json").read_text())
    if tuple(manifest["class_ids"]) != structures.SLOT_IDS:
        raise SystemExit("needs the latents of the 31 slots")
    derived = not manifest.get("exclude_source_class_ids")
    pool = condition_pool(slots, derived)
    held = checkpoint_holdout(args.model)
    if held.get("protocol") != PROTOCOLS[key]:
        raise SystemExit(f"{args.model} was trained with holdout {held.get('protocol')!r}, not {PROTOCOLS[key]}")
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    device = next(tokenizer.parameters()).device
    model = load_generative(args.model, args.device)
    slot_ids = list(tokenizer.slot_ids)
    position = slot_ids.index(args.structure)
    rows = []
    for index, case, present in imagecas_requests(args, args.structure, manifest.get("exclude_source_class_ids")):
        has = torch.tensor([s in present for s in slot_ids], dtype=torch.bool)
        condition = hidden_condition(has, position, slot_ids, case.name, pool=pool, derived_parents=derived)
        if condition is None:
            continue
        if case.volume_shape != (256, 256, 256):
            raise SystemExit(f"{case.name}: expected the full 256^3 grid")
        rows.append(score_request(args, model, tokenizer, (index, case, present), condition.to(device), position))
        print(f"{case.name}: structure {args.structure}, IoU {rows[-1]['generated_iou']:.4f}", flush=True)
    write(
        args.output / f"class_{args.structure:02d}.json",
        {
            "schema_version": "source_holdout_mm_stage2_v1",
            "created_at": now(),
            "group": key,
            "protocol": PROTOCOLS[key],
            "class_id": args.structure,
            "condition_pool": pool,
            "d11": derived,
            "stage2_checkpoint": str(args.model),
            "checkpoint_source_holdout": held,
            "stage1_checkpoint": str(args.tokenizer),
            "latent_cache_root": str(args.latents),
            "split_file": str(args.split_file),
            "split": args.split,
            "num_samples": args.num_samples,
            "num_steps": 64,
            "sampler_seed_policy": "request_generator('single', split_seed 42, val-split case index, slot, k)",
            "decode": DECODE,
            "n_rows": len(rows),
            "target_rows": rows,
        },
    )


def score_request(args, model, tokenizer, request: tuple, condition: torch.Tensor, position: int) -> dict:
    """The row of one request: Mean@K of the samples, their IoUs and diversity, and the oracle."""
    index, case, present = request
    device = condition.device
    latents = checked_latents(args, case, present, tokenizer, device)
    slot = int(tokenizer.slot_ids[position])
    label = load_masks(args.masks, case.name, [slot], case.volume_shape)[..., 0]
    oracle = mask_scores(decode(tokenizer, latents, case, [slot])[..., 0], label)
    target = torch.zeros_like(condition)
    target[0, position] = True
    scores, masks = [], []
    for k in range(args.num_samples):
        completed = complete(model, latents, condition, target, hidden_generator(index, position, k, device))
        masks.append(decode(tokenizer, completed, case, [slot])[..., 0])
        scores.append(mask_scores(masks[-1], label))
    return {
        "case_id": case.name,
        "case_index": int(index),
        "source": "imagecas",
        "class_id": slot,
        "target_set": [slot],
        "condition_class_ids": [s for s, flag in zip(tokenizer.slot_ids, condition[0].tolist(), strict=True) if flag],
        "n_samples": len(scores),
        "generated_iou": float(np.mean([s["iou"] for s in scores])),
        "generated_dice": float(np.mean([s["dice"] for s in scores])),
        "generated_pred_voxels": float(np.mean([s["pred_voxels"] for s in scores])),
        "generated_iou_samples": [s["iou"] for s in scores],
        "diversity_1_minus_iou": pairwise_diversity(masks),
        "gt_voxels": oracle["gt_voxels"],
        "oracle_iou": oracle["iou"],
        "oracle_dice": oracle["dice"],
        "oracle_pred_voxels": oracle["pred_voxels"],
    }


def write(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1) + "\n")


def em_fit(args: argparse.Namespace) -> None:
    """``em_fit``: refit PPCA-EM without the withheld labels; write the predicted latents of every request."""
    key, slots = GROUPS[args.group]
    shape = ppca.read_manifest_shape(args.latents, structures.SLOT_IDS)
    pool, removed_slots = condition_pool(slots), withheld(slots)
    train = sorted(split_cases(args.split_file, "train"))
    samples, removed = {}, 0
    for case in train:
        parts = read_latents(args.latents, "train", case)
        if case.startswith("imagecas__"):
            removed += sum(1 for s in removed_slots if s in parts)
            parts = {s: v for s, v in parts.items() if s not in removed_slots}
        samples[case] = {s: v.reshape(shape) for s, v in parts.items()}
    cases = imagecas_cases(args.split_file, args.split)
    held = {case: read_latents(args.latents, args.split, case) for case in cases}
    for t in T_LIST:
        start = time.time()
        model = ppca.fit(samples, train, structures.SLOT_IDS, rank=RANK, iterations=t, sigma_scale=SIGMA_SCALE)
        root = em_root(args.output, key, t, args.split)
        relative = {s: [] for s in slots}
        written = 0
        for case in cases:
            parts = held[case]
            conditions = {s: parts[s].reshape(shape) for s in pool if s in parts}
            targets = [s for s in slots if s in parts]
            if not conditions or not targets:
                continue
            predicted = ppca.predict(model, conditions, targets)
            destination = root / "pred_latents" / args.split / case
            destination.mkdir(parents=True, exist_ok=True)
            for s in targets:
                latent = np.asarray(predicted[s], dtype=np.float32).reshape(shape)
                np.save(destination / f"class_{s:02d}.npy", latent, allow_pickle=False)
                truth = np.asarray(parts[s], dtype=np.float64).reshape(-1)
                relative[s].append(float(np.sum((latent.reshape(-1) - truth) ** 2) / (np.sum(truth**2) + 1e-12)))
                written += 1
        stopped = model.stopped or (model.history[-1].get("stopped") if model.history else None)
        record = {
            "created_at": now(),
            "group": key,
            "protocol": PROTOCOLS[key],
            "T": int(t),
            "rank": RANK,
            "sigma_scale": SIGMA_SCALE,
            "sigma2_ml": float(model.sigma2_ml),
            "stopped": stopped,
            "iterations_run": len(model.history),
            "algorithm": model.algorithm,
            "class_ids_modelled": list(structures.SLOT_IDS),
            "condition_pool": pool,
            "targets": list(slots),
            "excluded_ic_train_classes": list(removed_slots),
            "removed_ic_train_blocks": removed,
            "n_train_cases": len(train),
            "n_val_cases": len(cases),
            "n_predictions": written,
            "cache_root": str(args.latents),
            "latent_relmse": {
                str(s): {"n": len(v), "mean": float(np.mean(v)) if v else None} for s, v in relative.items()
            },
            "seconds": round(time.time() - start, 1),
        }
        write(root / "manifest.json", record)
        print(f"{key} T={t}: {written} predictions", flush=True)


@torch.no_grad()
def em_score(args: argparse.Namespace) -> None:
    """``em_score``: the PPCA-EM prediction of one structure for every request, decoded and scored."""
    key, slots = GROUPS[args.group]
    pool = condition_pool(slots)
    root = em_root(args.output, key, args.t, args.split)
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    device = next(tokenizer.parameters()).device
    slot_ids = list(tokenizer.slot_ids)
    position = slot_ids.index(args.structure)
    rows = []
    for index, case, present in imagecas_requests(args, args.structure):
        prediction = root / "pred_latents" / args.split / case.name / f"class_{args.structure:02d}.npy"
        if not prediction.is_file():
            raise SystemExit(f"missing PPCA-EM prediction {prediction}")
        latents = checked_latents(args, case, present, tokenizer, device)
        completed = latents.clone()
        completed[0, position] = torch.from_numpy(np.load(prediction).reshape(latents.shape[2:])).to(latents)
        label = load_masks(args.masks, case.name, [args.structure], case.volume_shape)[..., 0]
        scores = mask_scores(decode(tokenizer, completed, case, [args.structure])[..., 0], label)
        oracle = mask_scores(decode(tokenizer, latents, case, [args.structure])[..., 0], label)
        rows.append(
            {
                "case_id": case.name,
                "case_index": int(index),
                "source": "imagecas",
                "class_id": args.structure,
                "target_set": [args.structure],
                "condition_class_ids": sorted(s for s in pool if s in present),
                "predictor": f"em_holdout_mm_{key}_T{args.t}",
                "generated_iou": scores["iou"],
                "generated_dice": scores["dice"],
                "generated_pred_voxels": scores["pred_voxels"],
                "gt_voxels": scores["gt_voxels"],
                "generated_volume_ratio": scores["pred_volume_ratio"],
                "oracle_iou": oracle["iou"],
                "oracle_dice": oracle["dice"],
                "oracle_pred_voxels": oracle["pred_voxels"],
            }
        )
    content = {"schema_version": "source_holdout_mm_em_v1", "created_at": now(), "group": key, "T": args.t}
    content.update(class_id=args.structure, condition_pool=pool, stage1_checkpoint=str(args.tokenizer))
    content.update(latent_cache_root=str(args.latents), split_file=str(args.split_file), split=args.split)
    content.update(decode=DECODE, n_rows=len(rows), target_rows=rows)
    write(root / "fullres" / f"class_{args.structure:02d}.json", content)


def _table_of(paths: Sequence[Path]) -> dict[tuple[str, int], float]:
    out = {}
    for path in paths:
        for row in json.loads(path.read_text())["target_rows"]:
            out[(row["case_id"], int(row["class_id"]))] = float(row["generated_iou"])
    return out


def _macro(table: dict, cases: Sequence[str], slots: Sequence[int]) -> float:
    return float(np.mean([np.mean([table[(c, s)] for c in cases if (c, s) in table]) for s in slots]))


def _paired(left: dict, right: dict, slots: Sequence[int]) -> dict[str, Any] | None:
    """left - right: the macro difference on the common cases and its case bootstrap."""
    common = sorted({c for c, _ in left} & {c for c, _ in right})
    if not common:
        return None
    rng = np.random.default_rng(42)
    differences = []
    for _ in range(DRAWS):
        pick = [common[i] for i in rng.integers(0, len(common), len(common))]
        differences.append(_macro(left, pick, slots) - _macro(right, pick, slots))
    differences = np.asarray(differences)
    low, high = np.percentile(differences, [2.5, 97.5])
    p = min(1.0, 2 * min(float(np.mean(differences <= 0)), float(np.mean(differences >= 0))))
    delta = _macro(left, common, slots) - _macro(right, common, slots)
    return {"delta": delta, "ci95": [float(low), float(high)], "p_two_sided": p, "draws": DRAWS, "n_cases": len(common)}


def table(args: argparse.Namespace) -> None:
    """``table``: the rows of every run (``--runs G6/<name>=<dir> ...``) and of PPCA-EM, and their differences."""
    result = {
        "created_at": now(),
        "note": "four-source source holdout, IC val, 256^3 IoU, class-equal MACRO; Stage2 rows are Mean@K",
        "groups": {},
    }
    runs = dict(item.split("=", 1) for item in args.runs or [])
    for key, slots in GROUPS.values():
        tables = {
            f"EM_T{t}": _table_of(sorted((em_root(args.results, key, t, args.split) / "fullres").glob("class_*.json")))
            for t in T_LIST
        }
        for name, root in runs.items():
            if name.startswith(key + "/"):
                found = sorted(Path(root).glob("class_*.json")) or sorted(Path(root).glob("class_*/fullres_b_a3.json"))
                tables[name] = _table_of(found)
        tables = {name: found for name, found in tables.items() if found}
        rows, paired = {}, {}
        for name, found in tables.items():
            cases = sorted({c for c, _ in found})
            per_class = {
                str(s): {
                    "mean": float(np.mean([v for (_, ss), v in found.items() if ss == s])),
                    "n": sum(1 for (_, ss) in found if ss == s),
                }
                for s in slots
            }
            rows[name] = {"macro": _macro(found, cases, slots), "n_cases": len(cases), "n_pairs": len(found)}
            rows[name]["per_class"] = per_class
        for left in [name for name in tables if not name.startswith("EM_")]:
            for right in [name for name in tables if name.startswith("EM_")]:
                difference = _paired(tables[left], tables[right], slots)
                if difference is not None:
                    paired[f"{left} - {right}"] = difference
        result["groups"][key] = {"classes": list(slots), "rows": rows, "paired": paired}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1) + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("sample", help="complete one withheld structure with a holdout model (GPU)")
    fit = commands.add_parser("em_fit", help="refit PPCA-EM without the withheld labels (CPU)")
    score = commands.add_parser("em_score", help="decode and score one (T, structure) of the refit (GPU)")
    for command in (sample, fit, score):
        command.add_argument("--group", required=True, choices=tuple(GROUPS))
        command.add_argument("--latents", required=True, type=Path)
        command.add_argument("--split_file", required=True, type=Path)
        command.add_argument("--split", choices=("val", "test"), default="val")
    for command in (sample, score):
        command.add_argument("--tokenizer", required=True, type=Path)
        command.add_argument("--points", required=True, type=Path)
        command.add_argument("--masks", required=True, type=Path)
        command.add_argument("--structure", required=True, type=int, help="a structure of the group")
        command.add_argument("--device", default="cuda")
    sample.add_argument("--model", required=True, type=Path, help="the holdout model (best_gen.pt)")
    sample.add_argument("--num_samples", type=int, default=5)
    sample.add_argument("--output", required=True, type=Path, help="directory of the run")
    fit.add_argument("--output", required=True, type=Path, help="the holdout results (em/ is written there)")
    score.add_argument("--t", required=True, type=int, choices=T_LIST)
    score.add_argument("--output", required=True, type=Path, help="the holdout results (as for em_fit)")
    summary = commands.add_parser("table", help="the table of the holdout runs and PPCA-EM (CPU)")
    summary.add_argument("--results", required=True, type=Path, help="the holdout results (em/ of em_fit)")
    summary.add_argument("--runs", nargs="*", default=None, help="G6/<name>=<directory> or G2/<name>=<directory>")
    summary.add_argument("--split", choices=("val", "test"), default="val")
    summary.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command in ("sample", "em_score") and args.structure not in GROUPS[args.group][1]:
        parser.error(f"structure {args.structure} is not in the group {args.group}")
    {"sample": sample_group, "em_fit": em_fit, "em_score": em_score, "table": table}[args.command](args)


if __name__ == "__main__":
    main()
