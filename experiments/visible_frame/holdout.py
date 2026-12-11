r"""The holdout chambers with the frame estimated from the visible structures (Supp. D.4).

The requests of ``experiments.completion.holdout`` (one withheld structure at a time, conditioned on the ImageCAS
structures that remain, the same noise), answered with the visible structures re-encoded in the estimated frame
(``experiments.visible_frame.encode``); the completions are decoded through the estimated frame onto the case's own
256^3 grid and scored against its label.  No model is retrained.

  sample    GPU  one withheld structure completed by a holdout model, K samples (K = 1 for a regression model);
                 with ``--rows`` one JSON line per case as it finishes (resumable on the same GPU type, the GPU type
                 recorded) -> ``<output_dir>/class_XX.json``
  em_fit    CPU  PPCA-EM refitted as for the holdout (the withheld ImageCAS labels removed from training), predicting
                 the withheld structures from the re-encoded visible latents -> ``<frame_root>/em_est/T<t>.npz``
  em_score  GPU  one (T, structure) of these predictions, decoded the same way -> ``<frame_root>/score_em/T<t>/``
  pairs     CPU  the rows of each run and of PPCA-EM paired by case with their rows in the case's own frame (the
                 holdout results of ``experiments.completion.holdout``) -> ``<frame_root>/collect.json``

    python -m experiments.visible_frame.holdout sample --structure 3 --model <run>/best_gen.pt --frame_root R \
        --tokenizer T --points P --latents L --masks M --split_file S --output_dir D [--num_samples 1 --rows]
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.baselines import ppca
from experiments.completion.holdout import (
    PROTOCOLS,
    RANK,
    SIGMA_SCALE,
    T_LIST,
    condition_pool,
    em_root,
    withheld,
)
from experiments.completion.requests import (
    annotated_slots,
    case_latents,
    hidden_condition,
    hidden_generator,
    read_case,
    split_cases,
)
from experiments.completion.scores import mask_scores, pairwise_diversity
from experiments.cooccurrence.design import now, write
from experiments.visible_frame import rows as row_files
from experiments.visible_frame.frame import HOLDOUT, read_frames
from gestaltheart import structures
from gestaltheart.evaluation.latents import read_latents
from gestaltheart.evaluation.references import load_masks
from gestaltheart.generative.completion import complete
from gestaltheart.generative.weights import load_generative
from gestaltheart.tokenizer.decode import decode_grid
from gestaltheart.tokenizer.weights import load_tokenizer

KEY, GROUP = HOLDOUT
POOL = condition_pool(GROUP)
DRAWS = 5000
SEED_POLICY = "request_generator('single', split_seed 42, val-split case index, slot, k)"  # as the files say
DECODE = "target slot only, 256^3 canonical grid through the estimated frame, sdf < 0, bf16 autocast"


def estimated_latents(latents: torch.Tensor, frame_root: Path, case: str, slot_ids: Sequence[int]) -> torch.Tensor:
    """The latents of a case with every structure re-encoded in the estimated frame in place of the stored one."""
    found = dict(np.load(Path(frame_root) / "latents_est" / f"{case}.npz"))
    out = latents.clone()
    for position, slot in enumerate(slot_ids):
        if f"class_{slot:02d}" in found:
            value = torch.from_numpy(found[f"class_{slot:02d}"].astype(np.float32))
            out[0, position] = value.to(device=latents.device, dtype=latents.dtype)
    return out


def decode_through(tokenizer, latents: torch.Tensor, frame: dict, slot: int, volume_shape) -> np.ndarray:
    """The mask of one slot on the case's grid, queried through the estimated frame."""
    shifts, scale = np.asarray(frame["shifts_est"]), float(frame["sf_est"])
    return decode_grid(
        tokenizer, latents, volume_shape=volume_shape, shifts=shifts, scale_factor=scale, slot_ids=[slot]
    )[..., 0]


def case_inputs(args, tokenizer, name: str, slot_ids: list[int]) -> tuple[Any, set[int], torch.Tensor, torch.Tensor]:
    """A validation case: its metadata, annotated slots, stored latents and latents of the estimated frame."""
    case = read_case(args.points, name)
    present = annotated_slots(case)
    latents, has = case_latents(args.latents, "val", name, tokenizer)
    if {s for s, flag in zip(slot_ids, has.tolist(), strict=True) if flag} != present:
        raise ValueError(f"{name}: the latents and the metadata disagree on the annotated slots")
    latents = latents.to(torch.device(args.device))
    return case, present, latents, estimated_latents(latents, args.frame_root, name, slot_ids)


def provenance(path: Path) -> dict[str, Any]:
    return dict(torch.load(Path(path), map_location="cpu", weights_only=False).get("provenance") or {})


def request_row(name: str, index: int, slot: int, condition, slot_ids, scores, masks, oracle, frame) -> dict:
    """The row of one request: Mean@K of the samples, their IoUs, diversity, the oracle in the estimated frame."""
    return {
        "case_id": name,
        "case_index": int(index),
        "class_id": slot,
        "condition_class_ids": [s for s, flag in zip(slot_ids, condition[0].tolist(), strict=True) if flag],
        "n_samples": len(scores),
        "generated_iou": float(np.mean([s["iou"] for s in scores])),
        "generated_iou_samples": [s["iou"] for s in scores],
        "generated_pred_voxels": float(np.mean([s["pred_voxels"] for s in scores])),
        "diversity_1_minus_iou": pairwise_diversity(masks),
        "gt_voxels": oracle["gt_voxels"],
        "oracle_est_iou": oracle["iou"],
        "center_err_mm": frame["center_err_mm"],
        "volume_ratio_est_over_true": frame["volume_ratio_est_over_true"],
    }


@torch.no_grad()
def sample(args: argparse.Namespace) -> None:
    """``sample``: the requests of one withheld structure, answered by a holdout model in the estimated frame."""
    frames = read_frames(args.frame_root)
    manifest = json.loads((args.latents / "manifest.json").read_text())
    if tuple(manifest["class_ids"]) != structures.SLOT_IDS or manifest.get("exclude_source_class_ids"):
        raise SystemExit("needs the latents with derived parents")
    found = provenance(args.model)
    held = dict(found.get("source_holdout") or {})
    if held.get("protocol") != PROTOCOLS[KEY]:
        raise SystemExit(f"{args.model} was trained with holdout {held.get('protocol')!r}, not {PROTOCOLS[KEY]}")
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    device, slot_ids = torch.device(args.device), [int(s) for s in tokenizer.slot_ids]
    model = load_generative(args.model, args.device)
    position = slot_ids.index(args.structure)
    jsonl, done, gpu = None, {}, None
    if args.rows:  # one line per case as it finishes, resumable on the same GPU type
        row_files.outside(args.output_dir, args.frame_root)
        gpu = row_files.gpu_name(device)
        jsonl = args.output_dir / "rows" / f"class_{args.structure:02d}.jsonl"
        done = row_files.done_rows(jsonl, gpu=gpu)
    rows = []
    for index, name in enumerate(split_cases(args.split_file, "val")):
        if name not in frames:
            continue
        if name in done:
            rows.append(done[name])
            continue
        case = read_case(args.points, name)
        present = annotated_slots(case)
        if args.structure not in present:
            continue
        has = torch.tensor([s in present for s in slot_ids], dtype=torch.bool)
        condition = hidden_condition(has, position, slot_ids, name, pool=POOL, derived_parents=True)
        if condition is None:
            continue
        case, present, _, estimated = case_inputs(args, tokenizer, name, slot_ids)
        frame = frames[name]
        label = load_masks(args.masks, name, [args.structure], case.volume_shape)[..., 0]
        oracle = mask_scores(decode_through(tokenizer, estimated, frame, args.structure, case.volume_shape), label)
        condition, target = condition.to(device), torch.zeros(1, len(slot_ids), dtype=torch.bool, device=device)
        target[0, position] = True
        scores, masks = [], []
        for k in range(args.num_samples):
            completed = complete(model, estimated, condition, target, hidden_generator(index, position, k, device))
            masks.append(decode_through(tokenizer, completed, frame, args.structure, case.volume_shape))
            scores.append(mask_scores(masks[-1], label))
        rows.append(request_row(name, index, args.structure, condition, slot_ids, scores, masks, oracle, frame))
        if jsonl is not None:
            rows[-1]["gpu_name"] = gpu
            row_files.append_row(jsonl, rows[-1])
        print(f"{name}: structure {args.structure}, IoU {rows[-1]['generated_iou']:.4f}", flush=True)
    content = {"schema_version": "visible_frame_g6_stage2_v1", "created_at": now(), "class_id": args.structure}
    content.update(condition_pool=POOL, stage2_checkpoint=str(args.model), checkpoint_source_holdout=held)
    content.update(frame="estimated from visible", num_samples=args.num_samples, num_steps=64)
    content.update(sampler_seed_policy=SEED_POLICY, decode=DECODE, n_rows=len(rows), target_rows=rows)
    if jsonl is not None:  # limit_cases: a key of the files of the paper's runs, always null here
        content.update(gpu_name=gpu, model_kind=str(found.get("model_kind") or ""), frame_root=str(args.frame_root))
        content.update(rows_jsonl=str(jsonl), limit_cases=None, n_rows_resumed=len(done))
    write(args.output_dir / f"class_{args.structure:02d}.json", content)


def em_fit(args: argparse.Namespace) -> None:
    """``em_fit``: the PPCA-EM of the holdout, predicting the withheld structures from the re-encoded latents."""
    start = time.time()
    shape = ppca.read_manifest_shape(args.latents, structures.SLOT_IDS)
    removed_slots = withheld(GROUP)
    train = sorted(split_cases(args.split_file, "train"))
    samples, removed = {}, 0
    for case in train:  # as experiments.completion.holdout em_fit
        parts = read_latents(args.latents, "train", case)
        if case.startswith("imagecas__"):
            removed += sum(1 for s in removed_slots if s in parts)
            parts = {s: v for s, v in parts.items() if s not in removed_slots}
        samples[case] = {s: v.reshape(shape) for s, v in parts.items()}
    cases = sorted(read_frames(args.frame_root))
    found = {c: dict(np.load(args.frame_root / "latents_est" / f"{c}.npz")) for c in cases}
    (args.frame_root / "em_est").mkdir(parents=True, exist_ok=True)
    for t in T_LIST:
        model = ppca.fit(samples, train, structures.SLOT_IDS, rank=RANK, iterations=t, sigma_scale=SIGMA_SCALE)
        predictions = {}
        for case in cases:
            latents = found[case]
            conditions = {
                s: latents[f"class_{s:02d}"].astype(np.float32).reshape(shape)
                for s in POOL
                if f"class_{s:02d}" in latents
            }
            targets = [s for s in GROUP if f"class_{s:02d}" in latents]
            if not conditions or not targets:
                continue
            predicted = ppca.predict(model, conditions, targets)
            for s in targets:
                predictions[f"{case}__class_{s:02d}"] = np.asarray(predicted[s], dtype=np.float32).reshape(shape)
        np.savez(args.frame_root / "em_est" / f"T{t}.npz", **predictions)
        print(f"T={t}: {len(predictions)} predictions, {removed} ImageCAS training latents removed "
              f"({time.time() - start:.0f} s)", flush=True)  # fmt: skip


@torch.no_grad()
def em_score(args: argparse.Namespace) -> None:
    """``em_score``: the predictions of one (T, structure) decoded through the estimated frame and scored."""
    frames = read_frames(args.frame_root)
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    slot_ids = [int(s) for s in tokenizer.slot_ids]
    position = slot_ids.index(args.structure)
    predictions = np.load(args.frame_root / "em_est" / f"T{args.t}.npz")
    rows = []
    for name in sorted(frames):
        key = f"{name}__class_{args.structure:02d}"
        if key not in predictions.files:
            continue
        case, _, _, estimated = case_inputs(args, tokenizer, name, slot_ids)
        frame = frames[name]
        label = load_masks(args.masks, name, [args.structure], case.volume_shape)[..., 0]
        oracle = mask_scores(decode_through(tokenizer, estimated, frame, args.structure, case.volume_shape), label)
        completed = estimated.clone()
        value = torch.from_numpy(predictions[key].reshape(estimated.shape[2:]))
        completed[0, position] = value.to(device=estimated.device, dtype=estimated.dtype)
        scores = mask_scores(decode_through(tokenizer, completed, frame, args.structure, case.volume_shape), label)
        rows.append({"case_id": name, "class_id": args.structure, "generated_iou": scores["iou"]})
        rows[-1].update(generated_dice=scores["dice"], generated_pred_voxels=scores["pred_voxels"])
        rows[-1].update(
            gt_voxels=scores["gt_voxels"], oracle_est_iou=oracle["iou"], center_err_mm=frame["center_err_mm"]
        )
    content = {"schema_version": "visible_frame_g6_em_v1", "created_at": now(), "T": args.t, "class_id": args.structure}
    content.update(
        frame="estimated from visible", decode="target slot only, 256^3 canonical grid through the estimated frame"
    )
    content.update(n_rows=len(rows), target_rows=rows)
    write(args.frame_root / "score_em" / f"T{args.t}" / f"class_{args.structure:02d}.json", content)


def target_rows(path: Path) -> dict[str, dict]:
    """The rows of a ``class_XX.json`` by case; none for a missing file."""
    return {r["case_id"]: r for r in json.loads(path.read_text()).get("target_rows", [])} if path.exists() else {}


def paired_by_case(true: dict, estimated: dict, key_true: str, key_estimated: str, seed: int = 0) -> dict | None:
    """The macro means of the rows of both frames on their common cases, and the estimated minus the own frame with a
    bootstrap that resamples the cases of each structure (``DRAWS`` draws)."""
    slots = [s for s in estimated if estimated[s] and true.get(s)]
    if not slots:
        return None
    pairs = {}
    for s in slots:
        common = sorted(set(true[s]) & set(estimated[s]))
        pairs[s] = np.asarray([[true[s][c][key_true], estimated[s][c][key_estimated]] for c in common])
    mean_true = float(np.mean([p[:, 0].mean() for p in pairs.values()]))
    mean_estimated = float(np.mean([p[:, 1].mean() for p in pairs.values()]))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(DRAWS):
        draws.append(
            np.mean([(p[i, 1] - p[i, 0]).mean() for p in pairs.values() for i in [rng.integers(0, len(p), len(p))]])
        )
    low, high = np.percentile(draws, [2.5, 97.5])
    return {
        "classes": slots,
        "n_pairs": {str(s): int(len(p)) for s, p in pairs.items()},
        "macro_true": mean_true,
        "macro_est": mean_estimated,
        "delta": mean_estimated - mean_true,
        "delta_ci95": [float(low), float(high)],
        "per_class": {str(s): {"true": float(p[:, 0].mean()), "est": float(p[:, 1].mean())} for s, p in pairs.items()},
    }


def pairs(args: argparse.Namespace) -> None:
    """``pairs``: every run and every T of PPCA-EM in both frames."""
    found: dict[str, Any] = {"created_at": now(), "stage2": {}, "em": {}}
    for run in args.runs:
        true = {s: target_rows(args.holdout / "eval" / run / f"class_{s:02d}.json") for s in GROUP}
        estimated = {s: target_rows(args.frame_root / "score_stage2" / run / f"class_{s:02d}.json") for s in GROUP}
        found["stage2"][run] = {
            "iou": paired_by_case(true, estimated, "generated_iou", "generated_iou"),
            "oracle": paired_by_case(true, estimated, "oracle_iou", "oracle_est_iou"),
        }
    for t in T_LIST:
        true = {s: target_rows(em_root(args.holdout, KEY, t, "val") / "fullres" / f"class_{s:02d}.json") for s in GROUP}
        estimated = {s: target_rows(args.frame_root / "score_em" / f"T{t}" / f"class_{s:02d}.json") for s in GROUP}
        found["em"][f"T{t}"] = paired_by_case(true, estimated, "generated_iou", "generated_iou")
    write(args.frame_root / "collect.json", found)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sample_parser = commands.add_parser("sample", help="a holdout model in the estimated frame (GPU)")
    fit_parser = commands.add_parser("em_fit", help="PPCA-EM from the re-encoded latents (CPU)")
    score_parser = commands.add_parser("em_score", help="one (T, structure) of PPCA-EM (GPU)")
    pairs_parser = commands.add_parser("pairs", help="the rows of both frames paired by case (CPU)")
    for command in (sample_parser, fit_parser, score_parser, pairs_parser):
        command.add_argument("--frame_root", required=True, type=Path, help="the directory of the fit")
    for command in (sample_parser, fit_parser, score_parser):
        command.add_argument("--latents", required=True, type=Path)
        command.add_argument("--split_file", required=True, type=Path)
    for command in (sample_parser, score_parser):
        command.add_argument("--structure", required=True, type=int, choices=GROUP)
        command.add_argument("--tokenizer", required=True, type=Path)
        command.add_argument("--points", required=True, type=Path)
        command.add_argument("--masks", required=True, type=Path)
        command.add_argument("--device", default="cuda")
    sample_parser.add_argument("--model", required=True, type=Path, help="a holdout-chambers model (best_gen.pt)")
    sample_parser.add_argument("--output_dir", required=True, type=Path)
    sample_parser.add_argument("--num_samples", type=int, default=5)
    sample_parser.add_argument("--rows", action="store_true", help="one JSON line per case, resumable")
    score_parser.add_argument("--t", required=True, type=int, choices=T_LIST)
    pairs_parser.add_argument(
        "--holdout", required=True, type=Path, help="the results of experiments.completion.holdout"
    )
    pairs_parser.add_argument(
        "--runs", nargs="+", required=True, help="runs under <holdout>/eval and <frame_root>/score_stage2"
    )
    args = parser.parse_args(argv)
    {"sample": sample, "em_fit": em_fit, "em_score": em_score, "pairs": pairs}[args.command](args)


if __name__ == "__main__":
    main()
