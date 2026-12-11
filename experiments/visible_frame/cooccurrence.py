r"""Cutting co-occurrence with the frame estimated from the conditions (Supp. D.5): X = {RA, PA, LA} completed from
B = {PV, LAA, aorta} in a frame estimated from B alone.

The case's own frame comes from its heart, which contains X.  The frame fitted on TotalSeg from exactly B
(``experiments.visible_frame.frame --fit totalseg --visible 6 8 15``) uses no ImageCAS chamber label; B is re-encoded
in it (``experiments.visible_frame.encode``).  Everything else is the indirect request of
``experiments.cooccurrence.complete``: the same case index, noise, 64 steps, K = 5 samples, scores and final weights.
The direct requests (X from A) are not repeated: there is no estimate of the frame from A.

  sample      GPU  one structure of X completed by the model of a design; one JSON line per case as it finishes,
                   resumable on the same GPU type -> ``<output_dir>/class_XX_two_hop.json``
  class_mean  CPU  the Class mean of the experiment (the template of the 40 carriers of X) placed by the estimated
                   frame and, as a check, by the case's own frame; one JSON line per case and structure
                   -> ``<output_dir>/rows.json``

    python -m experiments.visible_frame.cooccurrence sample --model <run>/last.pt --structure 3 --frame_root R \
        --tokenizer T --points P --latents L --masks M --split_file S --output_dir D
    python -m experiments.visible_frame.cooccurrence class_mean --visibility V.json --frame_root R --points P \
        --masks M --split_file S --output_dir D
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from experiments.completion.requests import annotated_slots, case_latents, read_case, split_cases
from experiments.completion.scores import mask_scores
from experiments.cooccurrence.class_mean import carriers_of, label, mean_shape, metadata, place
from experiments.cooccurrence.complete import condition_of, request_row, sample_request
from experiments.cooccurrence.design import (
    CONDITIONS,
    X_GROUPS,
    imagecas_cases,
    now,
    over_samples,
    request_scores,
    write,
)
from experiments.visible_frame import rows as row_files
from experiments.visible_frame.definitions import COOCCURRENCE_CLASS_MEAN
from experiments.visible_frame.holdout import decode_through, estimated_latents
from gestaltheart.generative.weights import load_generative
from gestaltheart.tokenizer.weights import load_tokenizer

CONDITION = "two_hop"  # X from B, the indirect requests
X = X_GROUPS["LRP"]
SEED_POLICY = "request_generator('single', split_seed 42, val-split case index, slot, k)"  # as the files say
DECODE = "target slot only, 256^3 canonical grid through the frame, sdf < 0, bf16 autocast"


def frame_cases(frame_root: Path) -> dict:
    """The frames of a fit; it must be the TotalSeg fit from exactly B."""
    found = json.loads((Path(frame_root) / "frames.json").read_text())
    visible = tuple(int(s) for s in found["visible_class_ids"])
    if visible != tuple(CONDITIONS[CONDITION]) or found.get("fit_source") != "totalseg":
        raise SystemExit(f"{frame_root}: needs the TotalSeg fit from exactly {CONDITIONS[CONDITION]}")
    return found["cases"]


@torch.no_grad()
def sample(args: argparse.Namespace) -> None:
    """``sample``: the indirect requests of one structure of X in the estimated frame."""
    givens = CONDITIONS[CONDITION]
    frames = frame_cases(args.frame_root)
    output_dir = row_files.outside(args.output_dir, args.frame_root)
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    device, slot_ids = torch.device(args.device), [int(s) for s in tokenizer.slot_ids]
    position = slot_ids.index(args.structure)
    model = load_generative(args.model, args.device)
    wanted = set(imagecas_cases(args.split_file, "val"))
    gpu = row_files.gpu_name(device)
    name = f"class_{args.structure:02d}_{CONDITION}"
    jsonl = output_dir / "rows" / f"{name}.jsonl"
    done = row_files.done_rows(jsonl, gpu=gpu)
    rows = []
    for index, case_name in enumerate(split_cases(args.split_file, "val")):
        if case_name not in wanted:
            continue
        if case_name in done:
            rows.append(done[case_name])
            continue
        case = read_case(args.points, case_name)
        present = annotated_slots(case)
        if args.structure not in present or not set(givens) <= present:
            continue
        latents, has = case_latents(args.latents, "val", case_name, tokenizer)
        if {s for s, flag in zip(slot_ids, has.tolist(), strict=True) if flag} != present:
            raise ValueError(f"{case_name}: the latents and the metadata disagree on the annotated slots")
        found = np.load(args.frame_root / "latents_est" / f"{case_name}.npz").files
        lacking = [s for s in (*givens, args.structure) if f"class_{s:02d}" not in found]
        if lacking:
            raise SystemExit(f"{case_name}: no latent in the estimated frame for {lacking}")
        estimated = estimated_latents(latents.to(device), args.frame_root, case_name, slot_ids)
        frame = frames[case_name]
        truth = label(args.masks, case_name, args.structure)

        def decode_target(z: torch.Tensor, case=case, frame=frame) -> np.ndarray:
            return decode_through(tokenizer, z, frame, args.structure, case.volume_shape)

        oracle = mask_scores(decode_target(estimated), truth)["iou"]
        scores, masks = sample_request(
            model, estimated, condition_of(slot_ids, givens, device), position, index, decode_target, truth,
            float(case.metadata["voxel_mm"]), args.num_samples,
        )  # fmt: skip
        row = request_row(case_name, index, args.structure, CONDITION, scores, masks)
        rows.append(cut_row(row, oracle, frame, gpu))
        row_files.append_row(jsonl, rows[-1])
        print(f"{case_name}: structure {args.structure}, IoU {rows[-1]['iou']:.4f}, oracle {oracle:.4f}", flush=True)
    content = {"schema_version": "visible_frame_e3_score_v1", "created_at": now(), "checkpoint": str(args.model)}
    content.update(run=args.model.parent.name, class_id=args.structure, condition=CONDITION)
    content.update(condition_class_ids=list(givens), frame="estimated from the conditions (TotalSeg fit)")
    content.update(frame_root=str(args.frame_root), num_samples=args.num_samples, num_steps=64)
    content.update(seed_policy=SEED_POLICY, decode=DECODE, gpu_name=gpu, limit_cases=None, n_rows_resumed=len(done))
    content.update(rows_jsonl=str(jsonl), n_rows=len(rows), rows=rows)  # limit_cases: a key of the paper's files
    write(output_dir / f"{name}.json", content)


def cut_row(row: dict, oracle: float | None, frame: dict, gpu: str) -> dict:
    """A row of ``experiments.cooccurrence.complete`` with the frame, the oracle and the GPU type."""
    out = {key: row[key] for key in ("case_id", "case_index", "class_id", "condition", "condition_class_ids")}
    out["frame"] = "est"
    out.update({key: value for key, value in row.items() if key not in out})
    out.update(oracle_iou=oracle, center_err_mm=frame["center_err_mm"])
    out.update(volume_ratio_est_over_true=frame["volume_ratio_est_over_true"], gpu_name=gpu)
    return out


def class_mean(args: argparse.Namespace) -> None:
    """``class_mean``: the template of the carriers of X in the estimated frame and in the case's own frame."""
    visibility = json.loads(args.visibility.read_text())
    frames = frame_cases(args.frame_root)
    output_dir = row_files.outside(args.output_dir, args.frame_root)
    jsonl = output_dir / "rows" / "cases.jsonl"
    done = row_files.done_rows(jsonl, key="key")
    cases = imagecas_cases(args.split_file, "val")
    rows = []
    for slot in X if args.structure is None else (args.structure,):
        todo = [c for c in cases if f"{c}|{slot}" not in done]
        rows.extend(done[f"{c}|{slot}"] for c in cases if f"{c}|{slot}" in done)
        if not todo:
            continue
        carriers = carriers_of(visibility, slot)
        template, threshold = mean_shape(args.points, args.masks, carriers, slot)
        for case in todo:
            meta, truth, frame = metadata(args.points, case), label(args.masks, case, slot), frames[case]
            own = place(template, threshold, meta["shifts"], float(meta["scale_factor"]), truth.shape)
            estimated = place(template, threshold, frame["shifts_est"], float(frame["sf_est"]), truth.shape)
            scores = request_scores(estimated, truth, float(meta["voxel_mm"]))
            row = {"key": f"{case}|{slot}", "case_id": case, "class_id": slot, "condition": CONDITION, "n_samples": 1}
            row.update(frame="est", **over_samples([scores]))
            row.update(true_frame_iou=request_scores(own, truth, float(meta["voxel_mm"]))["iou"])
            row.update(n_carriers=len(carriers), center_err_mm=frame["center_err_mm"])
            row_files.append_row(jsonl, row)
            rows.append(row)
    content = {"schema_version": "visible_frame_e3_template_v1", "created_at": now()}
    content.update(definition=COOCCURRENCE_CLASS_MEAN, visibility=str(args.visibility))
    content.update(classes=list(X if args.structure is None else (args.structure,)), limit_cases=None)
    content.update(n_rows=len(rows), rows=rows)
    write(output_dir / "rows.json", content)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sample_parser = commands.add_parser("sample", help="X from B in the estimated frame (GPU)")
    mean_parser = commands.add_parser("class_mean", help="the template of the carriers of X (CPU)")
    for command in (sample_parser, mean_parser):
        command.add_argument("--frame_root", required=True, type=Path, help="the TotalSeg fit from B")
        command.add_argument("--points", required=True, type=Path)
        command.add_argument("--masks", required=True, type=Path)
        command.add_argument("--split_file", required=True, type=Path)
        command.add_argument("--output_dir", required=True, type=Path)
    sample_parser.add_argument("--model", required=True, type=Path, help="the model of a design (<run>/last.pt)")
    sample_parser.add_argument("--structure", required=True, type=int, choices=X)
    sample_parser.add_argument("--tokenizer", required=True, type=Path)
    sample_parser.add_argument("--latents", required=True, type=Path)
    sample_parser.add_argument("--num_samples", type=int, default=5)
    sample_parser.add_argument("--device", default="cuda")
    mean_parser.add_argument("--visibility", required=True, type=Path, help="the carriers: visibility_LRP_bridge_n40")
    mean_parser.add_argument("--structure", type=int, choices=X, default=None, help="one structure (default all)")
    args = parser.parse_args(argv)
    {"sample": sample, "class_mean": class_mean}[args.command](args)


if __name__ == "__main__":
    main()
