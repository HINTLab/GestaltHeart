r"""The structures of the ImageCAS validation cases re-encoded in their estimated frame (Supp. D.4, D.5).  GPU.

The surface points of every annotated structure (the points of the stored latents, the same selection) are moved
from the case's own frame to the estimated one, ``(points / scale_true + shifts_true - shifts_est) * scale_est``, and
encoded by the tokenizer.  The encoding in the case's own frame is compared with the stored latents (a check that the
points and the tokenizer are those of the latents).

    python -m experiments.visible_frame.encode --tokenizer T --points P --latents L --split_file S --frame_root R

writes ``<frame_root>/latents_est/<case>.npz`` (``class_XX``, float16) and ``<frame_root>/encode_report.json``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from experiments.cooccurrence.design import now, write
from experiments.visible_frame.frame import read_frames, stats
from gestaltheart.tokenizer.data import PointDataset
from gestaltheart.tokenizer.weights import load_tokenizer


def latent_differences(true: np.ndarray, estimated: np.ndarray, stored: np.ndarray) -> dict[str, float]:
    """The re-encoding in the case's own frame against the stored latent, and the estimated against the own frame."""
    difference = true - stored
    return {
        "max_abs": float(np.abs(difference).max()),
        "relmse": float((difference**2).sum() / ((stored**2).sum() + 1e-12)),
        "est_vs_true_relmse": float(((estimated - true) ** 2).sum() / ((true**2).sum() + 1e-12)),
    }


@torch.no_grad()
def encode_case(tokenizer, item: dict, frame: dict, device) -> tuple[np.ndarray, np.ndarray]:
    """``(latents in the own frame, latents in the estimated frame)``, ``[S, N, C]`` float32."""
    points = item["points"]
    offset = torch.tensor(np.asarray(frame["shifts_true"]) - np.asarray(frame["shifts_est"]), dtype=points.dtype)
    moved = (points / float(frame["sf_true"]) + offset) * float(frame["sf_est"])
    true = tokenizer.encode(points.unsqueeze(0).to(device))[0].float().cpu().numpy()
    estimated = tokenizer.encode(moved.unsqueeze(0).to(device))[0].float().cpu().numpy()
    return true, estimated


def encode_cases(args: argparse.Namespace) -> None:
    frames = read_frames(args.frame_root)
    manifest = json.loads((args.latents / "manifest.json").read_text())
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    slot_ids = [int(s) for s in tokenizer.slot_ids]
    dataset = PointDataset(  # the points of the stored latents
        args.points,
        split="val",
        split_file=args.split_file,
        slot_ids=slot_ids,
        surface_count=int(manifest["points_per_part"]),
        query_count=3,
        excluded_slots=manifest.get("exclude_source_class_ids"),
    )
    destination = args.frame_root / "latents_est"
    destination.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}
    for index, case in enumerate(dataset.case_names):
        if case not in frames:
            continue
        item = dataset[index]
        true, estimated = encode_case(tokenizer, item, frames[case], torch.device(args.device))
        saved, report[case] = {}, {}
        for position, slot in enumerate(slot_ids):
            if not bool(item["present"][position]):
                continue
            saved[f"class_{slot:02d}"] = estimated[position].astype(np.float16)
            stored = args.latents / "val" / case / f"class_{slot:02d}.npy"
            if stored.exists():
                stored_latent = np.load(stored).astype(np.float32)
                report[case][str(slot)] = latent_differences(true[position], estimated[position], stored_latent)
        np.savez(destination / f"{case}.npz", **saved)
        print(f"{case}: {len(saved)} structures", flush=True)
    values = {key: [v[key] for d in report.values() for v in d.values()] for key in ("max_abs", "relmse")}
    values["est"] = [v["est_vs_true_relmse"] for d in report.values() for v in d.values()]
    content = {"created_at": now(), "n_cases": len(report), "points_per_part": int(manifest["points_per_part"])}
    content["true_reencode_vs_cache_max_abs"] = stats(values["max_abs"]) if values["max_abs"] else None
    content["true_reencode_vs_cache_relmse"] = stats(values["relmse"]) if values["relmse"] else None
    content["est_vs_true_latent_relmse"] = stats(values["est"]) if values["est"] else None
    content["cases"] = report
    write(args.frame_root / "encode_report.json", content)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--points", required=True, type=Path)
    parser.add_argument("--latents", required=True, type=Path, help="the stored latents (manifest, check)")
    parser.add_argument("--split_file", required=True, type=Path)
    parser.add_argument("--frame_root", required=True, type=Path, help="the directory of the fit (frames.json)")
    parser.add_argument("--device", default="cuda")
    encode_cases(parser.parse_args(argv))


if __name__ == "__main__":
    main()
