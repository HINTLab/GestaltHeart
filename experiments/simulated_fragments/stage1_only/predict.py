r"""Test predictions of GH (Stage 1 only): every request of the given cases, decoded on the 256^3 grid.  GPU.

    python -m experiments.simulated_fragments.stage1_only.predict --tokenizer <tokenizer checkpoint> \
        --weights <workdir>/train/stage1_only/seed42/e840/stage1_only.pt --points <point data> \
        --out <workdir>/predictions/stage1_only/seed42/k0 [--cases <case> ...]

The input of a target slot is the union of the surface points of the conditions of the test case: 16,384 points, an
even share per structure, tagged with its slot (``model.labeled_union``); the targets are never read.  An SD request
fills its target slot with the union of its nine conditions, drawn with its own seed; each other condition set fills
all ten slots with one union.  Each condition set is encoded once, and its targets are decoded on the 256^3 grid,
16,384 voxels at a time, in float32.  Writes ``<out>/<case>/predictions.npz`` in the format of ``predict.py``
(without latents); a case whose file exists is skipped.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from experiments.simulated_fragments.decode import BITORDER, case_grid
from experiments.simulated_fragments.stage1_only.model import add_labels, case_seed, labeled_union
from experiments.simulated_fragments.structures import GRID_SIZE, NUM_SLOTS, POSITION, read_requests
from gestaltheart.tokenizer.decode import decode_grid
from gestaltheart.tokenizer.weights import load_tokenizer

UNION_POINTS = 16384
CHUNK_SIZE = 16384
FAMILIES = ("SD", "C3", "C6", "C1_myo", "C2_laa_myo")


def load_model(tokenizer: Path, weights: Path, device: torch.device) -> torch.nn.Module:
    """The labelled tokenizer of a stage1_only.pt, frozen, in eval mode."""
    model, _ = load_tokenizer(tokenizer, device="cpu")
    add_labels(model)
    model.load_state_dict(torch.load(weights, map_location="cpu")["tokenizer_state"], strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def surfaces(points: Path, case: str, slots: Sequence[int]) -> dict[int, torch.Tensor]:
    """The surface points of ``slots`` of a case, by slot position."""
    found = {}
    for slot in slots:
        values = np.load(points / case / f"class_{slot}" / "surface_pts.npy", allow_pickle=False)
        if values.ndim != 2 or values.shape[1] != 3 or not len(values) or not np.isfinite(values).all():
            raise ValueError(f"{case} slot {slot}: bad surface points {values.shape}")
        found[POSITION[slot]] = torch.from_numpy(np.asarray(values, np.float32))
    return found


@torch.no_grad()
def predict_condition_set(model, points: Path, case: str, family: str, rows: Sequence[dict], device) -> dict:
    """``{target: packed mask}`` of the requests of one condition set of a case."""
    group = [row for row in rows if row["family"] == family]
    inputs = torch.zeros((1, NUM_SLOTS, UNION_POINTS, 4), dtype=torch.float32)
    if family == "SD":
        targets = [row["target_id"] for row in group]
        for row in group:
            source = surfaces(points, case, row["condition_ids"])
            known = sorted(POSITION[slot] for slot in row["condition_ids"])
            generator = torch.Generator().manual_seed(case_seed("test", case, family, row["target_id"]))
            inputs[0, POSITION[row["target_id"]]] = labeled_union(source, known, UNION_POINTS, generator)
    else:
        first = group[0]
        targets = list(first["joint_target_ids"])
        if sorted(row["target_id"] for row in group) != sorted(targets):
            raise ValueError(f"{case} {family}: the requests are not one per joint target")
        source = surfaces(points, case, first["condition_ids"])
        known = sorted(POSITION[slot] for slot in first["condition_ids"])
        generator = torch.Generator().manual_seed(case_seed("test", case, family))
        inputs[0, :] = labeled_union(source, known, UNION_POINTS, generator)[None]
    latents = model.encode(inputs.to(device))
    shifts, scale_factor = case_grid(points, case)
    occupancy = decode_grid(
        model,
        latents,
        volume_shape=(GRID_SIZE,) * 3,
        shifts=shifts,
        scale_factor=scale_factor,
        slot_ids=targets,
        chunk_size=CHUNK_SIZE,
        bf16=False,
    )
    return {target: np.packbits(occupancy[..., j].ravel(), bitorder=BITORDER) for j, target in enumerate(targets)}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True, type=Path, help="the tokenizer that was fine-tuned")
    parser.add_argument("--weights", required=True, type=Path, help="stage1_only.pt of the last stage")
    parser.add_argument("--points", required=True, type=Path, help="point data: <case>/class_N/surface_pts.npy")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cases", nargs="*", default=None, help="default: every test case")
    args = parser.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    model = load_model(args.tokenizer, args.weights, device)
    by_case = read_requests("test")
    for case in args.cases or list(by_case):
        destination = args.out / case
        if (destination / "predictions.npz").exists():
            continue
        rows = by_case[case]
        masks = {family: predict_condition_set(model, args.points, case, family, rows, device) for family in FAMILIES}
        destination.mkdir(parents=True, exist_ok=True)
        temporary = destination / "predictions.tmp.npz"
        np.savez_compressed(
            temporary,
            masks_packed=np.stack([masks[row["family"]][row["target_id"]] for row in rows]),
            request_ids=np.array([row["request_id"] for row in rows]),
            target_ids=np.array([row["target_id"] for row in rows]),
            shape=np.array([GRID_SIZE] * 3),
            bitorder=np.array(BITORDER),
        )
        temporary.replace(destination / "predictions.npz")
        print(f"{case}: {len(rows)} requests", flush=True)


if __name__ == "__main__":
    main()
