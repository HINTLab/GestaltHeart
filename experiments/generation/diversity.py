"""Diversity of unconditional generation: the mean pairwise 1 - IoU between the samples of a run, per structure
(Table 5, Supp. C.4).

For one run and one structure of 1 to 13, every sample (200) is decoded for that structure on the shared grid of
``experiments.generation.rules`` (SDF < 0), and the mean of 1 - IoU over all pairs of samples (19,900) is recorded; a
pair whose union is empty counts 0.  The reference does the same for the latents of the cases that annotate the
structure.  The decoding belongs to the tokenizer; ``pairwise_distance``, ``structure_summary`` and
``write_structure`` turn the decoded masks of one structure into ``class_XX.json`` (summary) and ``class_XX_dist.npz``
(the distance matrix, float16).  ``collect`` averages the 13 structures of a run, then the runs of one configuration
over seeds (run names ``<configuration>_sNN``):

    python -m experiments.generation.diversity --diversity_root <root> --runs <run> ... --output F

It reads ``<root>/<run>`` and the reference in ``<root>/ref``.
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

from gestaltheart import structures

IMAGING = structures.IMAGING_STRUCTURE_IDS
ROW_BLOCK = 32
DEFINITION = (
    "mean over the 13 imaging-derived classes of the mean pairwise 1 - IoU over all sample pairs (decoded on the "
    "shared generation_rules grid); arms: mean +- std over seeds"
)


def _now() -> str:
    return datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds")


def pairwise_distance(masks: torch.Tensor) -> np.ndarray:
    """``(N, N)`` float64 matrix of 1 - IoU between the bool masks ``(N, D, H, W)``; 0 on the diagonal and for two
    empty masks.  Runs on the device of ``masks``, a block of ``ROW_BLOCK`` rows at a time."""
    n = int(masks.shape[0])
    flat = masks.view(n, -1)
    distance = np.zeros((n, n), dtype=np.float64)
    for i in range(n - 1):
        a = flat[i]
        for first in range(i + 1, n, ROW_BLOCK):
            b = flat[first : min(first + ROW_BLOCK, n)]
            intersection = (a & b).sum(dim=1, dtype=torch.int64).double()
            union = (a | b).sum(dim=1, dtype=torch.int64).double()
            block = torch.where(union > 0, 1.0 - intersection / union.clamp(min=1.0), torch.zeros_like(union))
            block = block.cpu().numpy()
            distance[i, first : first + len(block)] = block
            distance[first : first + len(block), i] = block
    return distance


def structure_summary(
    distance: np.ndarray, volumes: list[int], grid: dict, slot: int, checkpoint: Path, extra: dict
) -> dict[str, Any]:
    """The summary of one structure: mean and median pairwise 1 - IoU, empty samples, volumes, grid and inputs."""
    n = len(volumes)
    values = distance[np.triu_indices(n, k=1)]
    return {
        "created_at": _now(),
        "class_id": int(slot),
        "n": n,
        "n_pairs": int(len(values)),
        "mean_pairwise_1_minus_iou": float(values.mean()) if len(values) else None,
        "median_pairwise_1_minus_iou": float(np.median(values)) if len(values) else None,
        "n_empty": int(sum(v == 0 for v in volumes)),
        "volumes_voxels": volumes,
        "grid": grid,
        "stage1_checkpoint": str(checkpoint),
        **extra,
    }


def write_structure(outdir: Path, slot: int, summary: dict[str, Any], distance: np.ndarray) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(outdir / f"class_{slot:02d}_dist.npz", dist=distance.astype(np.float16))
    (outdir / f"class_{slot:02d}.json").write_text(json.dumps(summary) + "\n")


def _run_means(directory: Path) -> dict[str, Any] | None:
    """The diversity of every structure of a run and their mean; None unless all 13 are there."""
    values, counts = {}, {}
    for slot in IMAGING:
        path = directory / f"class_{slot:02d}.json"
        if not path.is_file():
            return None
        summary = json.loads(path.read_text())
        values[str(slot)] = summary["mean_pairwise_1_minus_iou"]
        counts[str(slot)] = summary["n"]
    return {"per_class": values, "n_per_class": counts, "mean13": float(np.mean(list(values.values())))}


def configuration_of(run: str) -> str:
    """The run name without its seed suffix ``_sNN``."""
    return run[:-4] if run[-4:-2] == "_s" and run[-2:].isdigit() else run


def collect(diversity_root: Path, runs: list[str]) -> dict[str, Any]:
    """Mean diversity of every run, mean and standard deviation over the seeds of a configuration, and the
    reference."""
    found: dict[str, Any] = {"created_at": _now(), "definition": DEFINITION, "runs": {}, "arms": {}, "reference": None}
    for run in runs:
        found["runs"][run] = _run_means(Path(diversity_root) / run)
    by_configuration: dict[str, list[float]] = {}
    for run, means in found["runs"].items():
        if means is not None:
            by_configuration.setdefault(configuration_of(run), []).append(means["mean13"])
    for configuration, values in by_configuration.items():
        found["arms"][configuration] = {
            "n_seeds": len(values),
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            "values": values,
        }
    found["reference"] = _run_means(Path(diversity_root) / "ref")
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--diversity_root", required=True, type=Path)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    found = collect(args.diversity_root, args.runs)
    args.output.write_text(json.dumps(found, indent=1) + "\n")
    for configuration, value in found["arms"].items():
        print(f"[diversity] {configuration}: {value['mean']:.3f} +- {value['std']} (n = {value['n_seeds']} seeds)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
