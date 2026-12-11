#!/usr/bin/env python3
"""Record the shape descriptors and the distribution scores of the reference generation evaluation.

    python tests/golden/record_generation_scores.py --reference <checkout of the tag `reference`> [--out <directory>]

Synthetic inputs: masks for the descriptors (empty, one voxel, two pieces, touching the border), and descriptor
sets for the scores (three structures, one with too few shapes, two with the same counts).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")

import numpy as np  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402

STEP = 0.0089


def masks() -> dict[str, np.ndarray]:
    out = {name: np.zeros((24, 24, 24), dtype=bool) for name in ("empty", "voxel", "pieces", "border")}
    out["voxel"][5, 6, 7] = True
    out["pieces"][3:9, 4:10, 5:12] = True
    out["pieces"][15:20, 15:21, 14:16] = True
    out["border"][0:6, 10:14, 20:24] = True
    return out


def rows() -> tuple[list[dict], list[dict], list[dict]]:
    rng = np.random.default_rng(11)

    def shapes(prefix: str, count: int, slots: dict[int, float]) -> list[dict]:
        out = []
        for i in range(count):
            classes = {}
            for slot, shift in slots.items():
                if rng.random() < 0.85:
                    features = list(rng.normal(shift, 1.0, 5)) + [float(rng.random() < 0.05)]
                    classes[str(slot)] = {
                        "features": features,
                        "lcc": None if features[5] else 0.9,
                        "empty": bool(features[5]),
                        "ncc10": 1,
                        "touches_boundary": False,
                    }
            out.append({"id": f"{prefix}{i}", "classes": classes})
        return out

    generated = shapes("g", 40, {1: 0.2, 2: 0.0, 3: 0.5})
    reference = shapes("r", 25, {1: 0.0, 2: 0.0, 3: 0.0})
    calibration = shapes("c", 30, {1: 0.0, 2: 0.1})  # structure 3 has no calibration shape
    # Identical shapes of both origins (as empty shapes are): their nearest neighbours tie, and the tie-break decides.
    tied = {
        "features": [0.1, 0.2, -0.3, 0.4, 0.0, 1.0],
        "lcc": None,
        "empty": True,
        "ncc10": 0,
        "touches_boundary": False,
    }
    for row in generated[:3] + reference[:3]:
        row["classes"]["1"] = dict(tied)
    return generated, reference, calibration


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    sys.path.insert(0, str(args.reference.resolve()))
    from gestaltheart.evaluation.generation import one_mask, structure_summary, summarize_classes

    described = {name: one_mask(mask, STEP) for name, mask in masks().items()}
    generated, reference, calibration = rows()
    scores = summarize_classes(generated, reference, calibration, [1, 2, 3], permutations=200)
    summary = structure_summary(generated, [1, 2, 3])
    golden.save_json(
        "generation_scores",
        {"described": json.dumps(described), "scores": json.dumps(scores), "summary": json.dumps(summary)},
        args.out,
    )


if __name__ == "__main__":
    main()
