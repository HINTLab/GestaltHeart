#!/usr/bin/env python3
"""Record the per-structure scores of the reference reconstruction on synthetic grids.

    python tests/golden/record_reconstruction_scores.py --reference <checkout of the tag `reference`> [--out <dir>]

Three structures on a 40^3 grid (partial overlap, an empty prediction, a thin shape), scored by the reference's
``score_occupancy`` with the surface distances; ``test_golden_reconstruction_scores.py`` scores them again.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # before numpy and torch are imported
os.environ.setdefault("OMP_NUM_THREADS", "1")

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402

VOXEL_MM = 0.7


def grids():
    import numpy as np

    rng = np.random.default_rng(3)
    pred = np.zeros((40, 40, 40, 3), dtype=bool)
    true = np.zeros_like(pred)
    true[8:30, 10:28, 6:25, 0] = True
    pred[10:31, 9:27, 7:26, 0] = True
    pred[..., 0] ^= rng.random((40, 40, 40)) < 0.01  # speckle
    true[15:22, 15:22, 15:22, 1] = True  # nothing predicted
    true[5:35, 20:22, 20, 2] = True  # a thin sheet
    pred[6:36, 20:23, 20, 2] = True
    return pred, true


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    sys.path.insert(0, str(args.reference.resolve()))
    from gestaltheart.tokenizer.evaluate_fullres import score_occupancy

    pred, true = grids()
    scored = score_occupancy(
        pred,
        true,
        class_ids=[3, 6, 16],
        observed_ids=[3, 6, 16],
        voxels_queried=40**3,
        true_fullres=False,
        source="imagecas",
        case_name="synthetic",
        extra_metrics=True,
        voxel_mm=VOXEL_MM,
    )
    keys = ("iou", "dice", "pred_voxels", "gt_voxels", "inter_voxels", "surface")
    rows = {str(row["class_id"]): {k: row[k] for k in keys} for row in scored["per_class"]}
    golden.save_json("reconstruction_scores", {"rows": json.dumps(rows)}, args.out)


if __name__ == "__main__":
    main()
