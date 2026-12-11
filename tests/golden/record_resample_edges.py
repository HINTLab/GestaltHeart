#!/usr/bin/env python3
"""Record how the reference resampling decides exact edge values.

    python tests/golden/record_resample_edges.py --reference <checkout of the tag `reference`> [--out <directory>]

Every grid point lies exactly halfway between two input voxels on every axis, so interpolated values of exactly 0.5
occur, and two structures that split a box tie there.  This pins down the threshold (> 0.5, not >= 0.5) and which
structure wins a tie (the lower slot id), which the synthetic cases of ``record_common_frame.py`` never reach.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # as in every record script; before numpy and torch are imported
sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402

# Input voxel j at j mm; grid voxel i at 6 + (i - 3.5) * 1 = i + 2.5 mm: always halfway between two input voxels.
TRANSFORM = {
    "n": 8,
    "pad_vox": 0,
    "voxel_mm_source": [1.0, 1.0, 1.0],
    "centre_mm": [6.0, 6.0, 6.0],
    "extent_mm": [12.0, 12.0, 12.0],
    "cube_mm": 8.0,
    "voxel_mm": 1.0,
    "source_shape": [12, 12, 12],
}


def edge_masks() -> dict[int, np.ndarray]:
    low = np.zeros((12, 12, 12), dtype=bool)
    low[:6] = True  # its value is exactly 0.5 at the grid points at x = 5.5
    high = np.zeros_like(low)
    high[6:, :, 2:9] = True  # ties with `low` at x = 5.5 where both are 0.5
    return {4: high, 3: low}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    from gestaltheart.preprocessing import resample as rs

    if not Path(rs.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {rs.__file__}, not from {reference}")
    masks = edge_masks()
    arrays = {f"input__{slot}": mask for slot, mask in masks.items()}
    for exclusive in (True, False):
        out = rs.resample_masks(
            masks, TRANSFORM["voxel_mm_source"], dict(TRANSFORM), method="linear", exclusive=exclusive
        )
        for slot, mask in out.items():
            arrays[f"{'exclusive' if exclusive else 'overlapping'}__{slot}"] = mask
    print(golden.save("resample_edges", arrays, args.out))


if __name__ == "__main__":
    main()
