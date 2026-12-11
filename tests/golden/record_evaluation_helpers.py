#!/usr/bin/env python3
"""Record the request generators and the stacking of latents of the reference evaluation.

python tests/golden/record_evaluation_helpers.py --reference <checkout of the tag `reference`> [--out <directory>]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # before numpy and torch are imported
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402

REQUESTS = [
    ("imagecas__104_mask", 5, 42, 0),
    ("imagecas__104_mask", 5, 42, 3),
    ("zenodo_hd__3L9ZV4XS", 30, 43, 1),
    ("totalseg__s0014", 0, 44, 4),
    ("whs3d__whs_mri_a010", 13, 42, 0),
]
SLOTS = [3, 6, 8, 13, 14]


def latents() -> dict[int, np.ndarray]:
    rng = np.random.default_rng(5)
    return {slot: rng.standard_normal(12).astype(np.float32) for slot in (6, 13, 2)}  # slot 2 is not in SLOTS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    sys.path.insert(0, str(args.reference.resolve()))
    from gestaltheart.evaluation.latent_io import latents_from_cache
    from gestaltheart.evaluation.sampling_common import paired_generator

    arrays = {}
    for index, (case, slot, seed, k) in enumerate(REQUESTS):
        arrays[f"noise_{index}"] = torch.randn(
            4, 3, generator=paired_generator(torch.device("cpu"), case, slot, seed, k)
        ).numpy()
    stacked, present, _ = latents_from_cache(latents(), SLOTS, 3, 4)
    arrays["stacked"], arrays["present"] = stacked.numpy(), present.numpy()
    golden.save("evaluation_helpers", arrays, args.out)


if __name__ == "__main__":
    main()
