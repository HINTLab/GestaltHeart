r"""Overlap of decoded hearts (the Overlap column of Table 5, Supp. C.4): the share of the voxels of the 13
imaging-derived structures that two or more of them claim.

A mask file holds the occupancy of every slot of one heart as packed bits (``packed``, ``shape``, ``class_ids``):
the masks that ``experiments.generation.shared_grid rules --save_masks 8`` keeps (the paper: the first eight samples
of seed 42; for a deterministic method its one heart, in each of its seeds), or completed cases of
``experiments.completion.export``.  With ``--observed`` only the structures that the case observes count
(``observed_class_ids``): the tokenizer reconstructions of its labels, the reference row (the paper: nine validation
cases of ImageCAS, WHS3D and HD50, the selection of the qualitative figures).  A case with fewer than two observed
imaging-derived structures gets no value.

    python -m experiments.generation.overlap --masks <rules>/<run>/masks/sample_*.npz --output overlap.json
    python -m experiments.generation.overlap --observed --masks <completions>/<run>/<case>.npz ... --output F

``mean_share2`` is the mean over the masks with a value; the paper reports it in percent (the reference row: the
smallest and the largest value).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from gestaltheart.structures import IMAGING_STRUCTURE_IDS

DEFINITION = "share of imaging-derived voxels claimed by at least two of classes 1..13"


def claimed_twice(path: Path, observed: bool = False) -> dict[str, Any] | None:
    """Voxels in at least one and in at least two of the imaging-derived structures of a mask file, and their ratio
    ``share2``; read one plane of the first axis at a time."""
    data = np.load(path)
    shape = tuple(int(n) for n in data["shape"])
    slots = [int(slot) for slot in data["class_ids"]]
    kept = set(IMAGING_STRUCTURE_IDS)
    if observed:
        kept &= {int(slot) for slot in data["observed_class_ids"]}
        if len(kept) < 2:
            return None
    columns = [i for i, slot in enumerate(slots) if slot in kept]
    plane_bits = int(np.prod(shape[1:]))
    if plane_bits % 8:
        raise SystemExit(f"{path}: a plane is not a whole number of bytes")
    packed, step = data["packed"], plane_bits // 8
    at_least_one = at_least_two = 0
    for d in range(shape[0]):
        plane = np.unpackbits(packed[d * step : (d + 1) * step]).reshape(shape[1:])[..., columns]
        count = plane.reshape(-1, len(columns)).astype(bool).sum(1)
        at_least_one += int((count >= 1).sum())
        at_least_two += int((count >= 2).sum())
    return {"share2": at_least_two / max(at_least_one, 1), "voxels_ge1": at_least_one, "voxels_ge2": at_least_two}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--masks", nargs="+", required=True, type=Path, help="mask files (npz)")
    parser.add_argument("--observed", action="store_true", help="only the structures that a completed case observes")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    rows = {str(path): claimed_twice(path, args.observed) for path in args.masks}
    values = [row["share2"] for row in rows.values() if row is not None]
    found = {"definition": DEFINITION, "observed_only": args.observed, "n_masks": len(values)}
    found.update(mean_share2=float(np.mean(values)) if values else None, masks=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(found, indent=1) + "\n")
    print(f"overlap: {100 * found['mean_share2']:.2f}% over {len(values)} masks" if values else "overlap: no value")


if __name__ == "__main__":
    main()
