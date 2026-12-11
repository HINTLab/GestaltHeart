#!/usr/bin/env python3
"""Record the Geometric and transplant baselines of the reference on synthetic HD50 cases.

    python tests/golden/record_hd50_geometric.py --reference <checkout of the tag `reference`> [--out <directory>]

``hd50_geometric.main`` of the reference runs on the cases of ``hd50_inputs.py`` with two workers, once as it is and
once with 150 surface points per structure (so that they are subsampled); its JSON is stored as text without the
running time, the surface points by digest.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # as in every record script; before numpy and torch are imported
sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import golden  # noqa: E402

from tests.golden import hd50_inputs  # noqa: E402

FEW_POINTS = 150


def outputs(result_file: Path) -> dict[str, str]:
    """The JSON without its running time, and the digests of the surface points written next to it."""
    content = json.loads(result_file.read_text())
    content["seconds"] = "<seconds>"
    with open(result_file.with_suffix(".surface_points.pkl"), "rb") as file:
        points = pickle.load(file)
    digests = {
        case: {
            "voxel_mm": p["voxel_mm"],
            "sets": p["sets"],
            "points": {k: golden.digest(v) for k, v in p["points"].items()},
        }
        for case, p in points.items()
    }
    return {"result": json.dumps(content), "points": json.dumps(digests)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    for name in [m for m in sys.modules if m == "gestaltheart" or m.startswith("gestaltheart.")]:
        del sys.modules[name]
    from gestaltheart.baselines import hd50_geometric as hg

    if not Path(hg.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {hg.__file__}, not from {reference}")
    with tempfile.TemporaryDirectory(prefix="golden_hd50_") as tmp:
        root = Path(tmp)
        hd50_inputs.write_tree(root)
        hg.CANON, hg.SPLIT = root / "masks" / "zenodo_hd", root / "split.json"
        sys.argv = ["hd50_geometric", "--workers", "2", "--out", str(root / "result.json")]
        hg.main()
        recorded = outputs(root / "result.json")
        # fewer surface points than the masks have, so that the points are subsampled
        hg.SURFACE_POINTS = FEW_POINTS
        sys.argv = ["hd50_geometric", "--workers", "2", "--out", str(root / "subsampled.json")]
        hg.main()
        recorded.update({f"subsampled_{k}": v for k, v in outputs(root / "subsampled.json").items()})
    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    print(golden.save_json("hd50_geometric", {"outputs": recorded, "meta": {"reference": commit}}, args.out))


if __name__ == "__main__":
    main()
