#!/usr/bin/env python3
"""Record the point sampling of the reference on two small synthetic cases.

    python tests/golden/record_points.py --reference <checkout of the tag `reference`> [--out <directory>]

An ImageCAS-like case (chambers, PV, coronary arteries) and an HD50-like case (pools, Myo, HD50-only structures, and
a structure that fills the whole grid, which has no surface and is recorded as failed), with few points per kind.
Every file is recorded (``points.json``); ``test_golden_points.py`` repeats the sampling with the rewritten code.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # as in every record script; before numpy and torch are imported
sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402
import synthetic  # noqa: E402

COUNTS = {"surface": 3000, "near": 2000, "volume": 2000, "uniform": 4000}
CONSTANTS = {"k": 1.41, "c": 0.0937}
CASES = [("imagecas", "902_mask"), ("zenodo_hd", "ZZZ")]


def case_masks(dataset: str) -> dict[int, np.ndarray]:
    if dataset == "imagecas":
        return synthetic.small_case_masks("imagecas")
    points = synthetic.voxel_centres((40, 40, 40), (1.0, 1.0, 1.0))
    hd50 = {
        4: synthetic.ellipsoid(points, (14, 13, 14), (5, 6, 7)),
        9: synthetic.ellipsoid(points, (24, 18, 14), (6, 5, 7)),
        10: synthetic.ellipsoid(points, (24, 18, 14), (8, 7, 9))
        & ~synthetic.ellipsoid(points, (24, 18, 14), (6, 5, 7)),
        16: synthetic.ellipsoid(points, (14, 13, 14), (6.5, 7.5, 8.5))
        & ~synthetic.ellipsoid(points, (14, 13, 14), (5, 6, 7)),
        19: synthetic.tube(points, [(24, 18, 22), (24, 24, 22)], 1.2),
        22: synthetic.ellipsoid(points, (30, 28, 26), (1.5, 1.5, 0.8)),
        21: np.ones((40, 40, 40), dtype=bool),  # no surface inside the grid: recorded as failed
    }
    return hd50


def heart_of(dataset: str, slots: dict[int, np.ndarray]) -> np.ndarray:
    parts = (3, 4, 5, 7, 9, 10) if dataset == "imagecas" else (4, 9, 10, 16)
    heart = np.zeros((40, 40, 40), dtype=bool)
    for slot in parts:
        if slot in slots:
            heart |= slots[slot]
    return heart


def file_tree(root: Path, tmp: Path) -> dict:
    found = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        key = str(path.relative_to(root))
        if path.suffix == ".json":
            found[key] = {"text": path.read_text(encoding="utf-8").replace(str(tmp), "<tmp>")}
        else:
            found[key] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    from gestaltheart import ontology
    from gestaltheart.preprocessing import common as cm
    from gestaltheart.preprocessing import prepare_points as pp

    if not Path(pp.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {pp.__file__}, not from {reference}")
    with tempfile.TemporaryDirectory(prefix="golden_points_") as tmp:
        tmp = Path(tmp)
        constants_file = tmp / "constants.json"
        constants_file.write_text(json.dumps(CONSTANTS))
        rows = []
        for dataset, case_id in CASES:
            case_dir = tmp / "masks" / dataset / case_id
            slots = case_masks(dataset)
            for slot, mask in slots.items():
                cm.write_mask(case_dir / f"class_{slot:02d}.nii.gz", mask, 0.6)
            cm.write_mask(case_dir / cm.D5_HEART_FILE, heart_of(dataset, slots), 0.6)
            cm.write_json(
                case_dir / "metadata.json",
                ontology.build_metadata(
                    case_id=case_id, source_dataset=dataset, observed_class_ids=sorted(slots), extra={"voxel_mm": 0.6}
                ),
            )
            settings = SimpleNamespace(
                output_dir=str(tmp / "points"),
                skip_existing=False,
                seed=20260427,
                num_surface_points=COUNTS["surface"],
                num_near_points=COUNTS["near"],
                num_vol_points=COUNTS["volume"],
                num_uniform_points=COUNTS["uniform"],
                d5_constants=str(constants_file),
            )
            row = pp.process_case(case_dir, settings, tuple(range(1, 32)), CONSTANTS)
            rows.append({key: value for key, value in row.items() if key != "seconds"})
        tables = {"rows": json.loads(json.dumps(rows)), "files": file_tree(tmp / "points", tmp)}
    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    tables["meta"] = {"reference": commit, "numpy": np.__version__}
    print(golden.save_json("points", tables, args.out))


if __name__ == "__main__":
    main()
