"""Point sampling gives, file for file, what the reference gave on the cases of ``record_points.py``."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from gestaltheart import structures
from gestaltheart.data import io, masks, points
from tests.golden import golden
from tests.golden.record_points import CASES, CONSTANTS, COUNTS, case_masks, heart_of

TABLES = golden.load_json("points")


def test_points_match_reference(tmp_path: Path) -> None:
    constants_file = tmp_path / "constants.json"
    constants_file.write_text(json.dumps(CONSTANTS))
    counts = points.PointCounts(COUNTS["surface"], COUNTS["near"], COUNTS["volume"], COUNTS["uniform"])
    rows = []
    for dataset, case_id in CASES:
        case_dir = tmp_path / "masks" / dataset / case_id
        slots = case_masks(dataset)
        for slot, mask in slots.items():
            io.write_mask(case_dir / masks.mask_file(slot), mask, 0.6)
        io.write_mask(case_dir / masks.HEART_MASK_FILE, heart_of(dataset, slots), 0.6)
        io.write_json(
            case_dir / masks.METADATA_FILE, masks.case_metadata(case_id, dataset, sorted(slots), {"voxel_mm": 0.6})
        )
        row = points.process_case(case_dir, tmp_path / "points", CONSTANTS, constants_file, counts)
        rows.append({key: value for key, value in row.items() if key != "seconds"})
    assert json.loads(json.dumps(rows)) == TABLES["rows"]
    found = {}
    for path in sorted(p for p in (tmp_path / "points").rglob("*") if p.is_file()):
        key = str(path.relative_to(tmp_path / "points"))
        if path.suffix == ".json":
            found[key] = {"text": path.read_text(encoding="utf-8").replace(str(tmp_path), "<tmp>")}
        else:
            found[key] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    assert sorted(found) == sorted(TABLES["files"])
    for name, content in TABLES["files"].items():
        assert found[name] == content, f"{name} differs from the reference"
    assert structures.NUM_SLOTS == 31
