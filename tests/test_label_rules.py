"""The rules on labels: the cropped measures give the rows of the full-grid ``score_occupancy`` (the reference's
``label_rules --verify``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from experiments.completion import label_rules
from gestaltheart.evaluation.rules import score_occupancy
from tests.golden import label_rules_inputs


def test_cropped_measures_give_the_full_grid_rows(tmp_path: Path) -> None:
    label_rules_inputs.write_tree(tmp_path)
    for case in label_rules_inputs.CASES:
        masks, voxel_mm = label_rules.load_case(case, tmp_path / "points", tmp_path / "masks")
        if not masks:
            continue
        slots = sorted(masks)
        metadata = json.loads((tmp_path / "points" / case / "metadata.json").read_text())
        official = score_occupancy(
            np.stack([masks[s] for s in slots], axis=-1),
            slots=slots,
            targets=slots,
            shifts=np.asarray(metadata["shifts"], dtype=np.float32),
            scale_factor=float(metadata["scale_factor"]),
            voxel_mm=voxel_mm,
        )
        fast = label_rules.score_labels(masks, voxel_mm)
        expected = label_rules.case_row(case, official, voxel_mm)
        assert json.dumps(label_rules.case_row(case, fast, voxel_mm)) == json.dumps(expected), case
