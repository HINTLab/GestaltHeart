"""The per-case scores of the paper's reconstruction run (reference code), in the format of
``experiments.reconstruction.evaluate``.  Their directory is ``<reconstruction_scores>_<split>/shard_*/summary.json``
(``GESTALTHEART_REAL_DATA``)."""

from __future__ import annotations

import json
from pathlib import Path

KEYS = ("iou", "dice", "pred_voxels", "gt_voxels", "inter_voxels", "surface")


def paper_scores(prefix: Path, split: str) -> list[dict]:
    cases = []
    for path in sorted(Path(f"{prefix}_{split}").glob("shard_*/summary.json")):
        for case in json.loads(path.read_text())["per_case"]:
            slots = {str(r["class_id"]): {k: r[k] for k in KEYS} for r in case["per_class"] if r["observed"]}
            cases.append({"case_name": case["case_name"], "dataset": case["source"], "slots": slots})
    return cases
