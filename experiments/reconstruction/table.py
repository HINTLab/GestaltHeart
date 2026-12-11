r"""The table of the tokenizer's reconstruction (Supp. D.1), from the scores of ``evaluate.py``.

    python -m experiments.reconstruction.table <results>/test.jsonl <results>/val.jsonl [--json <file>]

Per structure: the test cases that carry it, IoU pooled over the cases (summed intersections over summed unions) on
the test and validation cases, and the medians over test cases of the reconstructed over the reference volume and
of the average symmetric surface distance.  The heart and the aorta have one row for the datasets that annotate them
and one for the datasets where they are derived; the auxiliary parents are not results, but the table shows them.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from gestaltheart.structures import DATASETS, IMAGING_STRUCTURE_IDS, NAMES, PARENT_IDS

# The structures of HD50 in the order of the paper: walls, valve planes, orifice caps, wall stumps.
HD50_ORDER = (16, 17, 18, 19, 20, 21, 28, 22, 23, 24, 25, 29, 30, 31, 26, 27)


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def rows_of(cases: Iterable[dict], slot: int, datasets: Sequence[str] | None = None) -> list[dict]:
    return [
        case["slots"][str(slot)]
        for case in cases
        if str(slot) in case["slots"] and (datasets is None or case["dataset"] in datasets)
    ]


def pooled_iou(rows: list[dict]) -> float | None:
    union = sum(r["pred_voxels"] + r["gt_voxels"] - r["inter_voxels"] for r in rows)
    return None if union == 0 else sum(r["inter_voxels"] for r in rows) / union


def _median(values: Iterable[float | None]) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def groups() -> list[tuple[str, int, tuple[str, ...] | None]]:
    """``(label, slot, datasets)`` of every row; ``None``: all datasets."""
    out: list[tuple[str, int, tuple[str, ...] | None]] = [(NAMES[slot], slot, None) for slot in IMAGING_STRUCTURE_IDS]
    for parent in PARENT_IDS:
        native = tuple(d.key for d in DATASETS if parent in d.parents and parent not in d.derived_parents)
        derived = tuple(d.key for d in DATASETS if parent in d.derived_parents)
        out += [(f"{NAMES[parent]}, native", parent, native), (f"{NAMES[parent]}, derived", parent, derived)]
    return out + [(NAMES[slot], slot, None) for slot in HD50_ORDER]


def table(test: list[dict], val: list[dict]) -> list[dict[str, Any]]:
    out = []
    for label, slot, datasets in groups():
        test_rows, val_rows = rows_of(test, slot, datasets), rows_of(val, slot, datasets)
        if not test_rows:
            continue
        out.append(
            {
                "structure": label,
                "n": len(test_rows),
                "test_iou": pooled_iou(test_rows),
                "val_iou": pooled_iou(val_rows) if val_rows else None,
                "volume_ratio": _median(r["pred_voxels"] / r["gt_voxels"] for r in test_rows if r["gt_voxels"] > 0),
                "assd_mm": _median((r.get("surface") or {}).get("assd_mm") for r in test_rows),
            }
        )
    return out


def markdown(rows: list[dict[str, Any]]) -> str:
    def number(value, scale=1.0, digits=1):
        return "-" if value is None else f"{value * scale:.{digits}f}"

    lines = ["| Structure | n | Test IoU | Val. IoU | Vol. ratio | ASSD (mm) |", "|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(
            f"| {r['structure']} | {r['n']} | {number(r['test_iou'], 100)} | {number(r['val_iou'], 100)} | "
            f"{number(r['volume_ratio'], digits=2)} | {number(r['assd_mm'], digits=2)} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test", type=Path)
    parser.add_argument("val", type=Path)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)
    rows = table(read(args.test), read(args.val))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1) + "\n")
    print(markdown(rows))


if __name__ == "__main__":
    main()
