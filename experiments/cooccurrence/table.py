r"""The table of the cutting co-occurrence experiment (Table 7, Supp. D.5).  CPU.

Per X group (RA, PA, LA; coronary arteries), design and condition: the macro IoU (mean over the structures of X of
the mean over the 100 ImageCAS validation cases), each request averaged over the training seeds first, and the macro
of each seed; the PPCA-EM rows of every T and the best T on the evaluated cases (an upper bound); the Class mean rows;
case-bootstrap 95% intervals (5,000 draws) of the paired differences: with minus without bridge, matched bridge
against both, direct minus indirect, and the oracle (all ten labels) minus each design.

    python -m experiments.cooccurrence.table --results R --runs runs.json --designs configs/generative/cooccurrence \
        --split_file S --output R/collect.json

``runs.json`` maps ``<design>/s<seed>`` (``LRP_bridge_n40/s42``) to the run directory, whose name is that of its
directory under ``<results>/score``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from experiments.cooccurrence.definitions import TABLE
from experiments.cooccurrence.design import (
    CONDITIONS,
    T_LIST,
    X_GROUPS,
    design_name,
    imagecas_cases,
    mean_of,
    now,
    write,
    x_group,
)

DRAWS = 5000
SEED_MEAN_SCORES = ("iou", "dice", "assd_mm", "hd95_mm", "centroid_mm", "volume_ratio")
Rows = dict[tuple[str, int, str], dict[str, Any]]  # (case, structure, condition) -> row


def load_rows(paths: Iterable[Path]) -> Rows:
    """The rows of the result files that exist, by (case, structure, condition)."""
    found = {}
    for path in paths:
        if Path(path).exists():
            for row in json.loads(Path(path).read_text())["rows"]:
                found[(row["case_id"], int(row["class_id"]), row["condition"])] = row
    return found


def macro(rows: Rows, cases: Sequence[str], slots: Sequence[int], condition: str, key: str = "iou") -> float | None:
    """Mean over the structures of the mean over the cases (values that are None are left out)."""
    per_structure = []
    for slot in slots:
        values = [rows[(c, slot, condition)][key] for c in cases if (c, slot, condition) in rows]
        values = [v for v in values if v is not None]
        if values:
            per_structure.append(float(np.mean(values)))
    return float(np.mean(per_structure)) if per_structure else None


def paired(left: Rows, right: Rows, slots: Sequence[int], condition: str, other: str | None = None) -> dict | None:
    """Macro IoU of (left, condition) minus that of (right, other, default the same condition) on their common
    cases, and its case-bootstrap 95% interval."""
    other = condition if other is None else other
    cases = sorted({c for c, _, k in left if k == condition} & {c for c, _, k in right if k == other})
    if not cases:
        return None
    rng = np.random.default_rng(42)
    draws = []
    for _ in range(DRAWS):
        pick = [cases[i] for i in rng.integers(0, len(cases), len(cases))]
        a, b = macro(left, pick, slots, condition), macro(right, pick, slots, other)
        if a is not None and b is not None:
            draws.append(a - b)
    low, high = np.percentile(draws, [2.5, 97.5])
    delta = macro(left, cases, slots, condition) - macro(right, cases, slots, other)
    return {"delta": delta, "ci95": [float(low), float(high)], "n_cases": len(cases)}


def mean_over_seeds(tables: Sequence[Rows]) -> Rows:
    """The rows of the requests that every seed answered, each score averaged over the seeds."""
    keys = set.intersection(*(set(t) for t in tables)) if tables else set()
    return {k: {m: mean_of([t[k][m] for t in tables]) for m in SEED_MEAN_SCORES} for k in keys}


def score_files(slots: Sequence[int]) -> list[str]:
    return [f"class_{s:02d}_{condition}.json" for s in slots for condition in CONDITIONS]


def model_rows(block: dict, arms: dict[str, list[Rows]], merged: dict[str, Rows], cases, slots) -> None:
    for name, tables in arms.items():
        for condition in CONDITIONS:
            entry = {"n_seeds": len(tables), "iou_macro_per_seed": [macro(t, cases, slots, condition) for t in tables]}
            entry["iou_macro"] = macro(merged[name], cases, slots, condition)
            entry["assd_mm_macro"] = macro(merged[name], cases, slots, condition, "assd_mm")
            entry["centroid_mm_macro"] = macro(merged[name], cases, slots, condition, "centroid_mm")
            entry["per_class_iou"] = {str(s): macro(merged[name], cases, (s,), condition) for s in slots}
            block["rows"][f"{name}/{condition}"] = entry


def baseline_rows(block: dict, results: Path, design: str, cases, slots) -> None:
    """The PPCA-EM rows of every T and of the best T, and the Class mean rows, of one design."""
    files = score_files(slots)
    for condition in CONDITIONS:
        best = None
        for t in T_LIST:
            table = load_rows([results / "em_score" / design / f"T{t}" / f for f in files])
            if table:
                value = macro(table, cases, slots, condition)
                entry = {"iou_macro": value, "assd_mm_macro": macro(table, cases, slots, condition, "assd_mm")}
                block["rows"][f"EM_{design}_T{t}/{condition}"] = entry
                if value is not None and (best is None or value > best[1]):
                    best = (t, value)
        if best:
            entry = {"T": best[0], "iou_macro": best[1], "note": "T picked on the GT: an upper bound"}
            block["rows"][f"EM_{design}_bestT/{condition}"] = entry
    template = load_rows([results / "template" / design / "rows.json"])
    if template:
        for condition in CONDITIONS:
            entry = {"iou_macro": macro(template, cases, slots, condition)}
            entry["assd_mm_macro"] = macro(template, cases, slots, condition, "assd_mm")
            block["rows"][f"template_{design}/{condition}"] = entry


def differences(block: dict, x: str, merged: dict[str, Rows], slots) -> None:
    """The paired differences between the designs of one n_X, between the conditions, and to the oracle."""
    for n in (40, 80):
        bridge, cut, matched = f"{x}_bridge_n{n}", f"{x}_cut_n{n}", f"{x}_bridgeM_n{n}"
        for first, second in ((bridge, cut), (matched, cut), (bridge, matched)):
            if first in merged and second in merged:
                for condition in CONDITIONS:
                    difference = paired(merged[first], merged[second], slots, condition)
                    block["paired"][f"{first} - {second} / {condition}"] = difference
        for name in (bridge, matched, cut):
            if name in merged:
                difference = paired(merged[name], merged[name], slots, "one_hop", "two_hop")
                block["paired"][f"{name}: one_hop - two_hop"] = difference
                if "full10" in merged:
                    for condition in CONDITIONS:
                        difference = paired(merged["full10"], merged[name], slots, condition)
                        block["paired"][f"full10 - {name} / {condition}"] = difference


def x_block(x: str, runs: dict[str, str], args: argparse.Namespace) -> dict[str, Any]:
    slots, cases = X_GROUPS[x], imagecas_cases(args.split_file, "val")
    arms: dict[str, list[Rows]] = {}
    for key, run in runs.items():
        design = key.rsplit("/", 1)[0]
        if design == "full10" or x_group(design) == x:
            table = load_rows([args.results / "score" / Path(run).name / f for f in score_files(slots)])
            if table:
                arms.setdefault(design, []).append(table)
    block: dict[str, Any] = {"classes": list(slots), "rows": {}, "paired": {}}
    merged = {name: mean_over_seeds(tables) for name, tables in arms.items()}
    model_rows(block, arms, merged, cases, slots)
    for path in sorted(args.designs.glob("visibility_*.json")):
        design = design_name(path)
        if design == "full10" or x_group(design) == x:
            baseline_rows(block, args.results, design, cases, slots)
    differences(block, x, merged, slots)
    return block


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", required=True, type=Path, help="score/, em_score/, template/ of the experiment")
    parser.add_argument("--runs", required=True, type=Path, help="runs.json: <design>/s<seed> -> run directory")
    parser.add_argument("--designs", required=True, type=Path, help="the directory of the visibility files")
    parser.add_argument("--split_file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    runs = json.loads(args.runs.read_text())
    found = {"created_at": now(), "definition": TABLE, "x_groups": {x: x_block(x, runs, args) for x in ("LRP", "Cor")}}
    write(args.output, found)
    for x, block in found["x_groups"].items():
        for name, row in block["rows"].items():
            print(f"{x} {name:40s} IoU {row.get('iou_macro')}")


if __name__ == "__main__":
    main()
