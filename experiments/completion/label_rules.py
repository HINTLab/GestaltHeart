r"""The rules of the imaging-derived structures applied to the dataset labels themselves (Supp. C.1).

Every imaging-derived structure (1 to 13) that a case annotates is scored like a requested structure of whole-heart
completion (``gestaltheart.evaluation.rules.imaging_rules``), its partners being the other annotated structures: a
relation whose two sides no dataset annotates together (SVC-RA, IVC-RA, coronary arteries-AscAo) is not scored.  No
model output is read.  The rows use the measures of ``rules.score_occupancy`` on cropped masks, which give the same
values faster: emptiness on the voxel count of the full grid, components on the bounding box of the mask, surface
distances on the joint bounding box of the two masks, IoU of every pair.

    python -m experiments.completion.label_rules score --points <points> --masks <masks> --split_file <split> \
        --split train --shard i --n_shards N --outdir D
    python -m experiments.completion.label_rules collect --split_file <split> --split train --outdir D

``score`` appends one JSON line per case to ``D/rows/<split>_shard_XXofYY.jsonl`` as it finishes, and skips the cases
already there.  ``collect`` counts, per dataset and structure and pooled, the annotated structures and those passing
each rule, the cases whose annotated structures all pass, and the adjacency distances:
``D/collect_<split>.json`` and ``D/table_<split>.txt``.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import nibabel as nib
import numpy as np

from experiments.definitions import LABEL_RULES
from gestaltheart import structures
from gestaltheart.data import masks as mask_files
from gestaltheart.evaluation import relations, rules
from gestaltheart.evaluation.metrics import connectivity_stats

IMAGING = structures.IMAGING_STRUCTURE_IDS
NAMES = {slot: structures.NAMES[slot] for slot in IMAGING}
RULES = ("nonempty", "not_overfilled", "single", "adjacency", "overlap_ok", "all")
ADJACENCY_KEYS = ("min_dist_mm", "min_dist_decrumbed_mm", "score")


def _now() -> str:
    return datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds")


def load_case(case: str, points_root: Path, masks_root: Path) -> tuple[dict[int, np.ndarray], float]:
    """The label masks (bool) of the imaging-derived structures that a case annotates, and its voxel size (mm)."""
    metadata = json.loads((Path(points_root) / case / "metadata.json").read_text())
    dataset, case_id = case.split("__", 1)
    found = {}
    for slot in (int(s) for s in metadata["visible_class_ids"] if int(s) in IMAGING):
        path = Path(masks_root) / dataset / case_id / mask_files.mask_file(slot)
        mask = np.asanyarray(nib.load(str(path)).dataobj) > 0
        if tuple(mask.shape) != tuple(metadata["volume_shape"]):
            raise ValueError(f"{case}: {path.name} shape {mask.shape} != {metadata['volume_shape']}")
        found[slot] = mask
    return found, float(metadata["voxel_mm"])


def _bounding_box(mask: np.ndarray, margin: int = 1) -> tuple[slice, ...]:
    voxels = np.argwhere(mask)
    if voxels.size == 0:
        return (slice(0, 1),) * 3
    low = np.maximum(voxels.min(axis=0) - margin, 0)
    high = np.minimum(voxels.max(axis=0) + margin + 1, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(low, high, strict=True))


def score_labels(masks: dict[int, np.ndarray], voxel_mm: float) -> dict[str, Any]:
    """The parts of a ``rules.score_occupancy`` row that the rules read, with every structure requested."""
    slots = sorted(masks)
    total = int(np.prod(next(iter(masks.values())).shape))
    per_class = {}
    for slot in slots:
        entry = rules.emptiness_from_voxels(int(masks[slot].sum()), total, slot)
        entry["connectivity_stats"] = connectivity_stats(masks[slot][_bounding_box(masks[slot])])
        per_class[str(slot)] = entry
    named = {}
    for name, a, b in rules.ADJACENCY_PAIRS:
        if a in masks and b in masks:
            named[name] = relations.near_relation_stats(*relations.crop_to_union(masks[a], masks[b]), voxel_mm=voxel_mm)
            if name in rules.UNSCORED_ADJACENCY:
                named[name]["score"] = float("nan")
    return {"per_class": per_class, "pairwise_overlap": rules.pairwise_iou(masks), "named_adjacency": named}


def case_row(case: str, scored: dict[str, Any], voxel_mm: float) -> dict[str, Any]:
    """The rules of every annotated structure of a case, and its adjacency distances."""
    slots = sorted(int(s) for s in scored["per_class"])
    scored = dict(scored, observed_class_ids=[], generated_class_ids=slots)
    row = {
        "case": case,
        "source": case.split("__", 1)[0],
        "voxel_mm": voxel_mm,
        "classes": slots,
        "per_class": {},
        "adjacency": {},
        "pairwise_overlap": scored["pairwise_overlap"],
    }
    for slot in slots:
        entry, components = scored["per_class"][str(slot)], scored["per_class"][str(slot)]["connectivity_stats"]
        flags = rules.imaging_rules(scored, slot)
        ious = [v for key, v in scored["pairwise_overlap"].items() if str(slot) in key.split("_")]
        row["per_class"][str(slot)] = {
            "voxels": int(entry["pred_voxels"]),
            "grid_share": float(entry["occupied_fraction"]),
            "volume_cap": float(entry["volume_cap"]),
            "n_components": int(components["n_components"]),
            "n_components_ge1pct": int(components["n_components_ge1pct"]),
            "largest_component_fraction": components["largest_component_fraction"],
            "max_iou": max(ious) if ious else 0.0,
            "rules": {
                "nonempty": bool(flags["nonempty"]),
                "not_overfilled": not bool(flags["overfill"]),
                "single": flags["single"],
                "adjacency": flags["adjacency"],
                "overlap_ok": bool(flags["overlap_ok"]),
                "all": bool(flags["all"]),
            },
        }
    for name, relation in scored["named_adjacency"].items():
        row["adjacency"][name] = {
            k: None if isinstance(relation.get(k), float) and math.isnan(relation[k]) else relation.get(k)
            for k in ADJACENCY_KEYS
        }
    return row


def score(args: argparse.Namespace) -> None:
    cases = list(json.loads(Path(args.split_file).read_text())[args.split])[args.shard :: args.n_shards]
    destination = Path(args.outdir) / "rows" / f"{args.split}_shard_{args.shard:02d}of{args.n_shards:02d}.jsonl"
    destination.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if destination.is_file():
        done = {json.loads(line)["case"] for line in destination.read_text().splitlines() if line.strip()}
    print(f"[label rules] {_now()} {len(cases)} cases, {len(done)} already done -> {destination}", flush=True)
    for case in cases:
        if case in done:
            continue
        start = time.time()
        masks, voxel_mm = load_case(case, args.points, args.masks)
        if masks:
            row = case_row(case, score_labels(masks, voxel_mm), voxel_mm)
        else:
            row = {"case": case, "source": case.split("__", 1)[0], "voxel_mm": voxel_mm, "classes": [],
                   "per_class": {}, "adjacency": {}, "pairwise_overlap": {}}  # fmt: skip
        row["seconds"] = round(time.time() - start, 1)
        with destination.open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(f"[label rules] {case}: {len(row['classes'])} structures, {row['seconds']} s", flush=True)


def _add(table: dict, key: tuple, flags: dict[str, bool | None]) -> None:
    """Count the rules of one structure into a cell: [passed, applicable] per rule."""
    cell = table.setdefault(key, {r: [0, 0] for r in RULES})
    for rule in RULES:
        if flags[rule] is not None:  # not applicable: PV and coronary pieces, no annotated partner
            cell[rule][0] += int(bool(flags[rule]))
            cell[rule][1] += 1


def collect_rows(rows: dict[str, dict], expected: list[str]) -> dict[str, Any]:
    """The tables of ``collect`` from the rows of the cases (keyed by case) and the cases of the split."""
    table: dict = {}
    hearts: dict[str, list[int]] = {}
    for case in expected:
        row = rows.get(case)
        if row is None:
            continue
        dataset = row["source"]
        for slot, entry in row["per_class"].items():
            for key in ((dataset, int(slot)), ("all", int(slot)), (dataset, "all classes"), ("all", "all classes")):
                _add(table, key, entry["rules"])
        if row["per_class"]:
            heart = hearts.setdefault(dataset, [0, 0])
            heart[0] += int(all(entry["rules"]["all"] for entry in row["per_class"].values()))
            heart[1] += 1
    distances: dict[tuple[str, str], list[float]] = {}
    for row in rows.values():
        for name, relation in row["adjacency"].items():
            if relation.get("min_dist_decrumbed_mm") is not None:
                distances.setdefault((row["source"], name), []).append(float(relation["min_dist_decrumbed_mm"]))
    cells = [
        {"source": k[0], "class": k[1], "name": NAMES.get(k[1], str(k[1])),
         **{r: {"pass": v[r][0], "n": v[r][1]} for r in RULES}}
        for k, v in sorted(table.items(), key=str)
    ]  # fmt: skip
    adjacency = [
        {"source": s, "pair": name, "n": len(v), "max": max(v), "median": float(np.median(v)),
         "n_within_3mm": int(sum(x <= 3.0 for x in v))}
        for (s, name), v in sorted(distances.items())
    ]  # fmt: skip
    return {
        "missing_cases": [c for c in expected if c not in rows],
        "n_cases": len(rows) - len([c for c in rows if c not in set(expected)]),
        "cells": cells,
        "cases_with_every_annotated_class_passing": {s: {"pass": h[0], "n": h[1]} for s, h in hearts.items()},
        "adjacency_decrumbed_mm": adjacency,
    }


def _table_text(result: dict[str, Any], split: str, n_expected: int) -> str:
    lines = [
        f"Rules of the imaging-derived structures on the {split} labels: {result['n_cases']} of "
        f"{n_expected} cases scored, {len(result['missing_cases'])} missing",
        f"{'dataset':10s} {'class':12s} " + " ".join(f"{r:>16s}" for r in RULES),
    ]
    for cell in result["cells"]:
        counts = " ".join(f"{cell[r]['pass']:>7d}/{cell[r]['n']:<8d}" for r in RULES)
        lines.append(f"{cell['source']:10s} {cell['name']:12s} " + counts)
    for dataset, heart in result["cases_with_every_annotated_class_passing"].items():
        lines.append(f"cases with every annotated class passing, {dataset}: {heart['pass']}/{heart['n']}")
    for a in result["adjacency_decrumbed_mm"]:
        lines.append(
            f"adjacency {a['source']} {a['pair']}: n {a['n']}, within 3 mm {a['n_within_3mm']}, "
            f"median {a['median']:.2f} mm, max {a['max']:.2f} mm"
        )
    return "\n".join(lines) + "\n"


def collect(args: argparse.Namespace) -> None:
    outdir = Path(args.outdir)
    expected = list(json.loads(Path(args.split_file).read_text())[args.split])
    rows = {}
    for path in sorted((outdir / "rows").glob(f"{args.split}_shard_*.jsonl")):
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["case"]] = row
    found = collect_rows(rows, expected)
    result = {
        "created_at": _now(),
        "definition": LABEL_RULES,
        "split": args.split,
        "n_expected_cases": len(expected),
        "n_cases": found["n_cases"],
        "missing_cases": found["missing_cases"],
        "cells": found["cells"],
        "cases_with_every_annotated_class_passing": found["cases_with_every_annotated_class_passing"],
        "adjacency_decrumbed_mm": found["adjacency_decrumbed_mm"],
    }
    (outdir / f"collect_{args.split}.json").write_text(json.dumps(result, indent=1) + "\n")
    text = _table_text(result, args.split, len(expected))
    (outdir / f"table_{args.split}.txt").write_text(text)
    print(text, end="", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("score", "collect"))
    parser.add_argument("--split_file", required=True, type=Path)
    parser.add_argument("--split", default="train", choices=("train", "val", "test"))
    parser.add_argument("--outdir", required=True, type=Path)
    parser.add_argument("--points", type=Path, help="score: the point data (metadata of each case)")
    parser.add_argument("--masks", type=Path, help="score: the masks in the common frame")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n_shards", type=int, default=1)
    args = parser.parse_args(argv)
    if args.mode == "score" and (args.points is None or args.masks is None):
        parser.error("score needs --points and --masks")
    {"score": score, "collect": collect}[args.mode](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
