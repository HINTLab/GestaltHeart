"""Anatomical rules on unconditionally generated hearts (Table 5, Supp. C.4).

The rules need every structure on one grid: all 31 slots of a sample are decoded on an origin-centered 256^3 grid
(``generation_grid``) whose voxel is the median training scale factor, the step of
``configs/evaluation/generation_grids.json``; it spans +-1.137 normalized units and holds every HD50 structure and
chamber, and cuts the far ends of long vessels as a case's own 256^3 grid does.  A generated sample has no physical
size: its voxel size is the step times the median millimetres per normalized unit of the training cases.  Every
structure is generated and none observed (so "aorta" is the parent 15):

  structures 1 to 13    ``rules.imaging_rules``: non-empty, not overfilled, one piece (except PV and coronary
                        arteries), adjacency score at least 1, overlap at most 0.10
  HD50 structures       the fixed rules of ``configs/evaluation/hd50_rule_thresholds.json``

The decoding of the samples belongs to the tokenizer; ``score_sample`` scores one decoded sample and
``shard_payload`` and ``write_sample_masks`` write what the scoring writes.  ``collect`` gathers the shards of runs:

    python -m experiments.generation.rules --rules_root <root> --runs <run> ... --output F
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from experiments.definitions import GENERATION_RULES
from gestaltheart import structures
from gestaltheart.evaluation import rules

GRIDS_FILE = Path(__file__).resolve().parents[2] / "configs" / "evaluation" / "generation_grids.json"
SIZE = 256
IMAGING = structures.IMAGING_STRUCTURE_IDS
HD50 = structures.HD50_ONLY_STRUCTURE_IDS
TARGETS = list(IMAGING) + list(HD50)
WALLS = (16, 17, 18)  # RVWall, LAWall, RAWall: left out of the macro "no walls"
COLLECTED_RULES = ("nonempty", "single", "adjacency", "overlap_ok", "all")
SCHEMA = "gen_rules_mm_v1"
HD50_REFERENCE = "281 / 290 rule checks"  # the HD50 validation labels through the tokenizer


def _now() -> str:
    return datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds")


def generation_grid(points_root: Path, split_file: Path, grids_file: Path = GRIDS_FILE) -> dict[str, Any]:
    """The shared 256^3 grid of generated hearts, centred on the origin, and its voxel size in mm.

    The voxel size is the step times the median, over the training cases, of voxel_mm / scale_factor.
    """
    step = float(json.loads(Path(grids_file).read_text())["step"]) * (SIZE - 1) / (SIZE - 1)
    ratios = []
    for case in json.loads(Path(split_file).read_text())["train"]:
        metadata = json.loads((Path(points_root) / case / "metadata.json").read_text())
        ratios.append(float(metadata["voxel_mm"]) / float(metadata["scale_factor"]))
    mm_per_unit = float(np.median(ratios))
    return {
        "size": SIZE,
        "shifts": [(SIZE - 1) / 2.0] * 3,
        "scale_factor": step,
        "mm_per_unit": mm_per_unit,
        "voxel_mm": step * mm_per_unit,
        "half_extent_model": (SIZE - 1) / 2.0 * step,
        "n_train": len(ratios),
    }


def score_sample(
    occupancy: np.ndarray,
    slots: list[int],
    grid: dict[str, Any],
    thresholds: rules.HD50Thresholds,
    *,
    sample_index: int,
    seed: int,
    exclusive_report: dict | None = None,
) -> dict[str, Any]:
    """The rule row of one decoded sample: the row of ``rules.score_occupancy`` with every structure generated, and
    ``rules_old`` / ``rules_hd50``, the pass rules of the structures 1 to 13 and of the HD50 structures."""
    row = rules.score_occupancy(
        occupancy,
        slots=slots,
        targets=TARGETS,
        shifts=np.asarray(grid["shifts"], dtype=np.float32),
        scale_factor=grid["scale_factor"],
        observed=(),
        voxel_mm=grid["voxel_mm"],
    )
    row.update(
        sample_index=int(sample_index),
        seed=int(seed),
        target_class_ids=list(TARGETS),
        generated_class_ids=list(TARGETS),
        observed_class_ids=[],
        source="generated",
    )
    imaging = {str(s): rules.imaging_rules(row, s) for s in IMAGING}
    hd50 = {}
    for s in HD50:
        passed, missing = rules.hd50_rules(row, s, thresholds)
        hd50[str(s)] = {"all": passed, "missing_value": missing}
    row["rules_old"], row["rules_hd50"] = imaging, hd50
    if exclusive_report is not None:
        row["exclusive_report"] = exclusive_report
    return row


def shard_payload(
    rows: list[dict],
    grid: dict[str, Any],
    *,
    samples: Path,
    checkpoint: Path,
    shard: int,
    n_shards: int,
    exclusive_order: str | None = None,
) -> str:
    """The text of a shard file of rule rows (``shard_XX.json``)."""
    payload = {
        "schema_version": SCHEMA,
        "created_at": _now(),
        "samples": str(samples),
        "grid": grid,
        "postprocessing": None if exclusive_order is None else {"name": "exclusive", "order": exclusive_order},
        "stage1_checkpoint": str(checkpoint),
        "shard": int(shard),
        "n_shards": int(n_shards),
        "n_rows": len(rows),
        "rows": rows,
    }
    return json.dumps(payload) + "\n"


def write_sample_masks(path: Path, occupancy: np.ndarray, slots: list[int], grid: dict[str, Any]) -> None:
    """The decoded occupancy of a sample as packed bits, for figures."""
    np.savez_compressed(
        path,
        packed=np.packbits(occupancy.reshape(-1)),
        shape=np.asarray(occupancy.shape),
        class_ids=np.asarray(slots),
        shifts=np.asarray(grid["shifts"], dtype=np.float32),
        scale_factor=grid["scale_factor"],
        voxel_mm=grid["voxel_mm"],
    )


def _imaging_rate(rows: list[dict], slot: int, rule: str) -> float | None:
    """Pass rate of one rule of a structure over the samples where it applies; None where it never applies."""
    values = [r["rules_old"][str(slot)][rule] for r in rows if r["rules_old"][str(slot)][rule] is not None]
    return float(np.mean(values)) if values else None


def summarize_run(rows: list[dict]) -> dict[str, Any]:
    """Per-structure pass rates of a run and their macro means."""
    imaging = {str(s): {rule: _imaging_rate(rows, s, rule) for rule in COLLECTED_RULES} for s in IMAGING}
    hd50 = {str(s): float(np.mean([r["rules_hd50"][str(s)]["all"] for r in rows])) for s in HD50}
    return {
        "n_samples": len(rows),
        "old_macro_all": float(np.mean([v["all"] for v in imaging.values()])),
        "hd50_macro_all": float(np.mean(list(hd50.values()))),
        "hd50_macro_all_no_walls": float(np.mean([v for s, v in hd50.items() if int(s) not in WALLS])),
        "old": imaging,
        "hd50": hd50,
    }


def collect(rules_root: Path, runs: list[str]) -> dict[str, Any]:
    """The pass rates of every run with rows under ``<rules_root>/<run>/shard_*.json``."""
    found = {"created_at": _now(), "definition": GENERATION_RULES, "reference_hd50_stage1": HD50_REFERENCE, "runs": {}}
    for run in runs:
        rows = []
        for path in sorted((Path(rules_root) / run).glob("shard_*.json")):
            rows += json.loads(path.read_text())["rows"]
        if rows:
            found["runs"][run] = summary = summarize_run(rows)
            print(f"[generation rules] {run}: {len(rows)} samples, imaging all {summary['old_macro_all']:.3f}")
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rules_root", required=True, type=Path, help="directory of the runs' rule rows")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    args.output.write_text(json.dumps(collect(args.rules_root, args.runs), indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
