r"""The scores of the generated hearts and Table S18.  CPU.

    python -m experiments.simulated_fragments.generation.scores describe --generation <workdir>/generation \
        [--runs gestaltheart/seed42 ...] [--workers 32]
    python -m experiments.simulated_fragments.generation.scores table --generation <workdir>/generation

``describe`` scores every heart of a run (``samples/<run>/*.npz``, in the order of the names) and writes
``scores/<run>.json``; a run whose file lists the same hearts is skipped.  Per heart:

- the six shape descriptors of each structure (``experiments.generation.shapes.describe``, voxel = the grid step);
- overlap: the voxels claimed by two or more structures over the union of the ten;
- the rules of the four datasets (``gestaltheart.evaluation.rules.score_occupancy`` and ``imaging_rules``) for the
  nine structures that they define (all but the aorta, slot 15).  The voxel is the grid step times the millimetres
  per model unit of the four datasets; emptiness and overfill are judged on the voxel count converted to their
  rule grid (``FOUR_DATASET_STEP``), where the thresholds are defined.  A heart passes when all nine pass.

and per structure the diversity of the run, the mean 1 - IoU over ``PAIRS`` random pairs of distinct hearts (seed
``PAIR_SEED`` + position; an empty union counts 0).  A regression variant gives one heart: it is scored as 200
copies, as in the paper.

``table`` writes ``generation.json`` and ``generation.md``.  Fidelity per structure: MMD^2 and 1-NN accuracy of the
hearts of a run against the test references, calibrated on the validation references
(``experiments.generation.fidelity.distribution``), averaged over the ten structures.  The T of PPCA-EM is the one
whose samples have the lowest MMD^2 against the validation references (first on ties); the table reports it on the
test references.  Rows over the three training seeds give the mean and the standard deviation (ddof 1).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from experiments.generation.fidelity import distribution, permutation_labels
from experiments.generation.shapes import describe
from experiments.simulated_fragments.generation import (
    CENTRE,
    DETERMINISTIC,
    EM_T,
    GRID_SIZE,
    HALF_EXTENT,
    SAMPLES,
    SEEDS,
    STEP,
)
from experiments.simulated_fragments.structures import NAMES, NUM_SLOTS, STRUCTURE_IDS
from experiments.simulated_fragments.variants import VARIANTS
from gestaltheart.evaluation import rules

RULED = (3, 4, 5, 6, 7, 8, 9, 10, 13)  # the aorta of ImageCAS (15) is not a structure of the four datasets
RULE_NAMES = ("all", "nonempty", "overfill", "single", "adjacency", "overlap_ok")
FOUR_DATASET_STEP = 0.008917387570418255  # grid step of the rules of the four datasets (model units)
MM_PER_UNIT = 72.93350480510347  # millimetres per model unit of the four datasets
PAIRS, PAIR_SEED = 2000, 20261014
VOXELS = GRID_SIZE**3
ROWS = ("single_target", "regression_single_target", "gestaltheart", "all_labels")  # after PPCA-EM


def unpacked(path: Path) -> np.ndarray:
    """The masks ``[10, 256, 256, 256]`` of a heart."""
    with np.load(path) as stored:
        if stored["class_ids"].tolist() != list(STRUCTURE_IDS) or float(stored["grid_half_extent"]) != HALF_EXTENT:
            raise ValueError(f"{path}: not a heart of the generation grid")
        packed = stored["masks_packed"]
    return np.unpackbits(packed, axis=1, count=VOXELS, bitorder="little").reshape(NUM_SLOTS, *(GRID_SIZE,) * 3) > 0


def heart_rules(masks: np.ndarray) -> dict[str, Any]:
    """The rules of the nine structures of one heart, and whether all pass."""
    row = rules.score_occupancy(
        np.moveaxis(masks, 0, -1),
        slots=STRUCTURE_IDS,
        targets=STRUCTURE_IDS,
        shifts=np.full(3, CENTRE),
        scale_factor=STEP,
        observed=(),
        voxel_mm=STEP * MM_PER_UNIT,
    )
    ratio = (STEP / FOUR_DATASET_STEP) ** 3
    for slot in STRUCTURE_IDS:
        entry = row["per_class"][str(slot)]
        voxels = entry["pred_voxels"] * ratio
        judged = rules.emptiness_from_voxels(int(round(voxels)), VOXELS, slot)
        entry["is_empty"] = bool(entry["pred_voxels"] == 0 or voxels < rules.MIN_VOXELS)
        entry["is_overfilled"] = judged["is_overfilled"]
    row.update(observed_class_ids=[], generated_class_ids=list(STRUCTURE_IDS))
    found = {str(slot): rules.imaging_rules(row, slot) for slot in RULED}
    return {"rules": found, "whole_heart": all(r["all"] for r in found.values())}


def describe_heart(path: Path) -> dict[str, Any]:
    masks = unpacked(path)
    shapes = [describe(mask, STEP) for mask in masks]
    claims = masks.sum(axis=0, dtype=np.uint8)
    union = int(np.count_nonzero(claims))
    return {
        "sample": path.stem,
        "features": [shape["features"] for shape in shapes],
        "empty": [shape["empty"] for shape in shapes],
        "overlap_fraction": float(np.count_nonzero(claims >= 2) / union) if union else None,
        **heart_rules(masks),
    }


def diversity(task: tuple[list[Path], int]) -> float:
    """Mean 1 - IoU of the structure at ``position`` over ``PAIRS`` random pairs of distinct hearts."""
    paths, position = task
    packs = []
    for path in paths:
        with np.load(path) as stored:
            packs.append(stored["masks_packed"][position].copy())
    rng = np.random.default_rng(PAIR_SEED + position)
    values = []
    for _ in range(PAIRS):
        a, b = rng.choice(len(packs), 2, replace=False)
        union = int(np.bitwise_count(packs[a] | packs[b]).sum())
        both = int(np.bitwise_count(packs[a] & packs[b]).sum())
        values.append(1 - both / union if union else 0.0)
    return float(np.mean(values))


def runs(root: Path) -> list[str]:
    return sorted(str(d.relative_to(root / "samples")) for d in (root / "samples").glob("*/*") if d.is_dir())


def score_run(root: Path, run: str, pool: ProcessPoolExecutor) -> None:
    paths = sorted((root / "samples" / run).glob("*.npz"), key=lambda p: p.stem)
    names = [p.stem for p in paths]
    destination = root / "scores" / f"{run}.json"
    if destination.exists() and json.loads(destination.read_text())["samples"] == names:
        return
    copies = 1
    if run.split("/")[0] in DETERMINISTIC and len(paths) == 1:
        copies = SAMPLES
    records = list(pool.map(describe_heart, paths, chunksize=2))
    hearts = [p for p in paths for _ in range(copies)]
    spread = list(pool.map(diversity, [(hearts, position) for position in range(NUM_SLOTS)]))
    content = {"run": run, "samples": names, "copies": copies, "records": records, "diversity": spread}
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(content) + "\n")
    temporary.replace(destination)
    print(f"{run}: {len(records)} hearts", flush=True)


# ------------------------------------------------------------------------------------------------------- table
def records(root: Path, run: str) -> tuple[list[dict], list[float]]:
    content = json.loads((root / "scores" / f"{run}.json").read_text())
    return [r for r in content["records"] for _ in range(content["copies"])], content["diversity"]


def fidelity(rows: Sequence[dict], reference: Sequence[dict], calibration: Sequence[dict]) -> dict[str, Any]:
    per_structure, labels = {}, {}
    for position, slot in enumerate(STRUCTURE_IDS):
        x, y, c = (np.array([r["features"][position] for r in group]) for group in (rows, reference, calibration))
        key = (len(x), len(y))
        if key not in labels:
            labels[key] = permutation_labels(*key)
        found, _, _ = distribution(x, y, c, labels[key])
        per_structure[str(slot)] = {"mmd2": found["mmd2"], "one_nn": found["one_nn"]}
    return {
        "per_structure": per_structure,
        "mmd2": float(np.mean([v["mmd2"] for v in per_structure.values()])),
        "one_nn": float(np.mean([v["one_nn"] for v in per_structure.values()])),
        "one_nn_chance": found["one_nn_null_expectation"],
    }


def plausibility(rows: Sequence[dict], spread: Sequence[float]) -> dict[str, Any]:
    def rate(slot: int, name: str) -> float | None:
        values = [r["rules"][str(slot)][name] for r in rows if r["rules"][str(slot)][name] is not None]
        return float(np.mean([v is True for v in values])) if values else None

    per_structure = {NAMES[slot]: {name: rate(slot, name) for name in RULE_NAMES} for slot in RULED}
    overlaps = [r["overlap_fraction"] for r in rows if r["overlap_fraction"] is not None]
    return {
        "overlap": float(np.mean(overlaps)),
        "structure": float(np.mean([v["all"] for v in per_structure.values()])),
        "heart": float(np.mean([r["whole_heart"] for r in rows])),
        "diversity": float(np.mean(spread)),
        "diversity_per_structure": dict(zip(NAMES.values(), spread, strict=True)),
        "rules_per_structure": per_structure,
        "empty_structures": int(sum(sum(r["empty"]) for r in rows)),
    }


STATISTICS = ("mmd2", "one_nn", "overlap", "structure", "heart", "diversity")


def over_seeds(found: dict[str, dict], runs_of: Sequence[str]) -> dict[str, Any]:
    out = {"runs": list(runs_of)}
    for name in STATISTICS:
        values = [found[run][name] for run in runs_of]
        out[name] = {"per_seed": values, "mean": float(np.mean(values))}
        out[name]["sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
    return out


def table(root: Path) -> dict[str, Any]:
    reference, reference_spread = records(root, "reference/test")
    calibration, _ = records(root, "reference/val")
    found, selection = {}, {}
    for t in EM_T:
        rows, _ = records(root, f"ppca_em/T{t}")
        selection[str(t)] = fidelity(rows, calibration, calibration)["mmd2"]
    selected = min(EM_T, key=lambda t: selection[str(t)])
    scored = [f"ppca_em/T{selected}"] + [f"{v}/seed{s}" for v in ROWS for s in SEEDS]
    for run in scored:
        if not (root / "scores" / f"{run}.json").exists():
            continue
        rows, spread = records(root, run)
        found[run] = fidelity(rows, reference, calibration) | plausibility(rows, spread)
    lines = {"ppca_em": over_seeds(found, [f"ppca_em/T{selected}"])}
    for name in ROWS:
        present = [f"{name}/seed{s}" for s in SEEDS if f"{name}/seed{s}" in found]
        if present:
            lines[name] = over_seeds(found, present)
    content = {
        "rows": lines,
        "reference": plausibility(reference, reference_spread),
        "runs": found,
        "ppca_em_selection": {"mmd2_on_validation": selection, "selected_t": selected},
        "one_nn_chance": found[scored[0]]["one_nn_chance"],
    }
    (root / "generation.json").write_text(json.dumps(content, indent=1) + "\n")
    (root / "generation.md").write_text(report(content))
    return content


def report(content: dict[str, Any]) -> str:
    def cell(entry: dict, scale: float, digits: int) -> str:
        text = f"{entry['mean'] * scale:.{digits}f}"
        return text + (f" ± {entry['sd'] * scale:.{digits}f}" if entry["sd"] is not None else "")

    formats = {"mmd2": (1, 3), "one_nn": (100, 1), "overlap": (100, 2), "structure": (100, 1), "heart": (100, 1)}
    formats["diversity"] = (100, 1)
    lines = [
        "# Simulated fragments: generation (Table S18)",
        "",
        "| Method | MMD² | 1-NN | Overlap | Structure | Heart | 1 − IoU |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, entry in content["rows"].items():
        label = "PPCA-EM" if name == "ppca_em" else VARIANTS[name].paper_name
        lines.append(f"| {label} | " + " | ".join(cell(entry[s], *formats[s]) for s in STATISTICS) + " |")
    ref = content["reference"]
    values = " | ".join(f"{ref[s] * 100:.{formats[s][1]}f}" for s in ("overlap", "structure", "heart", "diversity"))
    lines += [f"| Reference | -- | -- | {values} |", ""]
    selection = content["ppca_em_selection"]
    lines.append(
        f"1-NN at chance {content['one_nn_chance'] * 100:.1f}.  PPCA-EM: T = {selection['selected_t']} "
        "(MMD² on the validation references: "
        + ", ".join(f"T={t} {v:.4f}" for t, v in selection["mmd2_on_validation"].items())
        + ")."
    )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("describe", "table"))
    parser.add_argument("--generation", required=True, type=Path, help="<workdir>/generation")
    parser.add_argument("--runs", nargs="*", default=None, help="default: every run under samples/")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args(argv)
    if args.command == "table":
        print(report(table(args.generation)))
        return
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
        for run in args.runs or runs(args.generation):
            score_run(args.generation, run, pool)


if __name__ == "__main__":
    main()
