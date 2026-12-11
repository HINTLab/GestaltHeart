r"""Class mean on the simulated fragments (Table 2, Supp. D.2): the mean shape of each structure over the training
labels that the fragments show, placed in the frame of each test case.  CPU.

The templates are those of ``experiments.baselines.class_mean``, built only from the labels that
``protocol/train_visibility.json`` shows: per structure, the labels of the training cases that show it, moved to
model coordinates ((voxel - shifts) * scale_factor) and averaged on the common grid (half extent 2.0, step 0.0125),
thresholded so that the template keeps the median training volume.  A prediction reads nothing of the test case but
its frame, so every request with the same target gets the same mask.

    python -m experiments.simulated_fragments.baselines.class_mean build --points P --masks M --templates T \
        [--workers 16]
    python -m experiments.simulated_fragments.baselines.class_mean predict --points P --templates T \
        --out <workdir>/predictions/class_mean/seed0/k0 [--cases <case> ...]

``build`` writes ``<templates>/class_XX.npz`` (the arrays of ``class_mean build``); ``predict`` writes
``<out>/<case>/predictions.npz`` in the format of ``predict.py`` (without latents), which ``score.py`` reads.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from experiments.baselines.class_mean import GRID, HALF, STEP, Templates, case_cells, threshold_mean
from experiments.simulated_fragments.decode import BITORDER
from experiments.simulated_fragments.structures import (
    GRID_SIZE,
    PROTOCOL,
    STRUCTURE_IDS,
    read_json,
    read_requests,
    read_splits,
    read_visibility,
)


def build(points: Path, masks: Path, templates: Path, workers: int) -> dict[int, dict]:
    """The templates of the ten structures from the shown training labels; returns carriers, threshold and median
    volume per structure."""
    train, shown = sorted(read_splits()["train"]), read_visibility()
    total, carriers, volumes = {}, {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = [(points, masks, case, shown[case]) for case in train]
        for result in pool.map(case_cells, tasks, chunksize=4):
            for slot, cells in result["classes"].items():
                if slot not in total:
                    total[slot] = np.zeros((GRID,) * 3, dtype=np.float32)
                low, high = cells["lo"], cells["hi"]
                total[slot][low[0] : high[0], low[1] : high[1], low[2] : high[2]] += cells["counts"]
                carriers[slot] = carriers.get(slot, 0) + 1
                volumes.setdefault(slot, []).append(cells["volume"])
    expected = read_json(PROTOCOL / "train_visibility.json")["per_class_training_cases"]
    if {str(slot): n for slot, n in carriers.items()} != expected:
        raise ValueError(f"carriers {carriers} differ from protocol/train_visibility.json {expected}")
    templates.mkdir(parents=True, exist_ok=True)
    info = {}
    for slot in STRUCTURE_IDS:
        mean, threshold, volume = threshold_mean(total[slot], carriers[slot], volumes[slot])
        np.savez_compressed(
            templates / f"class_{slot:02d}.npz",
            prob=mean.astype(np.float16),
            threshold=threshold,
            half=HALF,
            step=STEP,
            n_carriers=carriers[slot],
            median_volume=volume,
        )
        info[slot] = {"carriers": carriers[slot], "threshold": threshold, "median_volume": volume}
    (templates / "info.json").write_text(json.dumps(info, indent=1) + "\n")
    return info


def predict_case(task: tuple[Path, Path, Path, str]) -> str:
    """The template of each request's target in the frame of one test case; skipped if its file exists."""
    points, templates, out, case = task
    destination = out / case
    if (destination / "predictions.npz").exists():
        return case
    placed = Templates(templates.parent, templates.name)
    metadata = json.loads((points / case / "metadata.json").read_text())
    shape = tuple(int(n) for n in metadata["volume_shape"])
    if shape != (GRID_SIZE,) * 3:
        raise ValueError(f"{case}: grid {shape} instead of {GRID_SIZE}^3")
    rows, masks = read_requests("test")[case], {}
    for slot in sorted({row["target_id"] for row in rows}):
        mask = placed.render(slot, metadata["shifts"], float(metadata["scale_factor"]), shape)
        masks[slot] = np.packbits(mask.ravel(), bitorder=BITORDER)
    destination.mkdir(parents=True, exist_ok=True)
    temporary = destination / "predictions.tmp.npz"
    np.savez_compressed(
        temporary,
        masks_packed=np.stack([masks[row["target_id"]] for row in rows]),
        target_ids=np.array([row["target_id"] for row in rows]),
        request_ids=np.array([row["request_id"] for row in rows]),
        shape=np.array(shape),
        bitorder=np.array(BITORDER),
    )
    temporary.replace(destination / "predictions.npz")
    return case


def predict(points: Path, templates: Path, out: Path, cases: Sequence[str] | None = None, workers: int = 1) -> None:
    """The predictions of the test cases (default all 100), ``workers`` cases at a time."""
    tasks = [(Path(points), Path(templates), Path(out), case) for case in cases or read_splits()["test"]]
    if workers <= 1:
        for task in tasks:
            print(predict_case(task), flush=True)
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for case in pool.map(predict_case, tasks):
            print(case, flush=True)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    built = commands.add_parser("build", help="the templates")
    placed = commands.add_parser("predict", help="the test predictions")
    for command in (built, placed):
        command.add_argument("--points", required=True, type=Path, help="point data: <case>/metadata.json")
        command.add_argument("--templates", required=True, type=Path)
    built.add_argument("--masks", required=True, type=Path, help="the labels: <dataset>/<case>/class_XX.nii.gz")
    built.add_argument("--workers", type=int, default=16)
    placed.add_argument("--out", required=True, type=Path, help="<workdir>/predictions/class_mean/seed0/k0")
    placed.add_argument("--cases", nargs="*", default=None, help="default: the 100 test cases")
    placed.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.command == "build":
        build(args.points, args.masks, args.templates, args.workers)
    else:
        predict(args.points, args.templates, args.out, args.cases, args.workers)


if __name__ == "__main__":
    main()
