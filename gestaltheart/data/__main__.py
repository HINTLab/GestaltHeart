"""Data processing, one step per command, in the order of the pipeline:

    python -m gestaltheart.data whs3d-orientation   flip the WHS3D label arrays into the orientation of ImageCAS
    python -m gestaltheart.data totalseg-crop       cut the heart region out of the TotalSeg scans
    python -m gestaltheart.data totalseg-window     clear the TotalSeg aorta and IVC below a plane under the heart
    python -m gestaltheart.data hd50-extract        the meshes of HD50, out of the zip files of the record
    python -m gestaltheart.data masks imagecas       masks of every case in the common frame, dataset by dataset
    python -m gestaltheart.data masks whs3d
    python -m gestaltheart.data masks totalseg       (and the silver chambers)
    python -m gestaltheart.data masks hd50
    python -m gestaltheart.data parents              derived heart and aorta of ImageCAS and WHS3D
    python -m gestaltheart.data normalization        the two constants of the normalization by the heart
    python -m gestaltheart.data points               points with signed distances, the data of the tokenizer
    python -m gestaltheart.data split                the train / validation / test split (needs all four datasets)

The per-case steps (orientation, crop, window, masks, parents, points) process the cases in worker processes; a case
that fails is recorded and the run goes on, and the command exits with a nonzero status at the end.  They write one
JSON line per case to ``<checks>/whs3d_orientation.jsonl``, ``totalseg_crop.jsonl``, ``totalseg_window.jsonl``,
``masks_<dataset>.jsonl``, ``parents.jsonl`` and ``points.jsonl``.  In file names HD50 is ``zenodo_hd``: its masks
go to ``<masks>/zenodo_hd/``, its checks to ``masks_zenodo_hd.jsonl``.  The extraction of HD50, the split and the
normalization run in one process and write no check file; the extraction writes ``extract_report.json`` next to the
meshes.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any

from gestaltheart.data import io, masks, normalization, parents, points, split
from gestaltheart.data.datasets import hd50, imagecas, totalseg, whs3d


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m gestaltheart.data", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    steps = parser.add_subparsers(dest="step", required=True)

    step = steps.add_parser("whs3d-orientation", help="flip the WHS3D label arrays into the orientation of ImageCAS")
    step.add_argument("--input", type=Path, required=True, help="the WHS3D dataset")
    step.add_argument("--output", type=Path, required=True, help="the oriented copy (flipped files and links)")
    _common_arguments(step)
    step.set_defaults(run=_run_whs3d_orientation)

    step = steps.add_parser("totalseg-crop", help="cut the heart region out of the TotalSeg scans")
    step.add_argument("--input", type=Path, required=True, help="the TotalSegmentator dataset v2.0.1 (s<number>/)")
    step.add_argument("--scans", type=Path, required=True, help="the scans to cut (data/totalseg_scans.json)")
    step.add_argument("--output", type=Path, required=True, help="the crop tree")
    _common_arguments(step)
    step.set_defaults(run=_run_totalseg_crop)

    step = steps.add_parser("totalseg-window", help="clear the TotalSeg aorta and IVC below a plane under the heart")
    step.add_argument("--input", type=Path, required=True, help="the cropped TotalSeg cases (output of totalseg-crop)")
    step.add_argument("--output", type=Path, required=True, help="the window tree: links and the cut labels")
    _common_arguments(step)
    step.set_defaults(run=_run_totalseg_window)

    step = steps.add_parser("hd50-extract", help="the meshes of HD50, out of the zip files of the record")
    step.add_argument("--zips", type=Path, required=True, help="the 50 zip files of the record and dataset_info.csv")
    step.add_argument("--output", type=Path, required=True, help="the meshes, one directory per case")
    step.set_defaults(run=_run_hd50_extract)

    step = steps.add_parser("masks", help="masks of every case in the common frame")
    per_dataset = step.add_subparsers(dest="dataset", required=True)
    dataset = per_dataset.add_parser("imagecas")
    dataset.add_argument("--labels", type=Path, required=True, help="the NeAR-refined label maps (<id>_mask.nii.gz)")
    dataset.add_argument("--ct", type=Path, required=True, help="the CT images (<id>.nii.img.nii.gz), headers only")
    dataset.add_argument("--original-labels", type=Path, required=True, help="the full-resolution labels")
    dataset.add_argument("--output", type=Path, required=True, help="root of the masks")
    _common_arguments(dataset)
    dataset = per_dataset.add_parser("whs3d")
    dataset.add_argument("--input", type=Path, required=True, help="the output of whs3d-orientation")
    dataset.add_argument("--output", type=Path, required=True, help="root of the masks")
    _common_arguments(dataset)
    dataset = per_dataset.add_parser("totalseg")
    dataset.add_argument("--input", type=Path, required=True, help="the output of totalseg-window")
    dataset.add_argument("--output", type=Path, required=True, help="root of the masks")
    dataset.add_argument("--silver-input", type=Path, default=None, help="the TotalSegmentator dataset v1")
    dataset.add_argument("--silver-output", type=Path, default=None, help="root of the silver chambers")
    _common_arguments(dataset)
    dataset = per_dataset.add_parser("hd50")
    dataset.add_argument("--input", type=Path, required=True, help="the output of hd50-extract")
    dataset.add_argument("--output", type=Path, required=True, help="root of the masks (HD50 goes to zenodo_hd/)")
    _common_arguments(dataset)
    step.set_defaults(run=_run_masks)

    step = steps.add_parser("split", help="the train / validation / test split")
    step.add_argument("--masks", type=Path, required=True, help="root of the masks")
    step.add_argument("--imagecas-split", type=Path, required=True, help="the split file of ImageCAS")
    step.add_argument("--silver", type=Path, required=True, help="the rebuilt silver chambers of TotalSeg")
    step.add_argument("--hd50-info", type=Path, required=True, help="dataset_info.csv of HD50")
    step.add_argument("--output", type=Path, required=True, help="split_v1.json")
    step.set_defaults(run=_run_split)

    step = steps.add_parser("parents", help="derived heart and aorta of ImageCAS and WHS3D")
    step.add_argument("--masks", type=Path, required=True, help="root of the masks")
    step.add_argument("--radius-mm", type=float, default=1.0, help="radius of the closing of the heart")
    _common_arguments(step)
    step.set_defaults(run=_run_parents)

    step = steps.add_parser("normalization", help="the two constants of the normalization by the heart")
    step.add_argument("--masks", type=Path, required=True, help="root of the masks")
    step.add_argument("--split", type=Path, default=None, help="the split (default: <masks>/split_v1.json)")
    step.add_argument("--output", type=Path, required=True, help="JSON with the constants")
    step.add_argument("--workers", type=int, default=8)
    step.set_defaults(run=_run_normalization)

    step = steps.add_parser("points", help="points with signed distances, the data of the tokenizer")
    step.add_argument("--masks", type=Path, required=True, help="root of the masks")
    step.add_argument("--constants", type=Path, required=True, help="JSON written by the normalization step")
    step.add_argument("--output", type=Path, required=True, help="root of the points")
    _common_arguments(step)
    step.set_defaults(run=_run_points)

    args = parser.parse_args(argv)
    return args.run(args)


def _common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--checks", type=Path, required=True, help="directory of the per-case check files")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cases", default="", help="comma-separated case ids; all cases when empty")


# ---- steps


def _run_whs3d_orientation(args: argparse.Namespace) -> int:
    items = _select(whs3d.find_cases(args.input), args.cases, _whs3d_case_id)
    work = partial(_orient_whs3d, input_dir=args.input, output_dir=args.output)
    rows = sorted(
        _for_each(partial(_guarded, work=work, name=_whs3d_case_id), items, args.workers),
        key=lambda row: (row.get("subset", ""), row["case"]),
    )
    _append_rows(args.checks / "whs3d_orientation.jsonl", rows)
    problems = whs3d.orientation_problems(rows, full_run=not args.cases)
    for problem in problems:
        print("problem:", problem, flush=True)
    print(f"whs3d-orientation: {len(rows)} cases, {len(problems)} problems", flush=True)
    return 1 if problems else 0


def _run_totalseg_crop(args: argparse.Namespace) -> int:
    found = {totalseg.case_id(path): path for path in totalseg.find_scans(args.input)}
    listed = totalseg.read_scans(args.scans)
    missing = [scan for scan in listed if scan not in found]
    if missing:
        raise SystemExit(f"{len(missing)} scans of {args.scans} are not in {args.input}, such as {missing[0]}")
    items = _select([found[scan] for scan in sorted(listed)], args.cases, totalseg.case_id)
    run = partial(_guarded, work=partial(totalseg.crop_scan, output_root=args.output), name=totalseg.case_id)
    return _run_and_record(run, items, args.workers, args.checks / "totalseg_crop.jsonl")


def _run_totalseg_window(args: argparse.Namespace) -> int:
    if args.output.resolve() == args.input.resolve():
        raise SystemExit("refusing to write into the input tree")
    items = _select(totalseg.find_window_cases(args.input), args.cases, totalseg.case_id)
    work = partial(totalseg.window_case, output_root=args.output)
    rows = sorted(
        _for_each(partial(_guarded, work=work, name=totalseg.case_id), items, args.workers), key=lambda row: row["case"]
    )
    _append_rows(args.checks / "totalseg_window.jsonl", rows)
    summary = totalseg.window_summary(rows, totalseg.ALPHA, args.input, args.output)
    if not args.cases:
        io.write_json(args.output / totalseg.WINDOW_SUMMARY, summary)
    counts = {key: summary[key] for key in ("n_input", "n_error", "n_applied_crop", "n_skip_crop", "n_aorta_wiped")}
    print(f"totalseg-window: {json.dumps(counts)}", flush=True)
    return 0 if summary["n_error"] == 0 else 2


def _run_hd50_extract(args: argparse.Namespace) -> int:
    report = hd50.extract(args.zips, args.output)
    incomplete = {case: files["missing"] for case, files in report.items() if files["missing"]}
    for case, missing in incomplete.items():
        print(f"{case}: missing {missing}", flush=True)
    print(f"hd50-extract: {len(report)} cases, {len(incomplete)} with missing files", flush=True)
    return 2 if incomplete else 0


def _run_masks(args: argparse.Namespace) -> int:
    key = args.dataset  # the name of the dataset in the files
    if args.dataset == "imagecas":
        items = imagecas.find_cases(args.labels)
        name: Callable[[Any], str] = imagecas.case_id
        work = partial(
            imagecas.process, ct_dir=args.ct, original_labels_dir=args.original_labels, output_root=args.output
        )
    elif args.dataset == "totalseg":
        if (args.silver_input is None) != (args.silver_output is None):
            raise SystemExit("give both --silver-input and --silver-output, or neither")
        items = totalseg.find_cases(args.input)
        name = totalseg.case_id
        work = partial(
            totalseg.process,
            output_root=args.output,
            silver_input=args.silver_input,
            silver_output=args.silver_output,
        )
    elif args.dataset == "hd50":
        key = hd50.DATASET
        items = hd50.find_cases(args.input)
        name = hd50.case_id
        info = hd50.read_dataset_info(args.input / "dataset_info.csv")
        work = partial(hd50.process, output_root=args.output, dataset_info=info)
    else:
        items = whs3d.find_cases(args.input)
        name = _whs3d_case_id
        work = partial(_whs3d_masks, output_root=args.output)
    items = _select(items, args.cases, name)
    if args.dataset == "totalseg" and args.silver_output is not None:
        done = partial(
            _totalseg_masks_exist,
            root=args.output / key,
            silver_input=args.silver_input,
            silver_output=args.silver_output,
            name=name,
        )
    else:
        done = partial(_masks_exist, root=args.output / key, name=name)
    run = partial(_guarded, work=work, name=name, done=done, extra={"source": key})
    return _run_and_record(run, items, args.workers, args.checks / f"masks_{key}.jsonl")


def _run_split(args: argparse.Namespace) -> int:
    result = split.make_split(args.masks, args.imagecas_split, args.silver, args.hd50_info)
    split.write_split(result, args.output)
    print(json.dumps({"counts": result["counts"], "per_dataset": result["counts_per_source"]}), flush=True)
    return 0


def _run_parents(args: argparse.Namespace) -> int:
    items = [
        (dataset, case_dir)
        for dataset in ("imagecas", "whs3d")
        for case_dir in sorted((args.masks / dataset).iterdir())
        if (case_dir / masks.METADATA_FILE).is_file()
    ]
    items = _select(items, args.cases, _parents_case_id)
    run = partial(_guarded, work=partial(_add_parents, radius_mm=args.radius_mm), name=_parents_case_id)
    return _run_and_record(run, items, args.workers, args.checks / "parents.jsonl")


def _run_normalization(args: argparse.Namespace) -> int:
    split = args.split or args.masks / "split_v1.json"
    constants = normalization.write(args.masks, split, args.output, args.workers)
    print(json.dumps({key: constants[key] for key in ("k", "c", "n_fit")}), flush=True)
    return 0


def _run_points(args: argparse.Namespace) -> int:
    constants = json.loads(args.constants.read_text())
    items = [
        case_dir
        for dataset in ("imagecas", "whs3d", "totalseg", "zenodo_hd")
        if (args.masks / dataset).is_dir()
        for case_dir in sorted((args.masks / dataset).iterdir())
        if case_dir.is_dir() and (case_dir / masks.METADATA_FILE).is_file()
    ]
    items = _select(items, args.cases, _points_case_name)
    work = partial(points.process_case, output_root=args.output, constants=constants, constants_file=args.constants)
    done = partial(_points_exist, root=args.output)
    run = partial(_guarded, work=work, name=_points_case_name, done=done)
    return _run_and_record(run, items, args.workers, args.checks / "points.jsonl")


# ---- running cases


def _guarded(
    item: Any,
    *,
    work: Callable[[Any], dict],
    name: Callable[[Any], str],
    done: Callable[[Any], bool] | None = None,
    extra: dict | None = None,
) -> dict:
    """``work(item)`` as a row of the check file; an exception becomes a row with status "error"."""
    if done is not None and done(item):
        return {"case": name(item), "status": "skip_existing"}
    start = time.time()
    try:
        row = work(item)
        row["status"] = "ok"
    except Exception as error:  # recorded per case; the run goes on
        row = {"case": name(item), "status": "error", "error": repr(error), "traceback": traceback.format_exc()}
    row["seconds"] = round(time.time() - start, 2)
    row.update(extra or {})
    return row


def _for_each(function: Callable[[Any], dict], items: Iterable[Any], workers: int) -> Iterator[dict]:
    """``function`` over the items, in ``workers`` processes; rows come as the cases finish."""
    items = list(items)
    if int(workers) <= 1:
        yield from map(function, items)
        return
    with Pool(int(workers)) as pool:
        yield from pool.imap_unordered(function, items)


def _run_and_record(function: Callable[[Any], dict], items: list, workers: int, checks: Path) -> int:
    counts = {"ok": 0, "error": 0, "skip_existing": 0}
    checks.parent.mkdir(parents=True, exist_ok=True)
    with open(checks, "a", encoding="utf-8") as lines:
        for row in _for_each(function, items, workers):
            lines.write(json.dumps(io.to_json(row)) + "\n")
            lines.flush()
            counts[row["status"]] += 1
            print(f"{row['case']} {row['status']} {row.get('seconds', '')}", flush=True)
    print(f"done: {counts}; check file {checks}", flush=True)
    return 0 if counts["error"] == 0 else 2


def _append_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as lines:
        for row in rows:
            lines.write(json.dumps(io.to_json(row)) + "\n")


def _select(items: list, cases: str, name: Callable[[Any], str]) -> list:
    """The items whose case id is in the comma-separated ``cases``; all items when it is empty."""
    wanted = {case.strip() for case in cases.split(",") if case.strip()}
    if not wanted:
        return items
    selected = [item for item in items if name(item) in wanted]
    unknown = wanted - {name(item) for item in selected}
    if unknown:
        raise SystemExit(f"unknown cases: {sorted(unknown)}")
    return selected


# Module-level adapters, so that the worker processes can unpickle them.


def _orient_whs3d(item: tuple[str, Path], input_dir: Path, output_dir: Path) -> dict:
    return whs3d.orient_case(*item, input_dir, output_dir)


def _whs3d_case_id(item: tuple[str, Path]) -> str:
    return whs3d.case_id(*item)


def _whs3d_masks(item: tuple[str, Path], output_root: Path) -> dict:
    return whs3d.process(*item, output_root=output_root)


def _masks_exist(item: Any, root: Path, name: Callable[[Any], str]) -> bool:
    return (root / name(item) / masks.METADATA_FILE).is_file()


def _totalseg_masks_exist(
    item: Any, root: Path, silver_input: Path, silver_output: Path, name: Callable[[Any], str]
) -> bool:
    case = name(item)
    if not _masks_exist(item, root, name):
        return False
    source = Path(silver_input) / case / "segmentations"
    if not source.is_dir() or any(not (source / filename).is_file() for filename in totalseg.SILVER_FILES.values()):
        return True
    provenance = Path(silver_output) / case / "provenance.json"
    if not provenance.is_file():
        return False
    try:
        written = json.loads(provenance.read_text(encoding="utf-8"))["stats"]["written"]
    except (OSError, KeyError, TypeError, ValueError):
        return False
    valid_slots = set(totalseg.SILVER_FILES)
    if (
        not isinstance(written, list)
        or any(type(slot) is not int or slot not in valid_slots for slot in written)
        or len(written) != len(set(written))
    ):
        return False
    return all((provenance.parent / masks.mask_file(slot)).is_file() for slot in written)


def _parents_case_id(item: tuple[str, Path]) -> str:
    return item[1].name


def _points_case_name(case_dir: Path) -> str:
    return f"{case_dir.parent.name}__{case_dir.name}"


def _points_exist(case_dir: Path, root: Path) -> bool:
    return (root / _points_case_name(case_dir) / masks.METADATA_FILE).is_file()


def _add_parents(item: tuple[str, Path], radius_mm: float) -> dict:
    dataset, case_dir = item
    return parents.add_parents(case_dir, dataset, radius_mm)


if __name__ == "__main__":
    sys.exit(main())
