"""Scores of the test predictions of one trained variant and seed: every sample of every request against its label.

    python -m experiments.simulated_fragments.score --predictions <workdir>/predictions/gestaltheart/seed42 \\
        --masks <masks> --out <workdir>/scores/gestaltheart/seed42 [--samples 0 1 2 3 4] [--cases <case> ...] \\
        [--workers 8] [--reconstruction]

Reads ``<predictions>/k<k>/<case>/predictions.npz`` (``predict.py``; by default every ``k<k>`` there) and the labels
``<masks>/imagecas/<case>/class_NN.nii.gz`` (``metrics.read_labels``).  Writes ``<out>/<case>.json``:

    samples           the sample indices k, in order
    rows              per sample, per request (the order of ``protocol/requests_test.jsonl``): its ``request_id`` and
                      the measures of ``metrics.mask_metrics``
    single_component  per request, whether each sample is a single component (None for the structures not scored)
    diversity         per request, the mean 1 - IoU of the pairs of its samples; None with one sample

With ``--reconstruction`` the predictions are the tokenizer's reconstruction of the test labels (``decode.py
--reconstruct``) and their requests those of ``structures.reconstruction_requests``; the file also says whether each
label is a single component (``label_single_component``, None for the structures not scored), the reference of 1-CC.

A case whose file exists with the same samples is skipped; with other samples it is scored again.  One case takes
about 5 minutes per sample on one core (mostly the two centroids on the full grid), so spread the cases over
``--workers`` processes.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from experiments.completion.scores import pairwise_diversity
from experiments.simulated_fragments import decode, metrics
from experiments.simulated_fragments.structures import GRID_SIZE, read_requests, reconstruction_requests


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", required=True, type=Path, help="the k<k>/ directories of a variant and seed")
    parser.add_argument("--masks", required=True, type=Path, help="the labels: <masks>/imagecas/<case>/class_NN.nii.gz")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--samples", type=int, nargs="*", default=None, help="default: every k<k> directory")
    parser.add_argument("--cases", nargs="*", default=None, help="default: every test case")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--reconstruction", action="store_true", help="the reconstruction of the test labels")
    return parser.parse_args(argv)


def read_predictions(path: Path, rows: list[dict]) -> np.ndarray:
    """The packed masks of the requests of a case, checked against the protocol."""
    with np.load(path, allow_pickle=False) as archive:
        if archive["request_ids"].tolist() != [row["request_id"] for row in rows]:
            raise ValueError(f"{path}: the requests are not those of the protocol, in its order")
        if archive["target_ids"].tolist() != [row["target_id"] for row in rows]:
            raise ValueError(f"{path}: the targets are not those of the protocol")
        if archive["shape"].tolist() != [GRID_SIZE] * 3 or str(archive["bitorder"]) != decode.BITORDER:
            raise ValueError(f"{path}: not a {GRID_SIZE}^3 grid packed in {decode.BITORDER} bit order")
        packed = archive["masks_packed"]
    if packed.shape != (len(rows), decode.VOXELS // 8) or packed.dtype != np.uint8:
        raise ValueError(f"{path}: masks_packed {packed.dtype} {packed.shape}")
    return packed


def score_case(
    case: str, predictions: Path, samples: list[int], masks: Path, reconstruction: bool = False
) -> dict[str, Any]:
    rows = reconstruction_requests(case) if reconstruction else read_requests("test")[case]
    packed = [read_predictions(predictions / f"k{k}" / case / "predictions.npz", rows) for k in samples]
    labels, voxel_mm = metrics.read_labels(masks, case)
    scored = {str(k): [] for k in samples}
    flags, diversity = [], []
    for index, row in enumerate(rows):
        masks_of_request = [decode.unpack(sample[index]) for sample in packed]
        for k, mask in zip(samples, masks_of_request, strict=True):
            measures = metrics.mask_metrics(labels[row["target_id"]], mask, voxel_mm)
            scored[str(k)].append({"request_id": row["request_id"], **measures})
        scorable = row["target_id"] not in metrics.NOT_SINGLE_COMPONENT
        flags.append([metrics.single_component(mask) for mask in masks_of_request] if scorable else None)
        diversity.append(pairwise_diversity(masks_of_request))
    result = {
        "case_id": case,
        "voxel_mm": voxel_mm,
        "samples": samples,
        "rows": scored,
        "single_component": flags,
        "diversity": diversity if len(samples) > 1 else None,
    }
    if reconstruction:
        result["label_single_component"] = [
            None
            if row["target_id"] in metrics.NOT_SINGLE_COMPONENT
            else metrics.single_component(labels[row["target_id"]])
            for row in rows
        ]
    return result


def score_and_write(
    case: str, predictions: Path, samples: list[int], masks: Path, out: Path, reconstruction: bool = False
) -> str:
    destination = out / f"{case}.json"
    if destination.exists() and json.loads(destination.read_text())["samples"] == samples:
        return case
    result = score_case(case, predictions, samples, masks, reconstruction)
    temporary = destination.with_name(f"{destination.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(result, allow_nan=False) + "\n")
    temporary.replace(destination)
    return case


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    samples = args.samples
    if samples is None:
        samples = sorted(int(path.name[1:]) for path in args.predictions.glob("k*") if path.name[1:].isdigit())
    if not samples or len(set(samples)) != len(samples):
        raise ValueError(f"no samples, or repeated ones, under {args.predictions}: {samples}")
    by_case = read_requests("test")
    cases = args.cases or sorted(by_case)
    unknown = sorted(set(cases) - set(by_case))
    if unknown:
        raise ValueError(f"not test cases: {unknown}")
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(case, args.predictions, samples, args.masks, args.out, args.reconstruction) for case in cases]
    if args.workers <= 1:
        for job in jobs:
            print(score_and_write(*job), flush=True)
        return
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        for case in pool.map(score_and_write, *zip(*jobs, strict=True)):
            print(case, flush=True)


if __name__ == "__main__":
    main()
