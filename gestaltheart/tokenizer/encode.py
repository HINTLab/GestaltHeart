r"""Write the latents of every case: the frozen tokenizer encodes each case once, and the generative model reads them.

    python -m gestaltheart.tokenizer.encode latents --tokenizer <checkpoint> --points <point data> \
        --output <new directory> [--splits train val test] [--surface-count 16384]
    python -m gestaltheart.tokenizer.encode view --latents <directory> --output <new directory> \
        --exclude '{"imagecas": [14], "whs3d": [14, 15]}'

``latents`` writes ``<output>/<split>/<case>/class_<NN>.npy`` (``[96, 96]`` float16, one file per annotated slot; a
slot without a label gets no file), a copy of the split file and ``manifest.json``.  ``latent_std`` in the manifest is
the standard deviation of the training latents, ``sigma_data`` of the generative model.  The training cases draw
their surface points without a seed (``gestaltheart.tokenizer.data``), so their latents differ between two runs;
the validation and test latents do not.

``view`` derives the latents of the variant without derived parents from a full set, by hard links: the same files
minus the excluded (dataset, slot) pairs, and the statistics of the remaining training latents.  Encoding again
would change every training latent.

The manifest keeps the keys and values of the reference code, which wrote the latents of the paper.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gestaltheart.tokenizer.data import PointDataset, dataset_index
from gestaltheart.tokenizer.weights import load_tokenizer

SPLITS = ("train", "val", "test")
SEED = 42  # seeds the surface points of the validation and test cases


class Moments:
    """Count, mean and standard deviation of every value passed to ``update``, summed in float64."""

    def __init__(self) -> None:
        self.count, self.total, self.total_sq = 0, 0.0, 0.0

    def update(self, values: np.ndarray) -> None:
        flat = np.asarray(values, dtype=np.float64).ravel()
        self.count += int(flat.size)
        self.total += float(flat.sum())
        self.total_sq += float(np.square(flat).sum())

    def summary(self) -> dict[str, float]:
        if self.count == 0:
            raise RuntimeError("no latent was written: there is no statistic to report")
        mean = self.total / self.count
        variance = max(self.total_sq / self.count - mean * mean, 0.0)
        return {"count": float(self.count), "mean": mean, "std": float(variance**0.5)}


class LatentStatistics:
    """The statistics of the manifest: over all latents, per slot (``"<slot>"``), per slot and dataset index
    (``"<slot>|<dataset>"``)."""

    def __init__(self) -> None:
        self.all = Moments()
        self.per_slot: dict[str, Moments] = {}
        self.per_slot_dataset: dict[str, Moments] = {}

    def update(self, slot: int, dataset: int, array: np.ndarray) -> None:
        self.all.update(array)
        self.per_slot.setdefault(str(slot), Moments()).update(array)
        self.per_slot_dataset.setdefault(f"{slot}|{dataset}", Moments()).update(array)

    def manifest_entries(self) -> dict[str, Any]:
        scale = self.all.summary()
        per_slot = {key: book.summary() for key, book in sorted(self.per_slot.items())}
        per_slot_dataset = {key: book.summary() for key, book in sorted(self.per_slot_dataset.items())}
        return {
            "latent_std": scale["std"],
            "latent_mean": scale["mean"],
            "latent_value_count": scale["count"],
            "latent_stats_per_class": per_slot,
            "latent_stats_per_class_source": per_slot_dataset,
            "latent_scale_spread": scale_spread(per_slot, per_slot_dataset),
        }


def scale_spread(per_slot: Mapping[str, dict], per_slot_dataset: Mapping[str, dict]) -> dict[str, Any]:
    """Whether one ``sigma_data`` suits every slot, and whether a slot lands in the same place from every dataset.

    ``class_std_ratio``: largest over smallest standard deviation of a slot.  ``xsrc_mean_gap_over_std``, per slot
    annotated in two datasets or more: the largest difference of the means of two datasets over their pooled
    standard deviation.
    """
    stds = {key: value["std"] for key, value in per_slot.items() if value["count"] > 0}
    report: dict[str, Any] = {}
    if stds:
        low, high = min(stds.values()), max(stds.values())
        report.update(
            class_std_min=low, class_std_max=high, class_std_ratio=float(high / low) if low > 0 else float("inf")
        )
    by_slot: dict[str, dict[str, dict]] = {}
    for key, value in per_slot_dataset.items():
        slot, _, dataset = key.partition("|")
        by_slot.setdefault(slot, {})[dataset] = value
    gaps: dict[str, float] = {}
    for slot, datasets in by_slot.items():
        if len(datasets) < 2:
            continue
        worst, names = 0.0, sorted(datasets)
        for i, first in enumerate(names):
            for second in names[i + 1 :]:
                a, b = datasets[first], datasets[second]
                pooled = ((a["std"] ** 2 + b["std"] ** 2) / 2.0) ** 0.5
                if pooled > 0:
                    worst = max(worst, abs(a["mean"] - b["mean"]) / pooled)
        gaps[slot] = float(worst)
    report["xsrc_mean_gap_over_std"] = gaps
    report["xsrc_comparable_classes"] = sorted(gaps)
    return report


@torch.no_grad()
def encode_split(tokenizer, dataset: PointDataset, output: Path, statistics: LatentStatistics | None) -> dict[str, Any]:
    """Encode every case of a dataset split and write one file per present slot; return the counts."""
    device = next(tokenizer.parameters()).device
    parts, per_dataset = 0, {}
    for index in range(len(dataset)):
        item = dataset[index]
        case_name = item["case_name"]
        latents = tokenizer.encode(item["points"][None].to(device))[0].detach().float().cpu().numpy()
        case = output / dataset.split / case_name
        case.mkdir(parents=True, exist_ok=True)
        source = dataset_index(case_name)
        for position, slot in enumerate(tokenizer.slot_ids):
            if not bool(item["present"][position]):
                continue  # not annotated: no file
            array = np.asarray(latents[position], dtype=np.float16)
            if not np.isfinite(array).all():
                raise RuntimeError(f"{case_name} slot {slot}: the latent is not finite")
            np.save(case / f"class_{slot:02d}.npy", array, allow_pickle=False)
            if statistics is not None:
                statistics.update(slot, source, array)
            parts += 1
        per_dataset[str(source)] = per_dataset.get(str(source), 0) + 1
    return {"cases": len(dataset), "parts": parts, "per_source": per_dataset}


def encode_latents(
    checkpoint: Path,
    points: Path,
    output: Path,
    *,
    splits: Sequence[str] = SPLITS,
    split_file: Path | None = None,
    surface_count: int = 16384,
    device: str = "cuda",
) -> dict[str, Any]:
    """Write the latents of ``splits`` and the manifest; the statistics come from the training split."""
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise SystemExit(f"{output} is not empty")
    split_file = Path(split_file or Path(points) / "split_v1.json")
    tokenizer, info = load_tokenizer(checkpoint, device=device, sha256=True)
    statistics = LatentStatistics()
    counts = {}
    for split in splits:
        dataset = PointDataset(
            points,
            split=split,
            split_file=split_file,
            slot_ids=tokenizer.slot_ids,
            surface_count=surface_count,
            query_count=3,  # the queries are not used; drawing them keeps the points of the reference
            seed=SEED,
        )
        counts[split] = encode_split(tokenizer, dataset, output, statistics if split == "train" else None)
    shutil.copy2(split_file, output / split_file.name)
    manifest = _manifest(tokenizer, info, statistics, counts, split_file, surface_count)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def _manifest(tokenizer, info, statistics, counts, split_file, surface_count) -> dict[str, Any]:
    cross_structure = tokenizer.processor_depth > 0
    return {
        "cache_schema_version": 1,
        "stage1_checkpoint": info["checkpoint"],
        "stage1_checkpoint_sha256": info.get("sha256"),
        "stage1_source_sha256": info.get("source_sha256"),
        "stage1_epoch": info.get("epoch"),
        "stage1_global_step": info.get("global_step"),
        "tokenizer_config": info["recorded_config"],
        "class_ids": list(tokenizer.slot_ids),
        "tokens_per_part": tokenizer.codec_tokens,
        "channels": tokenizer.codec_dim,
        "stage2_source": "latent_cache_post_hpt" if cross_structure else "latent_cache_per_part",
        "processor_depth": tokenizer.processor_depth,
        "cross_class_mixing": cross_structure,
        **statistics.manifest_entries(),
        "storage_dtype": "float16",
        "split_case_counts": {split: value["cases"] for split, value in counts.items()},
        "split_part_counts": {split: value["parts"] for split, value in counts.items()},
        "split_source_counts": {split: value["per_source"] for split, value in counts.items()},
        "partial_cache": False,
        "split_val_ratio": None,
        "split_seed": None,
        "split_file": str(split_file),
        "stats_splits": ["train"],
        "exclude_source_class_ids": None,
        "points_per_part": int(surface_count),
        "augment": False,
        # The reference could require a reconstruction check before encoding; the paper encoded without it.
        "gate_result": None,
        "gate_result_sha256": None,
        "gate_passed": None,
        "baked_ungated": True,
    }


def _excluded(case_name: str, slot: int, exclude: Mapping[str, Sequence[int]]) -> bool:
    return int(slot) in {int(value) for value in exclude.get(case_name.split("__", 1)[0], ())}


STATISTIC_KEYS = (
    "latent_std",
    "latent_mean",
    "latent_value_count",
    "latent_stats_per_class",
    "latent_stats_per_class_source",
    "latent_scale_spread",
)


def train_statistics(root: Path, cases: Sequence[str], slot_ids: Sequence[int], exclude) -> dict[str, Any]:
    """The statistics of the manifest over the training latents under ``root``, in the order of encoding."""
    statistics = LatentStatistics()
    for case_name in cases:
        for slot in slot_ids:
            path = root / "train" / case_name / f"class_{slot:02d}.npy"
            if _excluded(case_name, slot, exclude) or not path.is_file():
                continue
            statistics.update(slot, dataset_index(case_name), np.load(path, allow_pickle=False))
    return statistics.manifest_entries()


def largest_difference(a, b) -> float:
    """The largest numeric difference between two JSON values of the same structure; inf if the structure differs."""
    if isinstance(a, dict) and isinstance(b, dict):
        return float("inf") if set(a) != set(b) else max((largest_difference(a[k], b[k]) for k in a), default=0.0)
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return float("inf")
        return max((largest_difference(x, y) for x, y in zip(a, b, strict=True)), default=0.0)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    return 0.0 if a == b else float("inf")


def derive_view(source: Path, output: Path, exclude: Mapping[str, Sequence[int]]) -> dict[str, Any]:
    """Hard-link the latents of ``source`` without the excluded (dataset, slot) pairs; write the manifest."""
    source, output = Path(source).resolve(), Path(output).resolve()
    exclude = {str(key): [int(v) for v in values] for key, values in exclude.items()}
    if output.exists():
        raise SystemExit(f"{output} exists")
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("exclude_source_class_ids"):
        raise SystemExit(f"{source} already excludes {manifest['exclude_source_class_ids']}; start from a full set")
    split_path = source / Path(manifest["split_file"]).name
    split = json.loads(split_path.read_text(encoding="utf-8"))
    slot_ids = [int(slot) for slot in manifest["class_ids"]]
    for name in SPLITS:
        if sorted(os.listdir(source / name)) != sorted(split[name]):
            raise SystemExit(f"{source / name} does not hold exactly the {name} cases of {split_path}")
    # The recomputation must give the statistics of the source before it is trusted for the view.
    check = train_statistics(source, split["train"], slot_ids, {})
    if max(largest_difference(check[key], manifest[key]) for key in STATISTIC_KEYS) > 1e-12:
        raise SystemExit("the statistics recomputed on the source differ from its manifest; nothing written")
    output.mkdir(parents=True)
    parts = {}
    for name in SPLITS:
        kept = 0
        for case_name in split[name]:
            (output / name / case_name).mkdir(parents=True)
            for file_name in sorted(os.listdir(source / name / case_name)):
                if not _excluded(case_name, int(file_name[len("class_") : len("class_") + 2]), exclude):
                    os.link(source / name / case_name / file_name, output / name / case_name / file_name)
                    kept += 1
        parts[name] = kept
    shutil.copy2(split_path, output / split_path.name)
    view = {**manifest, **train_statistics(output, split["train"], slot_ids, exclude)}
    view["exclude_source_class_ids"] = exclude
    view["split_part_counts"] = parts
    view["derived_from"] = {
        "cache": str(source),
        "method": "hard links to the part files of the cache above, minus the excluded (source, class) parts; "
        "statistics recomputed on train in the order of encoding",
        "script": "gestaltheart/tokenizer/encode.py",
        "source_latent_std": manifest["latent_std"],
        "created": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }
    (output / "manifest.json").write_text(json.dumps(view, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return view


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    latents = commands.add_parser("latents", help="encode every case")
    latents.add_argument("--tokenizer", required=True, type=Path, help="checkpoint or exported weights")
    latents.add_argument("--points", required=True, type=Path, help="the point data")
    latents.add_argument("--output", required=True, type=Path, help="a new directory")
    latents.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    latents.add_argument("--split-file", type=Path, default=None, help="default: split_v1.json of the point data")
    latents.add_argument("--surface-count", type=int, default=16384, help="surface points per slot")
    latents.add_argument("--device", default="cuda")
    view = commands.add_parser("view", help="the same latents without some slots")
    view.add_argument("--latents", required=True, type=Path)
    view.add_argument("--output", required=True, type=Path)
    view.add_argument("--exclude", required=True, help='per dataset, the slots to leave out, e.g. {"imagecas": [14]}')
    args = parser.parse_args(argv)
    if args.command == "latents":
        manifest = encode_latents(
            args.tokenizer,
            args.points,
            args.output,
            splits=args.splits,
            split_file=args.split_file,
            surface_count=args.surface_count,
            device=args.device,
        )
    else:
        manifest = derive_view(args.latents, args.output, json.loads(args.exclude))
    print(json.dumps({key: manifest[key] for key in ("latent_std", "split_case_counts", "split_part_counts")}))


if __name__ == "__main__":
    main()
