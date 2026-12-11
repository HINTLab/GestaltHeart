r"""The six chambers completed on TotalSeg, scored against the silver chamber labels (Table 3, TotalSeg silver column).

TotalSeg never annotates the six chambers RA 3, RV 4, PA 5, LA 7, LV 9 and Myo 10.  The TotalSegmentator v1 labels
of the same scans, resampled to the common frame of each TotalSeg case (``<silver>/<case>/class_XX.nii.gz``), are a
reference after a quality check, not ground truth, and never used for training.

    python -m experiments.completion.silver <command> [arguments]

  qc      CPU  per (case, chamber): the union of the six silver chambers lies >= 0.70 inside the heart label (14) of
               the case and no silver chamber overlaps its PV, LAA or aorta label by more than 0.15 (case level); the
               chamber is not empty and its share of the six-chamber volume lies inside the [p1, p99] range of the
               same share on the ImageCAS and WHS3D validation cases.
  sample  GPU  the whole-heart completion of ``never_annotated`` (every missing structure in one sample, sample k
               from ``request_generator(case, first target position, 42, k)``; K = 1 for a regression model), the
               six chambers decoded one at a time on the 256^3 grid and scored: ``raw``, IoU as generated;
               ``scale_shift``, the generated union of RA, RV, LA, LV and Myo scaled to the volume of the heart label
               and moved onto its centroid (trilinear, >= 0.5).  The six chamber latents are saved (float16,
               ``latents/<case>.npz``, keys ``c<structure>_s<k>``).
  table   CPU  per run and variant, the mean over the six chambers of the mean IoU over the pairs that pass the
               quality check (the IoU of a pair is its Mean@K), per chamber, with a case bootstrap (5,000 draws,
               seed 42), and paired differences of runs (``--pairs A:B``); ``--exclude_cases`` drops cases.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import torch
from scipy.ndimage import affine_transform

from experiments.completion.holdout import GROUPS, now
from experiments.completion.requests import case_latents, decode, read_case, split_cases
from experiments.completion.rule_tables import load_exclude
from experiments.completion.scores import iou
from gestaltheart.evaluation.references import mask_directory
from gestaltheart.generative.completion import SEED, complete, missing_structures
from gestaltheart.generative.sampler import request_generator
from gestaltheart.generative.weights import load_generative
from gestaltheart.tokenizer.weights import load_tokenizer

SIX = GROUPS["chambers"][1]  # the six chambers: RA, RV, PA, LA, LV, Myo
UNION_WITHOUT_PA = (3, 4, 7, 9, 10)  # the scale of scale_shift is set on the chambers without the PA
VESSELS = {"PV": 6, "LAA": 8, "Aorta": 15}
CONTAINED_MIN = 0.70
OVERLAP_MAX = 0.15
CROP_MARGIN = 4
DRAWS = 5000
SEED_POLICY = (
    "complete_missing: paired_generator(case, first target slot, 42, k), all missing classes in one simultaneous "
    "sample (policy condition)"
)
VARIANTS = {
    "raw": "as generated",
    "scale_shift": "generated {3,4,7,9,10} union scaled to the Heart14 label volume and moved onto its centroid, "
    "trilinear >= 0.5",
}


def load_bool(path: Path) -> np.ndarray:
    return np.asanyarray(nib.load(str(path)).dataobj) > 0


def totalseg_cases(split_file: Path, split: str) -> list[str]:
    return sorted(name for name in split_cases(split_file, split) if name.startswith("totalseg__"))


def silver_masks(silver: Path, case: str) -> dict[int, np.ndarray]:
    """The silver chambers of a TotalSeg case that exist."""
    directory = Path(silver) / case.split("__", 1)[1]
    return {
        s: load_bool(directory / f"class_{s:02d}.nii.gz")
        for s in SIX
        if (directory / f"class_{s:02d}.nii.gz").is_file()
    }


def transform_mask(mask: np.ndarray, *, s: float, c_src, c_dst) -> np.ndarray:
    """Similarity resampling: output voxel o reads input (o - c_dst) / s + c_src, trilinear, >= 0.5.

    Only a crop that holds the mask and its image (plus ``CROP_MARGIN`` voxels) is resampled.
    """
    mask = np.asarray(mask, dtype=bool)
    shape = np.asarray(mask.shape, dtype=np.int64)
    if not mask.any() or not np.isfinite(s) or s <= 0:
        return np.zeros(mask.shape, dtype=bool)
    c_src, c_dst = np.asarray(c_src, dtype=np.float64), np.asarray(c_dst, dtype=np.float64)
    index = np.argwhere(mask)
    image = s * (index.astype(np.float64) - c_src) + c_dst
    low = np.minimum(index.min(axis=0), np.floor(image.min(axis=0)).astype(np.int64)) - CROP_MARGIN
    high = np.maximum(index.max(axis=0) + 1, np.ceil(image.max(axis=0)).astype(np.int64) + 1) + CROP_MARGIN
    low, high = np.maximum(low, 0), np.minimum(high, shape)
    full = np.zeros(mask.shape, dtype=bool)
    if np.any(high <= low):
        return full
    crop = tuple(slice(int(low[i]), int(high[i])) for i in range(3))
    offset = (c_src - low) - (c_dst - low) / s
    moved = affine_transform(
        mask[crop].astype(np.float32), matrix=np.eye(3) / s, offset=offset, order=1, mode="constant", cval=0.0,
        prefilter=False,
    )  # fmt: skip
    full[crop] = moved >= 0.5
    return full


def score_chambers(masks: dict, chambers: Sequence[int], silver: dict, heart: np.ndarray, per_class: dict, extra: dict):
    """Append the scores of one sample: raw, and scale_shift (the union without the PA moved onto the heart label)."""
    shape = heart.shape
    heart_voxels, heart_centre = int(heart.sum()), np.argwhere(heart).mean(axis=0)
    union = np.zeros(shape, dtype=bool)
    for slot in UNION_WITHOUT_PA:
        if slot in masks:
            union |= masks[slot]
    union_voxels = int(union.sum())
    s = (heart_voxels / union_voxels) ** (1.0 / 3.0) if union_voxels and heart_voxels else None
    centre = np.argwhere(union).mean(axis=0) if union_voxels else None
    aligned_union = np.zeros(shape, dtype=bool)
    for slot in chambers:
        mask = masks.get(slot, np.zeros(shape, dtype=bool))
        entry = per_class[str(slot)]
        entry["pred_voxels"].append(int(mask.sum()))
        entry["iou_raw"].append(iou(mask, silver[slot]) if slot in silver else None)
        if s is None:
            entry["iou_scale_shift"].append(None)
            continue
        aligned = transform_mask(mask, s=s, c_src=centre, c_dst=heart_centre)
        if slot in UNION_WITHOUT_PA:
            aligned_union |= aligned
        entry["iou_scale_shift"].append(iou(aligned, silver[slot]) if slot in silver else None)
    extra["s_heart"].append(s)
    extra["com_delta_vox"].append(None if centre is None else float(np.linalg.norm(heart_centre - centre)))
    extra["heart_union_iou_raw"].append(iou(union, heart))
    extra["heart_union_iou_scale_shift"].append(iou(aligned_union, heart) if s is not None else None)


def empty_scores(chambers: Sequence[int], silver: dict) -> tuple[dict, dict]:
    per_class = {
        str(s): {"silver_voxels": int(silver[s].sum()) if s in silver else 0, "pred_voxels": [], "iou_raw": []}
        for s in chambers
    }
    for entry in per_class.values():
        entry["iou_scale_shift"] = []
    extra = {"s_heart": [], "com_delta_vox": [], "heart_union_iou_raw": [], "heart_union_iou_scale_shift": []}
    return per_class, extra


# ------------------------------------------------------------------------------------------------------------- qc
def share_bounds(args) -> tuple[dict[int, list[float]], int]:
    """[p1, p99] of the share of each chamber in the six-chamber volume, on the ImageCAS and WHS3D validation cases
    with all six labelled."""
    reference = sorted(c for c in split_cases(args.split_file, "val") if c.startswith(("imagecas__", "whs3d__")))
    shares: dict[int, list[float]] = {s: [] for s in SIX}
    for case in reference:
        directory = mask_directory(args.masks, case)
        volumes = {}
        for slot in SIX:
            path = directory / f"class_{slot:02d}.nii.gz"
            if not path.is_file():
                break
            volumes[slot] = int(load_bool(path).sum())
        if len(volumes) != len(SIX) or sum(volumes.values()) <= 0:
            continue
        total = float(sum(volumes.values()))
        for slot, volume in volumes.items():
            if volume > 0:
                shares[slot].append(volume / total)
    return {s: [float(np.percentile(v, 1)), float(np.percentile(v, 99))] for s, v in shares.items()}, len(reference)


def qc_row(args, case: str, split: str, bounds: dict) -> dict[str, Any]:
    directory = mask_directory(args.masks, case)
    heart_path = directory / "class_14.nii.gz"
    silver = silver_masks(args.silver, case)
    row: dict[str, Any] = {"case_id": case, "split": split, "silver_classes": sorted(silver)}
    if not silver or not heart_path.is_file():
        row.update(case_geo_ok=False, reason="no silver" if not silver else "no Heart14 label")
        row["per_class"] = {str(s): {"pass": False} for s in SIX}
        return row
    heart = load_bool(heart_path)
    union = np.zeros_like(heart)
    for mask in silver.values():
        union |= mask
    union_voxels = int(union.sum())
    contained = float(np.count_nonzero(union & heart) / union_voxels) if union_voxels else 0.0
    overlap, flags = {}, []
    for name, slot in VESSELS.items():
        path = directory / f"class_{slot:02d}.nii.gz"
        if not path.is_file():
            continue
        vessel = load_bool(path)
        for chamber, mask in silver.items():
            voxels = int(mask.sum())
            share = float(np.count_nonzero(mask & vessel) / voxels) if voxels else 0.0
            overlap[f"{chamber}_{name}"] = share
            if share > OVERLAP_MAX:
                flags.append(f"{chamber}_{name}")
    geometry_ok = contained >= CONTAINED_MIN and not flags
    total = float(sum(int(mask.sum()) for mask in silver.values()))
    per_class = {}
    for slot in SIX:
        voxels = 0 if slot not in silver else int(silver[slot].sum())
        share = voxels / total if total else None
        volume_ok = share is not None and voxels > 0 and bounds[slot][0] <= share <= bounds[slot][1]
        per_class[str(slot)] = {
            "silver_voxels": voxels,
            "empty": voxels == 0,
            "share": share,
            "vol_ok": bool(volume_ok),
            "pass": bool(geometry_ok and voxels > 0 and volume_ok),
        }
    row.update(contained=contained, overlap=overlap, overlap_flags=flags, case_geo_ok=bool(geometry_ok))
    row["per_class"] = per_class
    return row


def qc(args: argparse.Namespace) -> None:
    """``qc``: the quality check of the silver labels of the validation and test cases."""
    bounds, n_reference = share_bounds(args)
    rows = [
        qc_row(args, case, split, bounds)
        for split in ("val", "test")
        for case in totalseg_cases(args.split_file, split)
    ]
    passing = {
        split: {str(s): sum(1 for r in rows if r["split"] == split and r["per_class"][str(s)]["pass"]) for s in SIX}
        for split in ("val", "test")
    }
    content = {
        "schema_version": "ts_silver_mm_qc_v2",
        "created_at": now(),
        "silver_root": str(args.silver),
        "rules": {
            "contained_min": CONTAINED_MIN,
            "overlap_max": OVERLAP_MAX,
            "vessels": VESSELS,
            "share_reference": "IC + WHS val, all six chambers labelled, [p1, p99]",
        },
        "share_bounds": {str(s): b for s, b in bounds.items()},
        "n_reference_cases": n_reference,
        "passing_pairs": passing,
        "rows": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(content, indent=1) + "\n")


# --------------------------------------------------------------------------------------------------------- sample
@torch.no_grad()
def sample(args: argparse.Namespace) -> None:
    """``sample``: the chambers of the whole-heart completions of one shard of the TotalSeg cases."""
    tokenizer, _ = load_tokenizer(args.tokenizer, device=args.device)
    device = next(tokenizer.parameters()).device
    model = load_generative(args.model, args.device)
    deterministic = bool(getattr(model, "regression", False))
    num_samples = 1 if deterministic else args.num_samples
    slot_ids = list(tokenizer.slot_ids)
    cases = totalseg_cases(args.split_file, args.split)[args.shard :: args.n_shards]
    (args.output / "latents").mkdir(parents=True, exist_ok=True)
    rows = []
    for name in cases:
        case = read_case(args.points, name)
        latents, present = case_latents(args.latents, args.split, name, tokenizer)
        targets = missing_structures(present, slot_ids)
        chambers = [s for s in SIX if slot_ids.index(s) in targets]
        silver = silver_masks(args.silver, name)
        heart = load_bool(mask_directory(args.masks, name) / "class_14.nii.gz")
        per_class, extra = empty_scores(chambers, silver)
        saved = {}
        condition = present.reshape(1, -1).to(device)
        target = torch.zeros_like(condition)
        target[0, targets] = True
        for k in range(num_samples):
            generator = request_generator(name, targets[0], SEED, k, device=device)
            completed = complete(model, latents.to(device), condition, target, generator)
            masks = {s: decode(tokenizer, completed, case, [s])[..., 0] for s in chambers}
            for s in chambers:
                saved[f"c{s:02d}_s{k}"] = completed[0, slot_ids.index(s)].float().cpu().numpy().astype(np.float16)
            score_chambers(masks, chambers, silver, heart, per_class, extra)
        np.savez_compressed(args.output / "latents" / f"{name}.npz", **saved)
        row = {"case_id": name, "n_samples": num_samples, "chambers_generated": chambers}
        row.update(target_class_ids=[slot_ids[i] for i in targets], per_class=per_class, **extra)
        rows.append(row)
        print(f"{name}: {num_samples} samples", flush=True)
    content = {
        "schema_version": "ts_silver_mm_score_v1",
        "created_at": now(),
        "stage2_checkpoint": str(args.model),
        "deterministic": deterministic,
        "num_samples": num_samples,
        "num_steps": 64,
        "latent_cache_root": str(args.latents),
        "stage1_checkpoint": str(args.tokenizer),
        "silver_root": str(args.silver),
        "seed_policy": SEED_POLICY,
        "variants": VARIANTS,
        "grid_stride": 1,
        "shard": args.shard,
        "n_shards": args.n_shards,
        "n_rows": len(rows),
        "rows": rows,
    }
    (args.output / f"shard_{args.shard:02d}.json").write_text(json.dumps(content) + "\n")


# ---------------------------------------------------------------------------------------------------------- table
def bootstrap_macro(table: dict[str, dict[int, float]], slots: Sequence[int], rng) -> list[float]:
    """Case bootstrap of the class-equal macro mean; ``table[case][slot]`` = the IoU of the pair."""
    cases = sorted(table)
    out = []
    for _ in range(DRAWS):
        pick = [cases[i] for i in rng.integers(0, len(cases), len(cases))]
        means = []
        for slot in slots:
            values = [table[c][slot] for c in pick if slot in table[c]]
            if values:
                means.append(float(np.mean(values)))
        out.append(float(np.mean(means)) if means else float("nan"))
    return out


def run_tables(args, rows: list[dict], passing: set) -> dict[str, dict[str, dict[int, float]]]:
    """variant -> case -> chamber -> Mean@K IoU of the pairs that pass the quality check."""
    tables = {}
    for variant in ("raw", "scale_shift"):
        found: dict[str, dict[int, float]] = {}
        for row in rows:
            for slot, entry in row["per_class"].items():
                values = [x for x in entry[f"iou_{variant}"] if x is not None]
                if (row["case_id"], int(slot)) in passing and values:
                    found.setdefault(row["case_id"], {})[int(slot)] = float(np.mean(values))
        tables[variant] = found
    return tables


def table(args: argparse.Namespace) -> None:
    """``table``: the silver table of runs (directories of ``--results``) and their paired differences."""
    quality = json.loads(Path(args.qc).read_text())
    passing = {
        (row["case_id"], int(slot))
        for row in quality["rows"]
        if row["split"] == args.split
        for slot, entry in row["per_class"].items()
        if entry.get("pass")
    }
    exclude = load_exclude(args.exclude_cases)
    after = sum(1 for case, _ in passing if case not in exclude)
    out = {"created_at": now(), "qc": str(args.qc), "split": args.split, f"n_qc_pairs_{args.split}": len(passing)}
    out["exclude_cases"] = {"file": args.exclude_cases, "n_ids": len(exclude), f"n_qc_pairs_{args.split}_after": after}
    out.update(runs={}, paired={})
    tables = {}
    for run in args.runs:
        rows = []
        for path in sorted((args.results / run).glob("shard_*.json")):
            rows += [r for r in json.loads(path.read_text())["rows"] if r["case_id"] not in exclude]
        for variant, found in run_tables(args, rows, passing).items():
            per_class = {}
            for s in SIX:
                values = [t[s] for t in found.values() if s in t]
                per_class[str(s)] = {"n": len(values), "mean": float(np.mean(values)) if values else None}
            means = [v["mean"] for v in per_class.values() if v["mean"] is not None]
            draws = bootstrap_macro(found, SIX, np.random.default_rng(SEED))
            out["runs"][f"{run}/{variant}"] = {
                "n_cases": len(rows),
                "n_pairs": sum(v["n"] for v in per_class.values()),
                "macro6": float(np.mean(means)) if means else None,
                "ci95": [float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))],
                "per_class": per_class,
            }
            tables[(run, variant)] = found
    for a, b in (pair.split(":") for pair in args.pairs or []):
        for variant in ("raw", "scale_shift"):
            difference = paired_difference(tables.get((a, variant)), tables.get((b, variant)))
            if difference is not None:
                out["paired"][f"{a}-{b}/{variant}"] = difference
    args.output.write_text(json.dumps(out, indent=1) + "\n")


def paired_difference(left: dict | None, right: dict | None) -> dict[str, Any] | None:
    """left - right over the cases and chambers that both have: macro difference and its case bootstrap."""
    if not left or not right:
        return None
    common = sorted(set(left) & set(right))
    difference = {c: {s: left[c][s] - right[c][s] for s in SIX if s in left[c] and s in right[c]} for c in common}
    difference = {c: d for c, d in difference.items() if d}
    point = float(
        np.mean(
            [
                np.mean([d[s] for d in difference.values() if s in d])
                for s in SIX
                if any(s in d for d in difference.values())
            ]
        )
    )
    draws = bootstrap_macro(difference, SIX, np.random.default_rng(SEED))
    return {
        "n_cases": len(difference),
        "delta_macro6": point,
        "ci95": [float(np.nanpercentile(draws, 2.5)), float(np.nanpercentile(draws, 97.5))],
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("qc", help="the quality check of the silver labels (CPU)")
    sampled = commands.add_parser("sample", help="complete and score one shard of the TotalSeg cases (GPU)")
    for command in (check, sampled):
        command.add_argument("--masks", required=True, type=Path)
        command.add_argument("--silver", required=True, type=Path, help="the silver chambers in the common frame")
        command.add_argument("--split_file", required=True, type=Path)
    check.add_argument("--output", required=True, type=Path)
    sampled.add_argument("--tokenizer", required=True, type=Path)
    sampled.add_argument("--model", required=True, type=Path)
    sampled.add_argument("--points", required=True, type=Path)
    sampled.add_argument("--latents", required=True, type=Path)
    sampled.add_argument("--split", choices=("val", "test"), default="val")
    sampled.add_argument("--shard", type=int, default=0)
    sampled.add_argument("--n_shards", type=int, default=1)
    sampled.add_argument("--num_samples", type=int, default=5)
    sampled.add_argument("--output", required=True, type=Path, help="directory of the run")
    sampled.add_argument("--device", default="cuda")
    summary = commands.add_parser("table", help="the table of runs (CPU)")
    summary.add_argument("--results", required=True, type=Path, help="the directory that holds the runs")
    summary.add_argument("--qc", required=True, type=Path)
    summary.add_argument("--runs", nargs="+", required=True)
    summary.add_argument("--pairs", nargs="*", default=None, help="A:B pairs of runs")
    summary.add_argument("--split", choices=("val", "test"), default="val")
    summary.add_argument("--exclude_cases", default=None, help="JSON list of cases to drop (the slab scans)")
    summary.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    {"qc": qc, "sample": sample, "table": table}[args.command](args)


if __name__ == "__main__":
    main()
