r"""The frame of a case estimated from its visible structures (Supp. D.4, D.5).  CPU.

Every case is normalized by its heart H: ``shifts`` = the centroid of H (voxels), ``scale_factor`` =
2 0.98 / (k V^(1/3)) with V the voxel count of H.  For ImageCAS, H is the union of RA, RV, PA, LA, LV and Myo, exactly
the structures that the holdout chambers withhold, so the frame of a holdout case carries their position and size.
Here a ridge map from the visible structures to the heart (centroid and log volume, in mm) sets the frame instead.

Features per visible structure: the centroid of its surface points relative to the mean of the visible centroids (mm,
3) and the log of their RMS radius (mm); a structure that a case lacks takes the training mean.  Targets: the heart
centroid relative to that anchor (mm, 3) and the log heart volume (mm^3).  Ridge on z-scored features, lambda in
10^-3 .. 10^4 by 5-fold cross-validation on the training cases of the fit.  Two fits: on the ImageCAS training cases
from PV, LAA, coronary arteries and aorta (the condition pool of the holdout chambers), or on the TotalSeg training
cases from PV, LAA and aorta (``--visible 6 8 15``), in the frame of their own heart label, so that no ImageCAS chamber
label enters the estimate.

    python -m experiments.visible_frame.frame --fit imagecas|totalseg [--visible 6 8 15] --points P \
        --split_file S --frame_root R [--workers 8]

writes ``<frame_root>/frames.json``: per ImageCAS validation case the true and the estimated ``shifts`` and
``scale_factor`` and the errors of the estimate.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable, Sequence
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np

from experiments.completion.holdout import GROUPS, condition_pool
from experiments.completion.requests import split_cases
from experiments.cooccurrence.design import now, write

LAMBDAS = tuple(10.0**e for e in range(-3, 5))
FOLDS = 5
HOLDOUT = GROUPS["chambers"]  # ("G6", the six chambers)
# How the map is described in frames.json, in the words of the files of the paper's runs.
DESCRIPTION = {
    "features": "per visible class: surface-point centroid relative to the mean visible centroid (mm, 3) + "
    "log RMS radius (mm); missing class -> train mean",
    "targets": "heart volume centroid relative to the anchor (mm, 3); log heart volume (mm^3)",
    "model": "ridge on z-scored features, lambda by 5-fold CV on the training cases of the fit",
}


def read_frames(frame_root: Path) -> dict[str, dict[str, Any]]:
    """The estimated frame of every ImageCAS validation case of a fit (``frames.json``)."""
    return json.loads((Path(frame_root) / "frames.json").read_text())["cases"]


def case_features(points: Path, case: str, visible: tuple[int, ...]) -> dict[str, Any]:
    """The frame of a case (checked against the normalization by the heart) and the features of its visible
    structures: centroid (mm) and RMS radius (mm) of the surface points; None for a structure it lacks."""
    meta = json.loads((Path(points) / case / "metadata.json").read_text())
    shifts, scale, voxel_mm = (
        np.asarray(meta["shifts"], dtype=np.float64),
        float(meta["scale_factor"]),
        float(meta["voxel_mm"]),
    )
    k, heart_voxels = float(meta["d5"]["k"]), float(meta["d5"]["heart_voxels"])
    if not math.isclose(scale, 2.0 * 0.98 / (k * heart_voxels ** (1.0 / 3.0)), rel_tol=1e-6):
        raise SystemExit(f"{case}: scale_factor does not follow the normalization by the heart")
    if not np.allclose(shifts, np.asarray(meta["d5"]["heart_centroid_vox"], dtype=np.float64)):
        raise SystemExit(f"{case}: shifts differ from the heart centroid")
    features: dict[int, list[float] | None] = {}
    for slot in visible:
        path = Path(points) / case / f"class_{slot}" / "surface_pts.npy"
        if not path.exists():
            features[slot] = None
            continue
        position = (np.load(path).astype(np.float64) / scale + shifts) * voxel_mm
        centre = position.mean(axis=0)
        features[slot] = [*centre.tolist(), float(np.sqrt(((position - centre) ** 2).sum(axis=1).mean()))]
    return {
        "case": case,
        "shifts": shifts.tolist(),
        "sf": scale,
        "t": voxel_mm,
        "k": k,
        "heart_voxels": heart_voxels,
        "heart_c_mm": (shifts * voxel_mm).tolist(),
        "heart_logv_mm3": math.log(heart_voxels * voxel_mm**3),
        "feats": features,
    }


def design(rows: list[dict], visible: tuple[int, ...], fill: np.ndarray | None):
    """``(features [n, 4 v], anchors [n, 3], lacking structures per case, fill)``: per case, the centroids relative to
    the mean visible centroid and the log RMS radii; a lacking structure takes ``fill`` (the training means)."""
    features, anchors, lacking = [], [], []
    for row in rows:
        centres = [np.asarray(row["feats"][s][:3]) for s in visible if row["feats"][s] is not None]
        if not centres:
            raise SystemExit(f"{row['case']}: no visible structure")
        anchor = np.mean(centres, axis=0)
        values, lacks = [], []
        for slot in visible:
            found = row["feats"][slot]
            if found is None:
                lacks.append(slot)
                values.extend([math.nan] * 4)
            else:
                values.extend([*(np.asarray(found[:3]) - anchor).tolist(), math.log(found[3])])
        features.append(values)
        anchors.append(anchor)
        lacking.append(lacks)
    features = np.asarray(features, dtype=np.float64)
    if fill is None:
        fill = np.nanmean(features, axis=0)
    return np.where(np.isnan(features), fill[None, :], features), np.asarray(anchors), lacking, fill


def ridge(x: np.ndarray, y: np.ndarray, lam: float) -> dict[str, np.ndarray]:
    mean, sd = x.mean(axis=0), x.std(axis=0) + 1e-9
    z = (x - mean) / sd
    target_mean = y.mean(axis=0)
    weights = np.linalg.solve(z.T @ z + lam * np.eye(z.shape[1]), z.T @ (y - target_mean))
    return {"w": weights, "ym": target_mean, "mu": mean, "sd": sd}


def predict(model: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    return ((x - model["mu"]) / model["sd"]) @ model["w"] + model["ym"]


def cross_validation(x: np.ndarray, y: np.ndarray, error: Callable, seed: int = 0) -> dict[float, np.ndarray]:
    """Per lambda, the error of every training case predicted by the folds without it."""
    folds = np.array_split(np.random.default_rng(seed).permutation(len(x)), FOLDS)
    found = {}
    for lam in LAMBDAS:
        errors = np.zeros(len(x))
        for k in range(FOLDS):
            rest = np.concatenate([folds[j] for j in range(FOLDS) if j != k])
            errors[folds[k]] = error(predict(ridge(x[rest], y[rest], lam), x[folds[k]]), y[folds[k]])
        found[lam] = errors
    return found


def stats(values) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "n": int(values.size),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "p90": float(np.percentile(values, 90)),
        "max": float(values.max()),
    }


def frame_of(row: dict, centre_mm: np.ndarray, log_volume: float) -> dict[str, Any]:
    """The estimated frame of a validation case from the predicted heart centroid (mm) and log volume (mm^3)."""
    voxel_mm, k = row["t"], row["k"]
    scale = 2.0 * 0.98 / (k * (math.exp(log_volume) / voxel_mm**3) ** (1.0 / 3.0))
    error = float(np.linalg.norm(centre_mm - np.asarray(row["heart_c_mm"])))
    return {
        "shifts_true": row["shifts"],
        "sf_true": row["sf"],
        "shifts_est": (centre_mm / voxel_mm).tolist(),
        "sf_est": scale,
        "voxel_mm": voxel_mm,
        "center_err_mm": error,
        "center_err_vec_mm": (centre_mm - np.asarray(row["heart_c_mm"])).tolist(),
        "volume_ratio_est_over_true": math.exp(log_volume - row["heart_logv_mm3"]),
        "scale_ratio_est_over_true": scale / row["sf"],
    }


def fit_frames(args: argparse.Namespace) -> None:
    start = time.time()
    key, group = HOLDOUT
    visible = tuple(args.visible) if args.visible else tuple(condition_pool(group))
    prefix = "totalseg__" if args.fit == "totalseg" else "imagecas__"
    train = sorted(c for c in split_cases(args.split_file, "train") if c.startswith(prefix))
    val = sorted(c for c in split_cases(args.split_file, "val") if c.startswith("imagecas__"))
    with Pool(args.workers) as pool:
        rows_train = pool.starmap(case_features, [(args.points, c, visible) for c in train])
        rows_val = pool.starmap(case_features, [(args.points, c, visible) for c in val])
    rows_train = [r for r in rows_train if any(r["feats"][s] is not None for s in visible)]
    x_train, anchors_train, _, fill = design(rows_train, visible, None)
    x_val, anchors_val, lacking, _ = design(rows_val, visible, fill)
    centres = np.asarray([r["heart_c_mm"] for r in rows_train]) - anchors_train
    volumes = np.asarray([[r["heart_logv_mm3"]] for r in rows_train])
    cv_centre = cross_validation(x_train, centres, lambda p, y: np.linalg.norm(p - y, axis=1))
    cv_volume = cross_validation(x_train, volumes, lambda p, y: np.abs(p[:, 0] - y[:, 0]))
    lam_centre = min(cv_centre, key=lambda lam: cv_centre[lam].mean())
    lam_volume = min(cv_volume, key=lambda lam: cv_volume[lam].mean())
    centre_val = predict(ridge(x_train, centres, lam_centre), x_val) + anchors_val
    volume_val = predict(ridge(x_train, volumes, lam_volume), x_val)[:, 0]
    cases = {}
    for i, row in enumerate(rows_val):
        cases[row["case"]] = frame_of(row, centre_val[i], volume_val[i]) | {"missing_visible": lacking[i]}
    found = {"created_at": now(), "group": key, "visible_class_ids": list(visible), "held_out_class_ids": list(group)}
    found.update(fit_source=args.fit, n_train_fit=len(rows_train), **DESCRIPTION)
    found.update(lambda_center=lam_centre, lambda_log_volume=lam_volume)
    found["train"] = {
        "n": len(rows_train),
        "cv_center_err_mm": stats(cv_centre[lam_centre]),
        "cv_log_volume_abs_err": stats(cv_volume[lam_volume]),
        "mean_offset_center_err_mm_in_sample": stats(np.linalg.norm(centres - centres.mean(axis=0), axis=1)),
        "mean_offset_log_volume_abs_err_in_sample": stats(np.abs(volumes[:, 0] - volumes[:, 0].mean())),
    }
    found["val"] = {
        "n": len(rows_val),
        "center_err_mm": stats([c["center_err_mm"] for c in cases.values()]),
        "volume_ratio_est_over_true": stats([c["volume_ratio_est_over_true"] for c in cases.values()]),
        "scale_ratio_est_over_true": stats([c["scale_ratio_est_over_true"] for c in cases.values()]),
        "cases_with_missing_visible": sum(1 for m in lacking if m),
    }
    found.update(seconds=round(time.time() - start, 1), cases=cases)
    write(args.frame_root / "frames.json", found)
    print(f"{args.fit}: lambda {lam_centre:g} / {lam_volume:g}; centre error median "
          f"{found['val']['center_err_mm']['median']:.2f} mm", flush=True)  # fmt: skip


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", required=True, choices=("imagecas", "totalseg"), help="the training cases of the map")
    parser.add_argument("--visible", type=int, nargs="+", default=None, help="default: PV, LAA, coronaries, aorta")
    parser.add_argument("--points", required=True, type=Path)
    parser.add_argument("--split_file", required=True, type=Path)
    parser.add_argument("--frame_root", required=True, type=Path, help="the directory of the fit")
    parser.add_argument("--workers", type=int, default=8)
    fit_frames(parser.parse_args(argv))


if __name__ == "__main__":
    main()
