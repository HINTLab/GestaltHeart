"""Points with signed distances, the training data of the tokenizer.

For every structure of a case: surface points, near-surface points and volume points with their signed distances
(negative inside; distance transforms on the voxel grid, stored in normalized units), and the signed distances of
all 31 slots at its near-surface points.  For every case: a pool of uniform points with the signed distance of each
slot; absent slots hold a large positive value.

Normalization by the heart (``normalization.py``): a case is moved by the volume centroid of its heart mask and
scaled by scale_factor = 2 * 0.98 / (k * V^(1/3)).  Distance thresholds are presets in normalized units, turned into
voxels per case: threshold_vox = preset * c / scale_factor.  Nothing is cropped; points beyond [-1, 1] stay.

The draws use NumPy's global generator, seeded per case from its name, and one more generator for the uniform pool.
The files depend on the order of the draws, so the code keeps it.

Files of a case, in ``<points>/<dataset>__<case>/``:

    class_<id>/surface_pts.npy, near_pts.npy, near_sdf.npy, vol_pts.npy, vol_sdf.npy   for each structure
    class_<id>/near_pts_crosssdf.npy   signed distances of every slot at the near points (column = slot id - 1)
    class_<id>/stats.json
    uniform_pts.npy, uniform_sdf.npy (column = slot id - 1), metadata.json
"""

from __future__ import annotations

import gc
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np
import trimesh
from scipy import ndimage
from skimage import measure

from gestaltheart import structures
from gestaltheart.data import masks
from gestaltheart.data.normalization import HALF_EXTENT

SEED = 20260427  # base seed; the seed of a case is derived from its name
VERSION = "prep_mm_v1"
SLOTS = structures.SLOT_IDS  # every case keeps all 31 columns


@dataclass(frozen=True)
class PointCounts:
    surface: int = 300_000
    near: int = 300_000
    volume: int = 300_000
    uniform: int = 1_000_000


# Presets per sampling group, in normalized units unless stated.
NEAR = {  # (std of the offset from the surface, unused, maximum |distance|)
    "coronary": (0.0035, 0.05, 0.8),
    "small": (0.0050, 0.05, 1.0),
    "large": (0.0080, 0.08, 2.0),
}
LAYERS = {"coronary": (0.18, 0.40), "small": (0.22, 0.55), "large": (0.30, 1.00)}  # edges of the near layers
VOLUME = {  # (hard negatives up to, far negatives from, share inside, share hard, share far)
    "coronary": (1.5, 4.0, 0.35, 0.25, 0.40),
    "small": (2.0, 4.5, 0.35, 0.25, 0.40),
    "large": (3.0, 6.0, 0.40, 0.30, 0.30),
}
OVERSAMPLE = {"coronary": 15, "small": 10, "large": 6}  # near candidates per near point
_SMALL = (1, 2, 6, 8)  # SVC, IVC, PV, LAA; the HD50-only structures use the same preset


def sampling_group(slot: int) -> str:
    if int(slot) == 13:
        return "coronary"
    if int(slot) in _SMALL or int(slot) in structures.HD50_ONLY_STRUCTURE_IDS:
        return "small"
    return "large"


def case_seed(base_seed: int, case_name: str) -> int:
    digest = hashlib.blake2b(f"{int(base_seed)}:{case_name}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=False) % (2**32 - 1)


def process_case(
    case_dir: Path,
    output_root: Path,
    constants: dict,
    constants_file: Path,
    counts: PointCounts = PointCounts(),
    seed: int = SEED,
) -> dict:
    """Sample the points of one case of the masks and write them; returns the row of the check file."""
    case_dir = Path(case_dir)
    name = f"{case_dir.parent.name}__{case_dir.name}"
    out_dir = Path(output_root) / name
    start = time.time()
    this_seed = case_seed(seed, name)
    np.random.seed(this_seed)
    uniform_rng = np.random.default_rng(this_seed)

    mask_metadata = json.loads((case_dir / masks.METADATA_FILE).read_text(encoding="utf-8"))
    heart = _load(case_dir / masks.HEART_MASK_FILE)
    if heart is None:
        raise ValueError(f"{case_dir}: missing or empty {masks.HEART_MASK_FILE}")
    frame = heart_frame(heart, float(constants["k"]))
    shifts = np.asarray(frame.pop("shifts"), dtype=np.float64)
    scale_factor = float(frame["scale_factor"])
    distance_scale = float(constants["c"]) / scale_factor
    shape = tuple(int(n) for n in heart.shape)
    fill = float(max(shape)) * scale_factor
    del heart

    present: dict[int, np.ndarray] = {}
    for slot in SLOTS:
        mask = _load(case_dir / masks.mask_file(slot))
        if mask is not None:
            if tuple(mask.shape) != shape:
                raise ValueError(f"{case_dir}: slot {slot} shape {mask.shape} != {shape}")
            present[slot] = mask
    if not present:
        raise ValueError(f"{case_dir}: no non-empty masks")
    sdf = {slot: _grid_sdf(mask).astype(np.float32, copy=False) for slot, mask in present.items()}

    out_dir.mkdir(parents=True, exist_ok=True)
    processed, failed, stats, sampled = [], [], {}, {}
    for slot in SLOTS:
        if slot not in present:
            continue
        data = sample_structure(present[slot], slot, counts, shifts, scale_factor, shape, distance_scale, sdf[slot])
        if data is None:
            failed.append(slot)
            sdf.pop(slot, None)
            continue
        slot_dir = out_dir / f"class_{slot}"
        slot_dir.mkdir(parents=True, exist_ok=True)
        for key in ("surface_pts", "near_pts", "near_sdf", "vol_pts", "vol_sdf"):
            np.save(slot_dir / f"{key}.npy", data[key])
        _write_json(slot_dir / "stats.json", data["stats"])
        sampled[slot] = data
        stats[slot] = data["stats"]
        processed.append(slot)
    for slot, data in sampled.items():
        np.save(
            out_dir / f"class_{slot}" / "near_pts_crosssdf.npy",
            _all_slots_sdf(data["near_pts_vox"], sdf, scale_factor, fill),
        )
        del data["near_pts_vox"]

    uniform_pts, uniform_sdf, uniform_stats, uniform_pool = uniform_points(
        sdf, shifts, scale_factor, shape, counts.uniform, uniform_rng, fill
    )
    np.save(out_dir / "uniform_pts.npy", uniform_pts)
    np.save(out_dir / "uniform_sdf.npy", uniform_sdf)

    done = set(processed)
    supervised = tuple(sorted(int(s) for s in mask_metadata.get("loss_class_ids", []) if int(s) in done))
    annotated = tuple(sorted(int(s) for s in mask_metadata.get("visible_class_ids", []) if int(s) in done))
    parents = tuple(sorted(int(s) for s in mask_metadata.get("aux_class_ids", []) if int(s) in done))
    metadata = {
        "ontology": "phase4",
        "version": "phase4_mm_v1",
        "pipeline_version": f"{masks.PIPELINE_VERSION}/{VERSION}",
        "case_name": name,
        "canonical_case_dir": str(case_dir),
        "source_dataset": mask_metadata.get("source_dataset", case_dir.parent.name),
        "source_case_id": mask_metadata.get("case_id", case_dir.name),
        "prep_seed": int(seed),
        "case_seed": int(this_seed),
        "active_class_ids": list(SLOTS),
        "classes": list(SLOTS),
        "class_names": {str(slot): structures.NAMES[slot] for slot in SLOTS},
        "visible_class_ids": list(annotated),
        "aux_class_ids": list(parents),
        "loss_class_ids": list(supervised),
        "input_class_ids": list(supervised),
        "missing_class_ids": [slot for slot in SLOTS if slot not in supervised],
        "processed_class_ids": sorted(processed),
        "class_dirs_written": sorted(processed),
        "placeholder_class_ids": sorted(slot for slot in SLOTS if slot not in done),
        "placeholder_policy": "no class directory; never in loss_class_ids",
        "failed_class_ids": sorted(failed),
        "shifts": shifts.tolist(),
        "scale_factor": scale_factor,
        "normalization": "d5_heart_volume_cuberoot_centroid",
        "d5": frame,
        "distance_constant_c": float(constants["c"]),
        "distance_scale_vox": distance_scale,
        "d5_constants_file": str(constants_file),
        "voxel_mm": mask_metadata.get("voxel_mm"),
        "volume_shape": list(shape),
        "n_uniform": int(counts.uniform),
        "uniform_pool": uniform_pool,
        "uniform_stats": {str(slot): value for slot, value in uniform_stats.items()},
        "class_stats": {str(slot): value for slot, value in stats.items()},
        "has_cross_class_sdf": True,
        "canonical_metadata": mask_metadata,
    }
    _write_json(out_dir / masks.METADATA_FILE, metadata)
    row = {
        "case": name,
        "status": "ok",
        "seconds": round(time.time() - start, 1),
        "loss_class_ids": list(supervised),
        "failed": sorted(failed),
        "scale_factor": scale_factor,
        "heart_half_extent_norm": frame.get("heart_half_extent_norm"),
        "surface_frac_outside_unit_box": {str(s): v["surface_frac_outside_unit_box"] for s, v in stats.items()},
    }
    del sampled, present, sdf, uniform_pts, uniform_sdf
    gc.collect()
    return row


def voxel_to_model(voxels: np.ndarray, shifts: np.ndarray, scale_factor: float) -> np.ndarray:
    """Voxel coordinates ``[N, 3]`` to the normalized coordinates of the points, in float32:
    ``(voxel - shifts) * scale_factor``."""
    voxels = np.asarray(voxels, dtype=np.float32)
    offset = np.asarray(shifts, dtype=np.float32).reshape(1, 3)
    if voxels.ndim != 2 or voxels.shape[-1] != 3:
        raise ValueError(f"voxel coordinates must have shape (N, 3), got {voxels.shape}")
    if offset.shape != (1, 3):
        raise ValueError(f"shifts must have length 3, got {np.asarray(shifts).shape}")
    return (voxels - offset) * float(scale_factor)


def heart_frame(heart: np.ndarray, k: float) -> dict:
    """Centroid, scale factor and size of the heart of a case; ``shifts`` is the centroid as an array."""
    voxels = np.argwhere(heart)
    volume = float(voxels.shape[0])
    centroid = voxels.mean(axis=0).astype(np.float64)
    scale_factor = 2.0 * HALF_EXTENT / (float(k) * volume ** (1.0 / 3.0))
    longest = None
    try:
        vertices, _, _, _ = measure.marching_cubes(heart.astype(np.uint8), level=0.5)
        longest = float(np.max(vertices.max(axis=0) - vertices.min(axis=0)))
    except Exception:  # a heart without surface keeps no longest edge
        pass
    return {
        "heart_voxels": int(volume),
        "heart_centroid_vox": centroid.tolist(),
        "heart_longest_edge_vox": longest,
        "heart_half_extent_norm": None if longest is None else longest * scale_factor / 2.0,
        "k": float(k),
        "s": 1.0,
        "scale_factor": float(scale_factor),
        "shifts": centroid,
    }


def sample_structure(
    mask: np.ndarray,
    slot: int,
    counts: PointCounts,
    shifts: np.ndarray,
    scale_factor: float,
    shape: tuple[int, int, int],
    distance_scale: float,
    sdf: np.ndarray,
) -> dict | None:
    """Surface, near-surface and volume points of one structure; None when it has no surface."""
    d, h, w = shape
    group = sampling_group(slot)
    try:
        vertices, faces, _, _ = measure.marching_cubes(mask, level=0.5)
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces)
        if mesh.area < 1e-6:
            return None
    except Exception:  # no surface at level 0.5: recorded as failed
        return None

    surface_vox, _ = trimesh.sample.sample_surface(mesh, int(counts.surface))
    surface = (surface_vox - shifts) * scale_factor

    # Near points: surface samples moved along random directions, kept within max_dist of the surface, then drawn
    # in three layers of distance (40 % / 40 % / 20 %), each with as many points outside as inside.
    n_near = int(counts.near)
    n_candidates = n_near * OVERSAMPLE[group]
    base_vox, _ = trimesh.sample.sample_surface(mesh, n_candidates)
    base = (base_vox - shifts) * scale_factor
    near_std, _, max_dist_preset = NEAR[group]
    max_dist = max_dist_preset * distance_scale
    offsets = np.abs(np.random.normal(0, near_std, (n_candidates, 1))).astype(np.float32)
    directions = np.random.randn(n_candidates, 3).astype(np.float32)
    directions = directions / (np.linalg.norm(directions, axis=1, keepdims=True) + 1e-8)
    candidates = base + offsets * directions
    candidates_vox = candidates / scale_factor + shifts
    z, y, x = candidates_vox[:, 0], candidates_vox[:, 1], candidates_vox[:, 2]
    inside_grid = (z >= 0) & (z <= d - 1) & (y >= 0) & (y <= h - 1) & (x >= 0) & (x <= w - 1)
    candidates, candidates_vox = candidates[inside_grid], candidates_vox[inside_grid]
    candidates_sdf_vox = _trilinear(sdf, candidates_vox)
    close = np.abs(candidates_sdf_vox) <= max_dist
    candidates, candidates_vox, candidates_sdf_vox = candidates[close], candidates_vox[close], candidates_sdf_vox[close]

    ultra_edge, mid_edge = LAYERS[group]
    ultra_max = min(ultra_edge, max_dist_preset) * distance_scale
    mid_max = max(min(mid_edge, max_dist_preset) * distance_scale, ultra_max)
    if candidates.shape[0] == 0:
        near = _sample_rows(surface, n_near)
        near_sdf_vox = np.zeros((near.shape[0],), dtype=np.float32)
        near_vox = near / scale_factor + shifts
    else:
        distance = np.abs(candidates_sdf_vox)
        everything = np.arange(candidates.shape[0], dtype=np.int64)
        ultra = np.where(distance <= ultra_max)[0]
        mid = np.where((distance > ultra_max) & (distance <= mid_max))[0]
        far = np.where(distance > mid_max)[0]
        n_ultra = int(round(n_near * 0.40))
        n_mid = int(round(n_near * 0.40))
        n_far = n_near - n_ultra - n_mid
        chosen = np.concatenate(
            [
                _sample_balanced(candidates_sdf_vox, ultra, n_ultra),
                _sample_balanced(candidates_sdf_vox, mid, n_mid),
                _sample_balanced(candidates_sdf_vox, far, n_far),
            ],
            axis=0,
        )
        if chosen.size < n_near:
            chosen = np.concatenate([chosen, _sample_balanced(candidates_sdf_vox, everything, n_near - chosen.size)])
        elif chosen.size > n_near:
            np.random.shuffle(chosen)
            chosen = chosen[:n_near]
        near, near_sdf_vox, near_vox = candidates[chosen], candidates_sdf_vox[chosen], candidates_vox[chosen]
    near_sdf = (near_sdf_vox * scale_factor).reshape(-1, 1)

    # Volume points: grid voxels inside, close outside (hard negatives) and far outside, jittered within the voxel.
    n_volume = int(counts.volume)
    hard_preset, far_preset, share_inside, share_hard, _ = VOLUME[group]
    hard_max = hard_preset * distance_scale
    far_min = far_preset * distance_scale
    n_inside = int(round(n_volume * share_inside))
    n_hard = int(round(n_volume * share_hard))
    n_far = n_volume - n_inside - n_hard
    inside_voxels = np.argwhere(sdf < 0)
    hard_voxels = np.argwhere((sdf >= 0) & (sdf <= hard_max))
    far_voxels = np.argwhere(sdf >= far_min)
    outside_voxels = np.argwhere(sdf >= 0)
    volume_vox = np.vstack(
        [_sample_rows(inside_voxels, n_inside), _sample_rows(hard_voxels, n_hard), _sample_rows(far_voxels, n_far)]
    )
    if volume_vox.shape[0] < n_volume:
        needed = n_volume - volume_vox.shape[0]
        fallback = _sample_rows(outside_voxels, needed)
        if fallback.shape[0] == 0:
            fallback = _sample_rows(inside_voxels, needed)
        volume_vox = np.vstack([volume_vox, fallback])
    if volume_vox.shape[0] > n_volume:
        volume_vox = volume_vox[np.random.choice(volume_vox.shape[0], n_volume, replace=False)]
    if volume_vox.shape[0] > 0:
        volume_vox = volume_vox + np.random.uniform(-0.5, 0.5, volume_vox.shape).astype(np.float32)
        volume_vox[:, 0] = np.clip(volume_vox[:, 0], 0, d - 1)
        volume_vox[:, 1] = np.clip(volume_vox[:, 1], 0, h - 1)
        volume_vox[:, 2] = np.clip(volume_vox[:, 2], 0, w - 1)
    volume_sdf_vox = _trilinear(sdf, volume_vox)
    volume = (volume_vox - shifts) * scale_factor
    volume_sdf = (volume_sdf_vox * scale_factor).reshape(-1, 1)

    near_abs = np.abs(near_sdf_vox).reshape(-1)
    volume_abs = np.abs(volume_sdf_vox).reshape(-1)
    stats = {
        "class_id": int(slot),
        "class_name": structures.NAMES[int(slot)],
        "sampling_group": group,
        "n_surface": int(len(surface)),
        "n_near": int(len(near)),
        "n_vol": int(len(volume)),
        "near_pos_ratio": float((near_sdf > 0).mean() * 100),
        "near_neg_ratio": float((near_sdf < 0).mean() * 100),
        "vol_pos_ratio": float((volume_sdf > 0).mean() * 100),
        "vol_neg_ratio": float((volume_sdf < 0).mean() * 100),
        "near_sdf_abs_p50": float(np.percentile(np.abs(near_sdf), 50)),
        "near_sdf_abs_p90": float(np.percentile(np.abs(near_sdf), 90)),
        "near_sampling_std": float(near_std),
        "distance_scale_vox": float(distance_scale),
        "near_max_dist_vox": float(max_dist),
        "near_layer_ultra_max_vox": float(ultra_max),
        "near_layer_mid_max_vox": float(mid_max),
        "near_layer_ratio_ultra_sel": float((near_abs <= ultra_max).mean() * 100) if near_abs.size else 0.0,
        "near_layer_ratio_mid_sel": float(((near_abs > ultra_max) & (near_abs <= mid_max)).mean() * 100)
        if near_abs.size
        else 0.0,
        "near_layer_ratio_far_sel": float((near_abs > mid_max).mean() * 100) if near_abs.size else 0.0,
        "vol_hard_max_vox": float(hard_max),
        "vol_far_min_vox": float(far_min),
        "vol_ratio_inside_sel": float((volume_sdf_vox < 0).mean() * 100) if volume_sdf_vox.size else 0.0,
        "vol_ratio_hard_neg_sel": float(((volume_sdf_vox >= 0) & (volume_sdf_vox <= hard_max)).mean() * 100)
        if volume_sdf_vox.size
        else 0.0,
        "vol_ratio_far_neg_sel": float((volume_sdf_vox >= far_min).mean() * 100) if volume_sdf_vox.size else 0.0,
        "vol_sdf_abs_p50": float(np.percentile(volume_abs, 50)) if volume_abs.size else 0.0,
        "vol_sdf_abs_p90": float(np.percentile(volume_abs, 90)) if volume_abs.size else 0.0,
        "surface_frac_outside_unit_box": float((np.abs(surface) > 1.0).any(axis=1).mean()),
        "surface_abs_max": float(np.abs(surface).max()),
    }
    return {
        "surface_pts": surface.astype(np.float32),
        "near_pts": near.astype(np.float32),
        "near_pts_vox": near_vox.astype(np.float32),
        "near_sdf": near_sdf.astype(np.float32),
        "vol_pts": volume.astype(np.float32),
        "vol_sdf": volume_sdf.astype(np.float32),
        "stats": stats,
    }


def uniform_points(
    sdf: dict[int, np.ndarray],
    shifts: np.ndarray,
    scale_factor: float,
    shape: tuple[int, int, int],
    count: int,
    rng: np.random.Generator,
    fill: float,
) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    """Half of the points uniform over the voxel grid, half uniform over [-1, 1]^3 within the grid (by rejection)."""
    extent = np.asarray(shape, dtype=np.float64)
    n_grid = int(count) // 2
    n_box = int(count) - n_grid
    grid_vox = rng.uniform(0.0, 1.0, (n_grid, 3)) * (extent - 1.0)
    box_parts = []
    needed, rounds = n_box, 0
    while needed > 0:
        rounds += 1
        proposal = rng.uniform(-1.0, 1.0, (max(2 * needed, 4096), 3))
        vox = proposal / scale_factor + shifts
        kept = vox[((vox >= 0.0) & (vox <= extent - 1.0)).all(axis=1)][:needed]
        box_parts.append(kept)
        needed -= kept.shape[0]
        if rounds > 1000:
            raise RuntimeError("uniform box stratum: [-1, 1]^3 hardly overlaps the canonical cube")
    points_vox = np.vstack([grid_vox] + box_parts).astype(np.float32)
    points = ((points_vox - shifts) * scale_factor).astype(np.float32)
    values = np.full((points.shape[0], len(SLOTS)), fill, dtype=np.float32)
    stats = {}
    for column, slot in enumerate(SLOTS):
        grid = sdf.get(int(slot))
        if grid is None:
            continue
        signed = _trilinear(grid, points_vox) * scale_factor
        values[:, column] = signed
        stats[int(slot)] = {
            "inside_ratio": float((signed < 0).mean() * 100),
            "inside_ratio_whole": float((signed[:n_grid] < 0).mean() * 100),
            "inside_ratio_box": float((signed[n_grid:] < 0).mean() * 100),
        }
    pool = {
        "n_whole_cube": n_grid,
        "n_unit_box": n_box,
        "order": "rows [0, n_whole_cube) whole cube, then [-1,1]^3 ∩ cube",
        "whole_cube_frac_inside_unit_box": float((np.abs(points[:n_grid]) <= 1.0).all(axis=1).mean()),
        "unit_box_rejection_rounds": rounds,
        "abs_max": float(np.abs(points).max()),
    }
    return points, values, stats, pool


def _all_slots_sdf(points_vox: np.ndarray, sdf: dict[int, np.ndarray], scale_factor: float, fill: float) -> np.ndarray:
    values = np.full((points_vox.shape[0], len(SLOTS)), fill, dtype=np.float32)
    for column, slot in enumerate(SLOTS):
        grid = sdf.get(int(slot))
        if grid is not None:
            values[:, column] = _trilinear(grid, points_vox) * scale_factor
    return values


def _grid_sdf(mask: np.ndarray) -> np.ndarray:
    """Signed Euclidean distance in voxels, negative inside."""
    inside = ndimage.distance_transform_edt(mask)
    outside = ndimage.distance_transform_edt(~mask)
    return (outside - inside).astype(np.float32)


def _trilinear(grid: np.ndarray, points: np.ndarray) -> np.ndarray:
    """``grid`` read at continuous voxel coordinates ``points`` [N, 3], in array axis order."""
    d, h, w = grid.shape
    z, y, x = points[:, 0], points[:, 1], points[:, 2]
    z0 = np.clip(np.floor(z).astype(int), 0, d - 2)
    y0 = np.clip(np.floor(y).astype(int), 0, h - 2)
    x0 = np.clip(np.floor(x).astype(int), 0, w - 2)
    z1, y1, x1 = z0 + 1, y0 + 1, x0 + 1
    zd, yd, xd = z - z0, y - y0, x - x0
    c00 = grid[z0, y0, x0] * (1 - xd) + grid[z0, y0, x1] * xd
    c01 = grid[z0, y1, x0] * (1 - xd) + grid[z0, y1, x1] * xd
    c10 = grid[z1, y0, x0] * (1 - xd) + grid[z1, y0, x1] * xd
    c11 = grid[z1, y1, x0] * (1 - xd) + grid[z1, y1, x1] * xd
    c0 = c00 * (1 - yd) + c01 * yd
    c1 = c10 * (1 - yd) + c11 * yd
    return c0 * (1 - zd) + c1 * zd


def _sample_rows(rows: np.ndarray, k: int) -> np.ndarray:
    """``k`` rows drawn uniformly, with replacement only when there are fewer than ``k``."""
    if k <= 0 or rows.shape[0] == 0:
        return np.zeros((0, rows.shape[1]), dtype=np.float32)
    return rows[np.random.choice(rows.shape[0], k, replace=rows.shape[0] < k)].astype(np.float32)


def _sample_balanced(sdf: np.ndarray, pool: np.ndarray, k: int) -> np.ndarray:
    """``k`` indices from ``pool``, half outside (sdf > 0) and half inside, shuffled."""
    if k <= 0 or pool.size == 0:
        return np.array([], dtype=np.int64)
    pool = pool.astype(np.int64)
    outside, inside = pool[sdf[pool] > 0], pool[sdf[pool] <= 0]
    n_out = k // 2
    n_in = k - n_out
    chosen_out = np.array([], dtype=np.int64)
    chosen_in = np.array([], dtype=np.int64)
    if outside.size > 0:
        chosen_out = np.random.choice(outside, n_out, replace=(outside.size < n_out)).astype(np.int64)
    if inside.size > 0:
        chosen_in = np.random.choice(inside, n_in, replace=(inside.size < n_in)).astype(np.int64)
    chosen = np.concatenate([chosen_out, chosen_in], axis=0)
    if chosen.size < k:  # one side is empty: fill from the whole pool
        chosen = np.concatenate([chosen, np.random.choice(pool, k - chosen.size, replace=True).astype(np.int64)])
    if chosen.size > k:
        chosen = chosen[:k]
    np.random.shuffle(chosen)
    return chosen


def _load(path: Path) -> np.ndarray | None:
    if not path.is_file():
        return None
    data = np.asanyarray(nib.load(str(path)).dataobj) > 0
    if not bool(data.any()):
        return None
    return data.astype(bool, copy=False)


def _write_json(path: Path, payload: dict) -> None:
    """JSON with an indent of 2 and no final newline, as in the existing point data."""
    with open(path, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
