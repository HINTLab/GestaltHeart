"""Joint statistics of generated hearts, and a negative control of the rules: hearts reassembled from different
samples (Supp. C.4, D.7).

Reassembly: structure c of reassembled heart i comes from sample (i + c) mod N, so every shape is a real sample of the
run but the structures of one heart come from 31 different samples.  The reassembled hearts are decoded on the shared
grid of ``experiments.generation.rules`` and scored with the same rules; ``collect`` compares them with the rule rows
of the unshuffled samples.

Joint statistics: per imaging dataset, the slots that its labels fill (its structures and the parents it annotates)
form one set (``SETS``).  Descriptor of each structure: log volume, centroid relative to the mean centroid of the set
(3), log standard deviation along the three axes (3), empty flag; of each pair: centroid distance and overlap
coefficient |A n B| / min(|A|, |B|).  The reference is the validation cases of the dataset that carry every structure
of the set.  Unbiased MMD^2 (Gaussian kernel, squared bandwidth the median positive squared distance among the
reference) and leave-one-out 1-NN accuracy, each against 1,000 label permutations, with every continuous column
standardized by the reference (``--scale ref``) or by both sets (``pooled``).

The decoding belongs to the tokenizer: ``descriptors`` and ``score_reassembled`` act on decoded grids, and
``reassembled_latents`` builds the latents of a reassembled heart.

    python -m experiments.generation.joint --joint_root <root> --generation_rules <root> --runs <run> ... --output F

It reads ``<joint_root>/<run>/shard_*.json``, the reference descriptors ``<joint_root>/reference/val_shard_*.json``
and the rule rows ``<generation_rules>/<run>/shard_*.json``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from scipy.spatial.distance import cdist, pdist

from experiments.definitions import GENERATION_JOINT
from experiments.generation.fidelity import TIE_SEED, permutation_labels
from experiments.generation.rules import WALLS
from gestaltheart import structures
from gestaltheart.evaluation import rules

# The slots that the labels of each imaging dataset fill: its structures and the parents it annotates, not the derived
# parents (the heart of ImageCAS and WHS3D, the aorta of WHS3D).
SETS = {
    d.key: tuple(s for s in d.slots if s not in d.derived_parents)
    for d in structures.DATASETS
    if d.key in ("imagecas", "whs3d", "totalseg")
}
IMAGING = structures.IMAGING_STRUCTURE_IDS
HD50 = structures.HD50_ONLY_STRUCTURE_IDS
# The slots that the descriptors read, and how a heart is reassembled: both written into the shards of the scoring.
DESCRIPTOR_SLOTS = sorted({s for members in SETS.values() for s in members})
REASSEMBLY = "class c of sample i from sample (i + c) mod N"


def _now() -> str:
    return datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds")


# --------------------------------------------------------------------------------------------- reassembled hearts
def reassembled_latents(latents: np.ndarray, slots: list[int], index: int) -> np.ndarray:
    """``(S, N, C)`` float32: slot c of heart ``index`` from sample (index + c) mod n of ``latents (n, S, N, C)``."""
    n = len(latents)
    return np.stack([np.asarray(latents[(index + c) % n][k], dtype=np.float32) for k, c in enumerate(slots)])


def score_reassembled(
    occupancy: np.ndarray, slots: list[int], grid: dict[str, Any], thresholds: rules.HD50Thresholds, index: int, n: int
) -> dict[str, Any]:
    """The rule flags of one decoded reassembled heart and the sample of each of its slots."""
    row = rules.score_occupancy(
        occupancy,
        slots=slots,
        targets=list(IMAGING) + list(HD50),
        shifts=np.asarray(grid["shifts"], dtype=np.float32),
        scale_factor=grid["scale_factor"],
        observed=(),
        voxel_mm=grid["voxel_mm"],
    )
    row.update(observed_class_ids=[], generated_class_ids=list(IMAGING) + list(HD50))
    return {
        "rules_old": {str(s): rules.imaging_rules(row, s) for s in IMAGING},
        "rules_hd50": {
            str(s): dict(zip(("all", "missing_value"), rules.hd50_rules(row, s, thresholds), strict=True)) for s in HD50
        },
        "sources_of_classes": {str(c): int((index + c) % n) for c in slots},
    }


def shard_payload(rows: list[dict], grid: dict[str, Any], samples: Path) -> str:
    """The text of a shard file of descriptors and reassembled hearts (``shard_XX.json``)."""
    payload = {
        "created_at": _now(),
        "samples": str(samples),
        "grid": grid,
        "descriptor_classes": DESCRIPTOR_SLOTS,
        "sets": {name: list(members) for name, members in SETS.items()},
        "shuffle": REASSEMBLY,
        "rows": rows,
    }
    return json.dumps(payload) + "\n"


# ---------------------------------------------------------------------------------------------- joint statistics
def structure_stats(mask: np.ndarray, step: float, center: float) -> dict[str, Any]:
    """Voxel count, and for a non-empty mask its centroid, standard deviations and volume in normalized units."""
    n = int(mask.sum())
    if not n:
        return {"n": 0}
    position = (np.argwhere(mask).astype(np.float64) - center) * step
    return {"n": n, "centroid": position.mean(axis=0), "std": position.std(axis=0), "volume": n * step**3}


def descriptors(occupancy: np.ndarray, slots: list[int], step: float, center: float, sets: dict | None = None) -> dict:
    """{set name: descriptor vector} of one decoded heart; ``occupancy (D, H, W, len(slots))`` holds every slot of
    ``sets`` (default ``SETS``)."""
    sets = SETS if sets is None else sets
    stats = {s: structure_stats(occupancy[..., j], step, center) for j, s in enumerate(slots)}
    channel = {s: k for k, s in enumerate(slots)}
    floor_volume, floor_std = np.log(step**3), np.log(step / np.sqrt(12))
    found = {}
    for name, members in sets.items():
        present = [stats[s] for s in members if stats[s]["n"]]
        anchor = np.mean([p["centroid"] for p in present], axis=0) if present else np.zeros(3)
        features, empty = [], []
        for s in members:
            t = stats[s]
            if t["n"]:
                spread = np.log(np.maximum(t["std"], step / np.sqrt(12)))
                features += [np.log(t["volume"]), *(t["centroid"] - anchor), *spread]
                empty.append(0.0)
            else:
                features += [floor_volume, 0.0, 0.0, 0.0, floor_std, floor_std, floor_std]
                empty.append(1.0)
        for a, b in combinations(members, 2):
            ta, tb = stats[a], stats[b]
            if ta["n"] and tb["n"]:
                overlap = int(np.count_nonzero(occupancy[..., channel[a]] & occupancy[..., channel[b]]))
                features += [float(np.linalg.norm(ta["centroid"] - tb["centroid"])), overlap / min(ta["n"], tb["n"])]
            else:
                features += [0.0, 0.0]
        found[name] = features + empty
    return found


def joint_distribution(
    x: np.ndarray, y: np.ndarray, n_flags: int, labels: np.ndarray, scale_from: str = "ref"
) -> dict[str, Any]:
    """MMD^2 and 1-NN accuracy of generated ``x`` against reference ``y``, with their permutation nulls.

    Every continuous column is standardized by ``y`` (``ref``) or by both (``pooled``); the last ``n_flags`` columns
    (empty flags) stay 0/1, and the reference alone sets the mean and the kernel bandwidth.  With ``ref``, a column that
    the reference never fills (std 0) is divided by 1e-6, so a few such columns decide the distances.
    """
    k = x.shape[1] - n_flags
    mean = y[:, :k].mean(0)
    basis = np.concatenate((x[:, :k], y[:, :k])) if scale_from == "pooled" else y[:, :k]
    scale = np.maximum(basis.std(0), 1e-6)
    zero_columns = int(np.sum(y[:, :k].std(0) < 1e-6))

    def standardized(a: np.ndarray) -> np.ndarray:
        return np.column_stack(((a[:, :k] - mean) / scale, a[:, k:]))

    a, b = standardized(x), standardized(y)
    within = pdist(b, "sqeuclidean")
    bandwidth = max(float(np.median(within[within > 0])) if np.any(within > 0) else 1.0, 1e-6)
    pooled = np.concatenate((a, b))
    distances = cdist(pooled, pooled, "sqeuclidean")
    kernel = np.exp(-distances / (2 * bandwidth))
    m, n = len(a), len(b)
    all_labels = np.vstack((np.r_[np.ones(m), np.zeros(n)], labels)).astype(np.float64)
    one = all_labels @ kernel
    xx_sum = (one * all_labels).sum(1)
    row = one.sum(1)
    yy_sum = kernel.sum() - 2 * row + xx_sum
    cross = row - xx_sum
    mmd = (xx_sum - m) / (m * (m - 1)) + (yy_sum - n) / (n * (n - 1)) - 2 * cross / (m * n)
    np.fill_diagonal(distances, np.inf)
    rng = np.random.default_rng(TIE_SEED)  # ties broken at random, without the labels
    nearest = np.array([rng.choice(np.flatnonzero(np.isclose(r, r.min(), rtol=0, atol=1e-12))) for r in distances])
    accuracy = (all_labels[:, nearest] == all_labels).mean(1)
    null = (m * (m - 1) + n * (n - 1)) / ((m + n) * (m + n - 1))
    return {
        "n_generated": m,
        "n_reference": n,
        "dims": int(x.shape[1]),
        "scale_from": scale_from,
        "n_ref_zero_std_columns": zero_columns,
        "bandwidth_sq": bandwidth,
        "mmd2": float(mmd[0]),
        "mmd2_null_ci95": np.quantile(mmd[1:], [0.025, 0.975]).tolist(),
        "mmd2_p_upper": float((np.sum(mmd[1:] >= mmd[0] - 1e-12) + 1) / (len(mmd) - 1 + 1)),
        "one_nn": float(accuracy[0]),
        "one_nn_null_expectation": null,
        "one_nn_null_ci95": np.quantile(accuracy[1:], [0.025, 0.975]).tolist(),
    }


# ------------------------------------------------------------------------------------------------------- collect
def _shard_rows(directory: Path, pattern: str = "shard_*.json") -> list[dict]:
    rows = []
    for path in sorted(directory.glob(pattern)):
        rows += json.loads(path.read_text())["rows"]
    return rows


def rule_summary(rows: list[dict]) -> dict[str, Any]:
    """Pass rates of the hearts of ``rows`` (rule rows of generation or of reassembly)."""
    imaging = {str(s): float(np.mean([r["rules_old"][str(s)]["all"] for r in rows])) for s in IMAGING}
    hd50 = {str(s): float(np.mean([r["rules_hd50"][str(s)]["all"] for r in rows])) for s in HD50}
    return {
        "n": len(rows),
        "old_macro_all": float(np.mean(list(imaging.values()))),
        "hd50_macro_all": float(np.mean(list(hd50.values()))),
        "hd50_macro_all_no_walls": float(np.mean([v for s, v in hd50.items() if int(s) not in WALLS])),
        "old_whole_heart_all": float(np.mean([all(r["rules_old"][str(s)]["all"] for s in IMAGING) for r in rows])),
        "old": imaging,
        "hd50": hd50,
    }


def _run_entry(rows: list[dict], reference: dict[str, np.ndarray], matched: list[dict], scale: str) -> dict[str, Any]:
    entry: dict[str, Any] = {"n_samples": len(rows)}
    if all("descriptors" in r for r in rows):
        entry["joint"] = {}
        for name, y in reference.items():
            if len(y) >= 2:
                x = np.asarray([r["descriptors"][name] for r in rows], dtype=np.float64)
                labels = permutation_labels(len(x), len(y))
                entry["joint"][name] = joint_distribution(x, y, len(SETS[name]), labels, scale_from=scale)
    reassembled = [r for r in rows if "rules_old" in r]
    if reassembled:
        entry["rules_shuffled"] = rule_summary(reassembled)
        if matched:
            entry["rules_matched"] = rule_summary(matched)
    return entry


def collect(joint_root: Path, generation_rules: Path, runs: list[str], scale: str = "ref") -> dict[str, Any]:
    """Joint statistics and rule rates of the reassembled and of the unshuffled hearts, per run."""
    references = _shard_rows(Path(joint_root) / "reference", "val_shard_*.json")
    by_set = {
        name: np.asarray([r["descriptor"] for r in references if r["source"] == name], dtype=np.float64)
        for name in SETS
    }
    found = {"created_at": _now(), "definition": GENERATION_JOINT, "reference_n": {}, "runs": {}}
    found["reference_n"] = {name: int(len(v)) for name, v in by_set.items()}
    for run in runs:
        rows = _shard_rows(Path(joint_root) / run)
        if not rows:
            continue
        matched = _shard_rows(Path(generation_rules) / run) if any("rules_old" in r for r in rows) else []
        found["runs"][run] = _run_entry(rows, by_set, matched, scale)
        print(f"[joint] {run}: {len(rows)} samples", flush=True)
    return found


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--joint_root", required=True, type=Path)
    parser.add_argument("--generation_rules", required=True, type=Path, help="rule rows of the unshuffled samples")
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scale", choices=("ref", "pooled"), default="ref")
    args = parser.parse_args(argv)
    found = collect(args.joint_root, args.generation_rules, args.runs, args.scale)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(found, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
