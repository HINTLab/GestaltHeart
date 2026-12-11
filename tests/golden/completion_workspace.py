"""A synthetic workspace for the goldens of the completion experiments, and the stand-ins they run with.

The workspace has the layout of the reference (``dataset/``, ``outputs/``), so that the reference commands run on it
unchanged with ``GESTALTHEART_WORKSPACE`` set: point metadata, latents, labels, silver chambers, PPCA-EM predictions,
Geometric thresholds and checkpoints that hold only what the commands read.  Two trees: ``small`` (48^3 grids: the
whole-heart, silver, baseline and export commands) and ``full`` (256^3 grids, which the per-structure and holdout
commands require).  The labels are the synthetic heart of ``rules_inputs.py`` rolled per case.

The stand-ins replace what a CPU cannot run: the tokenizer decodes the structure of a slot as that synthetic heart
rolled by a shift read from its latent and from the frame of the case; the diffusion model is ``StandInDenoiser``;
the regression model a fixed function of its input and masks.  ``scenarios`` lists the commands of the reference and
of the rewrite on the same inputs, and the output files to compare.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import torch

from tests.golden import rules_inputs

TOKENS, CHANNELS = 4, 3
SLOTS = list(range(1, 32))
ANNOTATED = {
    "imagecas": (3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15),
    "whs3d": (3, 4, 5, 7, 9, 10, 11, 12, 14, 15),
    "totalseg": (1, 2, 6, 8, 14, 15),
    "zenodo_hd": (4, 9, 10, *range(16, 32)),
}
# case -> (split, slots it lacks among those of its dataset); the order of each split list is the order of the file
CASES = {
    "small": {
        "whs3d__v4": ("val", ()),
        "imagecas__v1": ("val", ()),
        "totalseg__v6": ("val", ()),
        "imagecas__v2": ("val", (13,)),
        "zenodo_hd__v9": ("val", ()),
        "totalseg__v7": ("val", ()),
        "imagecas__v3": ("val", ()),
        "totalseg__v8": ("val", (1,)),
        "whs3d__v5": ("val", ()),
        "imagecas__t1": ("test", ()),
        "totalseg__t2": ("test", ()),
        "imagecas__r1": ("train", ()),
        "totalseg__r4": ("train", ()),
        "whs3d__r3": ("train", ()),
        "imagecas__r2": ("train", (8,)),
        "zenodo_hd__h1": ("train", ()),
        "totalseg__r5": ("train", (2,)),
        "zenodo_hd__h2": ("train", ()),
        "zenodo_hd__h3": ("train", ()),
        "imagecas__v10": ("val", ()),  # three cases with the same slots: the donor drawn among two others
        "totalseg__v11": ("val", ()),
    },
    "full": {
        "whs3d__v4": ("val", ()),
        "imagecas__v1": ("val", ()),
        "imagecas__v2": ("val", (13,)),
        "zenodo_hd__v9": ("val", ()),
        "imagecas__v3": ("val", ()),
        "whs3d__v5": ("val", ()),
        "imagecas__t1": ("test", ()),
        "imagecas__r1": ("train", ()),
        "totalseg__r4": ("train", ()),
        "whs3d__r3": ("train", ()),
        "imagecas__r2": ("train", ()),
        "zenodo_hd__h1": ("train", ()),
        "totalseg__r5": ("train", ()),
        "zenodo_hd__h2": ("train", ()),
    },
}
SIZE = {"small": 48, "full": 256}
LAYOUT = {
    "points": "dataset/vecset_phase4_fused_mm",
    "latents": "dataset/phase4_E_latent_cache_c96_mm",
    "masks": "dataset/phase4_canonical_masks_mm",
    "silver": "dataset/totalseg_v1_silver_chambers/canonical_mm",
    "tokenizer": "outputs/phase4_E_tokenizer_mm/s1_4src_3600/checkpoints/"
    "best_small_iou-epoch=3539-small_iou=0.6519.ckpt",
    "stage2": "outputs/phase4_E_stage2",
    "em_full": "outputs/phase4_E_stage2/extra/em_full",
    "model": "models/diffusion.pt",
    "regression": "models/regression.pt",
    "holdout_g6": "models/holdout_g6.pt",
    "holdout_g2": "models/holdout_g2.pt",
}
GEOMETRIC = "outputs/phase4_E_stage2/hd50_geometric_baselines/hd50_geometric_baselines.json"
SHA256 = "0" * 64  # what the stand-in loaders report as the checksum of the tokenizer
TEMPLATE_STEP = 0.1  # the template grid of Class mean, coarser than the paper's for the goldens
# The runs of the table of the holdout controls under the names of the paper's runs, which the reference reads:
# model -> run -> (directory under outputs/phase4_E_stage2, name with {key} and {seed}).
HOLDOUT_RUNS = {
    "gestaltheart": {
        "matched": ("source_holdout_mm/eval", "ho{key}_J1b_s{seed}"),
        "swapped": ("extra/holdout/shuffle", "ho{key}_J1b_s{seed}"),
        "upper": ("extra/holdout/upper", "J1b_s{seed}_{key}"),
    },
    "single_target": {
        "matched": ("source_holdout_mm/eval", "ho{key}_S14b_s{seed}"),
        "swapped": ("extra/holdout/shuffle", "ho{key}_S14b_s{seed}"),
    },
    "regression": {
        "matched": ("extra/holdout/matched", "ho{key}_RJ1b_s{seed}"),
        "upper": ("extra/holdout/upper", "RJ1b_s{seed}_{key}"),
    },
    "regression_last": {
        "matched": ("extra/holdout/matched", "ho{key}_RJ1b_last_s{seed}"),
        "upper": ("extra/holdout/upper", "RJ1b_last_s{seed}_{key}"),
    },
}


def _save_mask(path: Path, mask: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(mask.astype(np.uint8), np.eye(4)), str(path))


def _place(mask: np.ndarray, size: int) -> np.ndarray:
    if size == mask.shape[0]:
        return mask
    full = np.zeros((size,) * 3, dtype=bool)
    full[: mask.shape[0], : mask.shape[1], : mask.shape[2]] = mask
    return full


def build(root: Path, tree: str) -> dict[str, Path]:
    """Write the workspace of ``tree`` under ``root``; returns the paths of ``LAYOUT``."""
    root = Path(root)
    paths = {key: root / value for key, value in LAYOUT.items()}
    size, heart = SIZE[tree], rules_inputs.heart()
    rng = np.random.default_rng(20261204)
    split = {"train": [], "val": [], "test": []}
    for index, (case, (part, lacking)) in enumerate(CASES[tree].items()):
        dataset, short = case.split("__")
        slots = [s for s in ANNOTATED[dataset] if s not in lacking]
        split[part].append(case)
        roll = index % 3 - 1
        masks = {s: _place(np.roll(heart[s], roll, axis=1), size) for s in slots}
        for slot, mask in masks.items():
            _save_mask(paths["masks"] / dataset / short / f"class_{slot:02d}.nii.gz", mask)
        if dataset == "zenodo_hd":
            union = np.logical_or.reduce([masks[s] for s in (4, 9, 10)])
            _save_mask(paths["masks"] / dataset / short / "d5_heart_mask.nii.gz", union)
        if dataset == "totalseg" and part != "train":
            for slot in (3, 4, 5, 7, 9, 10):
                if not (case == "totalseg__v7" and slot == 5):
                    mask = _place(np.roll(heart[slot], (index % 2, -roll), axis=(0, 2)), size)
                    _save_mask(paths["silver"] / short / f"class_{slot:02d}.nii.gz", mask)
        _point_case(paths, case, slots, size, index, rng)
        for slot in slots:
            latent = rng.normal(size=(TOKENS, CHANNELS))
            latent[0, 0] = rng.uniform(-2.5, 2.5)
            target = paths["latents"] / part / case / f"class_{slot:02d}.npy"
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, latent.astype(np.float16))
    (paths["points"] / "split_v1.json").write_text(json.dumps(split))
    manifest = {
        "cache_schema_version": 1,
        "stage1_checkpoint_sha256": SHA256,
        "stage1_source_sha256": SHA256,
        "stage2_source": "latent_cache_per_part",
        "processor_depth": 0,
        "class_ids": SLOTS,
        "tokens_per_part": TOKENS,
        "channels": CHANNELS,
        "points_per_part": 16384,
        "stage1_checkpoint": str(paths["tokenizer"]),
        "split_file": str(paths["points"] / "split_v1.json"),
        "exclude_source_class_ids": None,
        "latent_std": 0.07,
        "split_case_counts": {k: len(v) for k, v in split.items()},
    }
    (paths["latents"] / "manifest.json").write_text(json.dumps(manifest))
    _checkpoints(paths)
    _ppca_predictions(paths, split, rng)
    (root / GEOMETRIC).parent.mkdir(parents=True, exist_ok=True)
    thresholds = {"16": 2.0, "17": 2.0, "18": 1.5, "19": 6.0, "20": 6.0}
    (root / GEOMETRIC).write_text(json.dumps({"geometric": {"thresholds_mm": thresholds}}))
    (root / "exclude.json").write_text(json.dumps({"exclude": ["totalseg__v8"]}))
    selection = {"imagecas": ["imagecas__v3"], "totalseg": ["totalseg__v6"], "zenodo_hd": ["zenodo_hd__v9"]}
    (root / "cases.json").write_text(json.dumps({"selection": selection}))
    baselines = {"imagecas": ["imagecas__v1", "imagecas__v3"], "totalseg": ["totalseg__v6"], "whs3d": ["whs3d__v4"]}
    baselines["zenodo_hd"] = ["zenodo_hd__v9"]
    (root / "cases_baselines.json").write_text(json.dumps({"selection": baselines}))
    if tree == "full":
        _holdout_rows(root / LAYOUT["stage2"], split["val"], rng)
        _holdout_runs(root)
    return paths


def _point_case(paths: dict, case: str, slots: list[int], size: int, index: int, rng) -> None:
    dataset, short = case.split("__")
    directory = paths["points"] / case
    for slot in slots:
        (directory / f"class_{slot}").mkdir(parents=True, exist_ok=True)
    shifts = [24.0 + 0.37 * (index % 4), 23.6 + 0.21 * (index % 3), 24.2 - 0.13 * (index % 5)]
    metadata = {
        "case_name": case,
        "source_dataset": dataset,
        "source_case_id": short,
        "canonical_case_dir": str(paths["masks"] / dataset / short),
        "loss_class_ids": slots,
        "shifts": shifts,
        "scale_factor": 0.04 + 0.002 * (index % 4),
        "volume_shape": [size] * 3,
        "voxel_mm": float(rng.uniform(0.6, 1.4)),
        "canonical_metadata": {"source_support_canonical": [[1, 45], [0, 47], [2, 44]]},
    }
    (directory / "metadata.json").write_text(json.dumps(metadata))


def _checkpoints(paths: dict) -> None:
    paths["tokenizer"].parent.mkdir(parents=True, exist_ok=True)
    paths["tokenizer"].write_bytes(b"stand-in")
    for key, protocol in (("model", None), ("regression", None), ("holdout_g6", "MM_G6"), ("holdout_g2", "MM_G2")):
        paths[key].parent.mkdir(parents=True, exist_ok=True)
        holdout = {"source_holdout": {"protocol": protocol, "classes": [3]}} if protocol else {}
        torch.save({"provenance": holdout}, paths[key])


def _ppca_predictions(paths: dict, split: dict, rng) -> None:
    """Stand-ins for the conditional means of ``fit_ppca_em``: T = 0 and 3, whole heart and holdout requests."""
    for part in ("val", "test"):
        for t in (0, 3):
            root = paths["em_full"] / (f"T{t}" if part == "val" else f"{part}/T{t}")
            for case in split[part]:
                dataset = case.split("__")[0]
                present = {int(p.stem[6:8]) for p in (paths["latents"] / part / case).glob("class_*.npy")}
                missing = [s for s in SLOTS if s not in present and s not in (14, 15)]
                _save_npz(root / "natmiss" / f"{case}.npz", missing, rng)
                if dataset == "imagecas":
                    _save_npz(root / "holdout_G6" / f"{case}.npz", [3, 4, 5, 7, 9, 10], rng)
                    _save_npz(root / "holdout_G2" / f"{case}.npz", [6, 8], rng)
            (root / "manifest.json").write_text(json.dumps({"split": part, "T": t}))


def _save_npz(path: Path, slots: list[int], rng) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for slot in slots:
        latent = rng.normal(size=(TOKENS, CHANNELS))
        latent[0, 0] = rng.uniform(-2.5, 2.5)
        arrays[f"class_{slot:02d}"] = latent.astype(np.float16)
    np.savez(path, **arrays)


def _holdout_rows(stage2: Path, val: list[str], rng) -> None:
    """Row files of the runs that the table of the holdout controls reads (under the names of the paper's runs)."""
    imagecas = sorted(c for c in val if c.startswith("imagecas"))
    roots = []
    for key, slots in (("G6", (3, 4, 5, 7, 9, 10)), ("G2", (6, 8))):
        for seed in (42, 43, 44):
            for run in ("J1b", "S14b"):
                roots.append((stage2 / "source_holdout_mm" / "eval" / f"ho{key}_{run}_s{seed}", slots, False))
                roots.append((stage2 / "extra/holdout/shuffle" / f"ho{key}_{run}_s{seed}", slots, True))
            for run in ("RJ1b", "RJ1b_last"):
                roots.append((stage2 / "extra/holdout/matched" / f"ho{key}_{run}_s{seed}", slots, False))
            for run in ("J1b", "RJ1b", "RJ1b_last"):
                if not (run == "RJ1b_last" and seed == 44):  # one row without its three seeds
                    roots.append((stage2 / "extra/holdout/upper" / f"{run}_s{seed}_{key}", slots, False))
        for t in (0, 1, 3, 10, 30):
            roots.append((stage2 / "extra/holdout/em_shuffle" / f"{key}_T{t}", slots, False))
            roots.append((stage2 / "extra/holdout/em_full" / f"{key}_T{t}", slots, False))
        roots.append((stage2 / "extra/holdout/template" / key, slots, False))
    for root, slots, donor in roots:
        for slot in slots:
            rows = []
            for case in imagecas[: 2 + int(rng.integers(0, 2))]:
                row = {"case_id": case, "class_id": slot, "generated_iou": float(rng.uniform(0.2, 0.9))}
                if donor:
                    row["donor_oracle_iou"] = float(rng.uniform(0.1, 0.8))
                rows.append(row)
            root.mkdir(parents=True, exist_ok=True)
            (root / f"class_{slot:02d}.json").write_text(json.dumps({"target_rows": rows}))


def _holdout_runs(root: Path) -> None:
    """``holdout_runs.json``: the ``--runs`` of the table of the holdout controls, every run of ``HOLDOUT_RUNS``
    (one upper run has no directory, as one row of ``_holdout_rows`` lacks a seed)."""
    stage2 = root / LAYOUT["stage2"]
    runs = {
        group: {
            model: {
                kind: {str(seed): str(stage2 / directory / name.format(key=key, seed=seed)) for seed in (42, 43, 44)}
                for kind, (directory, name) in kinds.items()
            }
            for model, kinds in HOLDOUT_RUNS.items()
        }
        for group, key in (("chambers", "G6"), ("pv_laa", "G2"))
    }
    (root / "holdout_runs.json").write_text(json.dumps(runs, indent=1))


# ------------------------------------------------------------------------------------------------------ stand-ins
HEART = None


def standin_occupancy(latents, slot_ids, wanted, volume_shape, shifts) -> np.ndarray:
    """``(D, H, W, len(wanted))``: the synthetic structure of each wanted slot, rolled by a shift read from entry
    [0, 0] of its latent and from the frame; empty when entry [0, 1] is below -1.5."""
    global HEART
    if HEART is None:
        HEART = rules_inputs.heart()
    z = latents.detach().cpu().float().numpy() if torch.is_tensor(latents) else np.asarray(latents)
    grid = np.zeros((*(int(n) for n in volume_shape), len(wanted)), dtype=bool)
    frame = int(np.floor(float(np.asarray(shifts, dtype=np.float64)[0]) * 3.0)) % 3
    for j, slot in enumerate(wanted):
        value = z[0, list(slot_ids).index(int(slot))]
        if value[0, 1] < -1.5:
            continue
        shift = int(np.clip(np.floor(value[0, 0] * 2.0), -6, 6)) + frame
        block = np.roll(HEART[int(slot)], shift, axis=0)
        grid[: block.shape[0], : block.shape[1], : block.shape[2], j] = block
    return grid


def denoiser_weight() -> torch.Tensor:
    return torch.randn(len(SLOTS), TOKENS, CHANNELS, generator=torch.Generator().manual_seed(7)) * 0.3


def regression_forward(weight: torch.Tensor, x, condition, target) -> torch.Tensor:
    """The stand-in regression model: every slot reads the others and both masks."""
    x = x.to(torch.float32)
    others = torch.zeros_like(x)
    for shift in range(1, x.shape[1]):
        others = others + x.roll(shift, dims=1) / (shift + 2.0)
    role = condition[:, :, None, None].to(torch.float32) + 2.0 * target[:, :, None, None].to(torch.float32)
    return 0.5 * x + weight * others + 0.2 * role


class StandInTokenizer(torch.nn.Module):
    """What the commands read from the tokenizer, under the names of both packages."""

    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self.slot_ids = self.class_ids = tuple(SLOTS)
        self.num_slots = self.num_classes = len(SLOTS)
        self.codec_tokens = self.cache_tokens = TOKENS
        self.codec_dim = self.cache_dim = CHANNELS
        self.processor_depth = 0

    def cache_contract(self) -> dict:
        return {"cross_class_mixing": False}


# ------------------------------------------------------------------------------------------------------ comparison
def normalized_digest(path: Path, workspace: Path) -> dict | str:
    """A fingerprint of an output: of its text without the workspace path and the times, or of each array."""
    path = Path(path)
    if not path.is_file():
        return "missing"
    if path.suffix in (".npz", ".npy"):
        data = np.load(path, allow_pickle=False)
        arrays = {"": data} if path.suffix == ".npy" else {k: data[k] for k in data.files}
        return {
            k: hashlib.sha256(np.ascontiguousarray(a).tobytes() + str(a.dtype).encode()).hexdigest()
            for k, a in sorted(arrays.items())
        }
    text = path.read_text().replace(str(workspace), "{ws}")
    text = re.sub(r'"created_at": "[^"]*"', '"created_at": ""', text)
    text = re.sub(r'"seconds": [0-9.]+', '"seconds": 0', text)
    return hashlib.sha256(text.encode()).hexdigest()


def outputs(workspace: Path, names: list[str]) -> dict:
    """Fingerprints of the listed outputs (paths relative to the workspace, ``*`` patterns allowed)."""
    found = {}
    for name in names:
        matches = sorted(Path(workspace).glob(name)) if "*" in name else [Path(workspace) / name]
        for path in matches:
            found[str(path.relative_to(workspace))] = normalized_digest(path, workspace)
    return found
