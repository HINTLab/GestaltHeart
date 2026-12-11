"""A synthetic workspace for the goldens of the cutting co-occurrence and of the analyses of the frame, and the
stand-ins they run with (``record_cooccurrence.py``, ``record_visible_frame.py``).

The workspace has the layout that the reference reads through its module constants: point metadata with the frame of
the normalization by the heart (``d5``), surface points, latents, labels on 48^3 grids, visibility files of five
designs, checkpoints that hold only their provenance, and the list of runs.  The labels are the synthetic heart of
``rules_inputs`` rolled per case.  The stand-in tokenizer decodes the structure of a slot as that heart rolled by a
shift read from its latent and from the frame of the decode, and encodes surface points by keeping a few of them; the
stand-in diffusion model is ``StandInDenoiser``.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import nibabel as nib
import numpy as np
import torch

from tests.golden import rules_inputs
from tests.golden.standin import StandInDenoiser

SIZE, TOKENS, CHANNELS, SURFACE = 48, 4, 3, 24
SLOTS = list(range(1, 32))
K = 1.7  # the constant of the normalization by the heart, for the synthetic cases
ANNOTATED = {
    "imagecas": (3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15),
    "whs3d": (3, 4, 5, 7, 9, 10, 11, 12, 14, 15),
    "totalseg": (1, 2, 6, 8, 14, 15),
    "zenodo_hd": (4, 9, 10, *range(16, 32)),
}
# case -> (split, slots it lacks); the split file lists the cases of a split in this order
CASES = {
    "whs3d__v1": ("val", ()),
    "imagecas__v5": ("val", ()),
    "imagecas__v2": ("val", ()),
    "totalseg__v4": ("val", ()),
    "imagecas__v3": ("val", ()),
    "imagecas__v6": ("val", ()),
    "imagecas__t1": ("test", ()),
    **{f"imagecas__r{i}": ("train", ()) for i in range(1, 10)},
    **{f"totalseg__r{i}": ("train", ()) for i in range(10, 16)},
    "whs3d__r16": ("train", ()),  # with the HD50 cases: every slot has training latents (PPCA-EM)
    "zenodo_hd__r17": ("train", ()),
    "zenodo_hd__r18": ("train", ()),
}
DESIGNS = ("LRP_bridge_n40", "LRP_cut_n40", "LRP_bridgeM_n40", "Cor_cut_n40", "full10")
RUNS = {  # "<design>/s<seed>" -> run directory name
    "LRP_bridge_n40/s42": "run_bridge",
    "LRP_bridge_n40/s43": "run_bridge_seed43",
    "LRP_cut_n40/s42": "run_cut",
    "LRP_cut_n40/s43": "run_cut_seed43",
    "LRP_bridgeM_n40/s42": "run_matched",
    "Cor_cut_n40/s42": "run_coronary",
    "full10/s42": "run_oracle",
}
LAYOUT = {
    "points": "dataset/vecset_phase4_fused_mm",
    "latents": "dataset/phase4_E_latent_cache_c96_mm",
    "masks": "dataset/phase4_canonical_masks_mm",
    "designs": "configs/cooccurrence",
    "runs": "outputs/runs",
    "results": "outputs/e3",
    "tokenizer": "outputs/phase4_E_tokenizer_mm/s1_4src_3600/checkpoints/"
    "best_small_iou-epoch=3539-small_iou=0.6519.ckpt",
    "stage2": "outputs/phase4_E_stage2",
}


def build(root: Path) -> dict[str, Path]:
    """Write the workspace under ``root``; returns the paths of ``LAYOUT``."""
    root = Path(root)
    paths = {key: root / value for key, value in LAYOUT.items()}
    heart, rng = rules_inputs.heart(), np.random.default_rng(20261205)
    split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for index, (case, (part, lacking)) in enumerate(CASES.items()):
        dataset, short = case.split("__")
        slots = [s for s in ANNOTATED[dataset] if s not in lacking]
        split[part].append(case)
        roll = index % 3 - 1
        for slot in slots:
            mask = np.roll(heart[slot], roll, axis=1).astype(np.uint8)
            (paths["masks"] / dataset / short).mkdir(parents=True, exist_ok=True)
            nib.save(
                nib.Nifti1Image(mask, np.eye(4)), str(paths["masks"] / dataset / short / f"class_{slot:02d}.nii.gz")
            )
            latent = rng.normal(size=(TOKENS, CHANNELS))
            latent[0, 0] = rng.uniform(-2.5, 2.5)
            (paths["latents"] / part / case).mkdir(parents=True, exist_ok=True)
            np.save(paths["latents"] / part / case / f"class_{slot:02d}.npy", latent.astype(np.float16))
        _point_case(paths, case, slots, index, rng)
    (paths["points"] / "split_v1.json").write_text(json.dumps(split))
    manifest = {"class_ids": SLOTS, "tokens_per_part": TOKENS, "channels": CHANNELS, "points_per_part": SURFACE}
    manifest.update(exclude_source_class_ids=None, stage1_checkpoint=str(paths["tokenizer"]))
    (paths["latents"] / "manifest.json").write_text(json.dumps(manifest))
    paths["tokenizer"].parent.mkdir(parents=True, exist_ok=True)
    paths["tokenizer"].write_bytes(b"stand-in")
    _designs(paths, split["train"], rng)
    return paths


def _point_case(paths: dict, case: str, slots: list[int], index: int, rng) -> None:
    """Metadata with the frame of the normalization by the heart, and points of every slot."""
    dataset, short = case.split("__")
    directory = paths["points"] / case
    shifts = [23.0 + 0.37 * (index % 4), 24.6 - 0.21 * (index % 3), 23.8 + 0.13 * (index % 5)]
    heart_voxels = float(9000 + 431 * (index % 7))
    metadata = {
        "case_name": case,
        "source_dataset": dataset,
        "source_case_id": short,
        "canonical_case_dir": str(paths["masks"] / dataset / short),
        "loss_class_ids": slots,
        "shifts": shifts,
        "scale_factor": 2.0 * 0.98 / (K * heart_voxels ** (1.0 / 3.0)),
        "volume_shape": [SIZE] * 3,
        "voxel_mm": float(rng.uniform(0.6, 1.4)),
        "d5": {"k": K, "heart_voxels": heart_voxels, "heart_centroid_vox": shifts},
    }
    directory.mkdir(parents=True)
    (directory / "metadata.json").write_text(json.dumps(metadata))
    for slot in slots:
        part = directory / f"class_{slot}"
        part.mkdir()
        centre = rng.normal(scale=0.3, size=3)
        arrays = {"surface_pts": centre + rng.normal(scale=0.2, size=(SURFACE + 8, 3))}
        for name in ("near", "vol"):
            arrays[f"{name}_pts"] = rng.normal(scale=0.5, size=(12, 3))
            arrays[f"{name}_sdf"] = rng.normal(scale=0.1, size=(12, 1))
        for name, array in arrays.items():
            np.save(part / f"{name}.npy", array.astype(np.float32))


def _designs(paths: dict, train: list[str], rng) -> None:
    """The visibility files of the designs (ImageCAS training cases) and the checkpoints of the runs."""
    imagecas = [case for case in train if case.startswith("imagecas__")]
    exposed = {
        "LRP_bridge_n40": ((3, 4, 5, 7, 9, 10), (4, 6, 8, 9, 10, 13, 15), (6, 8, 15)),
        "LRP_cut_n40": ((3, 4, 5, 7, 9, 10), (4, 9, 10, 13), (6, 8, 15)),
        "LRP_bridgeM_n40": ((3, 4, 5, 7, 9, 10), (4, 6, 8, 9, 10, 15), (13,)),
        "Cor_cut_n40": ((4, 9, 10, 13), (3, 4, 5, 7, 9, 10), (6, 8, 15)),
    }
    paths["designs"].mkdir(parents=True)
    for design in DESIGNS:
        if design == "full10":
            cases = {case: [3, 4, 5, 6, 7, 8, 9, 10, 13, 15] for case in imagecas}
        else:  # carriers, the bridge (or not) and the rest
            groups = exposed[design]
            cases = {case: list(groups[min(i // 3, 2)]) for i, case in enumerate(imagecas)}
        content = {"experiment": f"e3_{design}", "train": cases, "val": {}}
        (paths["designs"] / f"visibility_{design}.json").write_text(json.dumps(content))
    for key, name in RUNS.items():
        (paths["runs"] / name).mkdir(parents=True)
        provenance = {"case_visibility": {"experiment": f"e3_{key.split('/')[0]}"}}
        torch.save({"provenance": provenance}, paths["runs"] / name / "last.pt")
    (paths["results"]).mkdir(parents=True)
    runs = {key: str(paths["runs"] / name) for key, name in RUNS.items()}
    (paths["results"] / "runs.json").write_text(json.dumps(runs))


# ------------------------------------------------------------------------------------------- the analyses of the frame
GROUP, SEEDS, ARMS = (3, 4, 5, 7, 9, 10), (42, 43, 44), ("bridge", "cut", "bridgeM")
TEMPLATE_STEP = 0.1  # the template grid of Class mean, coarser than the paper's
# The directories that the reference reads by name (the names of the paper's runs).
HOLDOUT_RUN, REGRESSION_RUN = "hoG6_J1b_s{}", "hoG6_RJ1b_s{}"
CUT_RUN = "e3_LRP_{}_n40_s{}"


def frame_inputs(paths: dict) -> None:
    """What the analyses of the frame read besides the cases, where the reference reads it: rows of the holdout in the
    case's own frame and of the seeds that the golden does not run, rows of the co-occurrence in the case's own frame,
    Class mean templates on a coarse grid, and the checkpoints."""
    stage2, rng = paths["stage2"], np.random.default_rng(31)
    for seed in SEEDS:
        _rows(stage2 / "source_holdout_mm/eval" / HOLDOUT_RUN.format(seed), ("generated_iou", "oracle_iou"), rng)
        _rows(stage2 / "extra/holdout/matched" / REGRESSION_RUN.format(seed), ("generated_iou",), rng)
    for t in (0, 1, 3, 10, 30):
        _rows(stage2 / f"source_holdout_mm/em/G6_T{t}/fullres", ("generated_iou",), rng)
    _rows(stage2 / "extra/holdout/template/G6", ("generated_iou",), rng)
    for seed in SEEDS[1:]:
        for root in ("visible_frame_g6", "visible_frame_g6_tsfit"):
            _rows(stage2 / root / "score_stage2" / HOLDOUT_RUN.format(seed), ("generated_iou", "oracle_est_iou"), rng)
        for fit in ("imagecas", "totalseg"):
            directory = stage2 / "visible_frame_g6_rows/score_stage2" / fit / REGRESSION_RUN.format(seed)
            _rows(directory, ("generated_iou", "oracle_est_iou"), rng, {"gpu_name": "cpu"})
    for arm in ARMS:
        for seed in SEEDS:
            _cooccurrence_rows(stage2 / "extra/e3/score" / CUT_RUN.format(arm, seed), rng, oracle=False)
            if seed != SEEDS[0]:
                _cooccurrence_rows(stage2 / "visible_frame_e3/score" / CUT_RUN.format(arm, seed), rng, oracle=True)
    rows = [
        _scores(case, slot, condition, rng)
        for slot in (3, 5, 7)
        for case in _validation()
        for condition in ("one_hop", "two_hop")
    ]
    (stage2 / "extra/e3/template/LRP_bridge_n40").mkdir(parents=True)
    (stage2 / "extra/e3/template/LRP_bridge_n40/rows.json").write_text(json.dumps({"rows": rows}))
    _templates(stage2 / "extra/templates/G6", rng)
    _checkpoints(paths)


def _validation() -> list[str]:
    return sorted(c for c, (part, _) in CASES.items() if part == "val" and c.startswith("imagecas__"))


def _rows(directory: Path, keys: tuple[str, ...], rng, extra: dict | None = None) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for slot in GROUP:
        rows = [
            {"case_id": c, "class_id": slot, **{k: float(rng.uniform(0.3, 0.9)) for k in keys}} for c in _validation()
        ]
        (directory / f"class_{slot:02d}.json").write_text(
            json.dumps({"target_rows": [r | (extra or {}) for r in rows]})
        )


def _scores(case: str, slot: int, condition: str, rng) -> dict:
    row = {"case_id": case, "class_id": slot, "condition": condition, "iou": float(rng.uniform(0.3, 0.9))}
    row.update(dice=float(rng.uniform(0.4, 0.9)), assd_mm=float(rng.uniform(1, 4)), hd95_mm=float(rng.uniform(3, 9)))
    row.update(centroid_mm=float(rng.uniform(1, 6)), volume_ratio=float(rng.uniform(0.8, 1.2)))
    return row


def _cooccurrence_rows(directory: Path, rng, oracle: bool) -> None:
    directory.mkdir(parents=True)
    for slot in (3, 5, 7):
        rows = [_scores(case, slot, "two_hop", rng) for case in _validation()]
        if oracle:
            rows = [r | {"oracle_iou": float(rng.uniform(0.7, 0.95))} for r in rows]
        (directory / f"class_{slot:02d}_two_hop.json").write_text(json.dumps({"gpu_name": "cpu", "rows": rows}))


def _templates(directory: Path, rng) -> None:
    """Gaussian blobs on the template grid (half extent 2.0), thresholded at 0.5."""
    directory.mkdir(parents=True)
    axis = np.linspace(-2.0, 2.0, int(round(4.0 / TEMPLATE_STEP)) + 1)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    for slot in GROUP:
        centre, width = rng.normal(scale=0.3, size=3), rng.uniform(0.15, 0.4)
        probability = np.exp(-(((grid - centre) / width) ** 2).sum(-1) / 2.0)
        np.savez_compressed(directory / f"class_{slot:02d}.npz", prob=probability.astype(np.float16), threshold=0.5)


def _checkpoints(paths: dict) -> None:
    holdout = {"protocol": "MM_G6", "classes": list(GROUP)}
    for name, kind in ((HOLDOUT_RUN.format(42), ""), (REGRESSION_RUN.format(42), "phase4_E_stage2_feedforward_acm")):
        (paths["runs"] / name).mkdir(parents=True)
        torch.save(
            {"provenance": {"source_holdout": holdout, "model_kind": kind}}, paths["runs"] / name / "best_gen.pt"
        )
    for arm in ARMS:
        directory = paths["stage2"] / "extra/runs" / CUT_RUN.format(arm, 42)
        directory.mkdir(parents=True)
        provenance = {"case_visibility": {"experiment": f"e3_LRP_{arm}_n40"}}
        torch.save({"provenance": provenance}, directory / "last.pt")


# ------------------------------------------------------------------------------------------------------ stand-ins
HEART = None


def occupancy(latents, wanted, volume_shape, shifts) -> np.ndarray:
    """``(D, H, W, len(wanted))``: the synthetic structure of each wanted slot, rolled by a shift read from entry
    [0, 0] of its latent and from the frame of the decode; empty when entry [0, 1] is below -1.5."""
    global HEART
    if HEART is None:
        HEART = rules_inputs.heart()
    z = latents.detach().cpu().float().numpy() if torch.is_tensor(latents) else np.asarray(latents)
    grid = np.zeros((*(int(n) for n in volume_shape), len(wanted)), dtype=bool)
    frame = int(np.floor(float(np.asarray(shifts, dtype=np.float64).sum()) * 2.0)) % 3
    for j, slot in enumerate(wanted):
        value = z[0, SLOTS.index(int(slot))]
        if value[0, 1] < -1.5:
            continue
        shift = int(np.clip(np.floor(value[0, 0] * 2.0), -6, 6)) + frame
        grid[..., j] = np.roll(HEART[int(slot)], shift, axis=0)
    return grid


def encode(points: torch.Tensor) -> torch.Tensor:
    """The stand-in encoder: ``[B, S, N, 3]`` points -> ``[B, S, TOKENS, CHANNELS]``, a few points per slot."""
    return points[:, :, :TOKENS, :CHANNELS].to(torch.float32) * 4.0


class StandInTokenizer(torch.nn.Module):
    """What the commands read from the tokenizer, under the names of both packages."""

    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self.slot_ids = self.class_ids = tuple(SLOTS)
        self.codec_tokens = self.cache_tokens = TOKENS
        self.codec_dim = self.cache_dim = CHANNELS

    def encode(self, points):
        return encode(points)

    def encode_stage2(self, points):
        return encode(points)


def denoiser_weight(checkpoint: str | Path) -> torch.Tensor:
    """The weight of the stand-in model of a run: seeded by the name of its directory, so that runs differ."""
    seed = int(hashlib.sha256(Path(checkpoint).parent.name.encode()).hexdigest()[:8], 16)
    return torch.randn(len(SLOTS), TOKENS, CHANNELS, generator=torch.Generator().manual_seed(seed)) * 0.3


def denoiser(checkpoint: str | Path) -> torch.nn.Module:
    return StandInDenoiser(denoiser_weight(checkpoint))


def regression_output(weight: torch.Tensor, x, condition, target) -> torch.Tensor:
    """The stand-in regression model: every slot reads the others and both masks."""
    x = x.to(torch.float32)
    others = torch.zeros_like(x)
    for shift in range(1, x.shape[1]):
        others = others + x.roll(shift, dims=1) / (shift + 2.0)
    role = condition[:, :, None, None].to(torch.float32) + 2.0 * target[:, :, None, None].to(torch.float32)
    return 0.5 * x + weight * others + 0.2 * role


class Regression(torch.nn.Module):
    """The stand-in regression model, called as the rewrite calls one."""

    regression = True

    def __init__(self, checkpoint: str | Path) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(denoiser_weight(checkpoint), requires_grad=False)

    def forward(self, x, condition, target):
        return regression_output(self.weight, x, condition, target)


def model(checkpoint: str | Path) -> torch.nn.Module:
    """The stand-in model of a run: a regression model for the runs of GH (regression)."""
    return Regression(checkpoint) if "RJ1b" in str(checkpoint) else denoiser(checkpoint)


def reference_regression(checkpoint: str | Path, base: type) -> torch.nn.Module:
    """``Regression`` as a subclass of the feed-forward model of the reference (``base``)."""

    class ReferenceRegression(base):
        def __init__(self) -> None:
            torch.nn.Module.__init__(self)
            self.weight = torch.nn.Parameter(denoiser_weight(checkpoint), requires_grad=False)
            self.config = SimpleNamespace(num_parts=len(SLOTS), tokens_per_part=TOKENS, channels=CHANNELS)

        def forward(self, x, condition_mask, target_mask):
            return regression_output(self.weight, x, condition_mask, target_mask)

    return ReferenceRegression()


def reference_denoiser(checkpoint: str | Path) -> torch.nn.Module:
    """``StandInDenoiser`` with the attributes that the sampler of the reference reads."""

    class Diffusion(StandInDenoiser):
        sigma_min, sigma_max, condition_sigma_scale = 0.0, float("inf"), 0.0

        def round_sigma(self, sigma):
            return torch.as_tensor(sigma)

    model = Diffusion(denoiser_weight(checkpoint))
    model.config = SimpleNamespace(
        num_parts=len(SLOTS), tokens_per_part=TOKENS, channels=CHANNELS, residual_prior_enabled=False
    )
    return model


# ------------------------------------------------------------------------------------------------------ comparison
def fingerprints(directory: Path, workspace: Path) -> dict[str, str]:
    """A digest of every file under ``directory``: of its text without the workspace path and the times, or of each
    array."""
    found = {}
    for path in sorted(p for p in Path(directory).rglob("*") if p.is_file()):
        key = str(path.relative_to(directory))
        if path.suffix == ".npz":
            with np.load(path) as data:
                found[key] = json.dumps({k: _digest(data[k]) for k in sorted(data.files)})
        else:
            text = path.read_text().replace(str(workspace), "{ws}")
            if path.suffix == ".jsonl":  # lines in the order the cases finished: compared as a set
                text = "".join(sorted(text.splitlines(keepends=True)))
            text = re.sub(r'"created_at": "[^"]*"', '"created_at": ""', text)
            text = re.sub(r'"seconds": [0-9.]+', '"seconds": 0', text)
            found[key] = hashlib.sha256(text.encode()).hexdigest()
    return found


def _digest(array: np.ndarray) -> str:
    array = np.ascontiguousarray(array)
    return hashlib.sha256(array.tobytes() + str(array.dtype).encode()).hexdigest()
