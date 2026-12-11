"""Synthetic inputs of the goldens of the generation commands (``record_generation_loops.py``), and the stand-ins of
the tokenizer and of the generative models.

A tree of point metadata (the shared grid reads the training cases), a tree of latents of validation, test and
training cases, and the samples of ``generation_inputs``.  A latent follows the convention of ``generation_inputs``:
its entry [0, 0] rolls the synthetic heart of ``rules_inputs`` along the first axis (9: no structure), so that the
stand-in decoder turns latents into hearts that differ.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from tests.golden import generation_inputs, golden
from tests.golden.standin import StandInDenoiser

SLOTS = generation_inputs.SLOTS
TOKENS = CHANNELS = 2
SEEDS = np.arange(100, 100 + generation_inputs.NUM_SAMPLES)
ANNOTATED = {
    "imagecas": (3, 4, 5, 6, 7, 8, 9, 10, 13, 14, 15),
    "whs3d": (3, 4, 5, 7, 9, 10, 11, 12, 14, 15),
    "totalseg": (1, 2, 6, 8, 14, 15),
    "zenodo_hd": (4, 9, 10, *range(16, 32)),
}
# case -> (split, slots it lacks); the split file lists the cases of a split in this order
CASES = {
    "whs3d__v2": ("val", ()),
    "totalseg__v6": ("val", ()),
    "imagecas__v1": ("val", ()),
    "totalseg__v3": ("val", ()),
    "imagecas__v4": ("val", (5,)),
    "zenodo_hd__v5": ("val", ()),
    "whs3d__v7": ("val", (11,)),
    "imagecas__t2": ("test", ()),
    "imagecas__t1": ("test", ()),
    "totalseg__t3": ("test", ()),
    "imagecas__r1": ("train", ()),
    "whs3d__r2": ("train", ()),
    "totalseg__r3": ("train", (2,)),
    "imagecas__r4": ("train", (5, 13)),
    "zenodo_hd__r5": ("train", ()),
    "totalseg__r6": ("train", ()),
}
TOKENIZER = "outputs/tokenizer.ckpt"  # a path only: the stand-in loaders read nothing


def build(root: Path) -> dict[str, Path]:
    """Write the trees under ``root``; returns the paths ``points``, ``latents``, ``samples``, ``tokenizer``."""
    root = Path(root)
    paths = {"points": root / "points", "latents": root / "latents", "samples": root / "samples.npz"}
    paths["tokenizer"] = root / TOKENIZER
    rng = np.random.default_rng(23)
    split = {"train": [], "val": [], "test": []}
    for case, (part, lacking) in CASES.items():
        split[part].append(case)
        metadata = {"voxel_mm": float(rng.uniform(0.3, 1.5)), "scale_factor": float(rng.uniform(0.003, 0.01))}
        (paths["points"] / case).mkdir(parents=True)
        (paths["points"] / case / "metadata.json").write_text(json.dumps(metadata))
        for slot in (s for s in ANNOTATED[case.split("__")[0]] if s not in lacking):
            latent = rng.normal(size=(TOKENS, CHANNELS))
            latent[0, 0] = rng.integers(-3, 4) if rng.uniform() > 0.1 else generation_inputs.EMPTY
            (paths["latents"] / part / case).mkdir(parents=True, exist_ok=True)
            np.save(paths["latents"] / part / case / f"class_{slot:02d}.npy", latent.astype(np.float16))
    (paths["points"] / "split_v1.json").write_text(json.dumps(split))
    manifest = {"class_ids": SLOTS, "tokens_per_part": TOKENS, "channels": CHANNELS}
    manifest.update(cache_tokens=TOKENS, cache_dim=CHANNELS, exclude_source_class_ids=None)
    (paths["latents"] / "manifest.json").write_text(json.dumps(manifest))
    np.savez(paths["samples"], latents=generation_inputs.latents(), class_ids=np.asarray(SLOTS), seeds=SEEDS)
    return paths


def decode(latents, slot_ids=None) -> np.ndarray:
    """The stand-in decoder: ``(48, 48, 48, k)`` of the listed slots (all by default), whatever the grid."""
    z = latents.detach().cpu().float().numpy() if torch.is_tensor(latents) else np.asarray(latents)
    return generation_inputs.decode(z, SLOTS, None if slot_ids is None else [int(s) for s in slot_ids])


def denoiser_weight() -> torch.Tensor:
    return torch.randn(len(SLOTS), TOKENS, CHANNELS, generator=torch.Generator().manual_seed(11)) * 0.3


def regression_output(weight: torch.Tensor, x, condition, target) -> torch.Tensor:
    """The stand-in regression model: every slot reads the others and both masks."""
    x = x.to(torch.float32)
    others = torch.zeros_like(x)
    for shift in range(1, x.shape[1]):
        others = others + x.roll(shift, dims=1) / (shift + 3.0)
    role = condition[:, :, None, None].to(torch.float32) + 2.0 * target[:, :, None, None].to(torch.float32)
    return 0.5 * x + weight * others + 0.2 * role * weight


class Regression(torch.nn.Module):
    """The stand-in regression model, called as the rewrite calls one."""

    regression = True

    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(denoiser_weight(), requires_grad=False)

    def forward(self, x, condition, target):
        return regression_output(self.weight, x, condition, target)


class StandInTokenizer(torch.nn.Module):
    """What the commands read from the tokenizer, under the names of both packages."""

    def __init__(self) -> None:
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self.slot_ids = self.class_ids = tuple(SLOTS)
        self.codec_tokens = self.cache_tokens = TOKENS
        self.codec_dim = self.cache_dim = CHANNELS


def reference_models(acm_kind: str) -> tuple[torch.nn.Module, torch.nn.Module]:
    """The stand-in diffusion and regression models with the attributes that the reference reads."""
    config = SimpleNamespace(
        num_parts=len(SLOTS), tokens_per_part=TOKENS, channels=CHANNELS, residual_prior_enabled=False
    )

    class Diffusion(StandInDenoiser):
        sigma_min, sigma_max, condition_sigma_scale = 0.0, float("inf"), 0.0

        def round_sigma(self, sigma):
            return torch.as_tensor(sigma)

    class ReferenceRegression(Regression):
        model_kind = acm_kind

    diffusion, regression = Diffusion(denoiser_weight()), ReferenceRegression()
    diffusion.config = regression.config = config
    return diffusion, regression


def fingerprints(directory: Path, base: Path) -> dict[str, str]:
    """Every file under ``directory``: JSON as text without its creation time, arrays by digest, the ``meta`` of an
    npz as JSON text; ``base`` is written ``<root>``."""
    found = {}
    for path in sorted(p for p in Path(directory).rglob("*") if p.is_file()):
        key = str(path.relative_to(directory))
        if path.suffix == ".npz":
            with np.load(path) as archive:
                entry = {k: golden.digest(archive[k]) for k in sorted(archive.files) if k != "meta"}
                if "meta" in archive.files:
                    entry["meta"] = str(archive["meta"])
            found[key] = json.dumps(entry).replace(str(base), "<root>")
        else:
            content = json.loads(path.read_text())
            content["created_at"] = "<time>"
            found[key] = json.dumps(content).replace(str(base), "<root>")
    return found
