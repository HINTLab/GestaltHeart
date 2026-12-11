r"""Unconditional samples of PPCA-EM, in the sample format of the generation experiments.  CPU only.

    python -m experiments.baselines.sample_ppca_em --latents <latents> --split_file <split> --out_root <dir> \
        [--t_list 0:1:3:10:30] [--n 200]     ->  <out_root>/EM_T<t>/G/samples.npz

The fit of ``fit_ppca_em`` (31 slots, rank 384, residual variance scaled by 256) on every training case.  Sample i
draws x = mean + U (sqrt(variances) * e) + sqrt(sigma2_ml) * e', e ~ N(0, I_rank), e' ~ N(0, I_d), with numpy
``default_rng(i)``, as sample i of the generative model uses seed i.  U diag(sqrt(variances)) equals W up to a
rotation of z, so x follows mean + W z + eps.  The noise has the maximum-likelihood residual variance: the scaled one
only sets the shrinkage of the conditional mean.  Latent units throughout; slot k holds structure k + 1.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from experiments.baselines import ppca
from experiments.baselines.fit_ppca_em import RANK, SIGMA_SCALE, SLOTS, load_split_latents, parse_t_list

METHOD = "PPCA-EM (missing-data PPCA) fit on all train blocks; unconditional samples"


def draw(model: ppca.PPCAModel, n: int) -> np.ndarray:
    """``(n, S, *shape)`` float32 samples of a fitted model; sample i from ``default_rng(i)``."""
    mean = np.asarray(model.mean, dtype=np.float64)
    u = np.asarray(model.U, dtype=np.float64)
    root_variances = np.sqrt(np.maximum(np.asarray(model.variances, dtype=np.float64), 0.0))
    sigma2_ml = float(model.sigma2_ml)
    samples = np.empty((int(n), len(model.slots)) + tuple(model.shape), dtype=np.float32)
    for i in range(int(n)):
        rng = np.random.default_rng(i)
        x = (
            mean
            + u @ (root_variances * rng.standard_normal(u.shape[1]))
            + np.sqrt(sigma2_ml) * rng.standard_normal(mean.size)
        )
        samples[i] = x.reshape((len(model.slots),) + tuple(model.shape))
    return samples


def write_samples(
    latents: Path,
    split_file: Path,
    out_root: Path,
    t_values: Sequence[int],
    n: int,
    *,
    rank: int = RANK,
    sigma_scale: float = SIGMA_SCALE,
) -> None:
    start = time.time()
    shape = ppca.read_manifest_shape(latents, SLOTS)
    manifest = json.loads((Path(latents) / "manifest.json").read_text())
    train = sorted(json.loads(Path(split_file).read_text())["train"])
    samples = load_split_latents(latents, "train", train, shape)
    n_blocks = sum(len(v) for v in samples.values())
    print(f"[ppca-em samples] {len(train)} training cases, {n_blocks} latents", flush=True)
    for t in t_values:
        fit_start = time.time()
        model = ppca.fit(samples, train, SLOTS, rank=rank, iterations=t, sigma_scale=sigma_scale)
        if tuple(model.slots) != tuple(SLOTS) or tuple(model.shape) != shape:
            raise SystemExit("unexpected EM layout")
        fit_seconds = time.time() - fit_start
        drawn = draw(model, n)
        meta = {
            "created_at": datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds"),
            "method": METHOD,
            "T": t,
            "rank": rank,
            "sigma_scale_fit": sigma_scale,
            "sigma2_ml": float(model.sigma2_ml),
            "sigma2_scaled_not_used": float(model.sigma2),
            "noise": "sqrt(sigma2_ml)",
            "iterations_run": len(model.history),
            "stopped": model.stopped,
            "algorithm": model.algorithm,
            "n_train_cases": len(train),
            "n_train_blocks": n_blocks,
            "cache_root": str(latents),
            "seeds": "numpy default_rng(i), i = 0..n-1",
            "fit_seconds": round(fit_seconds, 1),
            "latent_mean": float(drawn.mean()),
            "latent_std": float(drawn.std()),
            "cache_latent_mean": manifest.get("latent_mean"),
            "cache_latent_std": manifest.get("latent_std"),
        }
        destination = Path(out_root) / f"EM_T{t}" / "G" / "samples.npz"
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            destination, latents=drawn, class_ids=np.asarray(SLOTS), seeds=np.arange(int(n)), meta=json.dumps(meta)
        )
        print(f"[ppca-em samples] T={t}: fit {fit_seconds:.0f} s -> {destination} ({time.time() - start:.0f} s)")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--latents", required=True, type=Path, help="the latents of every case (latents/)")
    parser.add_argument("--split_file", required=True, type=Path)
    parser.add_argument("--out_root", required=True, type=Path)
    parser.add_argument("--t_list", default="0:1:3:10:30", help="EM iterations, ':' or ',' separated")
    parser.add_argument("--n", type=int, default=200)
    args = parser.parse_args(argv)
    write_samples(args.latents, args.split_file, args.out_root, parse_t_list(args.t_list), args.n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
