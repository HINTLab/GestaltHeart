r"""PPCA-EM for generation: one fit per iteration count T on the latents that the training cases show, and its 200
unconditional samples (``experiments.baselines.sample_ppca_em.draw``: sample i from numpy ``default_rng(i)``, the
noise with the maximum-likelihood residual variance).  Rank 384; T in ``EM_T``.  CPU.

    python -m experiments.simulated_fragments.generation.ppca_em --latents <latents> \
        --out <workdir>/generation/ppca_em [--t 30 ...]

Writes ``T<t>.npz``: ``latents`` [200, 10, 96, 96] float32, ``variances``, ``sigma2_ml``.  The fit sums float32
products, whose last bits depend on the BLAS threads: the paper's fits ran on 16 threads (AMD EPYC 7713).
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from experiments.baselines import ppca
from experiments.baselines.sample_ppca_em import draw
from experiments.simulated_fragments.baselines.ppca_em import read_samples
from experiments.simulated_fragments.generation import EM_RANK, EM_SIGMA_SCALE, EM_T, SAMPLES
from experiments.simulated_fragments.structures import STRUCTURE_IDS


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--latents", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--t", type=int, nargs="*", default=list(EM_T))
    args = parser.parse_args(argv)
    samples = read_samples(args.latents, "train")
    cases = sorted(samples)
    args.out.mkdir(parents=True, exist_ok=True)
    for t in args.t:
        started = time.monotonic()
        model = ppca.fit(samples, cases, STRUCTURE_IDS, rank=EM_RANK, iterations=t, sigma_scale=EM_SIGMA_SCALE)
        latents = draw(model, SAMPLES)
        if not np.isfinite(latents).all():
            raise RuntimeError(f"T={t}: samples are not finite")
        temporary = args.out / f"T{t}.tmp.npz"
        np.savez_compressed(
            temporary, latents=latents, variances=np.asarray(model.variances), sigma2_ml=np.array(model.sigma2_ml)
        )
        temporary.replace(args.out / f"T{t}.npz")
        record = {"t": t, "seconds": time.monotonic() - started, "sigma2_ml": float(model.sigma2_ml)}
        record["blocks"] = sum(len(v) for v in samples.values())
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
