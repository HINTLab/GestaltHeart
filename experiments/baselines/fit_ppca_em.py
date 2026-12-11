r"""PPCA-EM fitted on every training case, and its conditional means for the completion experiments.  CPU only.

    python -m experiments.baselines.fit_ppca_em --latents <latents> --split_file <split> --split val \
        --out_root <dir> [--t_list 0:1:3:10:30]

The model is the one that ``sample_ppca_em`` samples from: all 31 slots, rank 384, residual variance scaled by 256,
T in {0, 1, 3, 10, 30} EM iterations.  For each T, under ``<out_root>/T<t>`` (validation) or
``<out_root>/<split>/T<t>``, one ``<case>.npz`` per request kind (keys ``class_XX``, float16, in latent units):

  holdout_G6   ImageCAS cases: the six chamber structures {3, 4, 5, 7, 9, 10} from {6, 8, 13, 15}; this fit sees the
               chambers of ImageCAS, it is the upper bound of the holdout chambers
  holdout_G2   ImageCAS cases: PV (6) and LAA (8) from {3, 4, 5, 7, 9, 10, 13, 14, 15}
  natmiss      every case: each structure of 1 to 13 and 16 to 31 that the case does not annotate, from every slot it
               carries (derived parents included), as in whole-heart completion

and ``manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

from experiments.baselines import ppca
from experiments.completion.holdout import GROUPS, condition_pool
from gestaltheart import structures
from gestaltheart.evaluation.latents import read_latents

SLOTS = structures.SLOT_IDS
STRUCTURES = structures.STRUCTURE_IDS
RANK = 384
SIGMA_SCALE = 256.0
# the holdout requests, by their key in the files: (conditions, the withheld structures), as in the holdout
HOLDOUT = {key: (tuple(condition_pool(slots)), slots) for key, slots in GROUPS.values()}
WHOLE_HEART_REQUEST = "targets = fine classes 1..13, 16..31 the case does not label; condition = every class it labels"


def parse_t_list(text: str) -> list[int]:
    return [int(x) for x in text.replace(":", ",").split(",")]


def load_split_latents(latents: Path, split: str, cases: Sequence[str], shape: tuple[int, int]) -> dict:
    return {c: {s: v.reshape(shape) for s, v in read_latents(latents, split, c).items()} for c in cases}


def requests(case: str, latents: dict[int, np.ndarray]) -> dict[str, tuple[dict[int, np.ndarray], list[int]]]:
    """kind -> (conditions, targets) of one held-out case."""
    found = {}
    if case.startswith("imagecas__"):
        for group, (pool, targets) in HOLDOUT.items():
            conditions = {s: latents[s] for s in pool if s in latents}
            wanted = [s for s in targets if s in latents]
            if conditions and wanted:
                found[f"holdout_{group}"] = (conditions, wanted)
    missing = [s for s in STRUCTURES if s not in latents]
    if missing:
        found["natmiss"] = (dict(latents), missing)
    return found


def write_conditional_means(
    latents: Path,
    split_file: Path,
    split: str,
    out_root: Path,
    t_values: Sequence[int],
    *,
    rank: int = RANK,
    sigma_scale: float = SIGMA_SCALE,
) -> None:
    """Fit once per T on the training cases and write the conditional means of the cases of ``split``."""
    start = time.time()
    shape = ppca.read_manifest_shape(latents, SLOTS)
    cases_of = json.loads(Path(split_file).read_text())
    train = sorted(cases_of["train"])
    samples = load_split_latents(latents, "train", train, shape)
    held_cases = sorted(cases_of[split])
    held = load_split_latents(latents, split, held_cases, shape)
    print(f"[ppca-em] {len(train)} training cases; {len(held)} {split} cases", flush=True)
    for t in t_values:
        fit_start = time.time()
        model = ppca.fit(samples, train, SLOTS, rank=rank, iterations=t, sigma_scale=sigma_scale)
        root = Path(out_root) / (f"T{t}" if split == "val" else f"{split}/T{t}")
        counts = {"holdout_G6": 0, "holdout_G2": 0, "natmiss": 0}
        for case, parts in held.items():
            for kind, (conditions, targets) in requests(case, parts).items():
                completed = ppca.predict(model, conditions, targets)
                (root / kind).mkdir(parents=True, exist_ok=True)
                arrays = {f"class_{s:02d}": np.asarray(completed[s], dtype=np.float16) for s in targets}
                np.savez(root / kind / f"{case}.npz", **arrays)
                counts[kind] += 1
        manifest = _manifest(model, t, rank, sigma_scale, split, train, held, counts, latents, fit_start)
        root.mkdir(parents=True, exist_ok=True)
        (root / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
        print(f"[ppca-em] T={t}: {counts} ({manifest['fit_seconds']} s, total {time.time() - start:.0f} s)")


def _manifest(model, t, rank, sigma_scale, split, train, held, counts, latents, fit_start) -> dict[str, Any]:
    return {
        "created_at": datetime.now(ZoneInfo("UTC")).isoformat(timespec="seconds"),
        "T": t,
        "rank": rank,
        "sigma_scale": sigma_scale,
        "sigma2_ml": float(model.sigma2_ml),
        "sigma2_used": float(model.sigma2),
        "iterations_run": len(model.history),
        "stopped": model.stopped,
        "algorithm": model.algorithm,
        "n_train_cases": len(train),
        "split": split,
        "n_cases": len(held),
        "requests_written": counts,
        "holdout_requests": {k: [list(a), list(b)] for k, (a, b) in HOLDOUT.items()},
        "natmiss_request": WHOLE_HEART_REQUEST,
        "cache_root": str(latents),
        "fit_seconds": round(time.time() - fit_start, 1),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--latents", required=True, type=Path, help="the latents of every case (latents/)")
    parser.add_argument("--split_file", required=True, type=Path)
    parser.add_argument("--split", default="val", choices=("val", "test"))
    parser.add_argument("--out_root", required=True, type=Path)
    parser.add_argument("--t_list", default="0:1:3:10:30", help="EM iterations, ':' or ',' separated")
    args = parser.parse_args(argv)
    write_conditional_means(args.latents, args.split_file, args.split, args.out_root, parse_t_list(args.t_list))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
