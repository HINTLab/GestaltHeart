#!/usr/bin/env python3
"""Record the golden training examples with the reference code (``losses.split_masks``).

    python tests/golden/record_generative_examples.py --reference <checkout of the tag `reference`> [--out <directory>]

For each kind of ``generative_examples_inputs.KINDS`` (the mixtures of the paper's configurations): 1,024 synthetic
rows, drawn in 64 batches of 16 with one seeded generator, as in training.  Stored: the rows, the condition and target
masks, and the shares of every batch.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import generative_examples_inputs as inputs  # noqa: E402
import golden  # noqa: E402


def record(split_masks, derived_parents, index: int, name: str, kind: dict) -> dict[str, np.ndarray]:
    observed, dataset = inputs.rows(kind["rows"], inputs.SEED + index)
    generator = torch.Generator().manual_seed(inputs.SEED + 1000 + index)
    conditions, targets, shares = [], [], []
    for start in range(0, len(observed), inputs.BATCH):
        batch = torch.from_numpy(observed[start : start + inputs.BATCH])
        condition, target, share = split_masks(
            batch,
            source_ids=torch.from_numpy(dataset[start : start + inputs.BATCH]),
            class_ids=list(range(1, 32)),
            source_class_sets={int(k): v for k, v in kind["annotated"].items()},
            mask_policy=kind["mask_policy"],
            random_k_max=kind.get("random_k_max", 3),
            p_keep=0.75,
            pi_single=0.25,
            pi_joint=kind.get("pi_joint", 0.25),
            generator=generator,
            derived_parents=derived_parents if kind["rules"] else None,
            min_available=kind.get("min_available", 2),
        )
        conditions.append(condition.numpy())
        targets.append(target.numpy())
        shares.append(share)
    return {
        "observed": observed,
        "dataset": dataset,
        "condition": np.concatenate(conditions),
        "target": np.concatenate(targets),
        "shares": np.asarray(json.dumps(shares)),
        "after": torch.rand(4, generator=generator).numpy(),  # the state of the generator after the draws
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()

    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    import gestaltheart
    from gestaltheart.generative.losses import split_masks
    from gestaltheart.generative.source_masks import DERIVED_PARENTS_MM

    if not Path(gestaltheart.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {gestaltheart.__file__}, not from {reference}")
    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    arrays = {"meta": np.asarray(json.dumps({"reference": commit, "torch": torch.__version__}))}
    for index, (name, kind) in enumerate(inputs.KINDS.items()):
        for key, value in record(split_masks, DERIVED_PARENTS_MM, index, name, kind).items():
            arrays[f"{name}__{key}"] = value
        targets, conditions = int(arrays[f"{name}__target"].sum()), int(arrays[f"{name}__condition"].sum())
        print(f"{name}: {targets} targets, {conditions} conditions")
    print(golden.save("generative_examples", arrays, args.out))


if __name__ == "__main__":
    main()
