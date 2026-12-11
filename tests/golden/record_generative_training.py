#!/usr/bin/env python3
"""Record the golden of training with the reference code: short runs of its training command on a CPU.

    python tests/golden/record_generative_training.py --reference <checkout of the tag `reference`> [--out <directory>]

For each run of ``generative_workspace.RUNS`` (GestaltHeart, GH (regression), GH (single-target) with the holdout of
the chambers, GestaltHeart without derived parents with the holdout of the chambers, missing as background, a
co-occurrence design with one-slot cases): the reference command trains a
small model on the synthetic latents for two or three epochs, with checkpoint selection at every epoch.  Stored
(``generative_training.json``): the metrics of every epoch, the files written, and of ``last.pt`` the weights, the
EMA weights and the optimizer state as digests, the records and the provenance.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from tests.golden import generative_workspace as workspace  # noqa: E402
from tests.golden import golden  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    reference = args.reference.resolve()
    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    env = {
        **os.environ,
        "MKL_CBWR": "AUTO,STRICT",
        "OMP_NUM_THREADS": "1",
        "PYTHONPATH": str(reference),
        "PYTHONDONTWRITEBYTECODE": "1",
        "WANDB_MODE": "disabled",
    }
    found = {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        paths = workspace.write(root)
        for name in workspace.RUNS:
            config = root / f"{name}.yaml"
            config.write_text(yaml.safe_dump(workspace.reference_config(name, paths)))
            run = root / "runs" / name
            command = [sys.executable, "-m", "gestaltheart.generative.train", "--config", str(config)]
            command += ["--output_dir", str(run), "--device", "cpu", "--num_workers", "0", "--no_wandb"]
            subprocess.run(command, cwd=reference, env=env, check=True, capture_output=True)
            found[name] = workspace.summary(run)
            print(f"{name}: {found[name]['files']}, last loss {found[name]['metrics'][-1].get('train/loss')}")
    import torch

    golden.save_json("generative_training", {"runs": found, "reference": commit, "torch": torch.__version__}, args.out)


if __name__ == "__main__":
    main()
