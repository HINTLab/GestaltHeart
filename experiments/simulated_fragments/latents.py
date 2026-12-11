r"""The latents of the simulated fragments: the tokenizer of the ten structures encodes every case once.  GPU.

    python -m experiments.simulated_fragments.latents --tokenizer <tokenizer checkpoint> --points <point data> \
        --out <workdir>/latents [--splits train val test] [--cases <case> ...]

Writes ``<out>/<split>/<case>/class_NN.npy``: the ``[96, 96]`` float32 latent of each of the ten structures, which
``data.read_split`` reads (Stage 2 never opens the latents of the structures that a training case does not show).
The paper's run encoded as follows, which ``gestaltheart.tokenizer.encode`` (the four datasets) does not:

- every split draws its surface points as the validation cases of the tokenizer do, from the generator of the
  FNV-1a hash of the case name plus seed 42 (``gestaltheart.tokenizer.data.case_generator``), so the training
  latents are reproducible too;
- the queries of the data of ``configs/tokenizer/simulated_fragments.yaml`` (8,192 per structure, its near and
  volume fractions) are drawn and not used: they advance the generator between the structures;
- float32 encoding with TF32 off, stored in float32 (float16 would move the decoded surfaces by more than the
  tolerance that the run allowed).

The cases are those of ``protocol/splits.json``.  A case whose ten files exist is skipped.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from experiments.simulated_fragments.decode import load_fragment_tokenizer
from experiments.simulated_fragments.structures import PROTOCOL, STRUCTURE_IDS
from gestaltheart.tokenizer.data import PointDataset, case_generator

SURFACE_COUNT = 16384
QUERY_COUNT = 8192
NEAR_FRACTION = (0.5, 0.5, 0.5, 0.58, 0.5, 0.58, 0.5, 0.5, 0.7, 0.5)
VOLUME_FRACTION = (0.25, 0.25, 0.25, 0.18, 0.25, 0.18, 0.25, 0.25, 0.1, 0.25)
SEED = 42


class SeededPointDataset(PointDataset):
    """``PointDataset`` whose training cases draw their points as the validation cases do."""

    def _generator(self, case_name: str, index: int) -> np.random.Generator:
        return case_generator(case_name, self.seed)


def dataset(points: Path, split: str) -> SeededPointDataset:
    return SeededPointDataset(
        points,
        split=split,
        split_file=PROTOCOL / "splits.json",
        slot_ids=STRUCTURE_IDS,
        surface_count=SURFACE_COUNT,
        query_count=QUERY_COUNT,
        near_fraction=NEAR_FRACTION,
        volume_fraction=VOLUME_FRACTION,
        seed=SEED,
        datasets=["imagecas"],
        excluded_slots={"imagecas": [14]},
    )


@torch.no_grad()
def encode_case(tokenizer: torch.nn.Module, item: dict) -> np.ndarray:
    """``[10, 96, 96]`` float32: the latents of one item of ``dataset``."""
    if not bool(item["present"].all()):
        raise ValueError(f"{item['case_name']}: every ImageCAS case annotates the ten structures")
    device = next(tokenizer.parameters()).device
    latents = tokenizer.encode(item["points"][None].to(device))[0].float().cpu().numpy()
    if latents.shape != (len(STRUCTURE_IDS), 96, 96) or not np.isfinite(latents).all():
        raise RuntimeError(f"{item['case_name']}: latents {latents.shape} are not finite [10, 96, 96]")
    return latents


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--points", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "test"])
    parser.add_argument("--cases", nargs="*", default=None, help="default: every case of the splits")
    args = parser.parse_args(argv)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    tokenizer, _ = load_fragment_tokenizer(args.tokenizer, device)
    for split in args.splits:
        cases = dataset(args.points, split)
        for index, case in enumerate(cases.case_names):
            if args.cases is not None and case not in args.cases:
                continue
            destination = args.out / split / case
            if all((destination / f"class_{slot:02d}.npy").exists() for slot in STRUCTURE_IDS):
                continue
            latents = encode_case(tokenizer, cases[index])
            destination.mkdir(parents=True, exist_ok=True)
            for position, slot in enumerate(STRUCTURE_IDS):
                temporary = destination / f"class_{slot:02d}.tmp.npy"
                np.save(temporary, np.ascontiguousarray(latents[position], dtype=np.float32), allow_pickle=False)
                temporary.replace(destination / f"class_{slot:02d}.npy")
            print(f"{split}/{case}", flush=True)


if __name__ == "__main__":
    main()
