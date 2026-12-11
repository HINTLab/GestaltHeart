"""The latents of the simulated fragments equal the tensors that the paper's runs trained and sampled from.

Needs ``GESTALTHEART_REAL_DATA`` with ``simulated_fragments_latents`` (the latents of the tokenizer of the simulated
fragments) and ``simulated_fragments_runs`` (the directory of the paper's runs); skipped otherwise.
"""

from __future__ import annotations

import json

import pytest
import torch

from experiments.simulated_fragments import data
from experiments.simulated_fragments.structures import STRUCTURE_IDS
from tests.golden.real_cases import load_paths

PATHS = load_paths()
REAL = pytest.mark.skipif(
    PATHS is None or "simulated_fragments_runs" not in PATHS, reason="GESTALTHEART_REAL_DATA is not set"
)
# the runs that prepared the training tensors: the fragments, and every label (GH (all labels))
PREPARED = {False: "imagecas_stage2_mm10_t36_seed42_20261006_decoderfix", True: "imagecas_full10_j1b_20261012"}


def test_shown_structures() -> None:
    shown = data.shown_structures("train")
    assert len(shown) == 798 and sum(len(ids) for ids in shown.values()) == 4597
    counts = [sum(slot_id in ids for ids in shown.values()) for slot_id in STRUCTURE_IDS]
    assert counts == [463, 463, 56, 742, 463, 335, 463, 463, 407, 742]
    assert all(ids == list(STRUCTURE_IDS) for ids in data.shown_structures("test").values())


@pytest.mark.slow
@REAL
@pytest.mark.parametrize("all_labels", [False, True])
def test_training_latents_and_scale(all_labels: bool) -> None:
    run = PATHS["simulated_fragments_runs"] / PREPARED[all_labels] / "prepared"
    mine = data.read_split(PATHS["simulated_fragments_latents"], "train", all_labels=all_labels)
    stored = torch.load(run / "train.pt", map_location="cpu", weights_only=False)
    assert mine.cases == list(stored["cases"]) and list(stored["class_ids"]) == list(STRUCTURE_IDS)
    assert torch.equal(mine.observed, stored["available"])
    assert torch.equal(mine.latents, stored["z"])
    scale = json.loads((run / "scale.json").read_text())
    assert data.latent_scale(mine) == {key: scale[key] for key in ("latent_std", "latent_mean", "values")}


@pytest.mark.slow
@REAL
@pytest.mark.parametrize("split", ["val", "test"])
def test_evaluation_latents(split: str) -> None:
    run = PATHS["simulated_fragments_runs"] / PREPARED[False] / "prepared"
    mine = data.read_split(PATHS["simulated_fragments_latents"], split)
    stored = torch.load(run / f"{split}.pt", map_location="cpu", weights_only=True)
    assert mine.cases == list(stored["cases"])
    assert bool(stored["available"].all()) and bool(mine.observed.all())
    assert torch.equal(mine.latents, stored["z"])
