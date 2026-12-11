"""Checkpoint selection (``selection.selection_scores``): complete validation cases and score the completed latents.

Ported from the reference (``test_generation_gate.py``), with the assertions of the reference.  Checked here: the
scores repeat for a fixed seed, a collapsed model is detected (no spread across cases, rho = 0), an oracle reaches
rho = 1, only the slots a case observes are scored, and with the parent rules a derived parent is never scored and
leaves the conditions when one of its parts is the target.

The reference ran on 6 slots and a table of derived parents given to the gate (slot 6 a parent of slots 1 and 2).
Selection here runs on the 31 slots, with the derived parents of ``structures``: the cases observe slots 1 to 6
(the others are unobserved), and the parent rules are tried on an ImageCAS case (the derived heart, slot 14, a
parent of its six parts) and on a TotalSeg case, whose heart is annotated, not derived.
"""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, Dataset

from gestaltheart import structures
from gestaltheart.generative.data import collate, expected_annotated
from gestaltheart.generative.model import Denoiser, ModelConfig
from gestaltheart.generative.selection import selection_scores

TINY = dict(
    num_slots=31, tokens=8, channels=4, dim=32, heads=2, dim_head=16, mlp_ratio=2, within_depth=1, summary_tokens=2,
    global_depth=1, decoder_depth=1,
)  # fmt: skip
CPU = torch.device("cpu")
FIRST_SIX = tuple(range(1, 7))


class TinyCache(Dataset):
    """Cases observing ``slots`` (one of them missing when ``missing_slot`` is a position), of dataset ``dataset``."""

    def __init__(
        self, n: int = 8, missing_slot: int | None = None, slots=FIRST_SIX, dataset: int = 0, mirror: bool = False
    ) -> None:
        self.items = []
        for i in range(n):
            observed = torch.zeros(31, dtype=torch.bool)
            observed[[s - 1 for s in slots]] = True
            if missing_slot is not None:
                observed[missing_slot] = False
            latents = torch.randn(31, 8, 4) * (1.0 if mirror else 0.5 + 0.1 * i)
            if mirror:  # slot 1 is an exact copy of slot 2, so a predictor that reads slot 2 is perfect
                latents[0] = latents[1]
            latents = torch.where(observed[:, None, None], latents, torch.zeros_like(latents))
            self.items.append(
                {"latents": latents, "observed": observed, "dataset": torch.tensor(dataset), "case_name": f"case_{i}"}
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> dict:
        return self.items[index]


def _loader(dataset: Dataset) -> DataLoader:
    return DataLoader(dataset, batch_size=2, collate_fn=collate)


class CollapseStub(Denoiser):
    """Always emit zeros as the denoised output: every case, every target."""

    def forward(self, x, sigma, condition, target):
        return torch.zeros_like(x)


class MirrorStub(Denoiser):
    """Predict every slot as the current content of slot 2: on the mirror cases, an oracle for slot 1."""

    def forward(self, x, sigma, condition, target):
        return x[:, 1:2].expand_as(x).clone()


class RecordingStub(Denoiser):
    """Emit zeros and record the (condition, target) masks the sampler passes in."""

    def forward(self, x, sigma, condition, target):
        self.calls.append((condition[0].clone().cpu(), target[0].clone().cpu()))
        return torch.zeros_like(x)


def test_selection_is_deterministic() -> None:
    torch.manual_seed(0)
    model = Denoiser(ModelConfig(**TINY)).eval()
    loader = _loader(TinyCache(4))
    options = dict(device=CPU, num_steps=2, max_cases=4, seed=1234, target_slots=[1, 2])
    a = selection_scores(model, loader, **options)
    b = selection_scores(model, loader, **options)
    for key in ("gen_relmse", "gen_cos", "gen_inter_case_std", "gen_rho", "gen_cases"):
        assert a[key] == b[key], (key, a[key], b[key])


def test_selection_detects_collapse() -> None:
    model = CollapseStub(ModelConfig(**TINY)).eval()
    scores = selection_scores(
        model, _loader(TinyCache(4)), device=CPU, num_steps=2, max_cases=4, seed=1234, target_slots=[1, 2]
    )
    assert scores["gen_inter_case_std"] < 1e-6, scores
    # A case-independent prediction is orthogonal to the case-centered truth by construction, so rho is exactly 0:
    # rho measures only the case-specific part of the sample, which gen_relmse mixes with the class mean.
    assert abs(scores["gen_rho"]) < 1e-6, scores["gen_rho"]


def test_rho_reaches_one_for_an_oracle() -> None:
    model = MirrorStub(ModelConfig(**TINY)).eval()
    scores = selection_scores(
        model, _loader(TinyCache(8, mirror=True)), device=CPU, num_steps=16, max_cases=8, seed=1234, target_slots=[1]
    )
    assert scores["gen_rho"] > 0.99, scores["gen_rho"]


def test_only_observed_targets_are_scored() -> None:
    model = Denoiser(ModelConfig(**TINY)).eval()
    scores = selection_scores(
        model,
        _loader(TinyCache(4, missing_slot=5)),
        device=CPU,
        num_steps=2,
        max_cases=4,
        seed=1234,
        target_slots=[1, 6],
    )
    assert "gen_relmse/class_06" not in scores, scores.keys()
    assert "gen_relmse/class_01" in scores


def test_parent_rules() -> None:
    """With the parent rules, selection applies the parent rules of training and of the evaluation."""
    parent = structures.HEART
    parts = set(structures.DATASETS[0].derived_parents[parent])
    imagecas = expected_annotated(derived_parents=True)[0]
    model = RecordingStub(ModelConfig(**TINY)).eval()
    model.calls = []
    loader = _loader(TinyCache(4, slots=imagecas, dataset=0))
    options = dict(device=CPU, num_steps=2, max_cases=4, seed=1234)
    scores = selection_scores(model, loader, parent_rules=True, **options)
    assert f"gen_relmse/class_{parent:02d}" not in scores, scores.keys()  # a derived parent is never scored
    for slot in imagecas:
        if slot != parent:
            assert f"gen_relmse/class_{slot:02d}" in scores, slot
    seen = set()
    for condition, target in model.calls:
        slot = int(torch.nonzero(target).flatten()[0]) + 1
        assert slot != parent
        # the parent is hidden when one of its parts is the target and kept otherwise
        assert bool(condition[parent - 1]) == (slot not in parts), (slot, condition)
        seen.add(slot)
    assert seen == set(imagecas) - {parent}, seen
    # without the parent rules, and for a dataset whose heart is annotated, the heart is scored
    assert f"gen_relmse/class_{parent:02d}" in selection_scores(model, loader, **options)
    totalseg = _loader(TinyCache(4, slots=expected_annotated(derived_parents=True)[2], dataset=2))
    assert f"gen_relmse/class_{parent:02d}" in selection_scores(model, totalseg, parent_rules=True, **options)
