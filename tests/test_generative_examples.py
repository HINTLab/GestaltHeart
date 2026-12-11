"""Training examples: the modes, the parent rules, rows with one observed slot, what each dataset annotates.

Ported from the reference (``test_task_sampling.py``, ``test_parent_rules.py``, ``test_single_structure_cases.py``,
``test_source_masks.py``), with the assertions of the reference, on the 31 slots.  The mixtures that drew
``source_like`` rows are replaced by mixtures of the modes that remain; single-target rows alone are a mixture of
``single`` alone (the simulated fragments, without parents).
"""

from __future__ import annotations

from collections import Counter

import pytest
import torch

from gestaltheart import structures
from gestaltheart.generative import train
from gestaltheart.generative.data import (
    annotated_by_dataset,
    check_annotated,
    expected_annotated,
    keeps_derived_parents,
    read_manifest,
)
from gestaltheart.generative.examples import ExamplePolicy, apply_parent_rules, draw_examples
from gestaltheart.generative.loss import DiffusionLoss
from gestaltheart.generative.model import Denoiser, ModelConfig

ANNOTATED = expected_annotated(derived_parents=True)  # dataset index -> slot ids, the derived parents included
DERIVED = {d: dict(dataset.derived_parents) for d, dataset in enumerate(structures.DATASETS)}
CHAMBERS = (3, 4, 5, 7, 9, 10)


def _rows(datasets: list[int], table=ANNOTATED) -> tuple[torch.Tensor, torch.Tensor]:
    observed = torch.zeros(len(datasets), 31, dtype=torch.bool)
    for row, d in enumerate(datasets):
        observed[row, [s - 1 for s in table[d]]] = True
    return observed, torch.tensor(datasets, dtype=torch.long)


def _draw(mixture, observed, dataset, seed=0, annotated=ANNOTATED, **options):
    policy = ExamplePolicy(mixture, **options)
    return draw_examples(policy, observed, dataset, annotated, torch.Generator().manual_seed(seed))


def _ids(row: torch.Tensor) -> set[int]:
    return {int(i) + 1 for i in torch.nonzero(row, as_tuple=False).flatten()}


# ---------------------------------------------------------------- test_task_sampling.py
MIXED = {"single": 0.4, "random_k": 0.4, "joint": 0.2}


def test_masks_never_escape_available() -> None:
    observed, dataset = _rows([0, 1, 2, 3])
    for mixture in ({"random_k": 1.0}, {"joint": 1.0}, {"varlen_joint": 1.0}, {"csdi_ratio": 1.0}, MIXED):
        for parent_rules in (False, True):
            condition, target, _ = _draw(mixture, observed, dataset, parent_rules=parent_rules)
            assert not bool((condition & ~observed).any())
            assert not bool((target & ~observed).any())


def test_condition_and_target_disjoint() -> None:
    observed, dataset = _rows([0] * 8 + [1] * 8 + [2] * 8)
    condition, target, _ = _draw(MIXED, observed, dataset, seed=1)
    assert not bool((condition & target).any())


def test_joint_mode_has_no_condition() -> None:
    observed, dataset = _rows([0] * 8)
    condition, target, shares = _draw({"joint": 1.0}, observed, dataset)
    assert bool((condition.sum(dim=1) == 0).all()), condition.sum(dim=1)
    assert bool((target == observed).all())
    assert abs(shares["joint"] - 1.0) < 1e-9


def test_fallback_is_counted_not_hidden() -> None:
    """A mode that cannot split a row (two random targets of two observed slots) falls back to one target."""
    observed = torch.zeros(16, 31, dtype=torch.bool)
    observed[:, [3, 8]] = True
    _, _, shares = _draw({"random_k": 1.0}, observed, torch.full((16,), 3))
    assert shares["fallback_to_single"] > 0.0, shares
    assert abs(shares["single"] - 1.0) < 1e-9, shares


def test_realised_shares_roughly_match_policy() -> None:
    observed, dataset = _rows([0] * 1000)
    _, _, shares = _draw(MIXED, observed, dataset, seed=123)
    for mode, want in MIXED.items():
        assert abs(shares[mode] - want) < 0.05, f"{mode}: got {shares[mode]}, want {want} ±0.05 ({shares})"
    assert shares["fallback_to_single"] == 0.0, shares


def test_random_k_respects_max() -> None:
    observed, dataset = _rows([0] * 32)
    _, target, shares = _draw({"random_k": 1.0}, observed, dataset, seed=7, random_k_max=3)
    counts = target.sum(dim=1)
    assert int(counts.min()) >= 2, counts
    assert int(counts.max()) <= 3, counts
    assert abs(shares["random_k"] - 1.0) < 1e-9


def test_bad_policy_rejected() -> None:
    for bad in ({"nope": 1.0}, {"single": -0.1}, {"single": 0.0, "random_k": 0.0, "joint": 0.0}):
        with pytest.raises(ValueError):
            ExamplePolicy(bad)
    # single alone trained only on the simulated fragments: no parents, and a condition in every row
    for options in ({"parent_rules": True}, {"min_observed": 1}):
        with pytest.raises(ValueError):
            ExamplePolicy({"single": 1.0}, **options)


def test_single_alone_is_one_target_and_every_other_slot() -> None:
    """``test_default_policy_is_pure_single`` and ``test_default_loss_path_still_uses_split_single_target`` of the
    reference (single alone was its default): one target, every other observed slot a condition; no mode is drawn,
    so the targets are the row-by-row draws of ``split_single_target``.  Any slot layout without parents (six here)."""
    observed = torch.zeros(4, 6, dtype=torch.bool)
    observed[:, :4] = True
    unknown = torch.full((4,), -1, dtype=torch.long)
    condition, target, shares = draw_examples(
        ExamplePolicy({"single": 1.0}), observed, unknown, None, torch.Generator().manual_seed(0)
    )
    assert bool((target.sum(dim=1) == 1).all())
    assert bool((condition.sum(dim=1) == observed.sum(dim=1) - 1).all())
    assert shares["single"] == 1.0 and shares["fallback_to_single"] == 0.0
    generator = torch.Generator().manual_seed(0)
    picks = [int(torch.randint(4, (), generator=generator)) for _ in range(4)]
    assert torch.nonzero(target)[:, 1].tolist() == picks


def test_parent_rules_need_the_31_slots() -> None:
    observed = torch.ones(2, 10, dtype=torch.bool)
    with pytest.raises(ValueError, match="31 slots"):
        draw_examples(ExamplePolicy({"varlen_joint": 1.0}, parent_rules=True), observed, torch.zeros(2), None)


def test_csdi_ratio_target_counts() -> None:
    """CSDI masking: n_t = round(r * n), r ~ U(0, 1), at least one target.  For n available parts the
    target count is 1 with probability 1.5 / n, k = 2 .. n-1 with 1 / n each and n (no condition) with 0.5 / n."""
    rows, n = 6000, 10  # ImageCAS: ten eligible slots (the derived heart is not one)
    observed, dataset = _rows([0] * rows)
    condition, target, shares = _draw({"csdi_ratio": 1.0}, observed, dataset, parent_rules=True)
    heart = 14 - 1
    assert not bool(target[:, heart].any()), "a derived parent became a target"
    fine = observed.clone()
    fine[:, heart] = False
    assert bool(((condition & target) == False).all()) and bool((target.sum(1) >= 1).all())  # noqa: E712
    assert bool(((condition | target) & fine).sum(1).eq(n).all()), "every eligible part is condition or target"
    counts = Counter(int(k) for k in target.sum(1))
    expected = {k: (1.5 if k == 1 else 0.5 if k == n else 1.0) / n for k in range(1, n + 1)}
    for k, p in expected.items():
        assert abs(counts.get(k, 0) / rows - p) < 0.02, (k, counts.get(k, 0) / rows, p)
    assert abs(shares["csdi_ratio"] - 1.0) < 1e-9 and shares["fallback_to_single"] == 0.0
    assert abs(shares["csdi_ratio_all_targets"] - expected[n]) < 0.02
    assert abs(shares["csdi_ratio_targets"] - float(target.sum(1).float().mean())) < 1e-6
    # mixed with coarse_to_fine as in the CSDI masking configuration; other mixtures never get the csdi_ratio keys
    _, _, mixed = _draw({"csdi_ratio": 0.8, "coarse_to_fine": 0.2}, observed, dataset, seed=1, parent_rules=True)
    assert abs(mixed["csdi_ratio"] - 0.8) < 0.03 and abs(mixed["coarse_to_fine"] - 0.2) < 0.03
    assert "csdi_ratio" not in ExamplePolicy({"varlen_joint": 0.8, "coarse_to_fine": 0.2}, parent_rules=True).weights
    _, _, old = _draw({"joint": 1.0}, observed[:8], dataset[:8])
    assert "csdi_ratio" not in old and "csdi_ratio_targets" not in old


# ---------------------------------------------------------------- test_parent_rules.py


def _batch(repeats: int = 64) -> tuple[torch.Tensor, torch.Tensor]:
    return _rows([d for _ in range(repeats) for d in range(4)])


def _check_rules(observed, dataset, condition, target) -> None:
    for r in range(observed.shape[0]):
        c, t = _ids(condition[r]), _ids(target[r])
        assert c.isdisjoint(t) and (c | t) <= _ids(observed[r])
        for parent, children in DERIVED[int(dataset[r])].items():
            assert parent not in t, (int(dataset[r]), parent, t)  # never a target
            if set(children) & t:
                assert parent not in c, (int(dataset[r]), parent, c, t)  # hidden
            elif c - {parent}:
                assert parent in c, (int(dataset[r]), parent, c, t)  # a condition


def test_single_and_varlen() -> None:
    observed, dataset = _batch()
    for mixture in ({"varlen_joint": 1.0}, {"single": 0.7, "random_k": 0.3}, {"csdi_ratio": 1.0}):
        condition, target, shares = _draw(mixture, observed, dataset, parent_rules=True)
        _check_rules(observed, dataset, condition, target)
        assert "d11_parent_hidden" in shares
    # the heart and the aorta of TotalSeg are annotated, not derived: ordinary targets
    rows = torch.nonzero(dataset == 2).flatten().tolist()
    seen = set()
    for seed in range(40):
        _, target, _ = _draw({"single": 0.7, "random_k": 0.3}, observed, dataset, seed=seed, parent_rules=True)
        for r in rows:
            seen |= _ids(target[r]) & {14, 15}
    assert seen == {14, 15}, seen


def test_coarse_to_fine_keeps_parent_and_hides_children() -> None:
    observed, dataset = _batch()
    condition, target, shares = _draw({"coarse_to_fine": 1.0}, observed, dataset, seed=1, parent_rules=True)
    kept = 0
    for r in range(observed.shape[0]):
        d = int(dataset[r])
        c, t = _ids(condition[r]), _ids(target[r])
        assert 14 not in t or d not in (0, 1)
        if d == 0:  # ImageCAS seen as TotalSeg
            assert 14 in c and set(CHAMBERS) <= t and {6, 8, 15} <= c, (c, t)
            kept += 1
        if d == 1:  # WHS3D seen as ImageCAS or TotalSeg
            assert (15 in c and {11, 12} <= t) or ({14, 15} <= c and set(CHAMBERS) <= t), (c, t)
            kept += 1
    assert kept > 0 and shares["d11_parent_kept_c2f"] > 0


def test_explicit_masks_and_tables() -> None:
    observed, dataset = _batch(1)
    imagecas = 0
    condition = torch.zeros_like(observed)
    target = torch.zeros_like(observed)
    target[imagecas, 9 - 1] = True  # hide LV
    condition[imagecas] = observed[imagecas] & ~target[imagecas]  # everything else, the derived heart included
    c2, t2, _ = apply_parent_rules(condition, target, observed, dataset)
    assert not bool(c2[imagecas, 14 - 1]) and bool(c2[imagecas, 3 - 1]) and bool(t2[imagecas, 9 - 1])
    assert 14 not in expected_annotated(derived_parents=False)[0]
    overlaps = check_annotated(ANNOTATED, ANNOTATED)
    assert overlaps["1|2"] == [14, 15] and overlaps["2|3"] == [] and set(overlaps["_hubs"]) == {0, 1}


def test_d11_follows_the_cache(tmp_path) -> None:
    """The parent rules follow from the latents; a configuration that contradicts them is an error."""
    parents = {"class_ids": list(range(1, 32))}
    without = {"class_ids": list(range(1, 32)), "exclude_source_class_ids": {"imagecas": [14], "whs3d": [14, 15]}}
    assert keeps_derived_parents(parents) and not keeps_derived_parents(without)
    config = train.with_defaults({"examples": {"mixture": {"varlen_joint": 1.0}}})
    assert train.example_policy(config, derived_parents=True).parent_rules
    assert not train.example_policy(config, derived_parents=False).parent_rules
    for given, latents in ((True, True), (False, False)):
        config["examples"]["parent_rules"] = given
        assert train.example_policy(config, derived_parents=latents).parent_rules == given
    for given, latents in ((False, True), (True, False)):
        config["examples"]["parent_rules"] = given
        with pytest.raises(ValueError):
            train.example_policy(config, derived_parents=latents)
    (tmp_path / "manifest.json").write_text(
        '{"cache_schema_version": 1, "stage1_checkpoint_sha256": "", "stage1_source_sha256": "", "class_ids": '
        '[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], "tokens_per_part": 2, "channels": 2, '
        '"stage2_source": "", "processor_depth": 0, "latent_std": 1.0, "split_case_counts": {}}'
    )
    with pytest.raises(ValueError, match="31 slots"):  # the latents of 15 slots of the reference
        read_manifest(tmp_path)


# ---------------------------------------------------------------- test_single_structure_cases.py
# A = RV, LV, Myo; B = PV, LAA, aorta; X = RA, PA, LA; CORONARY (the matched bridge of the cutting
# co-occurrence); the heart (14) is hidden in every case
A, B, X, CORONARY = (4, 9, 10), (6, 8, 15), (3, 5, 7), (13,)
GROUPS = {"N": A + X, "M": A + B, "S": CORONARY}
E3 = {"varlen_joint": 0.8, "coarse_to_fine": 0.2}
E3_OPTIONS = dict(p_keep=0.75, pi_single=0.25, pi_joint=0.5, parent_rules=True)
REJECT = "at least 2 observed slots"


def _groups(groups: list[str]) -> torch.Tensor:
    observed = torch.zeros(len(groups), 31, dtype=torch.bool)
    for row, g in enumerate(groups):
        observed[row, [s - 1 for s in GROUPS[g]]] = True
    return observed


def _split(observed: torch.Tensor, seed: int, mixture=E3, **options):
    dataset = torch.zeros(observed.shape[0], dtype=torch.long)
    return _draw(mixture, observed, dataset, seed=seed, annotated={0: A}, **{**E3_OPTIONS, **options})


def test_default_still_rejects_one_part_rows() -> None:
    observed = _groups(["N", "M", "S"])
    with pytest.raises(ValueError, match=REJECT):
        _split(observed, 0)
    with pytest.raises(ValueError, match=REJECT):
        _split(observed, 0, mixture={"varlen_joint": 1.0})


def test_one_part_rows_are_unconditional() -> None:
    groups = ["N", "M", "S"] * 6
    observed = _groups(groups)
    slot = 13 - 1
    for seed in range(20):
        condition, target, shares = _split(observed, seed, min_observed=1)
        for row, g in enumerate(groups):
            if g == "S":
                assert target[row].nonzero().flatten().tolist() == [slot]
                assert not bool(condition[row].any())
            else:
                assert bool(target[row].any())
            assert not bool(((condition | target)[row] & ~observed[row]).any())
        assert abs(shares["one_part_joint"] - 6 / 18) < 1e-9
        total = sum(shares[k] for k in ("single", "varlen_joint", "coarse_to_fine", "one_part_joint"))
        assert abs(total - 1.0) < 1e-9
    condition, target, shares = _split(observed, 0, mixture={"varlen_joint": 1.0}, min_observed=1)
    assert abs(shares["one_part_joint"] - 6 / 18) < 1e-9 and abs(shares["varlen_joint"] - 12 / 18) < 1e-9
    assert all(
        target[r].nonzero().flatten().tolist() == [slot] and not bool(condition[r].any())
        for r, g in enumerate(groups)
        if g == "S"
    )


def test_rows_with_two_or_more_parts_are_split_as_before() -> None:
    observed = _groups(["N", "M"] * 8)
    dataset = torch.zeros(16, dtype=torch.long)
    for seed in range(20):
        g1, g2 = torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed)
        c2, t2, s2 = draw_examples(ExamplePolicy(E3, **E3_OPTIONS), observed, dataset, {0: A}, g1)
        c1, t1, s1 = draw_examples(ExamplePolicy(E3, **E3_OPTIONS, min_observed=1), observed, dataset, {0: A}, g2)
        assert torch.equal(c1, c2) and torch.equal(t1, t2)
        assert s1.pop("one_part_joint") == 0.0
        assert s1 == s2
        assert torch.equal(g1.get_state(), g2.get_state())


def test_min_available_checks() -> None:
    with pytest.raises(ValueError, match="1 or 2"):
        ExamplePolicy(E3, **E3_OPTIONS, min_observed=3)
    with pytest.raises(ValueError):  # single-target rows alone need a condition (and are not supported here)
        ExamplePolicy({"single": 1.0}, min_observed=1)
    assert ExamplePolicy(E3, **E3_OPTIONS).min_observed == 2


def test_loss_runs_on_one_part_rows() -> None:
    torch.manual_seed(0)
    config = ModelConfig(
        num_slots=31, tokens=4, channels=4, dim=32, heads=2, dim_head=16, mlp_ratio=2, within_depth=1,
        summary_tokens=2, global_depth=1, decoder_depth=1, sigma_data=1.0, isolate_inactive=True,
    )  # fmt: skip
    model = Denoiser(config)
    observed = _groups(["N", "M", "S", "S"])
    latents = torch.randn(4, 31, 4, 4) * observed[:, :, None, None]
    dataset = torch.zeros(4, dtype=torch.long)
    loss_fn = DiffusionLoss(ExamplePolicy(E3, **E3_OPTIONS, min_observed=1), sigma_data=1.0)
    loss, metrics = loss_fn(model, latents, observed, dataset, {0: A}, torch.Generator().manual_seed(0))
    assert bool(torch.isfinite(loss))
    loss.backward()
    assert abs(metrics["mask_share/one_part_joint"] - 0.5) < 1e-9
    with pytest.raises(ValueError):
        DiffusionLoss(ExamplePolicy(E3, **E3_OPTIONS), sigma_data=1.0)(
            model, latents, observed, dataset, {0: A}, torch.Generator().manual_seed(0)
        )


# ---------------------------------------------------------------- test_source_masks.py


class FakeView:
    """Training cases whose observed slots follow what each dataset annotates."""

    def __init__(self, per_dataset: int = 20, drop: tuple[int, int, float] | None = None) -> None:
        self.rows = []
        for d, slots in ANNOTATED.items():
            for n in range(per_dataset):
                dropped = drop is not None and drop[0] == d and n < int(per_dataset * drop[2])
                self.rows.append((d, tuple(s for s in slots if not (dropped and s == drop[1]))))

    def observed_slots(self):
        return list(self.rows)


def test_derives_the_recorded_structure() -> None:
    check_annotated(annotated_by_dataset(FakeView()), ANNOTATED)


def test_partially_present_class_still_counts() -> None:
    """SVC is in about 80% of the TotalSeg cases, not 100%; an exact-match rule would drop it."""
    derived = annotated_by_dataset(FakeView(drop=(2, 1, 0.2)))
    assert 1 in derived[2], "a slot present in 80% of the cases of a dataset must still count as annotated"
    check_annotated(derived, ANNOTATED)


def test_mismatch_raises_loudly() -> None:
    derived = annotated_by_dataset(FakeView(drop=(2, 1, 0.9)))  # SVC now in 10%
    with pytest.raises(ValueError, match="dataset 2"):
        check_annotated(derived, ANNOTATED)
