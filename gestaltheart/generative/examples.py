"""Training examples: which observed slots of a case are conditions and which are targets.

A training example (a row of the batch) is one case.  Its conditions and targets are drawn among the slots the case
observes; a slot that the case does not observe is never a condition and never a supervised target, so that
partial labels do not become fake supervision.  Each row draws one mode from a mixture (``ExamplePolicy.mixture``):

    single          one target; the other observed slots are the conditions
    random_k        2 to ``random_k_max`` random targets, the rest conditions
    joint           no condition; every observed slot is a target
    varlen_joint    the task mixture of GestaltHeart: single-target, joint and random-split rows (``_varlen_joint``)
    coarse_to_fine  the case seen as another dataset that annotates a derived parent but not all of its parts
                    (``_coarse_to_fine``)
    csdi_ratio      the training mask of CSDI: a random share of the observed slots are targets (``_csdi_ratio``)

The paper's mixtures: GestaltHeart varlen_joint 0.8 + coarse_to_fine 0.2; GH (single-target) single 0.8 +
coarse_to_fine 0.2; GH (joint-only) joint; CSDI masking csdi_ratio 0.8 + coarse_to_fine 0.2; VecHeart (complete
cases) single 0.5 + random_k 0.5.  On the simulated fragments (ten slots, no parents): GestaltHeart varlen_joint
alone, GH (single-target) single alone.  A mode that cannot form a split for a row falls back to ``single`` (share
``fallback_to_single``).

Parent rules (``parent_rules``, on when the latents keep the derived parents): a derived parent (the heart of ImageCAS
and WHS3D, built from the six chamber structures; the aorta of WHS3D, from AscAo and DescAo) is never a target, and
it is a condition exactly when the row has other conditions and none of its parts is a target; coarse-to-fine rows
keep it as a condition.  Annotated parents (the heart and aorta of TotalSeg, the aorta of ImageCAS) are ordinary
slots.

All draws come from one generator, in a fixed order: one mode per row for the whole batch, then the draws of each
row in turn.  A mixture of one mode alone (varlen_joint or single) draws no mode.  Positions are slot ids minus one
(``gestaltheart.structures``); without the parent rules, the slots may be any layout (the draws depend only on the
order of the observed slots of a row).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import torch
from torch import Tensor

from gestaltheart import structures

# The modes in the order of the draw.  ``source_like`` (the case seen as another dataset, without a parent) is
# in no mixture of the paper and cannot be chosen here, but it keeps its place in the draw.
MODES = ("single", "source_like", "random_k", "joint", "varlen_joint", "coarse_to_fine")
# Appended to the draw only by a mixture that gives it a weight, so that the other mixtures draw as before.
EXTRA_MODES = ("csdi_ratio",)
# The three kinds of varlen_joint row: single-target, joint, random split.
VARLEN_KINDS = ("varlen_sub_single", "varlen_sub_joint", "varlen_sub_b")


@dataclass(frozen=True)
class ExamplePolicy:
    """How the examples of a batch are drawn.

    ``mixture``: weight of each mode (any positive scale).  ``random_k_max``: most targets of a random_k row.
    ``p_keep``, ``pi_single``, ``pi_joint``: the varlen_joint rows (``_varlen_joint``).  ``parent_rules``: the rules
    of the derived parents.  ``min_observed``: fewest observed slots a row may have, 2 (a target and a condition) or 1
    (such a row is a target without condition).
    """

    mixture: Mapping[str, float]
    random_k_max: int = 3
    p_keep: float = 0.75
    pi_single: float = 0.25
    pi_joint: float = 0.25
    parent_rules: bool = False
    min_observed: int = 2
    weights: dict[str, float] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        unknown = sorted(set(self.mixture) - set(MODES) - set(EXTRA_MODES))
        if unknown:
            raise ValueError(f"unknown modes {unknown}; the modes are {MODES + EXTRA_MODES}")
        modes = MODES + tuple(mode for mode in EXTRA_MODES if mode in self.mixture)
        raw = {mode: float(self.mixture.get(mode, 0.0)) for mode in modes}
        if any(value < 0 for value in raw.values()) or sum(raw.values()) <= 0:
            raise ValueError("the weights of the modes must be non-negative with a positive sum")
        total = sum(raw.values())
        weights = {mode: value / total for mode, value in raw.items()}
        object.__setattr__(self, "weights", weights)
        if weights["source_like"] > 0:
            raise ValueError("source_like is not supported (in no configuration of the paper)")
        if weights["single"] == 1.0 and (self.parent_rules or self.min_observed != 2):
            # single alone trained only on the simulated fragments, which have no parents; a row needs a condition
            raise ValueError("a mixture of single alone needs min_observed 2 and no parent rules")
        if weights["coarse_to_fine"] > 0 and not self.parent_rules:
            raise ValueError("coarse_to_fine needs the parent rules (latents with derived parents)")
        if int(self.random_k_max) < 2:
            raise ValueError("random_k_max must be at least 2")
        if not 0.0 < float(self.p_keep) <= 1.0:
            raise ValueError("p_keep must lie in (0, 1]")
        if self.pi_single < 0 or self.pi_joint < 0 or float(self.pi_single) + float(self.pi_joint) > 1.0:
            raise ValueError("pi_single and pi_joint must be non-negative and sum to at most 1")
        if self.min_observed not in (1, 2):
            raise ValueError(f"min_observed must be 1 or 2, got {self.min_observed}")

    @property
    def modes(self) -> list[str]:
        """The modes of the draw: ``MODES``, and ``EXTRA_MODES`` that have a weight."""
        return list(MODES) + [mode for mode in EXTRA_MODES if self.weights.get(mode, 0.0) > 0]

    @property
    def only_varlen_joint(self) -> bool:
        """With varlen_joint alone, no mode is drawn."""
        return self.weights["varlen_joint"] == 1.0

    @property
    def sole_mode(self) -> str | None:
        """The mode of a mixture of varlen_joint alone or single alone, which draws no mode; else None."""
        for mode in ("varlen_joint", "single"):
            if self.weights[mode] == 1.0:
                return mode
        return None

    @property
    def allows_no_condition(self) -> bool:
        weights = self.weights
        return (
            weights["joint"] > 0
            or weights["varlen_joint"] > 0
            or weights.get("csdi_ratio", 0.0) > 0
            or self.min_observed < 2
        )


def _derived_parents(dataset: int) -> Mapping[int, tuple[int, ...]]:
    """{derived parent: its parts} (slot ids) of a dataset index; none for an unknown dataset (-1)."""
    return structures.DATASETS[int(dataset)].derived_parents if 0 <= int(dataset) < len(structures.DATASETS) else {}


def parent_positions(dataset: int) -> list[tuple[int, list[int]]]:
    """``[(position of a derived parent, [positions of its parts])]`` in the cases of a dataset."""
    parents = _derived_parents(dataset)
    return [(parent - 1, [child - 1 for child in children]) for parent, children in parents.items()]


def derived_parent_mask(observed: Tensor, dataset: Tensor) -> Tensor:
    """``[B, S]`` True where a row observes a derived parent of its dataset."""
    mask = torch.zeros_like(observed, dtype=torch.bool)
    for row in range(observed.shape[0]):
        for parent, _ in parent_positions(int(dataset[row])):
            if bool(observed[row, parent]):
                mask[row, parent] = True
    return mask


def apply_parent_rules(
    condition: Tensor,
    target: Tensor,
    observed: Tensor,
    dataset: Tensor,
    keep: Sequence[set[int]] | None = None,
) -> tuple[Tensor, Tensor, dict[str, float]]:
    """The rules of the derived parents, applied to drawn roles; returns new roles and the shares of the outcomes.

    ``keep``: per row, the parent positions that a coarse-to-fine row keeps as conditions.
    """
    condition, target = condition.clone(), target.clone()
    counts = {"d11_parent_in_condition": 0.0, "d11_parent_hidden": 0.0, "d11_parent_kept_c2f": 0.0}
    seen = 0
    for row in range(condition.shape[0]):
        rows = parent_positions(int(dataset[row]))
        if not rows:
            continue
        parents = {parent for parent, _ in rows}
        others = [i for i in range(condition.shape[1]) if i not in parents]
        has_condition = bool(condition[row, others].any())
        kept = set() if keep is None else set(keep[row])
        for parent, children in rows:
            if not bool(observed[row, parent]):
                condition[row, parent] = False
                target[row, parent] = False
                continue
            seen += 1
            target[row, parent] = False  # never a target
            if parent in kept:  # coarse-to-fine
                condition[row, parent] = True
                counts["d11_parent_kept_c2f"] += 1.0
            elif bool(target[row, children].any()) or not has_condition:
                condition[row, parent] = False
                counts["d11_parent_hidden"] += 1.0
            else:
                condition[row, parent] = True
                counts["d11_parent_in_condition"] += 1.0
    return condition, target, {key: (value / seen if seen else 0.0) for key, value in counts.items()}


def draw_examples(
    policy: ExamplePolicy,
    observed: Tensor,
    dataset: Tensor,
    annotated: Mapping[int, Sequence[int]] | None = None,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor, dict[str, float]]:
    """``(condition, target, shares)`` of a batch.

    ``observed`` ``[B, S]`` bool (the 31 slots; any layout without the parent rules), ``dataset`` ``[B]`` the
    dataset index of each row (read only by the parent rules and coarse_to_fine), ``annotated`` the slot ids that
    each dataset annotates in the training cases (``data.annotated_by_dataset``; read by coarse_to_fine).
    ``shares``: the share of the rows of each mode and kind, and of the outcomes of the parent rules.
    """
    observed = observed.to(torch.bool)
    batch, num_slots = observed.shape
    if policy.parent_rules and num_slots != structures.NUM_SLOTS:
        raise ValueError(f"the parent rules need the {structures.NUM_SLOTS} slots, got {num_slots}")
    parents = derived_parent_mask(observed, dataset) if policy.parent_rules else None
    eligible = observed if parents is None else observed & ~parents
    if bool((eligible.sum(dim=1) < policy.min_observed).any()):
        raise ValueError(f"every row needs at least {policy.min_observed} observed slots (derived parents aside)")
    device = observed.device

    sole = policy.sole_mode
    modes = [sole] if sole else policy.modes
    picks = None
    if sole is None:
        probabilities = torch.tensor([policy.weights[m] for m in modes], dtype=torch.float32, device=device)
        picks = torch.multinomial(probabilities, batch, replacement=True, generator=generator)
    counts = _empty_counts(policy)
    condition, target = torch.zeros_like(observed), torch.zeros_like(observed)
    keep: list[set[int]] = [set() for _ in range(batch)]
    for row in range(batch):
        ids = torch.nonzero(eligible[row], as_tuple=False).flatten()
        mode = sole if picks is None else modes[int(picks[row])]
        if int(ids.numel()) == 1:  # only with min_observed 1: no draw
            target[row, ids] = True
            counts["one_part_joint"] += 1.0
            continue
        chosen = _draw_row(mode, ids, policy, int(dataset[row]), parents, row, annotated, counts, generator)
        if chosen is None:
            if mode != "single":
                counts["fallback_to_single"] += 1.0
            mode = "single"
            chosen = _single(ids, generator)
        else:
            keep[row] = chosen[2]
        counts[mode] += 1.0
        row_condition, row_target = chosen[0], chosen[1]
        target[row, row_target.to(device)] = True
        if int(row_condition.numel()) > 0:
            condition[row, row_condition.to(device)] = True

    shares = {key: value / batch for key, value in counts.items()}
    if parents is not None:
        condition, target, rule_shares = apply_parent_rules(condition, target, observed, dataset, keep)
        shares.update(rule_shares)
    _check(condition, target, observed, allow_no_condition=policy.allows_no_condition)
    return condition, target, shares


def _empty_counts(policy: ExamplePolicy) -> dict[str, float]:
    if policy.only_varlen_joint:
        counts = dict.fromkeys(MODES, 0.0)
    else:
        counts = dict.fromkeys(policy.modes, 0.0)
    counts["fallback_to_single"] = 0.0
    counts.update(dict.fromkeys(VARLEN_KINDS, 0.0))
    if "csdi_ratio" in counts:
        # summed over the csdi_ratio rows and divided by the batch: targets per row, and the share of rows that are
        # csdi_ratio rows without condition
        counts["csdi_ratio_targets"] = 0.0
        counts["csdi_ratio_all_targets"] = 0.0
    if policy.min_observed < 2:
        counts["one_part_joint"] = 0.0
    return counts


def _draw_row(mode, ids, policy, dataset, parents, row, annotated, counts, generator):
    """``(conditions, targets, kept parents)`` of one row, or None for a single-target row."""
    if mode == "random_k":
        return _random_k(ids, policy.random_k_max, generator)
    if mode == "joint":
        return torch.zeros(0, dtype=torch.long, device=ids.device), ids, set()
    if mode == "varlen_joint":
        condition, target, kind = _varlen_joint(ids, policy, generator)
        counts[kind] += 1.0
        return condition, target, set()
    if mode == "csdi_ratio":
        condition, target = _csdi_ratio(ids, generator)
        counts["csdi_ratio_targets"] += float(target.numel())
        if int(condition.numel()) == 0:
            counts["csdi_ratio_all_targets"] += 1.0
        return condition, target, set()
    if mode == "coarse_to_fine":
        row_parents = torch.nonzero(parents[row], as_tuple=False).flatten().tolist()
        return _coarse_to_fine(ids, dataset, row_parents, annotated, generator)
    return None


def _single(ids: Tensor, generator) -> tuple[Tensor, Tensor, set]:
    """One random target; the other slots are the conditions."""
    pick = int(torch.randint(int(ids.numel()), (), device=ids.device, generator=generator))
    return ids[ids != ids[pick]], ids[pick].reshape(1), set()


def _random_k(ids: Tensor, random_k_max: int, generator):
    """k targets, k uniform in 2 .. min(random_k_max, n - 1); None if that range is empty."""
    upper = min(int(random_k_max), int(ids.numel()) - 1)
    if upper < 2:
        return None
    k = int(torch.randint(2, upper + 1, (), device=ids.device, generator=generator))
    order = torch.randperm(int(ids.numel()), device=ids.device, generator=generator)
    return ids[order[k:]], ids[order[:k]], set()


def _varlen_joint(ids: Tensor, policy: ExamplePolicy, generator) -> tuple[Tensor, Tensor, str]:
    """One varlen_joint row: ``(conditions, targets, kind)``.

    Keep each observed slot with probability ``p_keep`` (one at random if none is kept).  Then with probability
    ``pi_single`` a single-target split of all observed slots; with ``pi_joint`` every kept slot is a target, without
    condition; otherwise the kept slots are split at random into conditions and targets, both non-empty (a single
    kept slot is a target without condition).
    """
    device, count = ids.device, int(ids.numel())
    kept = torch.rand(count, device=device, generator=generator) < float(policy.p_keep)
    if not bool(kept.any()):
        kept[int(torch.randint(count, (), device=device, generator=generator))] = True
    selected = ids[kept]
    rest = 1.0 - float(policy.pi_single) - float(policy.pi_joint)
    probabilities = torch.tensor(
        [float(policy.pi_single), float(policy.pi_joint), rest], dtype=torch.float32, device=device
    )
    kind = int(torch.multinomial(probabilities, 1, generator=generator).item())
    if kind == 0:
        condition, target, _ = _single(ids, generator)
        return condition, target, "varlen_sub_single"
    if kind == 1 or int(selected.numel()) == 1:
        return torch.zeros(0, dtype=torch.long, device=device), selected, VARLEN_KINDS[1 if kind == 1 else 2]
    n_selected = int(selected.numel())
    n_target = int(torch.randint(1, n_selected, (), device=device, generator=generator))
    order = torch.randperm(n_selected, device=device, generator=generator)
    return selected[order[n_target:]], selected[order[:n_target]], "varlen_sub_b"


def _csdi_ratio(ids: Tensor, generator) -> tuple[Tensor, Tensor]:
    """The mask of CSDI (Tashiro et al., 2021): a ratio r ~ U(0, 1); round(r n) targets, at least one."""
    count = int(ids.numel())
    ratio = float(torch.rand((), device=ids.device, generator=generator))
    n_target = min(max(int(round(ratio * count)), 1), count)
    order = torch.randperm(count, device=ids.device, generator=generator)
    return ids[order[n_target:]], ids[order[:n_target]]


def _coarse_to_fine(ids: Tensor, dataset: int, row_parents: list[int], annotated, generator):
    """The case seen as another dataset that annotates one of its derived parents but not all of that parent's parts.

    The slots of the case that the other dataset annotates are the conditions, its derived parents among them kept
    by the parent rules; the other slots are the targets.  An ImageCAS case seen as TotalSeg keeps its heart next to
    PV, LAA and the aorta and completes the chambers and the coronary arteries.  The other dataset is drawn among
    those that make such a split; None if none does.
    """
    device = ids.device
    have = [int(i) + 1 for i in ids]
    parent_ids = {position + 1: position for position in row_parents}
    parts = {parent: set(children) for parent, children in _derived_parents(dataset).items()}

    def useful(other: set[int]) -> bool:
        return any(parent in other and (parts.get(parent, set()) - other) for parent in parent_ids)

    others = [d for d in sorted(annotated) if int(d) != dataset and useful({int(c) for c in annotated[d]})]
    order = torch.randperm(len(others), device=device, generator=generator).tolist() if others else []
    for pick in order:
        other = {int(c) for c in annotated[others[pick]]}
        conditions = [c for c in have if c in other]
        targets = [c for c in have if c not in other]
        kept = {parent_ids[parent] for parent in parent_ids if parent in other}
        if targets and (conditions or kept):
            positions = lambda slot_ids: torch.tensor([c - 1 for c in slot_ids], dtype=torch.long, device=device)  # noqa: E731
            return positions(conditions), positions(targets), kept
    return None


def _check(condition: Tensor, target: Tensor, observed: Tensor, *, allow_no_condition: bool) -> None:
    if bool((condition & target).any()):
        raise RuntimeError("a slot is both condition and target")
    if not bool(target.any(dim=1).all()):
        raise RuntimeError("a row has no target")
    if not allow_no_condition and not bool(condition.any(dim=1).all()):
        raise RuntimeError("a row has no condition")
    if bool(((condition | target) & ~observed).any()):
        raise RuntimeError("a role was given to a slot the case does not observe")
