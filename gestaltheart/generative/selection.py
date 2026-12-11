"""Checkpoint selection: complete validation cases with a short sampler and score the completed latents.

The denoising loss at a random noise level says little about samples, so the checkpoint is chosen on samples.  Every
``every_n_epochs`` epochs (25 for GestaltHeart) the EMA model completes each observed slot of a fixed set of
validation cases from the case's other observed slots, with 16 steps of the sampler and a fixed noise per (case,
slot); a regression model completes it in one forward pass.  The checkpoint with the lowest relative error of the
completed latents (``gen_relmse``) is ``best_gen.pt``.

Scores, in latent space (training holds no decoder):

    gen_relmse           mean squared error relative to the energy of the real latent
    gen_cos              cosine similarity to the real latent
    gen_inter_case_std   spread of the samples across cases: a model that returns one average shape scores well on
                         the first two, not on this one
    gen_rho              correlation of the deviations of sample and real latent from the mean real latent of the
                         structure: whether the case-specific part is right, apart from the mean
    gen_dev_ratio        size of the sample's deviation relative to the real one
    gen_cases            the cases scored

With the parent rules, a derived parent is never scored, and it leaves the conditions when one of its parts is the
target.  The names of the scores are those of the paper's logs.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from gestaltheart import structures
from gestaltheart.generative.examples import apply_parent_rules, parent_positions
from gestaltheart.generative.sampler import sample

CASE_STRIDE = 100003  # the noise of a (case, slot) is seeded with seed + CASE_STRIDE * case index + slot position


def request_generator(device: torch.device, seed: int, case_index: int, position: int) -> torch.Generator:
    generator = torch.Generator(device=device) if device.type == "cuda" else torch.Generator()
    return generator.manual_seed(int(seed) + CASE_STRIDE * int(case_index) + int(position))


@torch.no_grad()
def complete_slot(model, latents: Tensor, condition: Tensor, target: Tensor, num_steps: int, generator) -> Tensor:
    """``[1, S, N, C]``: the target slot completed by a diffusion model (the sampler) or a regression model."""
    if getattr(model, "regression", False):
        given = torch.where(condition[:, :, None, None], latents, torch.zeros_like(latents))
        return model(given, condition, target).to(torch.float32)
    return sample(model, latents, condition, target, num_steps=num_steps, generator=generator)


@torch.no_grad()
def selection_scores(
    model: torch.nn.Module,
    batches: Iterable[dict],
    *,
    device: torch.device,
    num_steps: int = 16,
    max_cases: int = 32,
    target_slots: Sequence[int] | None = None,
    seed: int = 1234,
    parent_rules: bool = False,
) -> dict[str, float]:
    """The scores of a model on the validation ``batches`` (see the module docstring).

    ``target_slots``: the slot ids that are completed (all observed slots when None); ``max_cases``: the most cases
    scored, in the order of the batches.
    """
    was_training = model.training
    model.eval()
    wanted = None if target_slots is None else {int(s) for s in target_slots}
    samples, reals = defaultdict(list), defaultdict(list)
    relmse, cosine = defaultdict(list), defaultdict(list)
    n_cases = case_index = 0
    for batch in batches:
        latents = batch["latents"].to(device=device, dtype=torch.float32)
        observed = batch["observed"].to(device=device, dtype=torch.bool)
        for row in range(latents.shape[0]):
            if n_cases >= int(max_cases):
                break
            scored = False
            dataset = batch["dataset"][row].reshape(1).cpu()
            parents = {p + 1 for p, _ in parent_positions(int(dataset))} if parent_rules else set()
            for position, slot in enumerate(structures.SLOT_IDS):
                if (wanted is not None and slot not in wanted) or not bool(observed[row, position]) or slot in parents:
                    continue
                condition = observed[row].clone()
                condition[position] = False
                if int(condition.sum()) < 1:
                    continue
                target = torch.zeros(1, observed.shape[1], dtype=torch.bool, device=device)
                target[0, position] = True
                condition = condition.unsqueeze(0)
                if parent_rules:
                    condition, _, _ = apply_parent_rules(condition, target, observed[row].unsqueeze(0), dataset)
                    if not bool(condition.any()):
                        continue
                generator = request_generator(device, seed, case_index, position)
                completed = complete_slot(model, latents[row].unsqueeze(0), condition, target, num_steps, generator)
                predicted = completed[0, position].reshape(-1).float()
                real = latents[row, position].reshape(-1).float()
                relmse[slot].append(float((predicted - real).square().mean() / real.square().mean().clamp_min(1e-12)))
                cosine[slot].append(float(F.cosine_similarity(predicted[None], real[None]).item()))
                samples[slot].append(predicted.detach().cpu())
                reals[slot].append(real.detach().cpu())
                scored = True
            n_cases += int(scored)
            case_index += 1
        if n_cases >= int(max_cases):
            break
    if was_training:
        model.train()
    return _scores(samples, reals, relmse, cosine, n_cases)


def _scores(samples, reals, relmse, cosine, n_cases: int) -> dict[str, float]:
    spreads, rho, dev_ratio = [], {}, {}
    for slot, predicted in samples.items():
        if len(predicted) < 2:
            continue
        stacked = torch.stack(predicted, dim=0)
        spreads.append(float(stacked.std(dim=0).mean()))
        # both deviations from the mean of the real latents
        truth = torch.stack(reals[slot], dim=0).double()
        centre = truth.mean(dim=0, keepdim=True)
        a = (stacked.double() - centre).reshape(-1)
        b = (truth - centre).reshape(-1)
        denominator = float((a.square().sum() * b.square().sum()).sqrt())
        if denominator > 0:
            rho[slot] = float((a * b).sum() / denominator)
        energy = float(b.square().sum())
        if energy > 0:
            dev_ratio[slot] = float((a.square().sum() / energy).sqrt())
    every_relmse = [v for values in relmse.values() for v in values]
    every_cos = [v for values in cosine.values() for v in values]
    mean = lambda values: float(sum(values) / len(values)) if values else float("nan")  # noqa: E731
    scores = {
        "gen_relmse": mean(every_relmse),
        "gen_cos": mean(every_cos),
        "gen_inter_case_std": mean(spreads) if spreads else 0.0,
        "gen_rho": mean(list(rho.values())),
        "gen_cases": float(n_cases),
        "gen_dev_ratio": mean(list(dev_ratio.values())),
    }
    for slot, value in sorted(rho.items()):
        scores[f"gen_rho/class_{slot:02d}"] = value
    for slot, values in sorted(relmse.items()):
        scores[f"gen_relmse/class_{slot:02d}"] = mean(values)
        scores[f"gen_cos/class_{slot:02d}"] = mean(cosine[slot])
    return scores
