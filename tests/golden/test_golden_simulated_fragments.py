"""The simulated fragments against the reference: training examples, a training step, noise, packs, queries and
sampling (recorded by ``record_simulated_fragments.py``)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from experiments.simulated_fragments import decode, requests, variants
from gestaltheart.generative.loss import as_background
from gestaltheart.tokenizer.decode import grid_queries
from tests.golden import golden
from tests.golden import simulated_fragments_inputs as inputs

ARRAYS = golden.load("simulated_fragments")
TABLE = golden.load_json("simulated_fragments")
LABELS = {**inputs.DRAWS, "J1b_bg": "missing_as_background"}


def digests(tensors) -> list[str]:
    return [golden.digest(t.detach().cpu().numpy())["sha256"] for t in tensors]


def test_epoch_order() -> None:
    order = torch.randperm(798, generator=variants.Generators(inputs.SEED)["order"])
    golden.assert_same_bits(order.numpy(), ARRAYS["order"], "order")


@pytest.mark.parametrize("label", sorted(LABELS))
def test_training_examples(label: str) -> None:
    spec = variants.variant(LABELS[label])
    observed = torch.from_numpy(inputs.observed())
    if spec.missing_as_background:
        observed = torch.ones_like(observed)
    generators = variants.Generators(inputs.SEED)
    order = torch.from_numpy(ARRAYS["order"])
    conditions, targets = [], []
    for batch in range(inputs.EPOCH_BATCHES):
        rows = order[batch * inputs.BATCH : (batch + 1) * inputs.BATCH]
        condition, target = variants.training_examples(spec, observed[rows], generators)
        conditions.append(condition.numpy())
        targets.append(target.numpy())
    golden.assert_same_bits(np.concatenate(conditions), ARRAYS[f"examples__{label}__condition"], f"{label} conditions")
    golden.assert_same_bits(np.concatenate(targets), ARRAYS[f"examples__{label}__target"], f"{label} targets")
    after = torch.cat([torch.rand(4, generator=generators["target"]), torch.rand(4, generator=generators["condition"])])
    golden.assert_same_bits(after.numpy(), ARRAYS[f"examples__{label}__after"], f"{label} generators")


@pytest.mark.parametrize("label", sorted(LABELS))
def test_training_step(label: str) -> None:
    expected = TABLE["training_step"][label]
    spec = variants.variant(LABELS[label])
    observed = torch.from_numpy(inputs.observed())
    rows = torch.from_numpy(ARRAYS["order"])[: inputs.BATCH]
    latents, shown = inputs.batch_latents(inputs.SEED + 7), observed[rows]
    if spec.missing_as_background:
        latents, shown = as_background(latents, shown)
    torch.manual_seed(0)
    model = variants.build_model(spec, inputs.SIGMA_DATA)
    loss = variants.build_loss(spec, inputs.SIGMA_DATA)
    assert [name for name, _ in model.named_parameters()] == expected["names"]
    model.train()
    ema = variants.EMA(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    condition, target = variants.training_examples(spec, shown, variants.Generators(inputs.SEED))
    noise = variants.Generators(inputs.SEED)["noise"]
    part = slice(0, inputs.STEP_ROWS)
    optimizer.zero_grad(set_to_none=True)
    value, _ = loss.given_examples(model, latents[part], shown[part], condition[part], target[part], noise)
    value.backward()
    assert digests(p.grad for p in model.parameters()) == expected["gradients"]
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    ema.update(model)
    again, _ = loss.given_examples(model, latents[part], shown[part], condition[part], target[part], noise)
    assert (value.item(), norm.item(), again.item()) == (
        expected["loss"],
        expected["gradient_norm"],
        expected["loss_again"],
    )
    assert digests(model.parameters()) == expected["weights"]
    assert digests(ema.shadow.parameters()) == expected["ema"]


@pytest.mark.parametrize("case", inputs.CASES)
@pytest.mark.parametrize("k", range(5))
def test_noise(case: str, k: int) -> None:
    seeds = requests.noise_seeds(case, inputs.requests(case), k)
    expected = TABLE["noise"][f"{case}/k{k}"]
    assert {kind: {str(s): v for s, v in values.items()} for kind, values in seeds.items()} == expected["seeds"]
    for kind in ("initial", "path"):
        drawn = requests.draw_noise(seeds[kind], "cpu").numpy()
        assert golden.digest(drawn) == expected[kind], f"{case} k{k} {kind} noise"


def test_packs() -> None:
    packs = {case: decode.pack_requests(rows) for case, rows in inputs.all_test_requests().items()}
    assert packs == TABLE["packs"]


def test_queries() -> None:
    shifts = np.asarray(inputs.QUERY_GEOMETRY["shifts"], np.float32)
    scale = inputs.QUERY_GEOMETRY["scale_factor"]
    chunks = {start: queries for start, _, queries in grid_queries((256,) * 3, shifts, scale, 4096)}
    for start, _ in inputs.QUERY_SLICES:
        golden.assert_same_bits(chunks[start], ARRAYS[f"query__{start}"], f"queries from {start}")


@pytest.mark.slow
@pytest.mark.parametrize("sampler", inputs.SAMPLERS, ids=[s[0] for s in inputs.SAMPLERS])
def test_sampling(sampler) -> None:
    label, _, name, joint = sampler
    spec = variants.variant(name)
    torch.manual_seed(100 + inputs.SAMPLERS.index(sampler))
    model = variants.build_model(spec, inputs.SIGMA_DATA, predicting=True).eval().requires_grad_(False)
    for case_index, case in enumerate(inputs.CASES):
        expected = TABLE["sampling"][f"{label}/{case}"]
        assert expected["effective_batch"] == 8 and expected["batch_checks_passed"]
        rows = inputs.requests(case)
        seeds = requests.noise_seeds(case, rows, case_index)
        latents = inputs.batch_latents(inputs.SEED + 20 + case_index, rows=1)
        output = requests.complete_case(
            model,
            latents,
            rows[: inputs.ROWS],
            requests.draw_noise(seeds["initial"], "cpu"),
            requests.draw_noise(seeds["path"], "cpu"),
            joint=joint,
            num_steps=inputs.NUM_STEPS,
        )
        assert golden.digest(output) == expected["digest"], (
            f"{label} {case}: row sums {output.astype(np.float64).sum(axis=(1, 2)).tolist()} "
            f"instead of {expected['row_sums']}"
        )
