"""Shape, gradient and interface tests of the tokenizer on a tiny CPU model.

The encoder and decoder process each structure on its own; the optional processor between bottleneck and codec
(``processor_depth`` > 0) lets the structures exchange context.  Checked here: output shapes and gradients, that
with ``processor_depth`` = 0 a structure's latent does not depend on the other structures, and that the latents of
the generative model (after the processor and the codec) decode to the prediction of the forward pass.
"""

import torch

from gestaltheart.tokenizer.model import Tokenizer


def test_shapes_gradients_and_the_processor_across_structures() -> None:
    torch.manual_seed(7)
    model = Tokenizer(
        slot_ids=(1, 2, 3),
        latent_tokens=4,
        dim=16,
        bottleneck_dim=8,
        num_heads=4,
        encoder_depth=1,
        processor_depth=1,
        decoder_depth=1,
        fourier_dim=12,
    )
    model.eval()
    points = torch.randn(2, 3, 10, 3)
    queries = torch.randn(2, 3, 12, 3)
    output = model(points, queries)
    assert output["bottleneck"].shape == (2, 3, 4, 8)
    assert model.prepare(output["latents"]).shape == (2, 3, 4, 16)
    assert output["sdf"].shape == (2, 3, 12)
    decoded_from_latents = model.decode(model.prepare(output["latents"]), queries)
    assert decoded_from_latents.shape == output["sdf"].shape
    assert torch.allclose(decoded_from_latents, output["sdf"], atol=1e-5)

    perturbed = points.clone()
    perturbed[:, 2] += 100.0
    changed = model(perturbed, queries)
    # processor_depth=1 enables the processor across structures: slot 0 can read slot 2 in the round across
    # structures.  configs/tokenizer/tokenizer.yaml uses processor_depth 0 (next test).
    assert not torch.allclose(output["latents"][:, 0], changed["latents"][:, 0], atol=1e-6)
    assert not torch.allclose(output["sdf"][:, 0], changed["sdf"][:, 0], atol=1e-6)

    loss = output["sdf"].square().mean() + output["bottleneck"].square().mean()
    loss.backward()
    assert any(parameter.grad is not None for parameter in model.parameters())


def test_without_processor_the_slots_are_independent() -> None:
    torch.manual_seed(8)
    model = Tokenizer(
        slot_ids=(1, 2),
        latent_tokens=4,
        dim=16,
        bottleneck_dim=8,
        num_heads=4,
        encoder_depth=1,
        processor_depth=0,
        decoder_depth=1,
        fourier_dim=12,
    ).eval()
    points = torch.randn(1, 2, 8, 3)
    queries = torch.randn(1, 2, 10, 3)
    reference = model(points, queries)
    points[:, 1] += 10.0
    changed = model(points, queries)
    assert torch.allclose(reference["latents"][:, 0], changed["latents"][:, 0], atol=1e-6)


def test_latents_come_after_the_processor_and_the_codec() -> None:
    torch.manual_seed(9)
    model = Tokenizer(
        slot_ids=(1, 2),
        latent_tokens=4,
        dim=16,
        bottleneck_dim=8,
        num_heads=4,
        encoder_depth=1,
        processor_depth=1,
        decoder_depth=1,
        fourier_dim=12,
        codec_tokens=2,
        codec_dim=6,
    ).eval()
    points = torch.randn(1, 2, 8, 3)
    queries = torch.randn(1, 2, 10, 3)
    output = model(points, queries)

    assert output["latents"].shape == (1, 2, 2, 6)
    # The latents of the generative model are taken after the processor and the codec.
    assert torch.allclose(model.encode(points), output["latents"], atol=1e-6)
    decoded_from_latents = model.decode(model.prepare(output["latents"]), queries)
    assert torch.allclose(decoded_from_latents, output["sdf"], atol=1e-5)
