r"""Hearts for Table S18, decoded on the fixed grid of the generation (``generation/__init__.py``).  GPU.

    python -m experiments.simulated_fragments.generation.sample <command> --tokenizer <tokenizer checkpoint> ...

  variant    --variant <name> --checkpoint <run>/final.pt --out samples/<variant>/seed<s> [--first i --count n]
             sample G<i> of a learned variant: every slot a target, no condition, 64 steps; the starting noise
             [1, 10, 96, 96] from sha256("1234/G<i>/edm_initial"), drawn on the GPU, the same for every variant
             and seed; no slot noise (nothing is inactive).  A regression variant predicts one heart, written
             as G000.
  ppca_em    --samples ppca_em/T<t>.npz --out samples/ppca_em/T<t>     sample i is E<i>
  reference  --latents <latents> --split test|val --out samples/reference/<split>     one heart per case
  agreement  --weights <stage1_only.pt> --latents <latents> --references samples/reference/val --out agreement.json
             the decoder of GH (Stage 1 only), fine-tuned with its encoder, against the shared decoder: the
             latents of the first ten validation cases (sorted) decoded by both, IoU per structure and case
             (1 when both are empty), averaged over the cases and then over the structures.

Each heart is ``<out>/<id>.npz`` (``latents``, ``masks_packed``, ``class_ids``, ``shape``, ``bitorder``,
``grid_half_extent``, ``sample_id``); an existing one is skipped.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from experiments.simulated_fragments import data, decode, requests, variants
from experiments.simulated_fragments.generation import (
    CENTRE,
    CHUNK_SIZE,
    GRID_SIZE,
    HALF_EXTENT,
    NUM_STEPS,
    SAMPLES,
    STEP,
    sample_id,
)
from experiments.simulated_fragments.structures import CHANNELS, NAMES, NUM_SLOTS, STRUCTURE_IDS, TOKENS
from gestaltheart.tokenizer.decode import decode_grid

AGREEMENT_CASES = 10


@torch.no_grad()
def decode_heart(tokenizer: torch.nn.Module, latents: np.ndarray) -> np.ndarray:
    """``[10, 256^3 / 8]`` uint8: the ten structures of latents ``[10, 96, 96]`` on the fixed grid, packed."""
    device = next(tokenizer.parameters()).device
    occupancy = decode_grid(
        tokenizer,
        torch.as_tensor(latents, device=device)[None],
        volume_shape=(GRID_SIZE,) * 3,
        shifts=np.full(3, CENTRE),
        scale_factor=STEP,
        chunk_size=CHUNK_SIZE,
        bf16=False,
    )
    return np.packbits(occupancy.reshape(-1, NUM_SLOTS).T, axis=1, bitorder=decode.BITORDER)


def write_heart(out: Path, name: str, latents: np.ndarray, packed: np.ndarray) -> None:
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / f"{name}.tmp.npz"
    np.savez_compressed(
        temporary,
        latents=latents,
        masks_packed=packed,
        class_ids=np.array(STRUCTURE_IDS),
        shape=np.array([GRID_SIZE] * 3),
        bitorder=np.array(decode.BITORDER),
        grid_half_extent=np.array(HALF_EXTENT),
        sample_id=np.array(name),
    )
    temporary.replace(out / f"{name}.npz")


@torch.no_grad()
def unconditional(model: torch.nn.Module, name: str, device: torch.device) -> np.ndarray:
    """``[10, 96, 96]``: one heart of a learned variant, every slot a target."""
    generator = torch.Generator(device=device).manual_seed(requests.hash_seed(f"1234/{name}/edm_initial"))
    initial = torch.randn((1, NUM_SLOTS, TOKENS, CHANNELS), device=device, generator=generator)
    zeros = torch.zeros_like(initial)
    condition = torch.zeros((1, NUM_SLOTS), dtype=torch.bool, device=device)
    latents = requests.complete(model, zeros, condition, ~condition, initial, zeros, NUM_STEPS)
    latents = latents[0].cpu().numpy()
    if not np.isfinite(latents).all():
        raise RuntimeError(f"{name}: the latents are not finite")
    return latents


def run_variant(args: argparse.Namespace, tokenizer: torch.nn.Module, device: torch.device) -> None:
    spec = variants.variant(args.variant)
    model = variants.load_model(args.checkpoint, spec, device)
    if spec.regression:
        first, second = (unconditional(model, sample_id(0), device) for _ in range(2))
        if not np.array_equal(first, second) or not np.abs(first).sum() > 0:
            raise RuntimeError("the regression heart is not deterministic, or it is zero")
        if not (args.out / f"{sample_id(0)}.npz").exists():
            write_heart(args.out, sample_id(0), first, decode_heart(tokenizer, first))
        return
    for index in range(args.first, args.first + args.count):
        name = sample_id(index)
        if (args.out / f"{name}.npz").exists():
            continue
        latents = unconditional(model, name, device)
        write_heart(args.out, name, latents, decode_heart(tokenizer, latents))
        print(name, flush=True)


def run_latents(names: Sequence[str], latents: np.ndarray, out: Path, tokenizer: torch.nn.Module) -> None:
    for name, latent in zip(names, latents, strict=True):
        if (out / f"{name}.npz").exists():
            continue
        latent = np.ascontiguousarray(latent, dtype=np.float32)
        write_heart(out, name, latent, decode_heart(tokenizer, latent))
        print(name, flush=True)


def agreement(args: argparse.Namespace, device: torch.device) -> dict:
    from experiments.simulated_fragments.stage1_only.predict import load_model

    own = load_model(args.tokenizer, args.weights, device)
    split = data.read_split(args.latents, "val")
    cases = sorted(split.cases)[:AGREEMENT_CASES]
    per_case = {}
    for case in cases:
        latents = split.latents[split.cases.index(case)].numpy()
        with np.load(args.references / f"{case}.npz") as stored:
            if not np.array_equal(stored["latents"], latents):
                raise ValueError(f"{case}: the reference was decoded from other latents")
            shared = stored["masks_packed"]
        ious = []
        for mine, theirs in zip(decode_heart(own, latents), shared, strict=True):
            union = int(np.bitwise_count(mine | theirs).sum())
            ious.append(int(np.bitwise_count(mine & theirs).sum()) / union if union else 1.0)
        per_case[case] = dict(zip(NAMES.values(), ious, strict=True))
        print(case, json.dumps(per_case[case]), flush=True)
    per_structure = {name: float(np.mean([per_case[c][name] for c in cases])) for name in NAMES.values()}
    return {
        "cases": cases,
        "iou": float(np.mean(list(per_structure.values()))),
        "per_structure": per_structure,
        "per_case": per_case,
        "weights": str(args.weights),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    learned = commands.add_parser("variant")
    learned.add_argument("--variant", required=True, choices=sorted(variants.VARIANTS))
    learned.add_argument("--checkpoint", required=True, type=Path)
    learned.add_argument("--first", type=int, default=0)
    learned.add_argument("--count", type=int, default=SAMPLES)
    em = commands.add_parser("ppca_em")
    em.add_argument("--samples", required=True, type=Path, help="ppca_em/T<t>.npz")
    reference = commands.add_parser("reference")
    reference.add_argument("--latents", required=True, type=Path)
    reference.add_argument("--split", required=True, choices=("test", "val"))
    agree = commands.add_parser("agreement")
    agree.add_argument("--weights", required=True, type=Path, help="stage1_only.pt")
    agree.add_argument("--latents", required=True, type=Path)
    agree.add_argument("--references", required=True, type=Path, help="samples/reference/val")
    for command in (learned, em, reference, agree):
        command.add_argument("--tokenizer", required=True, type=Path)
        command.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    if args.command == "agreement":
        result = agreement(args, device)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1) + "\n")
        print(f"agreement IoU {result['iou']:.4f}")
        return
    tokenizer, _ = decode.load_fragment_tokenizer(args.tokenizer, device)
    if args.command == "variant":
        run_variant(args, tokenizer, device)
    elif args.command == "ppca_em":
        with np.load(args.samples) as stored:
            latents = stored["latents"]
        run_latents([f"E{i:03d}" for i in range(len(latents))], latents, args.out, tokenizer)
    else:
        split = data.read_split(args.latents, args.split)
        run_latents(split.cases, split.latents.numpy(), args.out, tokenizer)


if __name__ == "__main__":
    main()
