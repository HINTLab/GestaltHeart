"""Decoding the completed latents of the requests of a case onto its 256^3 grid, as packed bit masks.

The tokenizer of the simulated fragments is trained on the ten structures of ImageCAS and has no processor across
slots (``processor_depth`` 0), so each slot decodes on its own.  As in the paper's runs:

- the requests of a case are decoded in packs of distinct targets (``pack_requests``): a pack fills the slots of its
  targets and leaves the others at zero;
- every pack decodes all ten slots in float32 (no autocast) and keeps the columns of its targets, so that the
  products have the same shapes for every pack;
- the voxels are queried in C order, ``CHUNK_SIZE`` at a time, at ``(voxel - shifts) * scale_factor``
  (``gestaltheart.tokenizer.decode.grid_queries``);
- a voxel is inside where the signed distance is negative; each mask is packed with ``np.packbits`` in little bit
  order.

``predict.py`` decodes the samples of the learned variants.  Latents completed elsewhere (PPCA-EM) are decoded with

    python -m experiments.simulated_fragments.decode --completed <dir> --tokenizer <tokenizer checkpoint> \\
        --points <point data> --out <workdir>/predictions/ppca_em/seed0/k0 [--cases <case> ...]

which reads ``<completed>/<case>.npz`` (``latents`` and ``request_ids``, in the order of the requests) and writes
``<out>/<case>/predictions.npz`` as ``predict.py`` does.  The tokenizer's reconstruction of the test labels (Supp.
D.2) decodes every structure of a test case from its own latent (``structures.reconstruction_requests``):

    python -m experiments.simulated_fragments.decode --reconstruct <workdir>/latents --tokenizer <tokenizer> \
        --points <point data> --out <workdir>/predictions/reconstruction/seed0/k0

A case whose file exists is skipped.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from experiments.simulated_fragments.structures import (
    CHANNELS,
    GRID_SIZE,
    NUM_SLOTS,
    POSITION,
    STRUCTURE_IDS,
    TOKENS,
    read_requests,
    reconstruction_requests,
)
from gestaltheart.tokenizer.decode import decode_grid, grid_frame
from gestaltheart.tokenizer.weights import load_tokenizer

CHUNK_SIZE = 32768
BITORDER = "little"
VOXELS = GRID_SIZE**3


def pack_requests(rows: Sequence[dict]) -> list[list[int]]:
    """Row indices in packs of distinct targets: pack i holds the i-th request of each target, in the slot order."""
    pending: dict[int, list[int]] = {slot_id: [] for slot_id in STRUCTURE_IDS}
    for index, row in enumerate(rows):
        if row["target_id"] not in pending:
            raise ValueError(f"unknown target {row['target_id']}")
        pending[row["target_id"]].append(index)
    packs = []
    while any(pending.values()):
        packs.append([pending[slot_id].pop(0) for slot_id in STRUCTURE_IDS if pending[slot_id]])
    return packs


@torch.no_grad()
def decode_case(
    tokenizer: torch.nn.Module,
    latents: np.ndarray,
    rows: Sequence[dict],
    shifts: np.ndarray,
    scale_factor: float,
    chunk_size: int = CHUNK_SIZE,
) -> np.ndarray:
    """``[len(rows), 256^3 / 8]`` uint8: the packed mask of the completed target of every request.

    ``latents`` ``[len(rows), 96, 96]``: the completed target latent of every request (``requests.complete_case``).
    """
    if list(tokenizer.slot_ids) != list(STRUCTURE_IDS):
        raise ValueError(f"the tokenizer must have the slots {STRUCTURE_IDS}, got {list(tokenizer.slot_ids)}")
    device = next(tokenizer.parameters()).device
    packed = np.empty((len(rows), VOXELS // 8), np.uint8)
    for pack in pack_requests(rows):
        filled = torch.zeros((1, NUM_SLOTS, TOKENS, CHANNELS), device=device)
        for index in pack:
            filled[0, POSITION[rows[index]["target_id"]]] = torch.as_tensor(latents[index], device=device)
        occupancy = decode_grid(
            tokenizer,
            filled,
            volume_shape=(GRID_SIZE,) * 3,
            shifts=shifts,
            scale_factor=scale_factor,
            chunk_size=chunk_size,
            bf16=False,
        ).reshape(VOXELS, NUM_SLOTS)
        for index in pack:
            inside = occupancy[:, POSITION[rows[index]["target_id"]]]
            packed[index] = np.packbits(inside, bitorder=BITORDER)
    return packed


def unpack(packed: np.ndarray) -> np.ndarray:
    """The bool mask ``[256, 256, 256]`` of one packed row."""
    return np.unpackbits(packed, bitorder=BITORDER)[:VOXELS].astype(bool).reshape((GRID_SIZE,) * 3)


def load_fragment_tokenizer(path: Path | str, device: torch.device) -> tuple[torch.nn.Module, dict]:
    """The tokenizer of the simulated fragments (ten slots, no processor) and the information on its file."""
    tokenizer, information = load_tokenizer(path, device=device)
    if list(tokenizer.slot_ids) != list(STRUCTURE_IDS) or tokenizer.processor_depth != 0:
        raise ValueError("the tokenizer is not that of the simulated fragments (ten slots, no processor)")
    return tokenizer, information


def case_grid(points: Path | str, case: str) -> tuple[np.ndarray, float]:
    """The shifts and scale factor of a test case, whose grid must be 256^3."""
    shifts, scale_factor, shape = grid_frame(Path(points) / case)
    if shape != (GRID_SIZE,) * 3:
        raise ValueError(f"{case}: grid {shape} instead of {GRID_SIZE}^3")
    return shifts, scale_factor


def read_latents(directory: Path) -> np.ndarray:
    """``[10, 96, 96]`` float32: the latents ``class_NN.npy`` of a case, in slot order."""
    latents = np.stack(
        [np.load(directory / f"class_{slot_id:02d}.npy", allow_pickle=False) for slot_id in STRUCTURE_IDS]
    )
    if latents.dtype != np.float32 or latents.shape != (NUM_SLOTS, TOKENS, CHANNELS):
        raise ValueError(f"{directory}: {latents.dtype} {latents.shape} instead of float32 [10, 96, 96]")
    return latents


def write_predictions(destination: Path, completed: np.ndarray, packed: np.ndarray, rows: Sequence[dict]) -> None:
    """``<destination>/predictions.npz``, written atomically."""
    destination.mkdir(parents=True, exist_ok=True)
    temporary = destination / "predictions.tmp.npz"
    np.savez_compressed(
        temporary,
        latents=completed,
        masks_packed=packed,
        target_ids=np.array([row["target_id"] for row in rows]),
        request_ids=np.array([row["request_id"] for row in rows]),
        shape=np.array([GRID_SIZE] * 3),
        bitorder=np.array(BITORDER),
    )
    temporary.replace(destination / "predictions.npz")


@torch.no_grad()
def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--completed", type=Path, help="<case>.npz with latents and request_ids")
    source.add_argument("--reconstruct", type=Path, metavar="LATENTS", help="the latents: <latents>/test/<case>/")
    parser.add_argument("--tokenizer", required=True, type=Path, help="the tokenizer of the simulated fragments")
    parser.add_argument("--points", required=True, type=Path, help="point data: <case>/metadata.json, the grid frame")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cases", nargs="*", default=None, help="default: every test case")
    args = parser.parse_args(argv)
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    by_case = read_requests("test")
    tokenizer, _ = load_fragment_tokenizer(args.tokenizer, device)
    for case in args.cases or list(by_case):
        destination = args.out / case
        if (destination / "predictions.npz").exists():
            continue
        if args.reconstruct is not None:
            rows = reconstruction_requests(case)
            completed = read_latents(args.reconstruct / "test" / case)
        else:
            rows = by_case[case]
            with np.load(args.completed / f"{case}.npz", allow_pickle=False) as archive:
                if archive["request_ids"].tolist() != [row["request_id"] for row in rows]:
                    raise ValueError(f"{case}: the completed requests are not those of the protocol, in its order")
                completed = archive["latents"].astype(np.float32, copy=False)
        packed = decode_case(tokenizer, completed, rows, *case_grid(args.points, case))
        write_predictions(destination, completed, packed, rows)
        print(f"{case}: {len(rows)} requests", flush=True)


if __name__ == "__main__":
    main()
