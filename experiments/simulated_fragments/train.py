"""Training a generative variant on the simulated fragments (4,800 epochs; four GPUs in the paper).

    torchrun --nproc-per-node=4 -m experiments.simulated_fragments.train --variant gestaltheart --seed 42 \\
        --latents <latents of the tokenizer> --out <workdir>/train/gestaltheart/seed42

Every epoch shuffles the 798 training cases (generator ``order``) into 49 batches of 16.  Every rank draws the
conditions and targets of the whole batch (generators ``target`` and ``condition``, the same on every rank) and
computes the loss of its share of the rows with its own noise (``noise``); the gradients are averaged over the
ranks, clipped to norm 1, and AdamW (learning rate 1e-4, no weight decay) updates the weights, then the moving
average (``variants.EMA``).  The generators live on the GPU (``order`` on the CPU), so the draws depend on the
device; the paper trained on four GPUs, 4 rows each.

Written to ``--out``: ``metrics.jsonl`` (one line per epoch: the mean loss, and a hash of the order and the examples of
the epoch, ``mask_trace_sha256``, which equals that of the paper's run on the same kind of GPU), ``last.pt`` every 25
epochs (the state to resume from, including the generators), and ``final.pt`` at the end.  The EMA weights of
``final.pt`` are the model of the predictions (``variants.load_model``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from experiments.simulated_fragments import data, variants
from gestaltheart.generative.loss import as_background

EPOCHS = 4800
BATCH_SIZE = 16
SAVE_EVERY = 25
LEARNING_RATE = 1e-4


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", required=True, choices=sorted(variants.VARIANTS))
    parser.add_argument("--seed", required=True, type=int, help="training seed (the paper: 42, 43, 44)")
    parser.add_argument("--latents", required=True, type=Path, help="latents of the tokenizer of the fragments")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    return parser.parse_args(argv)


def setup(seed: int) -> None:
    """No TF32, full-precision float32 products, seeded global generators: as the paper's runs."""
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def trim_history(path: Path, epoch: int) -> None:
    """Keep the lines of the epochs that the checkpoint holds; a later tail was written after it."""
    lines = path.read_text().splitlines() if path.exists() else []
    if len(lines) < epoch:
        raise RuntimeError(f"{path} has {len(lines)} epochs, the checkpoint {epoch}")
    if path.exists():
        path.write_text("".join(line + "\n" for line in lines[:epoch]))


def save(path: Path, state: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    spec = variants.variant(args.variant)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank, local = int(os.environ.get("RANK", "0")), int(os.environ.get("LOCAL_RANK", "0"))
    if BATCH_SIZE % world:
        raise ValueError(f"the batch of {BATCH_SIZE} rows cannot be split over {world} ranks")
    rows_per_rank = BATCH_SIZE // world
    device = torch.device("cuda", local) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    setup(args.seed)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")

    split = data.read_split(args.latents, "train", all_labels=spec.all_labels)
    sigma_data = data.latent_scale(split)["latent_std"]  # before the missing structures become empty ones
    latents, observed = split.latents.to(device), split.observed.to(device)
    shown = observed.clone()
    if spec.missing_as_background:
        latents, observed = as_background(latents, observed)

    model = variants.build_model(spec, sigma_data).to(device)
    loss_function = variants.build_loss(spec, sigma_data)
    ema = variants.EMA(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.0)
    trained = model
    if world > 1:
        device_ids = [local] if device.type == "cuda" else None
        trained = DistributedDataParallel(
            model, device_ids=device_ids, broadcast_buffers=False, find_unused_parameters=True
        )
    generators = variants.Generators(args.seed, device, rank)

    args.out.mkdir(parents=True, exist_ok=True)
    start = 0
    if (args.out / "last.pt").exists():
        state = torch.load(args.out / "last.pt", map_location="cpu", weights_only=False)
        if state["world_size"] != world or state["variant"] != spec.name or state["training_seed"] != args.seed:
            raise ValueError("last.pt was written by another run")
        model.load_state_dict(state["model"])
        ema.shadow.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        saved = state["rank_rng"][rank]
        for name, generator in generators.by_name.items():
            generator.set_state(saved[name])
        torch.set_rng_state(saved["torch_cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(saved["torch_cuda"], device)
        start = int(state["epoch"])
    if rank == 0:
        trim_history(args.out / "metrics.jsonl", start)

    batches = len(split.cases) // BATCH_SIZE
    own = slice(rank * rows_per_rank, (rank + 1) * rows_per_rank)
    for epoch in range(start, args.epochs):
        tic = time.monotonic()
        order = torch.randperm(len(split.cases), generator=generators["order"])
        trained.train()
        trace, counts = hashlib.sha256(), Counter()
        total = torch.zeros((), device=device)
        for batch in range(batches):
            rows = order[batch * BATCH_SIZE : (batch + 1) * BATCH_SIZE].to(device)
            condition, target = variants.training_examples(spec, observed[rows], generators)
            for array in (rows, condition, target):
                trace.update(array.cpu().numpy().tobytes())
            missing = ~shown[rows]
            counts.update(
                condition_total=int(condition.sum()),
                target_total=int(target.sum()),
                missing_condition=int((condition & missing).sum()),
                missing_target=int((target & missing).sum()),
            )
            optimizer.zero_grad(set_to_none=True)
            value, _ = loss_function.given_examples(
                trained,
                latents[rows][own],
                observed[rows][own],
                condition[own],
                target[own],
                generators["noise"],
            )
            if not torch.isfinite(value):
                raise FloatingPointError(f"epoch {epoch + 1}, batch {batch}: the loss is not finite")
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            ema.update(model)
            total += value.detach()
        if world > 1:
            dist.all_reduce(total)
        if rank == 0:
            row = {
                "epoch": epoch + 1,
                "steps": batches,
                "train_loss": float(total / (world * batches)),
                "seconds": time.monotonic() - tic,
                "mask_trace_sha256": trace.hexdigest(),
                "mask_counts": dict(counts),
                "updates": (epoch + 1) * batches,
                "world_size": world,
            }
            with (args.out / "metrics.jsonl").open("a") as file:
                file.write(json.dumps(row) + "\n")
        if (epoch + 1) % SAVE_EVERY == 0 or epoch + 1 == args.epochs:
            save_checkpoint(args, spec, model, ema, optimizer, generators, device, world, rank, epoch + 1, sigma_data)
    if rank == 0:
        save(args.out / "final.pt", torch.load(args.out / "last.pt", map_location="cpu", weights_only=False))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def save_checkpoint(args, spec, model, ema, optimizer, generators, device, world, rank, epoch, sigma_data) -> None:
    """``last.pt``: weights, moving average, optimizer and the generators of every rank."""
    rng = {name: generator.get_state().cpu() for name, generator in generators.by_name.items()}
    rng["torch_cpu"] = torch.get_rng_state()
    if device.type == "cuda":
        rng["torch_cuda"] = torch.cuda.get_rng_state(device).cpu()
    states = [None] * world
    if world > 1:
        dist.all_gather_object(states, rng)
    else:
        states = [rng]
    if rank == 0:
        state = {
            "epoch": epoch,
            "model": model.state_dict(),
            "ema": ema.shadow.state_dict(),
            "optimizer": optimizer.state_dict(),
            "variant": spec.name,
            "training_seed": args.seed,
            "std": sigma_data,
            "rank_rng": states,
            "world_size": world,
        }
        save(args.out / "last.pt", state)
    if world > 1:
        dist.barrier()


if __name__ == "__main__":
    main()
