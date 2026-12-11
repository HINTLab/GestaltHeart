#!/usr/bin/env python3
"""Record the golden of the simulated fragments with the reference code (`simulated_fragments/mm10`, `k5`, `rj1b`).

    python tests/golden/record_simulated_fragments.py --reference <checkout of the tag `reference`> [--out <directory>]

Inputs: ``simulated_fragments_inputs.py``.  Stored (``simulated_fragments.json`` and ``.npz``):

- training examples: one epoch of the four example draws (and of GestaltHeart on the latents as background), with
  the epoch order and the generators of training seed 42;
- one training step of each network (and of the variant as background) from a seeded initialization: loss, gradient
  norm, and digests of the gradients, the updated weights and the moving average; the loss of a second call;
- the noise of samples 0 to 4 of two test cases (seeds and digests);
- the packs of the requests of every test case, and query points of the grid;
- sampling: the reference sampling loops (batches of 8, joint groups) on two cases with ``NUM_STEPS`` steps.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")
os.environ.setdefault("OMP_NUM_THREADS", "1")  # as tests/conftest.py

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import golden  # noqa: E402
import simulated_fragments_inputs as inputs  # noqa: E402


def tensor_digests(tensors) -> list[str]:
    return [golden.digest(t.detach().cpu().numpy())["sha256"] for t in tensors]


def record_examples(C, observed: torch.Tensor) -> dict:
    order = torch.randperm(len(observed), generator=torch.Generator().manual_seed(inputs.SEED))
    arrays = {"order": order.numpy()}
    draws = [(network, network, observed) for network in inputs.NETWORKS]
    draws.append(("J1b_bg", "J1b", torch.ones_like(observed)))
    for label, network, shown in draws:
        target = torch.Generator().manual_seed(inputs.SEED + 1009)
        condition = torch.Generator().manual_seed(inputs.SEED + 1021)
        conditions, targets = [], []
        for batch in range(inputs.EPOCH_BATCHES):
            rows = order[batch * inputs.BATCH : (batch + 1) * inputs.BATCH]
            c, t, _ = C.masks(shown[rows], network, target, condition)
            conditions.append(c.numpy())
            targets.append(t.numpy())
        arrays[f"examples__{label}__condition"] = np.concatenate(conditions)
        arrays[f"examples__{label}__target"] = np.concatenate(targets)
        arrays[f"examples__{label}__after"] = torch.cat(
            [torch.rand(4, generator=target), torch.rand(4, generator=condition)]
        ).numpy()
    return arrays


def record_training_step(C, observed: torch.Tensor) -> dict:
    order = torch.randperm(len(observed), generator=torch.Generator().manual_seed(inputs.SEED))
    rows = order[: inputs.BATCH]
    steps = {}
    for label, network in [(n, n) for n in inputs.NETWORKS] + [("J1b_bg", "J1b")]:
        latents, shown = inputs.batch_latents(inputs.SEED + 7), observed[rows]
        if label == "J1b_bg":
            latents = torch.where(shown[:, :, None, None], latents, torch.zeros_like(latents))
            shown = torch.ones_like(shown)
        torch.manual_seed(0)
        model, loss = C.build(network, inputs.SIGMA_DATA)
        model.train()
        ema = C.EMA(model)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
        c, t, _ = C.masks(
            shown,
            network,
            torch.Generator().manual_seed(inputs.SEED + 1009),
            torch.Generator().manual_seed(inputs.SEED + 1021),
        )
        noise = torch.Generator().manual_seed(inputs.SEED + 1045)
        part = slice(0, inputs.STEP_ROWS)
        optimizer.zero_grad(set_to_none=True)
        value = C.objective(model, loss, latents[part], shown[part], c[part], t[part], label, noise)
        value.backward()
        gradients = tensor_digests(p.grad for p in model.parameters())
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        ema.update(model)
        again = C.objective(model, loss, latents[part], shown[part], c[part], t[part], label, noise)
        steps[label] = {
            "loss": value.item(),
            "gradient_norm": norm.item(),
            "loss_again": again.item(),
            "gradients": gradients,
            "weights": tensor_digests(model.parameters()),
            "ema": tensor_digests(ema.shadow.parameters()),
            "names": [name for name, _ in model.named_parameters()],
        }
        print(f"training step {label}: loss {value.item():.6f}")
    return steps


def record_noise(K) -> dict:
    """Seeds and digests of the noise (``[10, 96, 96]`` per kind, slot order): random draws do not compress."""
    table = {}
    for case in inputs.CASES:
        rows = inputs.requests(case)
        for k in range(5):
            initial, path, seeds = K.noise(case, rows, k, "cpu")
            table[f"{case}/k{k}"] = {
                "seeds": {kind: {str(s): v for s, v in values.items()} for kind, values in seeds.items()},
                "initial": golden.digest(torch.stack([initial[s] for s in inputs.IDS]).numpy()),
                "path": golden.digest(torch.stack([path[s] for s in inputs.IDS]).numpy()),
            }
    return table


def record_sampling(C, K, RJ) -> dict:
    # the reference loops with NUM_STEPS steps: the defaults of the two sampling functions they call.  Both are
    # wrapped by torch.inference_mode(), so the defaults to change are those of the wrapped functions.
    batch, single = C.sample_batch.__wrapped__, C.sample.__wrapped__
    if batch.__defaults__ != (64,) or single.__defaults__ != (64, None):
        raise SystemExit(f"unexpected defaults {batch.__defaults__} {single.__defaults__} of the reference sampling")
    batch.__defaults__ = (inputs.NUM_STEPS,)
    single.__defaults__ = (inputs.NUM_STEPS, None)
    results = {}
    for index, (label, network, _, joint) in enumerate(inputs.SAMPLERS):
        torch.manual_seed(100 + index)
        model, _ = C.build(network, inputs.SIGMA_DATA)
        model.eval().requires_grad_(False)
        for case_index, case in enumerate(inputs.CASES):
            rows = inputs.requests(case)
            initial, path, _ = K.noise(case, rows, case_index, "cpu")
            latents = inputs.batch_latents(inputs.SEED + 20 + case_index, rows=1)
            sampler = RJ.Sampler(model, 8, joint) if label == "R_J1b_joint" else K.Sampler(model, network, 8)
            with torch.inference_mode():
                output = sampler.case(latents, rows[: inputs.ROWS], initial, path, "cpu")
            results[f"{label}/{case}"] = {
                "digest": golden.digest(output),
                "row_sums": [float(v) for v in output.astype(np.float64).sum(axis=(1, 2))],
                "effective_batch": sampler.effective_batch,
                "batch_checks_passed": all(check["passed"] for check in sampler.batch_checks),
            }
            print(f"sampling {label} {case}: effective batch {sampler.effective_batch}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()

    reference = args.reference.resolve()
    sys.path[:0] = [str(reference), str(reference / "simulated_fragments")]
    # k5.sample reads the workspace of the paper's runs at import; an empty one is enough here
    os.environ["GESTALTHEART_WORKSPACE"] = tempfile.mkdtemp()
    import mm10.common as C  # first: k5.sample puts the code of a run on the path
    import mm10.evaluate as E
    from k5 import sample as K
    from rj1b import sample as RJ

    import gestaltheart

    for module in (gestaltheart, C, K, RJ):
        if not Path(module.__file__).resolve().is_relative_to(reference):
            raise SystemExit(f"{module.__name__} was imported from {module.__file__}, not from {reference}")
    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()

    observed = torch.from_numpy(inputs.observed())
    arrays = record_examples(C, observed)
    requests = inputs.all_test_requests()
    for start, stop in inputs.QUERY_SLICES:
        arrays[f"query__{start}"] = E.query_chunk(start, stop, inputs.QUERY_GEOMETRY)
    table = {
        "meta": {"reference": commit, "torch": torch.__version__, "threads": torch.get_num_threads()},
        "training_step": record_training_step(C, observed),
        "noise": record_noise(K),
        "packs": {case: E.pack_requests(rows) for case, rows in requests.items()},
        "sampling": record_sampling(C, K, RJ),
    }
    print(golden.save("simulated_fragments", arrays, args.out))
    print(golden.save_json("simulated_fragments", table, args.out))


if __name__ == "__main__":
    main()
