#!/usr/bin/env python3
"""Record the golden of the completion experiments with the reference commands on a synthetic workspace.

    python tests/golden/record_completion_runs.py --reference <checkout of the tag `reference`> --tree small|full \
        [--out <directory>]

Builds the workspace of ``completion_workspace`` in a temporary directory, runs the reference commands of
``completion_scenarios`` on it with the stand-ins of the tokenizer, its decoder and the generative models, and writes
the fingerprints of their outputs to ``<out>/completion_runs_<tree>.json``.  ``test_golden_completion_runs.py`` runs
the rewritten commands on the same workspace.  The ``full`` tree decodes 256^3 grids: run it where a few GB of
memory are free.
"""

from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch  # noqa: E402

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tests.golden import golden  # noqa: E402
from tests.golden.completion_scenarios import SCENARIOS, fill  # noqa: E402
from tests.golden.completion_workspace import (  # noqa: E402
    CHANNELS,
    SHA256,
    SLOTS,
    TOKENS,
    StandInTokenizer,
    build,
    denoiser_weight,
    outputs,
    regression_forward,
    standin_occupancy,
)
from tests.golden.standin import StandInDenoiser  # noqa: E402


def patch_reference() -> None:
    """Replace the loaders and the decoders of the reference by the stand-ins, where the commands look them up."""
    from gestaltheart.evaluation import decode as decode_module
    from gestaltheart.evaluation import sampling_common
    from gestaltheart.generative.feedforward import FeedforwardACM
    from gestaltheart.tokenizer import evaluate_fullres, frozen

    class ReferenceModel(StandInDenoiser):
        def __init__(self, weight: torch.Tensor) -> None:
            super().__init__(weight)
            self.config = SimpleNamespace(
                num_parts=len(SLOTS), tokens_per_part=TOKENS, channels=CHANNELS, residual_prior_enabled=False,
                target_residual_scale=1.0,
            )  # fmt: skip
            self.sigma_min, self.sigma_max, self.condition_sigma_scale = 0.0, float("inf"), 0.0

        def round_sigma(self, sigma):
            return torch.as_tensor(sigma)

    class ReferenceRegression(FeedforwardACM):
        def __init__(self, weight: torch.Tensor) -> None:
            torch.nn.Module.__init__(self)
            self.weight = torch.nn.Parameter(weight, requires_grad=False)
            self.config = SimpleNamespace(num_parts=len(SLOTS), tokens_per_part=TOKENS, channels=CHANNELS)

        def forward(self, x, condition_mask, target_mask):
            return regression_forward(self.weight, x, condition_mask, target_mask)

    def load_tokenizer(path, device=None, compute_checkpoint_sha256=True, **_):
        return StandInTokenizer(), {"checkpoint_sha256": SHA256 if compute_checkpoint_sha256 else None}

    def load_denoiser(path, device):
        weight = denoiser_weight()
        return ReferenceRegression(weight) if "regression" in Path(path).name else ReferenceModel(weight)

    def decode_occupancy_grid(tokenizer, stage2_latents, *, volume_shape, shifts, scale_factor, chunk_size, device,
                              max_chunks=None, sdf_threshold=0.0, use_amp=False):  # fmt: skip
        occupancy = standin_occupancy(stage2_latents, SLOTS, SLOTS, volume_shape, shifts)
        total = int(occupancy[..., 0].size)
        record = {
            "volume_shape": [int(n) for n in volume_shape], "voxels_queried": total, "voxels_total": total,
            "chunks_run": -(-total // int(chunk_size)), "chunk_size": int(chunk_size), "max_chunks": None,
            "grid_complete": True, "sdf_threshold": float(sdf_threshold),
            "amp": bool(use_amp) and device.type == "cuda",
            "route": "encode_stage2 -> prepare_stage2_latents -> decode_uniform",
        }  # fmt: skip
        return occupancy, record

    def decode_target_slot(tokenizer, stage2_latents, *, target_id, volume_shape, shifts, scale_factor, **_):
        return standin_occupancy(stage2_latents, SLOTS, [target_id], volume_shape, shifts)[..., 0]

    def decode_slots(tokenizer, latents, class_list, *, volume_shape, shifts, scale_factor, device, chunk_size=65536):
        return standin_occupancy(latents, SLOTS, class_list, volume_shape, shifts)

    frozen.load_frozen_tokenizer = load_tokenizer
    sampling_common.load_denoiser = load_denoiser
    evaluate_fullres.decode_occupancy_grid = decode_occupancy_grid
    decode_module.decode_target_slot = decode_target_slot
    for name in ("complete_missing", "completion_fullres"):
        module = importlib.import_module(f"gestaltheart.evaluation.{name}")
        module.load_frozen_tokenizer, module.load_denoiser = load_tokenizer, load_denoiser
        module.decode_occupancy_grid = decode_occupancy_grid
    importlib.import_module("gestaltheart.baselines.nonlearned").decode_slots = decode_slots


SUBPROCESS = (
    "import runpy, sys\n"
    "module = sys.argv[1]\n"
    "sys.argv = [module] + sys.argv[2:]\n"
    "try:\n"
    "    runpy.run_module(module, run_name='__main__', alter_sys=True)\n"
    "except SystemExit as stop:\n"
    "    if stop.code not in (0, None):\n"
    "        raise\n"
)


def run(scenario: dict, paths: dict[str, str], reference: Path) -> None:
    module_name, argv = scenario["reference"]
    if scenario.get("hash_seed") is not None:  # no stand-in is needed by these commands
        env = dict(os.environ, PYTHONPATH=str(reference), PYTHONHASHSEED=str(scenario["hash_seed"]))
        command = [sys.executable, "-B", "-c", SUBPROCESS, module_name, *fill(argv, paths)]
        subprocess.run(command, env=env, check=True, cwd=paths["ws"])  # not the rewrite's directory: its package
        return
    module = importlib.import_module(module_name)
    saved = {}
    for target, values in scenario.get("patch", {}).get("reference", {}).items():
        patched = importlib.import_module(target)
        for key, value in values.items():
            saved[(target, key)] = getattr(patched, key)
            setattr(patched, key, value)
    sys.argv = [module_name, *fill(argv, paths)]
    try:
        module.main()
    finally:
        for (target, key), value in saved.items():
            setattr(importlib.import_module(target), key, value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--tree", required=True, choices=tuple(SCENARIOS))
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--keep", action="store_true", help="keep the workspace (its path is printed)")
    args = parser.parse_args()
    workspace = Path(tempfile.mkdtemp(prefix=f"gh_completion_{args.tree}_")).resolve()
    paths = {key: str(value) for key, value in build(workspace, args.tree).items()}
    paths.update(
        ws=str(workspace),
        split_file=f"{paths['points']}/split_v1.json",
        geometric=str(workspace / "outputs/phase4_E_stage2/hd50_geometric_baselines/hd50_geometric_baselines.json"),
    )
    os.environ["GESTALTHEART_WORKSPACE"] = str(workspace)
    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    import gestaltheart

    if not Path(gestaltheart.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {gestaltheart.__file__}, not from {reference}")
    patch_reference()
    recorded = {}
    for scenario in SCENARIOS[args.tree]:
        run(scenario, paths, reference)
        names = [name.format(**{**paths, "stage2": paths["stage2"]}) for name in scenario["outputs"]]
        recorded[scenario["name"]] = outputs(workspace, [str(Path(n).relative_to(workspace)) for n in names])
        print(f"{scenario['name']}: {len(recorded[scenario['name']])} outputs", flush=True)
    commit = subprocess.run(["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    content = {"reference": commit.strip(), "torch": torch.__version__, "scenarios": recorded}
    path = golden.save_json(f"completion_runs_{args.tree}", content, args.out)
    print(f"{path}: {len(recorded)} scenarios")
    if args.keep:
        print(f"workspace kept: {workspace}")
    else:
        shutil.rmtree(workspace)


if __name__ == "__main__":
    main()
