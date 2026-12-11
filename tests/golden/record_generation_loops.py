#!/usr/bin/env python3
"""Record the sampling and decoding commands of the generation experiments of the reference, with stand-ins.

    python tests/golden/record_generation_loops.py --reference <checkout of the tag `reference`> [--out <directory>]

The reference commands run as they are on the trees of ``generation_workspace``, with the tokenizer, its decoders and
the generative models replaced by the stand-ins: ``generation sample``, ``generation_baselines`` (both modes),
``generation_rules --mode score --sample_ids``, ``generation_diversity --mode gen / ref`` (both splits) and
``generation_joint --mode ref``.  The rule rows of whole shards and the joint descriptors of the samples are in the
golden of ``record_generation.py``.  Grids of 48^3 where the reference allows a coarser grid (rules, diversity).
The workspace of the reference (``GESTALTHEART_WORKSPACE``) is the temporary directory of the trees, which the
recorded files write as ``<root>``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tests.golden import generation_workspace as workspace  # noqa: E402
from tests.golden import golden  # noqa: E402

SMALL = 48  # the coarser grid of the rules and the diversity


def stand_in(diffusion, regression) -> None:
    """Replace the loaders and the decoders of the reference where its commands look them up."""
    import gestaltheart.baselines.nonlearned as nonlearned
    import gestaltheart.evaluation.decode as decode_module
    import gestaltheart.evaluation.sampling_common as sampling_common
    import gestaltheart.tokenizer.evaluate_fullres as fullres
    import gestaltheart.tokenizer.frozen as frozen

    def decode_target_slot(tokenizer, z, *, target_id, **kwargs):
        return workspace.decode(z, [target_id])[..., 0]

    frozen.load_frozen_tokenizer = lambda *args, **kwargs: (workspace.StandInTokenizer(), {})
    sampling_common.load_denoiser = lambda path, device: regression if "regression" in str(path) else diffusion
    fullres.decode_occupancy_grid = lambda tokenizer, z, **kwargs: (workspace.decode(z), {"grid_complete": True})
    decode_module.decode_target_slot = decode_target_slot
    nonlearned.decode_slots = lambda tokenizer, z, class_list, **kwargs: workspace.decode(z, class_list)


def record_samples(generation, baselines, paths: dict, root: Path) -> dict:
    out = root / "generated"
    args = dict(stage2_checkpoint=str(root / "models/diffusion.pt"), device="cpu", n=3, seed=5, num_steps=4)
    generation.cmd_sample(SimpleNamespace(**args, latent_cache_root=str(paths["latents"]), out=str(out / "s.npz")))
    baselines.CACHE_ON = paths["latents"]
    baselines.classmean(SimpleNamespace(out=str(out / "class_mean.npz"), n=4))
    model = str(root / "models/regression.pt")
    baselines.regress(SimpleNamespace(checkpoint=model, out=str(out / "regression.npz"), n=4, device="cpu"))
    return workspace.fingerprints(out, root)


def record_rules(rules, paths: dict, root: Path) -> dict:
    args = dict(samples=str(paths["samples"]), grid_size=SMALL, chunk_size=4096, limit_samples=None, device="cpu")
    args.update(shard=0, n_shards=1, save_masks=0, exclusive=False, exclusive_orders=None, excl_outdir_stem=None)
    rules.score(SimpleNamespace(**args, sample_ids=[4, 1], outdir=str(root / "rules_ids")))
    return workspace.fingerprints(root / "rules_ids", root)


def record_diversity(diversity, paths: dict, root: Path) -> dict:
    diversity.CACHE_ON, diversity.SPLIT_FILE = paths["latents"], paths["points"] / "split_v1.json"
    common = dict(device="cpu", grid_size=SMALL, chunk_size=4096, limit_samples=None, limit_cases=None)
    for index in (4, 0):  # PA, SVC
        diversity.gen(
            SimpleNamespace(**common, class_index=index, samples=str(paths["samples"]), outdir=str(root / "d"))
        )
        for split in ("val", "test"):
            diversity.ref(SimpleNamespace(**common, class_index=index, split=split, outdir=str(root / f"d_{split}")))
    return {name: workspace.fingerprints(root / name, root) for name in ("d", "d_val", "d_test")}


def record_joint_reference(joint, paths: dict, root: Path) -> dict:
    joint.CACHE_ON, joint.SPLIT_FILE = paths["latents"], paths["points"] / "split_v1.json"
    for shard in (0, 1):
        args = dict(device="cpu", split="val", shard=shard, n_shards=2, limit_samples=None)
        joint.ref(SimpleNamespace(**args, outdir=str(root / "joint_reference")))
    joint.ref(
        SimpleNamespace(device="cpu", split="test", shard=0, n_shards=1, limit_samples=None, outdir=str(root / "jt"))
    )
    return workspace.fingerprints(root / "joint_reference", root) | {
        f"test/{k}": v for k, v in workspace.fingerprints(root / "jt", root).items()
    }


def reference_modules(reference: Path, root: Path) -> SimpleNamespace:
    """The modules of the reference that the commands run, imported with ``root`` as its workspace: the reference
    builds its default paths (the tokenizer checkpoint that the rule rows and the diversity record) from
    ``GESTALTHEART_WORKSPACE`` when it is imported, so they are recorded as ``<root>/...``."""
    os.environ["GESTALTHEART_WORKSPACE"] = str(root)  # before the reference is imported
    sys.path.insert(0, str(reference))
    for name in [m for m in sys.modules if m == "gestaltheart" or m.startswith("gestaltheart.")]:
        del sys.modules[name]
    from gestaltheart.baselines import generation_baselines as baselines
    from gestaltheart.evaluation import generation, generation_diversity, generation_joint, generation_rules
    from gestaltheart.generative.feedforward import ACM_MODEL_KIND

    if not Path(generation.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {generation.__file__}, not from {reference}")
    return SimpleNamespace(
        baselines=baselines,
        generation=generation,
        diversity=generation_diversity,
        joint=generation_joint,
        rules=generation_rules,
        acm_kind=ACM_MODEL_KIND,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    reference = args.reference.resolve()
    with tempfile.TemporaryDirectory(prefix="golden_generation_loops_") as tmp:
        root = Path(tmp).resolve()
        ref = reference_modules(reference, root)
        stand_in(*workspace.reference_models(ref.acm_kind))
        paths = workspace.build(root)
        ref.rules.DATA_PATH, ref.rules.SPLIT_FILE = paths["points"], paths["points"] / "split_v1.json"
        outputs = {
            "grid_48": json.dumps(ref.rules.frame(SMALL)),
            "samples": record_samples(ref.generation, ref.baselines, paths, root),
        }
        outputs["rules_ids"] = record_rules(ref.rules, paths, root)
        outputs["diversity"] = record_diversity(ref.diversity, paths, root)
        outputs["joint_reference"] = record_joint_reference(ref.joint, paths, root)
    commit = subprocess.run(["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    content = {"outputs": outputs, "meta": {"reference": commit.strip(), "torch": torch.__version__}}
    print(golden.save_json("generation_loops", content, args.out))


if __name__ == "__main__":
    main()
