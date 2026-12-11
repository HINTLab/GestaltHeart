#!/usr/bin/env python3
"""Record the generation experiments of the reference on synthetic samples, with a stand-in decoder.

    python tests/golden/record_generation.py --reference <checkout of the tag `reference`> [--out <directory>]

The scoring modes of the reference (``generation_rules --mode score``, ``generation_joint --mode gen``) run as they
are, with the tokenizer and the decoding replaced by ``generation_inputs.decode``: so their whole loop is recorded,
shard files and saved masks included.  The collect modes run on what they wrote and on synthetic trees; the
generation grid on a synthetic tree of point metadata; the distances of ``generation_diversity`` on decoded masks.
The workspace of the reference (``GESTALTHEART_WORKSPACE``) is the temporary directory of the inputs, which the
recorded files write as ``<root>``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")  # as in every record script; before numpy and torch are imported
sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
import golden  # noqa: E402

from tests.golden import generation_inputs  # noqa: E402


class StandInTokenizer:
    class_ids = generation_inputs.SLOTS


def stand_in(reference) -> None:
    """Replace the tokenizer and the decoding of the reference by ``generation_inputs.decode``."""
    import gestaltheart.baselines.nonlearned as nonlearned
    import gestaltheart.tokenizer.evaluate_fullres as fullres
    import gestaltheart.tokenizer.frozen as frozen

    frozen.load_frozen_tokenizer = lambda *args, **kwargs: (StandInTokenizer(), {})

    def decode_grid(tokenizer, z, **kwargs):
        return generation_inputs.decode(z.cpu().numpy(), generation_inputs.SLOTS), {"grid_complete": True}

    def decode_slots(tokenizer, z, class_list, **kwargs):
        return generation_inputs.decode(z.cpu().numpy(), generation_inputs.SLOTS, [int(c) for c in class_list])

    fullres.decode_occupancy_grid = decode_grid
    nonlearned.decode_slots = decode_slots


def files(root: Path, base: Path) -> dict[str, str]:
    """Every file under ``root`` (or ``root`` itself): JSON as text without its creation time and with ``base``
    written ``<root>``, npz arrays by digest."""
    found = {}
    paths = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
    if not paths:
        raise ValueError(f"nothing to record under {root}")
    for path in paths:
        key = path.name if root.is_file() else str(path.relative_to(root))
        if path.suffix == ".npz":
            with np.load(path) as archive:
                found[key] = json.dumps({k: golden.digest(archive[k]) for k in sorted(archive.files)})
        else:
            content = json.loads(path.read_text())
            content["created_at"] = "<time>"
            found[key] = json.dumps(content).replace(str(base), "<root>")
    return found


def _score_args(samples: Path, **changes) -> SimpleNamespace:
    common = dict(
        samples=str(samples), grid_size=48, chunk_size=4096, limit_samples=None, sample_ids=None, device="cpu"
    )
    common.update(n_shards=2, outdir=None, save_masks=0, exclusive=False, exclusive_orders=None, excl_outdir_stem=None)
    return SimpleNamespace(**{**common, **changes})


def record_rules(gr, root: Path, samples: Path) -> dict:
    """generation_rules: score two shards (two samples' masks kept), score shard 0 in both exclusive orders, collect."""
    rules_root = root / "rules"
    for shard in (0, 1):
        gr.score(_score_args(samples, outdir=str(rules_root / "run_a"), shard=shard, save_masks=2))
    gr.score(
        _score_args(
            samples, shard=0, save_masks=1, exclusive_orders=["A", "B"], excl_outdir_stem=str(rules_root / "run_a")
        )
    )
    gr.OUT = rules_root
    gr.collect(SimpleNamespace(runs=["run_a", "run_a_excl", "missing"], output=str(root / "gen_rules.json")))
    return {"rules": files(rules_root, root), "rules_collect": files(root / "gen_rules.json", root)}


def reference_descriptors(sets: dict) -> list[dict]:
    rng = np.random.default_rng(17)
    rows = []
    for i in range(9):
        source = ("imagecas", "whs3d", "totalseg")[i % 3]
        k = len(sets[source])
        rows.append(
            {"case_id": f"{source}__{i}", "source": source, "descriptor": rng.normal(size=8 * k + k * (k - 1)).tolist()}
        )
    return rows


def record_joint(gj, root: Path, samples: Path) -> dict:
    """generation_joint: gen with descriptors and reassembly (run_a), each alone (run_b); collect at both scales."""
    joint_root = root / "joint"
    gj.GEN_RULES, gj.OUT = root / "rules", joint_root
    options = dict(samples=str(samples), n_shards=2, limit_samples=None, device="cpu")
    for shard in (0, 1):
        gj.gen(
            SimpleNamespace(
                **options, outdir=str(joint_root / "run_a"), shard=shard, descriptors=True, shuffle_rules=True
            )
        )
    for shard, (descriptors, shuffle) in enumerate(((True, False), (False, True))):
        run_b = str(joint_root / "run_b")
        gj.gen(SimpleNamespace(**options, outdir=run_b, shard=shard, descriptors=descriptors, shuffle_rules=shuffle))
    (joint_root / "reference").mkdir(parents=True)
    rows = reference_descriptors(gj.SETS)
    (joint_root / "reference" / "val_shard_00.json").write_text(json.dumps({"rows": rows}))
    found = {}
    for scale in ("ref", "pooled"):
        output = root / f"joint_{scale}.json"
        gj.collect(SimpleNamespace(runs=["run_a", "run_b", "missing"], output=str(output), scale=scale))
        found[f"joint_collect_{scale}"] = files(output, root)
    run_b = files(joint_root / "run_b", root)
    found["joint"] = files(joint_root / "run_a", root) | {f"b/{k}": v for k, v in run_b.items()}
    return found


def diversity_masks() -> torch.Tensor:
    """The PA of every sample, then two empty masks."""
    masks = [
        generation_inputs.decode(z[None], generation_inputs.SLOTS, [5])[..., 0] for z in generation_inputs.latents()
    ]
    return torch.from_numpy(np.stack(masks + [np.zeros((48,) * 3, bool)] * 2))


def record_diversity(gd, root: Path) -> dict:
    masks = diversity_masks()
    distance = gd.pairwise_distance(masks, torch.device("cpu"))
    summary = gd._summary(distance, [int(m.sum()) for m in masks], {"size": 48}, 5, {"samples": "<samples>"})
    summary["created_at"], summary["stage1_checkpoint"] = "<time>", "<checkpoint>"
    generation_inputs.diversity_tree(root / "diversity")
    gd.OUT = root / "diversity"
    gd.collect(SimpleNamespace(runs=["J1b_s42", "J1b_s43", "EM_T3", "S14b_s42"], output=str(root / "diversity.json")))
    return {
        "pairwise_distance": json.dumps(golden.digest(distance)),
        "diversity_summary": json.dumps(summary),
        "diversity_collect": files(root / "diversity.json", root),
    }


def reference_modules(reference: Path, workspace: Path) -> tuple:
    """``generation_rules``, ``generation_joint`` and ``generation_diversity`` of the reference, imported with
    ``workspace`` as its workspace: the reference builds its default paths (the tokenizer checkpoint that the rule
    rows record) from ``GESTALTHEART_WORKSPACE`` when it is imported, so they are recorded as ``<root>/...``."""
    os.environ["GESTALTHEART_WORKSPACE"] = str(workspace)  # before the reference is imported
    sys.path.insert(0, str(reference))
    for name in [m for m in sys.modules if m == "gestaltheart" or m.startswith("gestaltheart.")]:
        del sys.modules[name]
    from gestaltheart.evaluation import generation_diversity as gd
    from gestaltheart.evaluation import generation_joint as gj
    from gestaltheart.evaluation import generation_rules as gr

    if not Path(gr.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {gr.__file__}, not from {reference}")
    return gr, gj, gd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    reference = args.reference.resolve()
    with tempfile.TemporaryDirectory(prefix="golden_generation_") as tmp:
        root = Path(tmp).resolve()  # resolved, as the reference resolves its workspace
        gr, gj, gd = reference_modules(reference, root)
        stand_in(reference)
        generation_inputs.points_tree(root)
        gr.DATA_PATH, gr.SPLIT_FILE = root / "points", root / "split.json"
        samples = root / "samples.npz"
        seeds = np.arange(100, 100 + generation_inputs.NUM_SAMPLES)
        latents = generation_inputs.latents()
        np.savez(samples, latents=latents, class_ids=np.asarray(generation_inputs.SLOTS), seeds=seeds)
        outputs = {"grid_256": json.dumps(gr.frame(256))}
        outputs.update(record_rules(gr, root, samples))
        outputs.update(record_joint(gj, root, samples))
        outputs.update(record_diversity(gd, root))
    commit = subprocess.run(
        ["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    tables = {
        "outputs": outputs,
        "latents": hashlib.sha256(latents.tobytes()).hexdigest(),
        "meta": {"reference": commit},
    }
    print(golden.save_json("generation", tables, args.out))


if __name__ == "__main__":
    main()
