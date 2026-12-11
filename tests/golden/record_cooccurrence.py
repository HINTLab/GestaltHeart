#!/usr/bin/env python3
"""Record the commands of the cutting co-occurrence experiment of the reference on a synthetic workspace.

    python tests/golden/record_cooccurrence.py --reference <checkout of the tag `reference`> [--out <directory>]

``cooccurrence_cut`` runs as it is on the workspace of ``frame_workspace`` (its module constants pointed there), with
the stand-ins of the tokenizer, its decoder and the generative model, and PPCA-EM at rank 3 with T in 0, 1: ``score``
for every run of the workspace and every task of its design (two samples per request), ``em_write`` and ``score_em``
and ``template`` for three designs, ``collect``.  The digests of every file it writes go to
``<out>/cooccurrence.json``; ``test_golden_cooccurrence.py`` runs the rewritten commands on the same workspace.
"""

from __future__ import annotations

import argparse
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
from tests.golden import frame_workspace as workspace  # noqa: E402
from tests.golden import golden  # noqa: E402

RANK, T_LIST, SAMPLES = 3, "0:1", 2
BASELINE_DESIGNS = ("LRP_cut_n40", "LRP_bridge_n40", "Cor_cut_n40")


def stand_in() -> None:
    import gestaltheart.evaluation.decode as decode_module
    import gestaltheart.evaluation.sampling_common as sampling_common
    import gestaltheart.tokenizer.frozen as frozen

    def decode_target_slot(tokenizer, z, *, target_id, volume_shape, shifts, **kwargs):
        return workspace.occupancy(z, [target_id], volume_shape, shifts)[..., 0]

    frozen.load_frozen_tokenizer = lambda *a, **k: (workspace.StandInTokenizer(), {"class_ids": workspace.SLOTS})
    sampling_common.load_denoiser = lambda path, device: workspace.reference_denoiser(path)
    decode_module.decode_target_slot = decode_target_slot


def run(e3, paths: dict) -> None:
    for key, name in workspace.RUNS.items():
        design = key.split("/")[0]
        x = e3.vis_x(design)
        for task in range(len(e3.tasks(x))):
            args = dict(device="cpu", x=x, task_index=task, num_samples=SAMPLES, limit_cases=None)
            checkpoint = str(paths["runs"] / name / "last.pt")
            e3.score(SimpleNamespace(**args, checkpoint=checkpoint, outdir=str(paths["results"] / "score" / name)))
    for design in BASELINE_DESIGNS:
        visibility = str(paths["designs"] / f"visibility_{design}.json")
        e3.em_write(SimpleNamespace(visibility=visibility, t_list=T_LIST, limit_cases=None))
        for t in (0, 1):
            for task in range(len(e3.tasks(e3.vis_x(design)))):
                e3.score_em(SimpleNamespace(visibility=visibility, t=t, task_index=task, device="cpu"))
        e3.template(SimpleNamespace(visibility=visibility))
    runs = str(paths["results"] / "runs.json")
    e3.collect(SimpleNamespace(runs_json=runs, output=str(paths["results"] / "collect.json")))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    reference = args.reference.resolve()
    sys.path.insert(0, str(reference))
    for name in [m for m in sys.modules if m == "gestaltheart" or m.startswith("gestaltheart.")]:
        del sys.modules[name]
    from gestaltheart.evaluation import cooccurrence_cut as e3

    if not Path(e3.__file__).resolve().is_relative_to(reference):
        raise SystemExit(f"gestaltheart was imported from {e3.__file__}, not from {reference}")
    stand_in()
    with tempfile.TemporaryDirectory(prefix="golden_cooccurrence_") as tmp:
        root = Path(tmp).resolve()
        paths = workspace.build(root)
        e3.OUT, e3.VIS_DIR, e3.CACHE_ON = paths["results"], paths["designs"], paths["latents"]
        e3.DATA_PATH, e3.SPLIT_FILE, e3.STAGE1_CKPT = (
            paths["points"],
            paths["points"] / "split_v1.json",
            paths["tokenizer"],
        )
        e3.RANK = RANK
        run(e3, paths)
        outputs = workspace.fingerprints(paths["results"], root)
    commit = subprocess.run(["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    content = {"outputs": outputs, "meta": {"reference": commit.strip(), "torch": torch.__version__}}
    print(golden.save_json("cooccurrence", content, args.out), f"{len(outputs)} files")


if __name__ == "__main__":
    main()
