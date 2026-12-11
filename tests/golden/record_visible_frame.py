#!/usr/bin/env python3
"""Record the analyses of the frame of the reference (``visible_frame``, ``visible_frame_cut``) on a synthetic
workspace.

    python tests/golden/record_visible_frame.py --reference <checkout of the tag `reference`> [--out <directory>]

The reference reads its paths from ``GESTALTHEART_WORKSPACE``: the workspace of ``frame_workspace`` (with
``frame_inputs``) is built where it looks.  Stand-ins for the tokenizer, its decoder and the two kinds of generative
model; PPCA-EM at rank 3; Class mean templates on a grid of 0.1.  Both fits: frames, encode, PPCA-EM fit, GestaltHeart
(seed 42, two samples) and GH (regression) (seed 42, with rows) for every withheld structure, PPCA-EM scores (T = 30,
and T = 0 of one structure), Class mean; the pairs of the ImageCAS fit; the table; the co-occurrence in the frame from
B (seed 42 of the three designs), its Class mean and its table.  Run with ``PYTHONHASHSEED=0`` (set here), as the
test does: the table sums over tables in the order of a set.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as Args

os.environ.setdefault("MKL_CBWR", "AUTO,STRICT")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.dont_write_bytecode = True  # leave no __pycache__ in the reference checkout

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tests.golden import frame_workspace as workspace  # noqa: E402
from tests.golden import golden  # noqa: E402

RANK = 3
FITS = {"imagecas": "visible_frame_g6", "totalseg": "visible_frame_g6_tsfit"}
COMPARED = ("visible_frame_g6", "visible_frame_g6_tsfit", "visible_frame_g6_rows", "visible_frame_e3")
EM_TASKS = (24, 25, 26, 27, 28, 29, 0)  # (T, structure): T = 30 of every structure, T = 0 of RA


def stand_in(paths: dict) -> None:
    import gestaltheart.baselines.nonlearned as nonlearned
    import gestaltheart.evaluation.decode as decode_module
    import gestaltheart.evaluation.sampling_common as sampling_common
    import gestaltheart.tokenizer.frozen as frozen
    from gestaltheart.generative.feedforward import FeedforwardACM

    def decode_target_slot(tokenizer, z, *, target_id, volume_shape, shifts, **kwargs):
        return workspace.occupancy(z, [target_id], volume_shape, shifts)[..., 0]

    def load_denoiser(path, device):
        if "RJ1b" in str(path):
            return workspace.reference_regression(path, FeedforwardACM)
        return workspace.reference_denoiser(path)

    frozen.load_frozen_tokenizer = lambda *a, **k: (workspace.StandInTokenizer(), {"class_ids": workspace.SLOTS})
    sampling_common.load_denoiser = load_denoiser
    decode_module.decode_target_slot = decode_target_slot
    nonlearned.STEP = workspace.TEMPLATE_STEP
    nonlearned.NGRID = int(round(2 * nonlearned.HALF / workspace.TEMPLATE_STEP)) + 1


def run_fit(vf, fit: str, paths: dict) -> None:
    root = paths["stage2"] / FITS[fit]
    vf.frames(
        Args(
            fit_source=fit,
            visible="6:8:15" if fit == "totalseg" else None,
            out_root=str(root),
            workers=2,
            limit_train=None,
            limit_cases=None,
        )
    )
    vf.encode(Args(out_root=str(root), device="cpu"))
    vf.em(Args(out_root=str(root), t_list=None))
    common = dict(out_root=str(root), device="cpu", limit_cases=None)
    holdout, regression = (
        paths["runs"] / name.format(42) / "best_gen.pt" for name in ("hoG6_J1b_s{}", "hoG6_RJ1b_s{}")
    )
    for task in range(6):
        directory = root / "score_stage2" / "hoG6_J1b_s42"
        vf.score_stage2(
            Args(
                **common,
                task_index=task,
                checkpoint=str(holdout),
                outdir=str(directory),
                num_samples=2,
                rows_jsonl=False,
            )
        )
        directory = paths["stage2"] / "visible_frame_g6_rows/score_stage2" / fit / "hoG6_RJ1b_s42"
        vf.score_stage2(
            Args(
                **common,
                task_index=task,
                checkpoint=str(regression),
                outdir=str(directory),
                num_samples=1,
                rows_jsonl=True,
            )
        )
    for task in EM_TASKS:
        vf.score_em(Args(out_root=str(root), task_index=task, device="cpu", t_list=None))
    vf.score_template(Args(fit_source=fit, out_root=None, outdir=None, limit_cases=None, workers=2))


def run(vf, ve, paths: dict) -> None:
    for fit in FITS:
        run_fit(vf, fit, paths)
    vf.collect(Args(out_root=str(paths["stage2"] / FITS["imagecas"]), runs="hoG6_J1b_s42:hoG6_J1b_s43:hoG6_J1b_s44"))
    vf.collect_s15(Args(rows_root=None, output=None))
    for arm in workspace.ARMS:
        stem = workspace.CUT_RUN.format(arm, 42)
        checkpoint = str(paths["stage2"] / "extra/runs" / stem / "last.pt")
        for task in range(3):
            outdir = str(paths["stage2"] / "visible_frame_e3/score" / stem)
            ve.score(
                Args(
                    device="cpu",
                    task_index=task,
                    checkpoint=checkpoint,
                    outdir=outdir,
                    frame="est",
                    frame_root=None,
                    num_samples=2,
                    limit_cases=None,
                )
            )
    outdir = str(paths["stage2"] / "visible_frame_e3/template")
    ve.template(Args(outdir=outdir, visibility=None, frame_root=None, task_index=None, limit_cases=None))
    ve.collect(Args(rows_root=None, output=None))


def main() -> None:
    if os.environ.get("PYTHONHASHSEED") != "0":  # the order of the sets of the table
        os.execve(sys.executable, [sys.executable, *sys.argv], dict(os.environ, PYTHONHASHSEED="0"))
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reference", required=True, type=Path, help="checkout of the tag `reference`")
    parser.add_argument("--out", type=Path, default=None, help="output directory (default: tests/golden/data)")
    args = parser.parse_args()
    reference = args.reference.resolve()
    with tempfile.TemporaryDirectory(prefix="golden_visible_frame_") as tmp:
        root = Path(tmp).resolve()
        os.environ["GESTALTHEART_WORKSPACE"] = str(root)  # before the reference is imported
        sys.path.insert(0, str(reference))
        from gestaltheart.evaluation import cooccurrence_cut as e3
        from gestaltheart.evaluation import visible_frame as vf
        from gestaltheart.evaluation import visible_frame_cut as ve

        if not Path(vf.__file__).resolve().is_relative_to(reference):
            raise SystemExit(f"gestaltheart was imported from {vf.__file__}, not from {reference}")
        paths = workspace.build(root)
        workspace.frame_inputs(paths)
        stand_in(paths)
        e3.VIS_DIR, ve.CARRIER_VISIBILITY = paths["designs"], paths["designs"] / "visibility_LRP_bridge_n40.json"
        vf.RANK = RANK
        run(vf, ve, paths)
        outputs = {name: workspace.fingerprints(paths["stage2"] / name, root) for name in COMPARED}
    commit = subprocess.run(["git", "-C", str(reference), "rev-parse", "HEAD"], capture_output=True, text=True).stdout
    content = {"outputs": outputs, "meta": {"reference": commit.strip(), "torch": torch.__version__}}
    print(golden.save_json("visible_frame", content, args.out), sum(len(v) for v in outputs.values()), "files")


if __name__ == "__main__":
    main()
