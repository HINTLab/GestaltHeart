"""The analyses of the frame give the files of the reference commands on a synthetic workspace, with the same
stand-ins (``record_visible_frame.py``).  Slow: about two minutes."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.visible_frame import cooccurrence, cooccurrence_table, encode, frame, holdout, holdout_class_mean
from tests.golden import frame_workspace as workspace
from tests.golden import golden
from tests.golden.record_visible_frame import COMPARED, EM_TASKS, FITS, RANK

pytestmark = pytest.mark.slow
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def stand_ins(monkeypatch):
    def decode_grid(tokenizer, latents, *, volume_shape, shifts, slot_ids=None, **_):
        return workspace.occupancy(latents, list(slot_ids or workspace.SLOTS), volume_shape, shifts)

    for module in (encode, holdout, cooccurrence):
        monkeypatch.setattr(module, "load_tokenizer", lambda *a, **k: (workspace.StandInTokenizer(), {}))
    for module in (holdout, cooccurrence):
        monkeypatch.setattr(module, "load_generative", lambda path, device="cpu": workspace.model(path))
    monkeypatch.setattr(holdout, "decode_grid", decode_grid)
    monkeypatch.setattr(holdout, "RANK", RANK)
    monkeypatch.setattr("experiments.baselines.class_mean.STEP", workspace.TEMPLATE_STEP)


def run_fit(fit: str, paths: dict, data: list[str]) -> None:
    root, stage2 = paths["stage2"] / FITS[fit], paths["stage2"]
    shared = ["--points", str(paths["points"]), "--split_file", str(paths["points"] / "split_v1.json")]
    visible = ["--visible", "6", "8", "15"] if fit == "totalseg" else []
    frame.main(["--fit", fit, *visible, *shared, "--frame_root", str(root), "--workers", "2"])
    encode.main(
        [
            *shared,
            "--tokenizer",
            str(paths["tokenizer"]),
            "--latents",
            str(paths["latents"]),
            "--frame_root",
            str(root),
            "--device",
            "cpu",
        ]
    )
    holdout.main(["em_fit", "--frame_root", str(root), "--latents", str(paths["latents"]), shared[2], shared[3]])
    runs = {name: paths["runs"] / name.format(42) / "best_gen.pt" for name in ("hoG6_J1b_s{}", "hoG6_RJ1b_s{}")}
    for structure in workspace.GROUP:
        task = [*data, "--frame_root", str(root), "--structure", str(structure)]
        output = root / "score_stage2/hoG6_J1b_s42"
        holdout.main(
            ["sample", *task, "--model", str(runs["hoG6_J1b_s{}"]), "--output_dir", str(output), "--num_samples", "2"]
        )
        output = stage2 / "visible_frame_g6_rows/score_stage2" / fit / "hoG6_RJ1b_s42"
        holdout.main(
            [
                "sample",
                *task,
                "--model",
                str(runs["hoG6_RJ1b_s{}"]),
                "--output_dir",
                str(output),
                "--num_samples",
                "1",
                "--rows",
            ]
        )
    for task in EM_TASKS:
        t, structure = (0, 1, 3, 10, 30)[task // 6], workspace.GROUP[task % 6]
        holdout.main(["em_score", *data, "--frame_root", str(root), "--t", str(t), "--structure", str(structure)])
    output = stage2 / "visible_frame_g6_rows/score_template" / fit
    holdout_class_mean.main(
        [
            "--fit",
            fit,
            "--frame_root",
            str(root),
            "--templates",
            str(stage2 / "extra/templates"),
            "--points",
            str(paths["points"]),
            "--masks",
            str(paths["masks"]),
            "--output_dir",
            str(output),
            "--workers",
            "2",
        ]
    )


def sources(stage2: Path) -> dict:
    """The rows of the table, where the reference reads them."""
    seeds, rows = workspace.SEEDS, stage2 / "visible_frame_g6_rows"
    return {
        "ours": {
            "original": [str(stage2 / f"source_holdout_mm/eval/hoG6_J1b_s{s}") for s in seeds],
            **{fit: [str(stage2 / root / f"score_stage2/hoG6_J1b_s{s}") for s in seeds] for fit, root in FITS.items()},
        },
        "ppca_em_T30": {
            "original": [str(stage2 / "source_holdout_mm/em/G6_T30/fullres")],
            **{fit: [str(stage2 / root / "score_em/T30")] for fit, root in FITS.items()},
        },
        "regression": {
            "original": [str(stage2 / f"extra/holdout/matched/hoG6_RJ1b_s{s}") for s in seeds],
            **{fit: [str(rows / f"score_stage2/{fit}/hoG6_RJ1b_s{s}") for s in seeds] for fit in FITS},
        },
        "class_mean": {
            "original": [str(stage2 / "extra/holdout/template/G6")],
            **{fit: [str(rows / f"score_template/{fit}")] for fit in FITS},
        },
    }


def run(paths: dict, scratch: Path) -> None:
    stage2, split = paths["stage2"], ["--split_file", str(paths["points"] / "split_v1.json")]
    data = [
        "--tokenizer",
        str(paths["tokenizer"]),
        "--points",
        str(paths["points"]),
        "--latents",
        str(paths["latents"]),
    ]
    data += ["--masks", str(paths["masks"]), *split, "--device", "cpu"]
    for fit in FITS:
        run_fit(fit, paths, data)
    runs = ["hoG6_J1b_s42", "hoG6_J1b_s43", "hoG6_J1b_s44"]
    holdout.main(
        [
            "pairs",
            "--frame_root",
            str(stage2 / FITS["imagecas"]),
            "--holdout",
            str(stage2 / "source_holdout_mm"),
            "--runs",
            *runs,
        ]
    )
    (scratch / "sources.json").write_text(json.dumps(sources(stage2)))
    table = [
        "--sources",
        str(scratch / "sources.json"),
        "--output",
        str(stage2 / "visible_frame_g6_rows/collect_s15.json"),
    ]
    environment = dict(os.environ, PYTHONHASHSEED="0", PYTHONPATH=str(ROOT))  # the order of the sets, as recorded
    subprocess.run(
        [sys.executable, "-m", "experiments.visible_frame.holdout_table", *table],
        env=environment,
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    from_b = stage2 / FITS["totalseg"]
    for arm in workspace.ARMS:
        stem = workspace.CUT_RUN.format(arm, 42)
        for structure in (3, 5, 7):
            cooccurrence.main(
                [
                    "sample",
                    *data,
                    "--frame_root",
                    str(from_b),
                    "--structure",
                    str(structure),
                    "--model",
                    str(stage2 / "extra/runs" / stem / "last.pt"),
                    "--output_dir",
                    str(stage2 / "visible_frame_e3/score" / stem),
                    "--num_samples",
                    "2",
                ]
            )
    cooccurrence.main(
        [
            "class_mean",
            "--frame_root",
            str(from_b),
            "--points",
            str(paths["points"]),
            "--masks",
            str(paths["masks"]),
            *split,
            "--output_dir",
            str(stage2 / "visible_frame_e3/template"),
            "--visibility",
            str(paths["designs"] / "visibility_LRP_bridge_n40.json"),
        ]
    )
    runs = {arm: [workspace.CUT_RUN.format(arm, s) for s in workspace.SEEDS] for arm in workspace.ARMS}
    (scratch / "runs.json").write_text(json.dumps(runs))
    cooccurrence_table.main(
        [
            "--rows_root",
            str(stage2 / "visible_frame_e3"),
            "--runs",
            str(scratch / "runs.json"),
            "--cooccurrence",
            str(stage2 / "extra/e3"),
            "--cooccurrence_class_mean",
            str(stage2 / "extra/e3/template/LRP_bridge_n40/rows.json"),
            "--holdout_class_mean",
            str(stage2 / "visible_frame_g6_rows/score_template/totalseg"),
            "--holdout_oracle",
            str(from_b / "score_stage2/hoG6_J1b_s42"),
            "--frame_root",
            str(from_b),
            *split,
            "--output",
            str(stage2 / "visible_frame_e3/collect_e3.json"),
        ]
    )


def test_visible_frame_commands(tmp_path: Path, stand_ins) -> None:
    root = (tmp_path / "workspace").resolve()
    paths = workspace.build(root)
    workspace.frame_inputs(paths)
    run(paths, tmp_path)
    expected = golden.load_json("visible_frame")["outputs"]
    different = []
    for name in COMPARED:
        found = workspace.fingerprints(paths["stage2"] / name, root)
        different += [
            f"{name}/{k}" for k in sorted(set(found) | set(expected[name])) if found.get(k) != expected[name].get(k)
        ]
    assert not different, f"{len(different)} files differ from the reference: {different[:8]}"
