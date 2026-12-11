"""The holdout chambers in the estimated frame (``experiments.visible_frame``): resumable rows, the guard of the frame
root, the command line, the control flow of ``holdout sample`` with the GPU parts faked (without ``--rows`` the output
keys of the paper's files; with it, rows appended, resumed, and restarted on another GPU type), and, on the paper's
stored results, the Class mean placed in the case's own frame and the table of Supp. D.4.

Ported from the reference ``tests/test_visible_frame.py``; the two tests that read the stored results need
``GESTALTHEART_REAL_DATA`` with the keys ``stage2_outputs``, ``existing_points``, ``existing_masks`` and are skipped
otherwise.  The assertions on ``--limit_cases`` went with the option.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.visible_frame import holdout, holdout_class_mean, holdout_table
from experiments.visible_frame import rows as row_files
from tests.golden import frame_workspace as workspace
from tests.golden.real_cases import load_paths

PATHS = load_paths()
REAL = pytest.mark.skipif(PATHS is None or "stage2_outputs" not in PATHS, reason="GESTALTHEART_REAL_DATA is not set")
OLD_STAGE2_KEYS = [
    "schema_version",
    "created_at",
    "class_id",
    "condition_pool",
    "stage2_checkpoint",
    "checkpoint_source_holdout",
    "frame",
    "num_samples",
    "num_steps",
    "sampler_seed_policy",
    "decode",
    "n_rows",
    "target_rows",
]


def test_done_rows(tmp_path: Path) -> None:
    p = tmp_path / "rows" / "class_03.jsonl"
    row_files.append_row(p, {"case_id": "a", "gpu_name": "G1", "x": 1})
    row_files.append_row(p, {"case_id": "b", "gpu_name": "G1", "x": 2})
    with p.open("a") as f:
        f.write('{"case_id": "c", "gpu_na')  # a line cut by a kill
    rows = row_files.done_rows(p, gpu="G1")
    assert sorted(rows) == ["a", "b"]
    assert p.read_text().endswith("\n") and len(p.read_text().splitlines()) == 2
    row_files.append_row(p, {"case_id": "c", "gpu_name": "G1", "x": 3})
    assert sorted(row_files.done_rows(p, gpu="G1")) == ["a", "b", "c"]
    assert sorted(row_files.done_rows(p)) == ["a", "b", "c"]  # no GPU check (CPU rows)
    assert row_files.done_rows(p, gpu="G2") == {}  # another GPU type: set aside, start over
    assert not p.exists() and len(list(p.parent.glob("class_03.jsonl.stale_*"))) == 1
    assert row_files.done_rows(tmp_path / "missing.jsonl", gpu="G1") == {}


def test_outside(tmp_path: Path) -> None:
    root = tmp_path / "fit"
    for d in (root, root / "score_stage2" / "regression_s42"):
        with pytest.raises(SystemExit):
            row_files.outside(d, root)
    row_files.outside(tmp_path / "rows" / "score_stage2" / "imagecas" / "regression_s42", root)
    row_files.outside(tmp_path, root / "x")


def test_cli_defaults(monkeypatch) -> None:
    seen = {}
    monkeypatch.setattr(holdout, "sample", lambda a: seen.update(vars(a)))
    holdout.main(
        [
            "sample",
            "--frame_root",
            "r",
            "--latents",
            "l",
            "--split_file",
            "s",
            "--structure",
            "3",
            "--tokenizer",
            "t",
            "--points",
            "p",
            "--masks",
            "m",
            "--model",
            "c",
            "--output_dir",
            "o",
        ]
    )
    assert seen["rows"] is False and seen["num_samples"] == 5


FRAME = {"shifts_est": [24.0, 23.5, 24.5], "sf_est": 0.05, "center_err_mm": 3.0, "volume_ratio_est_over_true": 1.1}


def _run_sample(paths: dict, cases: list[str], output: Path, gpu: str, rows: bool, monkeypatch) -> int:
    """``holdout sample`` with every GPU and label call faked; returns the number of sampler calls."""
    checkpoint = paths["points"].parent / "fake.pt"
    if not checkpoint.exists():
        torch.save({"provenance": {"source_holdout": {"protocol": "MM_G6"}, "model_kind": "fake_acm"}}, checkpoint)
    calls = []

    def complete(model, latents, condition, target, generator):
        calls.append(1)
        return latents

    root = paths["points"].parent / "fit"
    root.mkdir(exist_ok=True)
    (root / "latents_est").mkdir(exist_ok=True)
    for case in cases:
        np.savez(
            root / "latents_est" / f"{case}.npz", class_06=np.zeros((workspace.TOKENS, workspace.CHANNELS), np.float16)
        )
    monkeypatch.setattr(holdout, "read_frames", lambda r: {c: FRAME for c in cases})
    monkeypatch.setattr(holdout, "load_tokenizer", lambda *a, **k: (workspace.StandInTokenizer(), {}))
    monkeypatch.setattr(holdout, "load_generative", lambda *a, **k: object())
    monkeypatch.setattr(holdout, "complete", complete)
    monkeypatch.setattr(holdout, "decode_grid", lambda *a, volume_shape, **k: np.zeros((*volume_shape, 1), bool))
    monkeypatch.setattr(holdout, "load_masks", lambda m, c, s, shape: np.zeros((*shape, len(s)), bool))
    monkeypatch.setattr(
        holdout, "mask_scores", lambda p, t: {"iou": 0.5, "dice": 0.6, "pred_voxels": 3, "gt_voxels": 4}
    )
    monkeypatch.setattr(holdout, "pairwise_diversity", lambda masks: 0.0)
    monkeypatch.setenv("VF_GPU_NAME", gpu)
    data = ["--points", str(paths["points"]), "--latents", str(paths["latents"]), "--masks", str(paths["masks"])]
    data += ["--split_file", str(paths["points"] / "split_v1.json"), "--tokenizer", "t", "--device", "cpu"]
    options = ["--frame_root", str(root), "--structure", "3", "--model", str(checkpoint), "--num_samples", "1"]
    holdout.main(["sample", *data, *options, "--output_dir", str(output), *(["--rows"] if rows else [])])
    return len(calls)


def test_sample_rows(tmp_path: Path, monkeypatch) -> None:
    paths = workspace.build(tmp_path / "workspace")
    cases = sorted(c for c in json.loads((paths["points"] / "split_v1.json").read_text())["val"] if "imagecas" in c)[:2]
    # default call: the output keys without --rows, no rows file
    d = tmp_path / "default"
    assert _run_sample(paths, cases, d, "FAKE-A", rows=False, monkeypatch=monkeypatch) == 2
    rec = json.loads((d / "class_03.json").read_text())
    assert list(rec) == OLD_STAGE2_KEYS and rec["n_rows"] == 2 and not (d / "rows").exists()
    assert all("gpu_name" not in r for r in rec["target_rows"])
    # --rows: one line per case, resume, another GPU type starts over
    n = tmp_path / "new"
    assert _run_sample(paths, cases, n, "FAKE-A", rows=True, monkeypatch=monkeypatch) == 2
    lines = (n / "rows/class_03.jsonl").read_text().splitlines()
    assert len(lines) == 2 and {json.loads(x)["gpu_name"] for x in lines} == {"FAKE-A"}
    rec = json.loads((n / "class_03.json").read_text())
    assert rec["gpu_name"] == "FAKE-A" and rec["model_kind"] == "fake_acm" and rec["n_rows_resumed"] == 0
    assert [r["case_id"] for r in rec["target_rows"]] == cases
    assert _run_sample(paths, cases, n, "FAKE-A", rows=True, monkeypatch=monkeypatch) == 0  # resumed
    assert json.loads((n / "class_03.json").read_text())["n_rows_resumed"] == 2
    assert _run_sample(paths, cases, n, "FAKE-B", rows=True, monkeypatch=monkeypatch) == 2  # other GPU: recomputed
    lines = (n / "rows/class_03.jsonl").read_text().splitlines()
    assert len(lines) == 2 and {json.loads(x)["gpu_name"] for x in lines} == {"FAKE-B"}
    assert len(list((n / "rows").glob("class_03.jsonl.stale_*"))) == 1
    with pytest.raises(SystemExit):  # --rows never writes into the frame root
        _run_sample(paths, cases, paths["points"].parent / "fit" / "score_stage2/x", "FAKE-A", True, monkeypatch)


@REAL
@pytest.mark.slow
def test_class_mean_two_cases(tmp_path: Path, monkeypatch) -> None:
    stage2 = PATHS["stage2_outputs"]
    frames = holdout_class_mean.read_frames(stage2 / "visible_frame_g6")
    monkeypatch.setattr(holdout_class_mean, "read_frames", lambda root: dict(sorted(frames.items())[:2]))
    out = tmp_path / "template"
    arguments = [
        "--fit",
        "imagecas",
        "--frame_root",
        str(stage2 / "visible_frame_g6"),
        "--templates",
        str(stage2 / "review1/templates"),
        "--points",
        str(PATHS["existing_points"]),
        "--masks",
        str(PATHS["existing_masks"]),
        "--output_dir",
        str(out),
        "--workers",
        "2",
    ]
    holdout_class_mean.main(arguments)
    lines = (out / "rows/cases.jsonl").read_text().splitlines()
    assert len(lines) == 2
    worst = 0.0
    for cid in (3, 4, 5, 7, 9, 10):
        rec = json.loads((out / f"class_{cid:02d}.json").read_text())
        assert rec["n_rows"] == 2 and rec["fit_source"] == "imagecas"
        stored = stage2 / "review1/holdout/template/G6" / f"class_{cid:02d}.json"
        ref = {r["case_id"]: r for r in json.loads(stored.read_text())["target_rows"]}
        for r in rec["target_rows"]:
            assert 0.0 <= r["generated_iou"] <= 1.0
            worst = max(worst, abs(r["true_frame_iou"] - ref[r["case_id"]]["generated_iou"]))
            assert r["true_frame_pred_voxels"] == ref[r["case_id"]]["generated_pred_voxels"]
    assert worst <= 1e-12, worst
    holdout_class_mean.main(arguments)  # resumed: nothing appended
    assert len((out / "rows/cases.jsonl").read_text().splitlines()) == 2


def _sources(stage2: Path, rows_root: Path) -> dict:
    seeds, fits = (42, 43, 44), {"imagecas": "visible_frame_g6", "totalseg": "visible_frame_g6_tsfit"}
    return {
        "ours": {
            "original": [str(stage2 / f"source_holdout_mm/eval/hoG6_J1b_s{s}") for s in seeds],
            **{f: [str(stage2 / r / f"score_stage2/hoG6_J1b_s{s}") for s in seeds] for f, r in fits.items()},
        },
        "ppca_em_T30": {
            "original": [str(stage2 / "source_holdout_mm/em/G6_T30/fullres")],
            **{f: [str(stage2 / r / "score_em/T30")] for f, r in fits.items()},
        },
        "regression": {
            "original": [str(stage2 / f"review1/holdout/matched/hoG6_RJ1b_s{s}") for s in seeds],
            **{f: [str(rows_root / f"score_stage2/{f}/hoG6_RJ1b_s{s}") for s in seeds] for f in fits},
        },
        "class_mean": {
            "original": [str(stage2 / "review1/holdout/template/G6")],
            **{f: [str(rows_root / f"score_template/{f}")] for f in fits},
        },
    }


def _fake_rows(root: Path, src: Path, shift: float, key: str = "generated_iou", extra: dict | None = None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("class_*.json")):
        rec = json.loads(f.read_text())
        rows = [
            {"case_id": r["case_id"], "class_id": r["class_id"], key: r["generated_iou"] + shift, **(extra or {})}
            for r in rec["target_rows"]
        ]
        (root / f.name).write_text(json.dumps({"target_rows": rows}))


def _table(tmp_path: Path, name: str, rows_root: Path) -> dict:
    (tmp_path / f"{name}.json").write_text(json.dumps(_sources(PATHS["stage2_outputs"], rows_root)))
    holdout_table.main(
        ["--sources", str(tmp_path / f"{name}.json"), "--output", str(tmp_path / name / "holdout_table.json")]
    )
    return json.loads((tmp_path / name / "holdout_table.json").read_text())


@REAL
def test_table(tmp_path: Path) -> None:
    stage2, rows_root = PATHS["stage2_outputs"], tmp_path / "rows_root"
    res = _table(tmp_path, "c1", rows_root)
    pct = lambda x: round(100 * x, 1)  # noqa: E731
    got = {
        m: [
            None if res["rows"][m][c]["macro"] is None else pct(res["rows"][m][c]["macro"])
            for c in ("original", "imagecas", "totalseg")
        ]
        for m in res["rows"]
    }
    assert got == {
        "ours": [64.2, 57.7, 52.6],
        "ppca_em_T30": [58.0, 53.6, 49.5],
        "regression": [63.9, None, None],
        "class_mean": [54.9, None, None],
    }, got
    diff = [(pct(b["delta"]), pct(b["ci95"][0]), pct(b["ci95"][1])) for b in res["ours_minus"]["ppca_em_T30"].values()]
    assert diff == [(6.2, 5.1, 7.2), (4.1, 3.2, 5.0), (3.1, 2.5, 3.7)], diff  # the difference row of the table
    assert res["n_expected_pairs"] == 600 and res["n_expected_cases"] == 100
    assert res["ours_minus"]["regression"]["imagecas"] is None
    assert res["rows"]["regression"]["imagecas"]["reason"] == "not_run"
    # wiring of the added rows: regression = its original rows - 0.05 in both fits, class mean = original - 0.1
    for fit in ("imagecas", "totalseg"):
        for s in (42, 43, 44):
            _fake_rows(
                rows_root / "score_stage2" / fit / f"hoG6_RJ1b_s{s}",
                stage2 / "review1/holdout/matched" / f"hoG6_RJ1b_s{s}",
                -0.05,
                extra={"gpu_name": "FAKE"},
            )
        template = stage2 / "review1/holdout/template/G6"
        _fake_rows(rows_root / "score_template" / fit, template, -0.1)
        _fake_rows(rows_root / "score_template" / fit, template, 0.0, key="true_frame_iou")
        for f in (rows_root / "score_template" / fit).glob("class_*.json"):  # both keys in one row
            est = {(r["case_id"]): r for r in json.loads(f.read_text())["target_rows"]}
            src = json.loads((template / f.name).read_text())["target_rows"]
            rows = [
                {
                    "case_id": r["case_id"],
                    "class_id": r["class_id"],
                    "generated_iou": r["generated_iou"] - 0.1,
                    "true_frame_iou": est[r["case_id"]]["true_frame_iou"],
                }
                for r in src
            ]
            f.write_text(json.dumps({"target_rows": rows}))
    res2 = _table(tmp_path, "c2", rows_root)
    r, c = res2["rows"]["regression"], res2["rows"]["class_mean"]
    for fit in ("imagecas", "totalseg"):
        assert abs(r[fit]["macro"] - (r["original"]["macro"] - 0.05)) < 1e-9
        assert abs(c[fit]["macro"] - (c["original"]["macro"] - 0.1)) < 1e-9
        assert abs(res2["est_minus_original"]["regression"][fit]["delta"] + 0.05) < 1e-9
        assert res2["checks"][f"class_mean_true_frame_rerender_{fit}"]["max_abs_diff_vs_holdout_template"] == 0.0
        assert res2["checks"][f"gpu_name_hoG6_RJ1b_s42_{fit}"] == ["None"]  # fake files carry no record key
        assert res2["ours_minus"]["class_mean"][fit] is not None
    assert (tmp_path / "c2/table_s15_rows.tex").read_text().count(r"\\") == 7
