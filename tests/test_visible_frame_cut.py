"""The co-occurrence in the frame estimated from B (``experiments.visible_frame.cooccurrence`` and
``cooccurrence_table``): the frames it accepts and the guard of the frame root, the control flow of ``sample`` with the
GPU parts faked (the estimated frame and latents; resume; restart on another GPU type; rows readable by the table of
the co-occurrence), the Class mean placed in the case's own frame against ``experiments.cooccurrence.class_mean``, the
table on synthetic rows against known differences, and the command line.

Ported from the reference ``tests/test_visible_frame_cut.py``.  The table and the Class mean read stored results of
the paper (``GESTALTHEART_REAL_DATA``: ``stage2_outputs``, ``visible_frame_rows``, ``existing_points``,
``existing_masks``) and are skipped without them; the Class mean (about 20 CPU minutes) also needs
``GESTALTHEART_TEMPLATE_TEST=1``.  The assertions on run names (``run_stems``, ``stem_of``) went with the fixed run
names, those on ``--frame true`` with that option; the case index is the position in the validation list of the split.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from experiments.cooccurrence import class_mean as cooccurrence_class_mean
from experiments.cooccurrence import complete
from experiments.cooccurrence import table as cooccurrence_tables
from experiments.visible_frame import cooccurrence, cooccurrence_table, holdout
from experiments.visible_frame import rows as row_files
from tests.golden import frame_workspace as workspace
from tests.golden.real_cases import load_paths

PATHS = load_paths()
REAL = pytest.mark.skipif(PATHS is None or "stage2_outputs" not in PATHS, reason="GESTALTHEART_REAL_DATA is not set")
ROWS = pytest.mark.skipif(
    PATHS is None or "visible_frame_rows" not in PATHS, reason="GESTALTHEART_REAL_DATA lacks visible_frame_rows"
)
E3_ROW_KEYS = {
    "assd_mm",
    "case_id",
    "case_index",
    "centroid_mm",
    "class_id",
    "condition",
    "condition_class_ids",
    "dice",
    "diversity_1_minus_iou",
    "gt_voxels",
    "hd95_mm",
    "iou",
    "iou_samples",
    "n_samples",
    "pred_voxels",
    "volume_ratio",
}


def _frames(root: Path, cases: list[str], visible=(6, 8, 15), fit="totalseg") -> dict:
    frames = {
        c: {
            "shifts_est": [24.0 + i, 23.5, 24.5],
            "sf_est": 0.05 + 0.001 * i,
            "center_err_mm": 3.0 + i,
            "volume_ratio_est_over_true": 1.1,
        }
        for i, c in enumerate(cases)
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "frames.json").write_text(
        json.dumps({"visible_class_ids": list(visible), "fit_source": fit, "cases": frames})
    )
    return frames


def test_frames_and_guards(tmp_path: Path) -> None:
    frames = _frames(tmp_path / "from_b", ["imagecas__a", "imagecas__b"])
    assert cooccurrence.frame_cases(tmp_path / "from_b") == frames
    _frames(tmp_path / "imagecas_fit", ["imagecas__a"], visible=(6, 8, 13, 15), fit="imagecas")
    with pytest.raises(SystemExit):  # that fit also sees the coronary arteries
        cooccurrence.frame_cases(tmp_path / "imagecas_fit")
    with pytest.raises(SystemExit):
        row_files.outside(tmp_path / "from_b" / "x", tmp_path / "from_b")
    assert row_files.outside(tmp_path / "ok", tmp_path / "from_b") == (tmp_path / "ok").resolve()


def _run_sample(paths: dict, cases: list[str], output: Path, gpu: str, monkeypatch, limit: int = 2) -> dict:
    """``sample`` with every GPU call faked; returns what the sampler and the decoder were given."""
    seen = {"sampler": [], "decode": []}

    def sample(model, latents, condition, target, generator):
        seen["sampler"].append((latents.clone(), condition.clone(), target[0].nonzero().flatten().tolist()))
        return latents

    def decode_grid(tokenizer, latents, *, volume_shape, shifts, scale_factor, slot_ids, **_):
        seen["decode"].append((np.asarray(shifts, dtype=float).copy(), float(scale_factor), list(slot_ids)))
        return np.zeros((2, 2, 2, 1), bool)

    metrics = {
        "iou": 0.5,
        "dice": 0.6,
        "pred_voxels": 3.0,
        "gt_voxels": 4,
        "volume_ratio": 0.75,
        "assd_mm": 1.5,
        "hd95_mm": 4.0,
        "centroid_mm": 2.0,
    }
    monkeypatch.setattr(cooccurrence, "imagecas_cases", lambda split_file, split: cases[:limit])
    monkeypatch.setattr(cooccurrence, "load_tokenizer", lambda *a, **k: (workspace.StandInTokenizer(), {}))
    monkeypatch.setattr(cooccurrence, "load_generative", lambda *a, **k: object())
    monkeypatch.setattr(cooccurrence, "label", lambda masks, case, slot: np.zeros((2, 2, 2), bool))
    monkeypatch.setattr(cooccurrence, "mask_scores", lambda p, t: {"iou": 0.9})
    monkeypatch.setattr(complete, "complete", sample)
    monkeypatch.setattr(complete, "request_scores", lambda p, t, v: dict(metrics))
    monkeypatch.setattr(complete, "pairwise_diversity", lambda masks: 0.0)
    monkeypatch.setattr(holdout, "decode_grid", decode_grid)
    monkeypatch.setenv("VF_GPU_NAME", gpu)
    data = ["--points", str(paths["points"]), "--latents", str(paths["latents"]), "--masks", str(paths["masks"])]
    data += ["--split_file", str(paths["points"] / "split_v1.json"), "--tokenizer", "t", "--device", "cpu"]
    options = ["--frame_root", str(paths["frame_root"]), "--structure", "3", "--model", str(paths["model"])]
    cooccurrence.main(["sample", *data, *options, "--num_samples", "2", "--output_dir", str(output)])
    return seen


def test_sample_rows(tmp_path: Path, monkeypatch) -> None:
    paths = workspace.build(tmp_path / "workspace")
    validation = json.loads((paths["points"] / "split_v1.json").read_text())["val"]
    cases = sorted(c for c in validation if c.startswith("imagecas__"))
    paths["frame_root"], paths["model"] = tmp_path / "from_b", tmp_path / "run/last.pt"
    frames = _frames(paths["frame_root"], cases)
    (paths["frame_root"] / "latents_est").mkdir()
    rng = np.random.default_rng(0)
    for case in cases:
        arrays = {
            f"class_{s:02d}": rng.normal(size=(workspace.TOKENS, workspace.CHANNELS)).astype(np.float16)
            for s in (3, 4, 5, 6, 7, 8, 9, 10, 13, 15)
        }
        np.savez(paths["frame_root"] / "latents_est" / f"{case}.npz", **arrays)
    d = tmp_path / "est"
    seen = _run_sample(paths, cases, d, "FAKE-A", monkeypatch)
    assert len(seen["sampler"]) == 4  # 2 cases x 2 samples
    rec = json.loads((d / "class_03_two_hop.json").read_text())
    assert rec["n_rows"] == 2 and rec["gpu_name"] == "FAKE-A" and rec["n_rows_resumed"] == 0
    assert [r["case_id"] for r in rec["rows"]] == cases[:2]
    assert [r["case_index"] for r in rec["rows"]] == [validation.index(c) for c in cases[:2]]  # position in the split
    assert E3_ROW_KEYS <= set(rec["rows"][0]) and rec["rows"][0]["oracle_iou"] == 0.9
    assert rec["rows"][0]["condition_class_ids"] == [6, 8, 15] and rec["rows"][0]["frame"] == "est"
    # conditions are exactly B, and their latents are the ones re-encoded in the estimated frame
    z, condition, slots = seen["sampler"][0]
    assert slots == [2] and condition[0].nonzero().flatten().tolist() == [5, 7, 14]
    estimated = np.load(paths["frame_root"] / "latents_est" / f"{cases[0]}.npz")
    for c in (6, 8, 15):
        assert np.allclose(z[0, c - 1].numpy(), estimated[f"class_{c:02d}"].astype(np.float32))
    # every decode (oracle + samples) goes through the estimated frame of its case
    assert len(seen["decode"]) == 2 * (1 + 2)
    for (shifts, sf, target), case in zip(seen["decode"], [cases[0]] * 3 + [cases[1]] * 3, strict=True):
        assert target == [3] and np.allclose(shifts, frames[case]["shifts_est"]) and sf == frames[case]["sf_est"]
    table = cooccurrence_tables.load_rows([d / "class_03_two_hop.json"])  # readable by the co-occurrence table
    assert set(table) == {(c, 3, "two_hop") for c in cases[:2]}
    lines = (d / "rows/class_03_two_hop.jsonl").read_text().splitlines()
    assert len(lines) == 2 and {json.loads(x)["gpu_name"] for x in lines} == {"FAKE-A"}
    # resume, more cases, another GPU type
    assert len(_run_sample(paths, cases, d, "FAKE-A", monkeypatch)["sampler"]) == 0
    assert json.loads((d / "class_03_two_hop.json").read_text())["n_rows_resumed"] == 2
    assert len(_run_sample(paths, cases, d, "FAKE-A", monkeypatch, limit=3)["sampler"]) == 2
    assert json.loads((d / "class_03_two_hop.json").read_text())["n_rows"] == 3
    assert len(_run_sample(paths, cases, d, "FAKE-B", monkeypatch)["sampler"]) == 4
    assert len(list((d / "rows").glob("class_03_two_hop.jsonl.stale_*"))) == 1
    with pytest.raises(SystemExit):  # never into the frame root
        _run_sample(paths, cases, paths["frame_root"] / "x", "FAKE-A", monkeypatch)


def _write_rows(root: Path, stem: str, values: dict, gpu: str = "FAKE", oracle: bool = True) -> None:
    for cid in (3, 5, 7):
        rows = []
        for case, v in values.items():
            r = {
                "case_id": case,
                "class_id": cid,
                "condition": "two_hop",
                "iou": v + 0.01 * (cid - 5),
                "dice": 0.7,
                "assd_mm": 3.0,
                "hd95_mm": 9.0,
                "centroid_mm": 4.0,
                "volume_ratio": 1.0,
            }
            if oracle:
                r["oracle_iou"] = 0.9
            rows.append(r)
        f = root / stem / f"class_{cid:02d}_two_hop.json"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"gpu_name": gpu, "rows": rows}))


@ROWS
@REAL  # the nearest mark is checked first
def test_table(tmp_path: Path, monkeypatch) -> None:
    stage2, split = PATHS["stage2_outputs"], PATHS["existing_points"] / "split_v1.json"
    cases = sorted(c for c in json.loads(split.read_text())["val"] if c.startswith("imagecas__"))
    rng = np.random.default_rng(0)
    base = {c: 0.5 + 0.2 * float(rng.random()) for c in cases}
    true_level = {"bridge": 0.07, "cut": 0.0, "bridgeM": 0.05}
    drop = {"bridge": 0.10, "cut": 0.12, "bridgeM": 0.11}
    rows_root, true_root = tmp_path / "rows", tmp_path / "e3"
    runs = {arm: [f"run_{arm}_s{s}" for s in (42, 43, 44)] for arm in cooccurrence_table.ARMS}
    for arm in cooccurrence_table.ARMS:
        for i, stem in enumerate(runs[arm]):
            seed_shift = 0.01 * (i - 1)
            _write_rows(
                true_root / "score", stem, {c: base[c] + true_level[arm] + seed_shift for c in cases}, oracle=False
            )
            _write_rows(
                rows_root / "score", stem, {c: base[c] + true_level[arm] - drop[arm] + seed_shift for c in cases}
            )
    stored_template = tmp_path / "e3template.json"  # Class mean: own frame stored, est frame new
    stored_template.write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "case_id": c,
                        "class_id": k,
                        "condition": cond,
                        "iou": base[c] - 0.15,
                        "dice": 0.6,
                        "assd_mm": 4.0,
                        "hd95_mm": 9.0,
                        "centroid_mm": 5.0,
                        "volume_ratio": 1.0,
                    }
                    for k in (3, 5, 7)
                    for c in cases
                    for cond in ("one_hop", "two_hop")
                ]
            }
        )
    )
    (rows_root / "template").mkdir(parents=True)
    (rows_root / "template" / "rows.json").write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "case_id": c,
                        "class_id": k,
                        "condition": "two_hop",
                        "iou": base[c] - 0.20,
                        "true_frame_iou": base[c] - 0.15,
                    }
                    for k in (3, 5, 7)
                    for c in cases
                ]
            }
        )
    )
    (tmp_path / "runs.json").write_text(json.dumps(runs))
    out = tmp_path / "cooccurrence_table.json"
    arguments = [
        "--rows_root",
        str(rows_root),
        "--runs",
        str(tmp_path / "runs.json"),
        "--cooccurrence",
        str(true_root),
        "--cooccurrence_class_mean",
        str(stored_template),
        "--holdout_class_mean",
        str(PATHS["visible_frame_rows"] / "score_template/totalseg"),
        "--holdout_oracle",
        str(stage2 / "visible_frame_g6_tsfit/score_stage2/hoG6_J1b_s42"),
        "--frame_root",
        str(stage2 / "visible_frame_g6_tsfit"),
        "--split_file",
        str(split),
        "--output",
        str(out),
    ]
    monkeypatch.setattr(cooccurrence_tables, "DRAWS", 200)
    cooccurrence_table.main(arguments)
    res = json.loads(out.read_text())
    mean = float(np.mean(list(base.values())))
    for arm in cooccurrence_table.ARMS:
        r = res["rows"][arm]
        assert r["true"]["complete"] and r["est"]["complete"] and r["est"]["n_pairs"] == [300, 300, 300]
        assert abs(r["true"]["iou_macro"] - (mean + true_level[arm])) < 1e-9
        assert abs(r["est"]["iou_macro"] - (mean + true_level[arm] - drop[arm])) < 1e-9
        assert abs(r["est"]["iou_seed_sd"] - 0.01) < 1e-9 and len(r["est"]["iou_macro_per_seed"]) == 3
        assert abs(res["est_minus_true"][arm]["delta"] + drop[arm]) < 1e-9
        assert res["est_minus_true"][arm]["n_cases"] == 100
    assert abs(res["paired"]["true"]["bridge - cut"]["delta"] - 0.07) < 1e-9
    assert abs(res["paired"]["est"]["bridge - cut"]["delta"] - 0.09) < 1e-9
    assert abs(res["paired"]["est"]["bridgeM - cut"]["delta"] - 0.06) < 1e-9
    assert abs(res["paired"]["est"]["bridge - bridgeM"]["delta"] - 0.03) < 1e-9
    lo, hi = res["paired"]["est"]["bridge - cut"]["ci95"]
    assert abs(lo - 0.09) < 1e-9 and abs(hi - 0.09) < 1e-9  # a constant difference: zero-width interval
    # the Class mean row of the experiment in both frames, and the own-frame placement check against the stored rows
    cm = res["class_mean"]
    assert cm["true"]["n_pairs"] == cm["est"]["n_pairs"] == 300
    assert abs(cm["true"]["iou_macro"] - (mean - 0.15)) < 1e-9 and abs(cm["est"]["iou_macro"] - (mean - 0.20)) < 1e-9
    check = res["checks"]["class_mean_own_frame_vs_stored"]
    assert check["n_pairs"] == 300 and check["max_abs_diff"] < 1e-12
    assert set(res["ours_minus_class_mean"]["est"]) == set(cooccurrence_table.ARMS)
    assert abs(res["ours_minus_class_mean"]["est"]["bridge"]["delta"] - (0.07 - 0.10 + 0.20)) < 1e-9
    assert abs(res["ours_minus_class_mean"]["true"]["cut"]["delta"] - 0.15) < 1e-9
    # the Class mean of the holdout chambers restricted to X: the stored rows
    s15 = res["class_mean_s15"]
    assert s15["true"]["n_pairs"] == s15["est"]["n_pairs"] == 300
    assert 0.45 < s15["est"]["iou_macro"] < s15["true"]["iou_macro"] < 0.56
    first = runs["bridge"][0]
    assert res["checks"][first] == {
        "gpu_names": ["FAKE"],
        "n_oracle_pairs": 300,
        "max_abs_oracle_diff_vs_october": res["checks"][first]["max_abs_oracle_diff_vs_october"],
    }
    assert res["checks"]["frame"]["n_cases"] == 100
    text = (tmp_path / "table_e3.txt").read_text()
    assert "GestaltHeart, with bridge" in text and "without bridge" in text
    assert "Class mean (40 carriers)" in text and "Class mean (chamber holdout)" in text
    # a short file: the design is reported incomplete and left out of every difference
    short = rows_root / "score" / runs["cut"][1] / "class_05_two_hop.json"
    rec = json.loads(short.read_text())
    rec["rows"] = rec["rows"][:50]
    short.write_text(json.dumps(rec))
    cooccurrence_table.main(arguments)
    res = json.loads(out.read_text())
    assert res["rows"]["cut"]["est"]["complete"] is False and res["rows"]["cut"]["est"]["iou_macro"] is None
    assert set(res["paired"]["est"]) == {"bridge - bridgeM"} and "cut" not in res["est_minus_true"]
    assert len(res["paired"]["true"]) == 3


@REAL
@pytest.mark.skipif(os.environ.get("GESTALTHEART_TEMPLATE_TEST") != "1", reason="about 20 CPU minutes")
def test_class_mean_tiny(tmp_path: Path, monkeypatch) -> None:
    """Three carriers, two validation cases: the own-frame placement equals the rows of the co-occurrence Class mean."""
    stage2, points, masks = PATHS["stage2_outputs"], PATHS["existing_points"], PATHS["existing_masks"]
    split = points / "split_v1.json"
    cases = sorted(c for c in json.loads(split.read_text())["val"] if c.startswith("imagecas__"))[:2]
    designs = Path(__file__).resolve().parents[1] / "configs/generative/cooccurrence"
    visibility = json.loads((designs / "visibility_LRP_bridge_n40.json").read_text())
    carriers = sorted(c for c, v in visibility["train"].items() if 3 in v)[:3]
    tiny = tmp_path / "visibility_LRP_tiny.json"
    tiny.write_text(json.dumps({"train": {c: [3, 5, 7] for c in carriers}}))
    monkeypatch.setattr(cooccurrence_class_mean, "imagecas_cases", lambda f, s: cases)
    common = ["--points", str(points), "--masks", str(masks), "--split_file", str(split)]
    cooccurrence_class_mean.main(["--visibility", str(tiny), *common, "--output", str(tmp_path / "e3out")])
    ref = {
        (r["case_id"], r["class_id"]): r
        for r in json.loads((tmp_path / "e3out/template/LRP_tiny/rows.json").read_text())["rows"]
        if r["condition"] == "two_hop"
    }
    monkeypatch.setattr(cooccurrence, "imagecas_cases", lambda f, s: cases)
    from_b = ["--frame_root", str(stage2 / "visible_frame_g6_tsfit"), "--visibility", str(tiny)]
    cooccurrence.main(["class_mean", *common, *from_b, "--output_dir", str(tmp_path / "tpl")])
    rec = json.loads((tmp_path / "tpl/rows.json").read_text())
    assert rec["n_rows"] == 6 and {(r["case_id"], r["class_id"]) for r in rec["rows"]} == set(ref)
    for r in rec["rows"]:
        stored = ref[(r["case_id"], r["class_id"])]
        assert r["true_frame_iou"] == stored["iou"] and r["n_carriers"] == 3 and r["frame"] == "est"
        assert 0.0 < r["iou"] < 1.0 and r["iou"] != r["true_frame_iou"]
    assert len((tmp_path / "tpl/rows/cases.jsonl").read_text().splitlines()) == 6
    cooccurrence.main(["class_mean", *common, *from_b, "--output_dir", str(tmp_path / "tpl")])  # resumed
    assert len((tmp_path / "tpl/rows/cases.jsonl").read_text().splitlines()) == 6
    monkeypatch.setattr(cooccurrence, "imagecas_cases", lambda f, s: cases[:1])
    cooccurrence.main(["class_mean", *common, *from_b, "--output_dir", str(tmp_path / "one"), "--structure", "5"])
    one = json.loads((tmp_path / "one/rows.json").read_text())["rows"]
    assert len(one) == 1 and one[0]["class_id"] == 5 and one[0]["true_frame_iou"] == ref[(cases[0], 5)]["iou"]
    with pytest.raises(SystemExit):  # never into the frame root
        cooccurrence.main(["class_mean", *common, *from_b, "--output_dir", str(stage2 / "visible_frame_g6_tsfit/x")])


def test_cli(monkeypatch) -> None:
    seen = {}
    monkeypatch.setattr(cooccurrence, "sample", lambda a: seen.update(vars(a)))
    required = ["--frame_root", "r", "--points", "p", "--masks", "m", "--split_file", "s", "--output_dir", "o"]
    model = ["--model", "c", "--tokenizer", "t", "--latents", "l"]
    cooccurrence.main(["sample", *required, *model, "--structure", "5"])
    assert seen["num_samples"] == 5
    for argv in (["sample", *required, *model, "--structure", "13"], ["sample", *required, *model]):
        with pytest.raises(SystemExit) as error:
            cooccurrence.main(argv)
        assert error.value.code == 2
    monkeypatch.setattr(cooccurrence, "class_mean", lambda a: seen.update(template=vars(a)))
    cooccurrence.main(["class_mean", *required, "--visibility", "v"])
    assert seen["template"]["structure"] is None
