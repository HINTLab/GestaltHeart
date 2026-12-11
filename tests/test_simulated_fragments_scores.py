"""The scores of the simulated fragments: measures of one mask, single components, indirect requests, aggregation,
the reconstruction of the test labels.

The slow test rescores stored predictions of the paper's runs and needs ``GESTALTHEART_REAL_DATA`` with
``simulated_fragments_runs`` (the directory of the runs) and ``existing_masks`` (the labels); skipped otherwise.
The aggregation was compared with the summaries of the paper's runs on their stored scores (all 100 cases): every
number of Tables S16 and S17 and of the paired differences is equal.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.simulated_fragments import decode, metrics, score, tables
from experiments.simulated_fragments.structures import read_requests, reconstruction_requests
from tests.golden.real_cases import load_paths

PATHS = load_paths()
REAL = pytest.mark.skipif(
    PATHS is None or not {"simulated_fragments_runs", "existing_masks"} <= set(PATHS),
    reason="GESTALTHEART_REAL_DATA is not set",
)
VOXEL_MM = 0.6


def cube(start: tuple[int, int, int], size: int = 10, shape: int = 40) -> np.ndarray:
    mask = np.zeros((shape,) * 3, bool)
    mask[tuple(slice(s, s + size) for s in start)] = True
    return mask


def test_mask_metrics() -> None:
    label = cube((10, 10, 10))
    same = metrics.mask_metrics(label, label.copy(), VOXEL_MM)
    assert same["iou"] == same["dice"] == 1.0 and same["status"] == "ok"
    assert same["assd_mm"] == same["hd95_mm"] == same["centroid_mm"] == same["abs_log_volume_ratio"] == 0.0
    shifted = metrics.mask_metrics(label, cube((11, 10, 10)), VOXEL_MM)
    assert (shifted["gt_voxels"], shifted["pred_voxels"], shifted["intersection"], shifted["union"]) == (
        1000,
        1000,
        900,
        1100,
    )
    assert shifted["iou"] == 900 / 1100 and shifted["dice"] == 0.9
    assert shifted["centroid_mm"] == pytest.approx(VOXEL_MM, abs=1e-12) and 0 < shifted["assd_mm"] < VOXEL_MM


def test_empty_prediction_and_label() -> None:
    label = cube((10, 10, 10))
    empty = metrics.mask_metrics(label, np.zeros_like(label), VOXEL_MM)
    assert empty["status"] == "empty_prediction" and empty["iou"] == 0.0 and empty["pred_voxels"] == 0
    assert all(empty[key] is None for key in ("assd_mm", "hd95_mm", "abs_log_volume_ratio", "centroid_mm"))
    with pytest.raises(ValueError, match="empty"):
        metrics.mask_metrics(np.zeros_like(label), label, VOXEL_MM)


def test_single_component() -> None:
    one = cube((0, 5, 30))  # touching the border of the grid
    assert metrics.single_component(one)
    assert not metrics.single_component(one | cube((25, 25, 0)))  # two pieces of the same size
    crumb = one.copy()
    crumb[39, 39, 39] = True  # a separate voxel, below 1% of the mask
    assert metrics.single_component(crumb)
    assert not metrics.single_component(np.zeros_like(one))


def test_indirect_requests() -> None:
    """The three indirect targets of every test case: PA from C3, LAA from C6 and from the myocardium alone."""
    never = metrics.never_coobserved()
    for rows in read_requests("test").values():
        found = sorted((row["family"], row["target_id"]) for row in rows if metrics.indirect(row, never))
        assert found == [("C1_myo", 8), ("C3", 5), ("C6", 8)]


def score_of(rows: list[dict], samples: int, iou, assd=0.5, flag=True, diversity=None) -> dict:
    """A score file of one case with the given values for every request (functions of the request)."""
    scored = []
    for k in range(samples):
        scored.append(
            [
                {
                    "request_id": row["request_id"],
                    "iou": iou(row, k),
                    "pred_voxels": 1,
                    **{key: 0.5 for key in metrics.METRICS if key not in ("iou", "assd_mm")},
                    "assd_mm": assd(row, k) if callable(assd) else assd,
                }
                for row in rows
            ]
        )
    return {
        "case_id": rows[0]["case_id"],
        "samples": list(range(samples)),
        "rows": {str(k): rows_k for k, rows_k in enumerate(scored)},
        "single_component": [
            None if row["target_id"] in metrics.NOT_SINGLE_COMPONENT else [flag] * samples for row in rows
        ],
        "diversity": diversity,
    }


def test_case_values() -> None:
    case, rows = next(iter(read_requests("test").items()))
    never = metrics.never_coobserved()
    values, empty, small = tables.case_values(score_of(rows, 5, lambda row, k: 0.1 * k), rows, never)
    assert values["overall/iou"] == pytest.approx(0.2) and values["indirect/iou"] == pytest.approx(0.2)
    assert values["overall/single_component"] == 1.0 and values["overall/diversity"] == 0.0
    assert empty["overall"] == [0, 21] and empty["indirect"] == [0, 3]
    # every prediction has one voxel, under the 32 of an empty one; per condition set and target as well
    assert small["overall"] == [105, 105] and small["indirect"] == [15, 15]
    sd_targets = [key for key in small if key.startswith("SD/")]
    assert len(sd_targets) == 10 and sum(small[key][0] for key in sd_targets) == small["SD"][0] == 50
    # one undefined distance in one sample leaves the request, and its condition set, without a distance
    sd = next(index for index, row in enumerate(rows) if row["family"] == "SD")
    undefined = score_of(rows, 2, lambda row, k: 0.5, lambda row, k: None if (row is rows[sd] and k == 1) else 1.0)
    values, _, _ = tables.case_values(undefined, rows, never)
    assert values["SD/assd_mm"] is None and values["overall/assd_mm"] is None and values["C3/assd_mm"] == 1.0
    # overall weights every structure of the case equally: one target with IoU 1, the others 0
    first = rows[0]["target_id"]
    values, _, _ = tables.case_values(score_of(rows, 1, lambda row, k: float(row["target_id"] == first)), rows, never)
    assert values["overall/iou"] == pytest.approx(0.1)


def test_reconstruction(tmp_path) -> None:
    """Each measure over the ten structures and then the cases; the labels' 1-CC over the scored requests."""
    requests = read_requests("test")
    cases = list(requests)[:2]
    directory = tmp_path / "reconstruction" / "seed0"
    directory.mkdir(parents=True)
    for case in cases:
        ten = reconstruction_requests(case)
        score = score_of(ten, 1, lambda row, k: 0.5 if row["target_id"] == 3 else 1.0)
        # the pulmonary artery (5) is in two pieces; 6, 13 and 15 are not scored
        score["label_single_component"] = [
            None if row["target_id"] in metrics.NOT_SINGLE_COMPONENT else row["target_id"] != 5 for row in ten
        ]
        (directory / f"{case}.json").write_text(json.dumps(score))
    result = tables.reconstruction(tmp_path, cases, requests, tables.bootstrap_draws(2))
    assert result["iou"]["mean"] == pytest.approx(0.95)
    assert result["label_single_component"]["mean"] == pytest.approx(6 / 7)
    assert tables.reconstruction(tmp_path / "none", cases, requests, tables.bootstrap_draws(2)) is None


def test_distribution_and_summary() -> None:
    draws = tables.bootstrap_draws(4)
    assert np.array_equal(draws, tables.bootstrap_draws(4)) and draws.shape == (5000, 4)
    flat = tables.distribution([0.5] * 4, draws)
    assert flat["mean"] == 0.5 and flat["ci95"] == [0.5, 0.5]
    missing = tables.distribution([0.5, None, 0.7, 0.9], draws)
    assert missing["mean"] is None and missing["valid_only_mean"] == pytest.approx(0.7)
    summary = tables.summarize({42: [0.1] * 4, 43: [0.2] * 4, 44: [0.3] * 4}, draws)
    assert summary["seed_mean"] == pytest.approx(0.2) and summary["seed_sd"] == pytest.approx(0.1)
    assert summary["three_seed"]["mean"] == pytest.approx(0.2)


def test_a_case_is_scored_again_with_other_samples(tmp_path, monkeypatch) -> None:
    calls = []

    def scored(case, predictions, samples, masks, reconstruction):
        calls.append(list(samples))
        return {"samples": list(samples)}

    monkeypatch.setattr(score, "score_case", scored)
    for samples in ([0, 1, 2], [0, 1, 2], [0, 1, 2, 3, 4]):
        score.score_and_write("imagecas__1_mask", tmp_path, samples, tmp_path, tmp_path)
    assert calls == [[0, 1, 2], [0, 1, 2, 3, 4]]
    assert json.loads((tmp_path / "imagecas__1_mask.json").read_text())["samples"] == [0, 1, 2, 3, 4]


def test_the_seeds_of_a_variant_have_the_same_samples(tmp_path) -> None:
    for seed, samples in ((42, [0, 1, 2, 3, 4]), (43, [0, 1, 2])):
        directory = tmp_path / "gestaltheart" / f"seed{seed}"
        directory.mkdir(parents=True)
        (directory / "imagecas__1_mask.json").write_text(json.dumps({"samples": samples}))
    with pytest.raises(ValueError, match="the seeds have different samples"):
        tables.read_scores(tmp_path, "gestaltheart", ["imagecas__1_mask"])


@pytest.mark.slow
@REAL
def test_rescored_requests_equal_the_stored_rows() -> None:
    """Five requests of a stored prediction of GestaltHeart (seed 42, sample 0) and their 1-CC flags."""
    runs, case = PATHS["simulated_fragments_runs"], "imagecas__118_mask"
    base = runs / "imagecas_stage2_mm10_t36_seed42_20261006_decoderfix"
    stored = json.loads((base / "metrics/J1b/seed42" / f"{case}.json").read_text())["rows"]
    flags = json.loads((runs / "imagecas_t1_k5_20261012/metrics/cases" / f"{case}.json").read_text())["single_cc"]
    rows = read_requests("test")[case]
    with np.load(base / "evaluation/J1b/seed42" / case / "predictions.npz") as archive:
        packed = archive["masks_packed"]
    labels, voxel_mm = metrics.read_labels(PATHS["existing_masks"], case)
    for index in range(5):
        mask = decode.unpack(packed[index])
        mine, theirs = metrics.mask_metrics(labels[rows[index]["target_id"]], mask, voxel_mm), stored[index]
        for key, value in mine.items():
            if key in ("assd_mm", "hd95_mm", "abs_log_volume_ratio", "centroid_mm") and value is not None:
                assert value == pytest.approx(theirs[key], rel=1e-12), key
            else:
                assert value == theirs[key], key
        expected = flags["J1b"][index][0]
        assert (
            None if rows[index]["target_id"] in metrics.NOT_SINGLE_COMPONENT else metrics.single_component(mask)
        ) == (expected)
