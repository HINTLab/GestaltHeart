"""The statistics that the manifest of the latents records (ported from the reference, ``test_latent_scale_stats.py``).

``class_std_ratio`` says whether one ``sigma_data`` suits every slot; ``xsrc_mean_gap_over_std`` must not change when
every latent is rescaled, otherwise shrinking the latents would look like agreement between datasets.
"""

from __future__ import annotations

import numpy as np
import pytest

from gestaltheart.tokenizer.encode import LatentStatistics, Moments, scale_spread


def _close(left: float, right: float, tol: float = 1e-6) -> bool:
    return abs(float(left) - float(right)) <= tol * max(1.0, abs(float(right)))


def test_statistics_match_numpy() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(2.0, 0.5, size=(7, 11)).astype(np.float32)
    b = rng.normal(-1.0, 3.0, size=(4, 11)).astype(np.float32)
    statistics = LatentStatistics()
    statistics.update(1, 0, a)
    statistics.update(1, 0, a)  # the same slot twice accumulates
    statistics.update(2, 0, b)
    summary = statistics.manifest_entries()["latent_stats_per_class"]
    doubled = np.concatenate([a.ravel(), a.ravel()])
    assert _close(summary["1"]["mean"], float(doubled.mean()))
    assert _close(summary["1"]["std"], float(doubled.std()))
    assert summary["1"]["count"] == float(doubled.size)
    assert _close(summary["2"]["std"], float(b.std()))
    assert list(summary) == ["1", "2"]


def test_no_value_no_scale() -> None:
    with pytest.raises(RuntimeError):
        Moments().summary()


def test_class_std_ratio_flags_unequal_scales() -> None:
    per_slot = {
        "3": {"count": 100.0, "mean": 0.0, "std": 1.0},
        "9": {"count": 100.0, "mean": 0.0, "std": 4.0},
        "1": {"count": 100.0, "mean": 0.0, "std": 2.0},
    }
    report = scale_spread(per_slot, {})
    assert _close(report["class_std_ratio"], 4.0)
    assert _close(report["class_std_min"], 1.0) and _close(report["class_std_max"], 4.0)


def test_dataset_gap_is_scale_invariant() -> None:
    base = {"3|0": {"count": 50.0, "mean": 1.0, "std": 2.0}, "3|1": {"count": 50.0, "mean": 3.0, "std": 2.0}}
    scaled = {key: {"count": v["count"], "mean": v["mean"] * 10.0, "std": v["std"] * 10.0} for key, v in base.items()}
    first = scale_spread({}, base)["xsrc_mean_gap_over_std"]["3"]
    second = scale_spread({}, scaled)["xsrc_mean_gap_over_std"]["3"]
    assert _close(first, 1.0)  # |1 - 3| / sqrt((4 + 4) / 2)
    assert _close(first, second)


def test_slot_of_one_dataset_is_omitted_not_zeroed() -> None:
    per_slot_dataset = {
        "1|2": {"count": 50.0, "mean": 0.0, "std": 1.0},  # TotalSeg only
        "3|0": {"count": 50.0, "mean": 0.0, "std": 1.0},
        "3|1": {"count": 50.0, "mean": 0.5, "std": 1.0},
    }
    report = scale_spread({}, per_slot_dataset)
    assert "1" not in report["xsrc_mean_gap_over_std"]
    assert report["xsrc_mean_gap_over_std"]["3"] > 0
    assert report["xsrc_comparable_classes"] == ["3"]


def test_gap_takes_the_worst_pair() -> None:
    per_slot_dataset = {
        "3|0": {"count": 50.0, "mean": 0.0, "std": 1.0},
        "3|1": {"count": 50.0, "mean": 0.2, "std": 1.0},
        "3|2": {"count": 50.0, "mean": 5.0, "std": 1.0},
    }
    assert _close(scale_spread({}, per_slot_dataset)["xsrc_mean_gap_over_std"]["3"], 5.0)
