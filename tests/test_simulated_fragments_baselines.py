"""The baselines of the simulated fragments: the selection of PPCA-EM and the Class mean.

The selection plan (pseudo-datasets, eligible, fit and held-out cases) follows from the protocol alone and equals that
of the paper's run.  The closed-form selection score must equal the score of the conditional means of
``ppca.predict``.  The slow test places the stored templates of the paper's Class mean in the frame of a test case
and needs ``GESTALTHEART_REAL_DATA`` with ``simulated_fragments_runs`` and ``simulated_fragments_points`` (the point
data of the ImageCAS cases); skipped otherwise.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from experiments.baselines import ppca
from experiments.simulated_fragments.baselines import class_mean, ppca_em
from experiments.simulated_fragments.structures import CHANNELS, STRUCTURE_IDS, TOKENS
from tests.golden.real_cases import load_paths

PATHS = load_paths()


def test_selection_plan() -> None:
    groups = ppca_em.groups()
    found = {
        size: (sorted(g["tasks"]), len(g["eligible"]), len(g["fit_cases"]), len(g["heldout_cases"]))
        for size, g in groups.items()
    }
    sd = [f"SD_{slot:02d}" for slot in STRUCTURE_IDS if slot not in (5, 8)]
    eight = [*sd, "C1_myo", "C2_laa_myo", "C3", "C6"]
    assert found == {8: (sorted(eight), 407, 717, 81), 6: (["SD_05"], 56, 787, 11), 3: (["SD_08"], 335, 731, 67)}
    pa = groups[6]["tasks"]["SD_05"]
    assert pa["pseudo_dataset"] == [3, 4, 5, 7, 9, 10]
    assert (pa["restricted_conditions"], pa["restricted_targets"]) == ([3, 4, 7, 9, 10], [5])
    for group in groups.values():
        assert set(group["heldout_cases"]) <= set(group["eligible"])
        assert not set(group["heldout_cases"]) & set(group["fit_cases"])
        assert len(group["heldout_cases"]) + len(group["fit_cases"]) == 798


def test_selection_scores_equal_the_conditional_means() -> None:
    rng = np.random.default_rng(3)
    shape = (TOKENS, CHANNELS)
    basis = rng.normal(size=(4, len(STRUCTURE_IDS), *shape))
    samples = {}
    for i in range(30):
        latent = np.tensordot(rng.normal(size=4), basis, 1) + 0.1 * rng.normal(size=basis.shape[1:])
        shown = STRUCTURE_IDS if i >= 24 else [s for k, s in enumerate(STRUCTURE_IDS) if (i + k) % 3]
        samples[f"case_{i:02d}"] = {s: latent[STRUCTURE_IDS.index(s)].astype(np.float32) for s in shown}
    cases = sorted(samples)
    model = ppca.fit(samples, cases[:24], STRUCTURE_IDS, rank=3, iterations=2, sigma_scale=1.0)
    conditions, targets, held = [3, 9, 10], [5, 8], cases[24:]
    scores = ppca_em.selection_scores(model, held, samples, conditions, targets, [1, 16])
    for scale, score in scores.items():
        scaled = dataclasses.replace(model, sigma2=model.sigma2_ml * scale)
        per_case = []
        for case in held:
            predicted = ppca.predict(scaled, {s: samples[case][s] for s in conditions}, targets)
            errors = [
                np.mean((predicted[t] - samples[case][t]) ** 2) / np.mean(samples[case][t].astype(np.float64) ** 2)
                for t in targets
            ]
            per_case.append(np.mean(errors))
        assert abs(score - np.mean(per_case)) <= 1e-9 * abs(score)
    assert scores[1] != scores[16]


@pytest.mark.slow
@pytest.mark.skipif(
    PATHS is None or not {"simulated_fragments_runs", "simulated_fragments_points"} <= set(PATHS),
    reason="GESTALTHEART_REAL_DATA is not set",
)
def test_class_mean_predictions_equal_the_stored_ones(tmp_path) -> None:
    """The paper's templates placed in the frame of one test case: the stored masks, bit for bit."""
    run, case = PATHS["simulated_fragments_runs"] / "imagecas_template_nn_20261019", "imagecas__118_mask"
    class_mean.predict(PATHS["simulated_fragments_points"], run / "templates/t36", tmp_path, [case])
    with np.load(tmp_path / case / "predictions.npz") as mine, np.load(run / "pred" / f"{case}.npz") as stored:
        assert mine["request_ids"].tolist() == stored["request_ids"].tolist()
        assert np.array_equal(mine["masks_packed"], stored["template"])
