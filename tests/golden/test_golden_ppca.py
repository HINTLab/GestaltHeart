"""PPCA-EM gives what the reference gave on synthetic latents (``record_ppca.py``): the fitted parameters, the
history, the conditional means, and the files of the two commands."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.baselines import fit_ppca_em, ppca, sample_ppca_em
from tests.golden import golden, ppca_inputs
from tests.golden.record_ppca import FITS, TREE_RANK, files, requests

OUTPUTS = golden.load_json("ppca")["outputs"]


def model_record(model: ppca.PPCAModel) -> str:
    arrays = {"mu": model.mean, "W": model.W, "U": model.U, "lam": model.variances}
    record = {k: golden.digest(np.asarray(v)) for k, v in arrays.items()}
    record["sigma2"], record["sigma2_ml"] = model.sigma2, model.sigma2_ml
    record["history"], record["stopped"] = model.history, model.stopped
    record["algorithm"], record["cases"] = model.algorithm, list(model.fit_cases)
    record["slots"], record["shape"], record["ridge_frac"] = list(model.slots), list(model.shape), model.ridge_frac
    return json.dumps(record)


@pytest.mark.parametrize("name", sorted(FITS))
def test_fit_and_conditional_means_match_reference(name: str) -> None:
    rank, t, scale, ridge = FITS[name]
    samples = ppca_inputs.samples()
    model = ppca.fit(
        samples, sorted(samples), ppca_inputs.CORE_SLOTS, rank=rank, iterations=t, sigma_scale=scale, ridge_frac=ridge
    )
    assert model_record(model) == OUTPUTS["core"][f"{name}/model"]
    for case, conditions, targets in requests(samples):
        predicted = ppca.predict(model, {s: samples[case][s] for s in conditions}, targets)
        assert json.dumps([[s, golden.digest(v)] for s, v in predicted.items()]) == OUTPUTS["core"][f"{name}/{case}"]


def test_invalid_requests_are_refused() -> None:
    samples = ppca_inputs.samples()
    cases = sorted(samples)
    with pytest.raises(ValueError):
        ppca.fit(samples, cases, ppca_inputs.CORE_SLOTS, rank=len(cases), iterations=0, sigma_scale=1.0)
    with pytest.raises(ValueError):
        ppca.fit(samples, cases + cases[:1], ppca_inputs.CORE_SLOTS, rank=2, iterations=0, sigma_scale=1.0)
    with pytest.raises(ValueError):
        ppca.fit(samples, cases, (1, 2), rank=2, iterations=0, sigma_scale=1.0)  # slot 2 has no carrier
    model = ppca.fit(samples, cases, ppca_inputs.CORE_SLOTS, rank=2, iterations=0, sigma_scale=1.0)
    with pytest.raises(ValueError):
        ppca.predict(model, {3: samples[cases[0]].get(3, np.zeros((3, 4)))}, [3])


def test_commands_match_reference(tmp_path: Path) -> None:
    latents = tmp_path / "latents"
    ppca_inputs.latent_tree(latents)
    split = latents / "split.json"
    for name in ("val", "test"):
        fit_ppca_em.write_conditional_means(latents, split, name, tmp_path / "fit", [0, 1, 4], rank=TREE_RANK)
    sample_ppca_em.write_samples(latents, split, tmp_path / "samples", [0, 2], 5, rank=TREE_RANK)
    assert files(tmp_path / "fit", latents) == OUTPUTS["fit"]
    assert files(tmp_path / "samples", latents) == OUTPUTS["samples"]
