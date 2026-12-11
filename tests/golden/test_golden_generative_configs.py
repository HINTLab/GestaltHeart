"""``scripts/04_generative.sh`` with the configurations of ``configs/generative/`` trains each model of the paper with
the settings of its configuration in the reference (``record_generative_configs.py``, 42 configurations).

The script runs with a stand-in for ``python`` that records its arguments; they are resolved by the code of the
training command (``train.configuration``) and compared, setting by setting, with what the reference resolved.  A
setting that a run does not use is not compared (the shares of the varlen_joint rows without varlen_joint rows, the
largest random_k without random_k rows, the noise levels of a regression); the settings that the code here no longer
has are checked to have the one value of the paper.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

import pytest

from gestaltheart.generative import model as generative_model
from gestaltheart.generative import train
from gestaltheart.generative.data import HOLDOUT_PROTOCOLS
from tests.golden import golden

ROOT = Path(__file__).resolve().parents[2]
RECORDED = golden.load_json("generative_configs")["configs"]
VARIANTS = {  # run code of the reference -> variant here (None: the main configuration)
    "J1b_gestaltheart": None,
    "S14b_single_target": "single_target",
    "S14b_iso_single_target_isolated": "single_target_isolated",
    "B3i_joint_only": "joint_only",
    "B3i_iso_joint_only_isolated": "joint_only_isolated",
    "CSDIr_csdi_masking": "csdi_masking",
    "J1a_lower_joint_share": "lower_joint_share",
    "J1b_bg_missing_as_background": "missing_as_background",
    "J1b_d11off_no_derived_parents": "no_derived_parents",
    "J1b_noiso_no_isolation": "no_isolation",
    "J1b_norepeat_no_source_repetition": "no_repetition",
    "J1b_whs2_whs3d_twice": "whs3d_twice",
    "RJ1b_regression": "regression",
    "Rmix_regression_single_target": "regression_single_target",
    "vhs_complete_cases": "complete_cases",
}
HOLDOUTS = {"holdout_chambers": "chambers", "holdout_pv_laa": "pv_laa"}
SCRIPT_KEYS = ("RUNS", "SEED", "RESUME", "VARIANT", "HOLDOUT", "DESIGN")  # the settings of the script
LATENTS = {
    "phase4_E_latent_cache_c96_mm": "LATENTS",
    "phase4_E_latent_cache_c96_mm_d11off_from_on": "LATENTS_NO_PARENTS",
}
MODEL_NAMES = {value: key for key, value in generative_model.REFERENCE_NAMES.items()} | {
    key: key
    for key in (
        "heads",
        "dim_head",
        "mlp_ratio",
        "within_depth",
        "summary_tokens",
        "global_depth",
        "decoder_depth",
        "isolate_inactive",
    )
}
NOISE = {
    "log_sigma_mean": "P_mean",
    "log_sigma_std": "P_std",
    "high_sigma_share": "high_sigma_probability",
    "high_log_sigma_mean": "high_sigma_P_mean",
    "high_log_sigma_std": "high_sigma_P_std",
}


def script_run(reference: str) -> tuple[dict[str, str], str]:
    """``(environment of scripts/04_generative.sh, run name)`` of a configuration of the reference."""
    folder, _, file = reference.rpartition("/")
    code = file.removesuffix(".yaml")
    if folder == "cooccurrence":
        design = code.removeprefix("e3_")
        return {"DESIGN": design}, f"cooccurrence_{design}"
    variant = VARIANTS[code]
    env = {} if variant is None else {"VARIANT": variant}
    if folder:
        group = HOLDOUTS[folder]
        return {**env, "HOLDOUT": group}, "_".join(["holdout", group] + ([variant] if variant else []))
    return env, variant or "gestaltheart"


@pytest.fixture(scope="module")
def stand_in(tmp_path_factory) -> Path:
    directory = tmp_path_factory.mktemp("stand_in")
    python = directory / "python"
    python.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$ARGUMENTS"\n')
    python.chmod(0o755)
    return directory


def run_script(stand_in: Path, workspace: Path, env: dict[str, str]) -> list[str]:
    """The arguments that the script passes to python."""
    arguments = workspace / "arguments.txt"
    keep = {key: value for key, value in os.environ.items() if key not in SCRIPT_KEYS}
    environment = {
        **keep,
        **env,
        "PATH": f"{stand_in}{os.pathsep}{os.environ['PATH']}",
        "ARGUMENTS": str(arguments),
        "GESTALTHEART_WORKSPACE": str(workspace),
    }
    subprocess.run(["bash", "scripts/04_generative.sh"], cwd=ROOT, env=environment, check=True)
    return arguments.read_text().splitlines()


def test_every_configuration_is_reached() -> None:
    """Every configuration of the reference has its run here, and every file of configs/generative/ is used."""
    assert len(RECORDED) == 42
    used = {"gestaltheart", "cooccurrence", "one_slot_cases"}
    for reference in RECORDED:
        env, _ = script_run(reference)
        used.update(value for key, value in env.items() if key == "VARIANT")
        used.update(f"holdout_{value}" for key, value in env.items() if key == "HOLDOUT")
    files = {path.stem for path in (ROOT / "configs" / "generative").glob("*.yaml")}
    assert files == used


@pytest.mark.parametrize("reference", sorted(RECORDED))
def test_configuration(reference: str, stand_in: Path, tmp_path: Path, monkeypatch) -> None:
    recorded = RECORDED[reference]
    env, name = script_run(reference)
    argv = run_script(stand_in, tmp_path, env)
    assert argv[:2] == ["-m", "gestaltheart.generative.train"], shlex.join(argv)
    args = train.parse_args(argv[2:])
    monkeypatch.chdir(ROOT)  # the paths of the configurations are relative to the root of the code
    config = train.configuration(args)
    workspace = tmp_path

    # the run, the latents and the seed
    assert Path(args.output_dir) == workspace / "outputs" / "runs" / f"{name}_s{recorded['seed']}"
    assert (
        Path(args.latents)
        == workspace
        / "data"
        / {"LATENTS": "latents", "LATENTS_NO_PARENTS": "latents_without_derived_parents"}[LATENTS[recorded["latents"]]]
    )
    derived_parents = LATENTS[recorded["latents"]] == "LATENTS"
    assert config["seed"] == recorded["seed"]
    assert args.resume is None and args.max_epochs is None

    # the model: the latents give the slots, their shape and sigma_data; the rest is fixed
    model = recorded["model"]
    assert (model["num_parts"], model["tokens_per_part"], model["channels"]) == (31, 96, 96)
    assert recorded["auto_sigma_data"] is True
    for key, value in generative_model.REFERENCE_FIXED.items():
        assert model[key] == value, key
    built = generative_model.ModelConfig(num_slots=31, tokens=96, channels=96, **config["model"]).to_dict()
    assert {MODEL_NAMES[key]: built[key] for key in MODEL_NAMES} == {key: model[key] for key in MODEL_NAMES.values()}

    # the examples
    loss = recorded["loss"]
    objective = {"SingleTargetEDMLoss": "diffusion", "FeedforwardTargetMSELoss": "regression"}[recorded["loss_type"]]
    assert config["loss"]["objective"] == objective
    policy = train.example_policy(config, derived_parents)
    assert policy.weights == loss["mask_policy"]
    assert policy.parent_rules == loss["parent_rules"]
    if policy.weights["varlen_joint"] > 0:
        assert (policy.p_keep, policy.pi_single, policy.pi_joint) == (
            loss["p_keep"],
            loss["pi_single"],
            loss["pi_joint"],
        )
    if policy.weights["random_k"] > 0:
        assert policy.random_k_max == loss["random_k_max"]
    assert loss["condition_policy"] == "all_remaining"  # min_conditions and max_conditions are then not read
    assert policy.min_observed == config["data"]["min_observed"] == recorded["data"]["min_available"]

    # the loss
    if objective == "diffusion":
        assert policy.min_observed == loss["min_available"]
        assert {NOISE[key]: config["loss"][key] for key in NOISE} == {key: loss[key] for key in NOISE.values()}
        assert config["loss"]["missing_as_background"] == loss["unavailable_as_background"]
    else:
        assert config["loss"]["missing_as_background"] is False

    # the data
    data = recorded["data"]
    assert (data["train_split"], data["val_split"]) == ("train", "val")
    assert data["require_class_ids"] is None and data["train_fraction"] == 1.0 and data["pseudo_hetero_variant"] is None
    holdout = config["data"]["holdout"]
    assert (None if holdout is None else HOLDOUT_PROTOCOLS[holdout]) == data["source_holdout"]
    assert config["data"]["repeat"] == data["train_source_repeat"]  # a dict: each case looks up its dataset
    visibility = config["data"]["visibility"]
    assert (None if visibility is None else Path(visibility).name) == data["case_visibility"]
    if visibility is not None:
        assert Path(visibility).resolve().parent == ROOT / "configs" / "generative" / "cooccurrence"

    # checkpoint selection (the generation gate of the reference)
    gate, selection = recorded["gate"], config["selection"]
    assert gate["extra_num_steps"] == []
    renamed = {"cases_per_source": "cases_per_dataset", "target_class_ids": "target_slots"}
    assert {key: selection[renamed.get(key, key)] for key in gate if key != "extra_num_steps"} == {
        key: value for key, value in gate.items() if key != "extra_num_steps"
    }

    # the trainer: one device, float32, no accumulation, as here
    trainer = recorded["trainer"]
    assert (trainer["accumulate_grad_batches"], trainer["precision"], trainer["devices"]) == (1, "32-true", 1)
    assert {key: config["trainer"][key] for key in train.DEFAULTS["trainer"]} == {
        key: trainer[key] for key in train.DEFAULTS["trainer"]
    }
    assert recorded["other_blocks"] == ["sampler"]  # read by no code of the reference


def test_resume_continues_the_run(stand_in: Path, tmp_path: Path) -> None:
    argv = run_script(stand_in, tmp_path, {"VARIANT": "regression", "SEED": "43", "RESUME": "1"})
    args = train.parse_args(argv[2:])
    assert args.seed == 43
    assert Path(args.resume) == tmp_path / "outputs" / "runs" / "regression_s43" / "last.ckpt"


def test_design_goes_alone(stand_in: Path, tmp_path: Path) -> None:
    with pytest.raises(subprocess.CalledProcessError):
        run_script(stand_in, tmp_path, {"DESIGN": "LRP_cut_n40", "VARIANT": "regression"})
