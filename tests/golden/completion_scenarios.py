"""The commands compared by the golden of the completion experiments: the reference command and the rewritten one on
the same synthetic workspace (``completion_workspace``), and the outputs that must be the same.

Each scenario gives the module and arguments of both commands (``{name}`` fields are paths of the workspace), the
outputs (relative to the workspace, both commands write the same files), and module constants to override on each
side (smaller PPCA rank and EM schedule, a coarser template grid).  Scenarios run in order; later ones read the
outputs of earlier ones on their own side.  A scenario with ``hash_seed`` runs in a subprocess with that
``PYTHONHASHSEED`` on both sides.
"""

from __future__ import annotations

VAL_SMALL = [
    "whs3d__v4", "imagecas__v1", "totalseg__v6", "imagecas__v2", "zenodo_hd__v9", "totalseg__v7", "imagecas__v3",
    "totalseg__v8", "whs3d__v5",
]  # fmt: skip
EVAL = "{stage2}/eval_mm"
SILVER = "{stage2}/ts_silver_mm"
EXTRA = "{stage2}/extra"
HOLDOUT = "{stage2}/source_holdout_mm"
CPU = ["--device", "cpu"]
NEW_DATA = ["--tokenizer", "{tokenizer}", "--points", "{points}", "--latents", "{latents}", "--masks", "{masks}"]
TEMPLATE_PATCH = {"HALF": 2.0, "STEP": 0.1, "NGRID": 41}
NEW_TEMPLATE_PATCH = {"HALF": 2.0, "STEP": 0.1, "GRID": 41}


def _whole_heart(run: str, model: str, k: int, outputs: list[str]) -> dict:
    output = f"{EVAL}/{run}/N/shard_00/natmiss.json"
    reference = ["--stage1_checkpoint", "{tokenizer}", "--stage2_checkpoint", model, "--data_path", "{points}"]
    reference += ["--cache_root", "{latents}", "--split", "val", "--cases", *VAL_SMALL, "--assembly", "simultaneous"]
    reference += ["--num_samples", str(k), "--num_steps", "64", "--chunk_size", "65536", "--split_seed", "42"]
    rewrite = [*NEW_DATA, "--model", model, "--split", "val", "--cases", *VAL_SMALL, "--num_samples", str(k)]
    return {
        "name": f"whole_heart_{run}",
        "tree": "small",
        "reference": ("gestaltheart.evaluation.complete_missing", [*reference, "--output", output, *CPU]),
        "rewrite": ("experiments.completion.never_annotated", [*rewrite, "--output", output, *CPU]),
        "outputs": [f"{EVAL}/{run}/N/shard_00/{name}" for name in outputs],
    }


def _natmiss(method: str, extra_reference: list[str], extra_rewrite: list[str], run: str) -> dict:
    output = f"{EVAL}/{run}/N/shard_00/natmiss.json"
    rewrite = [*NEW_DATA, "--method", method, "--split", "val", "--templates", f"{EXTRA}/templates"]
    rewrite += ["--transplant", f"{EXTRA}/nn_hd50/val.json", "--geometric", "{geometric}", "--ppca", "{em_full}"]
    reference = ["--mode", "natmiss", "--method", method, "--split", "val"]
    return {
        "name": f"baseline_{method}",
        "tree": "small",
        "reference": ("gestaltheart.baselines.nonlearned", [*reference, *extra_reference, *CPU]),
        "rewrite": ("experiments.baselines.never_annotated", [*rewrite, *extra_rewrite, "--output", output, *CPU]),
        "outputs": [output],
        "patch": {
            "reference": {"gestaltheart.baselines.nonlearned": TEMPLATE_PATCH},
            "rewrite": {"experiments.baselines.class_mean": NEW_TEMPLATE_PATCH},
        },
    }


def _silver_sample(run: str, model: str) -> dict:
    output = f"{SILVER}/{run}"
    reference = ["--mode", "score", "--split", "val", "--checkpoint", model, "--cache_root", "{latents}"]
    rewrite = ["sample", *NEW_DATA, "--silver", "{silver}", "--split_file", "{split_file}", "--model", model]
    return {
        "name": f"silver_{run}",
        "tree": "small",
        "reference": ("gestaltheart.evaluation.silver", [*reference, "--outdir", output, "--num_samples", "2", *CPU]),
        "rewrite": ("experiments.completion.silver", [*rewrite, "--num_samples", "2", "--output", output, *CPU]),
        "outputs": [f"{output}/shard_00.json", f"{output}/latents/*.npz"],
    }


SMALL = [
    _whole_heart(
        "GH",
        "{model}",
        5,
        [f"natmiss_sample{k}.json" for k in range(5)] + ["natmiss_index.json", "natmiss_diversity.json"],
    ),
    _whole_heart("RG", "{regression}", 1, ["natmiss.json"]),
    {
        "name": "silver_qc",
        "tree": "small",
        "reference": ("gestaltheart.evaluation.silver", ["--mode", "qc", "--output", f"{SILVER}/qc.json"]),
        "rewrite": (
            "experiments.completion.silver",
            [
                "qc",
                "--masks",
                "{masks}",
                "--silver",
                "{silver}",
                "--split_file",
                "{split_file}",
                "--output",
                f"{SILVER}/qc.json",
            ],
        ),
        "outputs": [f"{SILVER}/qc.json"],
    },
    _silver_sample("GH", "{model}"),
    _silver_sample("RG", "{regression}"),
    {
        "name": "silver_table",
        "tree": "small",
        "reference": (
            "gestaltheart.evaluation.silver",
            [
                "--mode",
                "collect",
                "--runs",
                "GH",
                "RG",
                "--pairs",
                "GH:RG",
                "--exclude_cases",
                "{ws}/exclude.json",
                "--output",
                f"{SILVER}/table.json",
            ],
        ),
        "rewrite": (
            "experiments.completion.silver",
            [
                "table",
                "--results",
                SILVER,
                "--qc",
                f"{SILVER}/qc.json",
                "--runs",
                "GH",
                "RG",
                "--pairs",
                "GH:RG",
                "--exclude_cases",
                "{ws}/exclude.json",
                "--output",
                f"{SILVER}/table.json",
            ],
        ),
        "outputs": [f"{SILVER}/table.json"],
    },
    {
        "name": "silver_swap",
        "tree": "small",
        "reference": (
            "gestaltheart.evaluation.silver_controls",
            ["--mode", "score", "--checkpoint", "{model}", "--outdir", f"{SILVER}/GH_shuf", "--num_samples", "2", *CPU],
        ),
        "rewrite": (
            "experiments.completion.silver_controls",
            [
                "swap",
                *NEW_DATA,
                "--silver",
                "{silver}",
                "--split_file",
                "{split_file}",
                "--model",
                "{model}",
                "--num_samples",
                "2",
                "--output",
                f"{SILVER}/GH_shuf",
                *CPU,
            ],
        ),
        "outputs": [f"{SILVER}/GH_shuf/shard_00.json"],
    },
    {
        "name": "silver_floor",
        "tree": "small",
        "reference": (
            "gestaltheart.evaluation.silver_controls",
            ["--mode", "floor", "--outdir", f"{SILVER}/donor_floor"],
        ),
        "rewrite": (
            "experiments.completion.silver_controls",
            [
                "floor",
                "--points",
                "{points}",
                "--latents",
                "{latents}",
                "--silver",
                "{silver}",
                "--split_file",
                "{split_file}",
                "--output",
                f"{SILVER}/donor_floor",
            ],
        ),
        "outputs": [f"{SILVER}/donor_floor/shard_00.json"],
    },
    *[
        {
            "name": f"silver_em{suffix}",
            "tree": "small",
            "reference": (
                "gestaltheart.evaluation.silver_controls",
                ["--mode", "em", "--t", "3", "--split", "val", "--outdir", f"{SILVER}/EM_full_T3{suffix}", *flag, *CPU],
            ),
            "rewrite": (
                "experiments.completion.silver_controls",
                [
                    "em",
                    *NEW_DATA,
                    "--silver",
                    "{silver}",
                    "--split_file",
                    "{split_file}",
                    "--t",
                    "3",
                    "--ppca",
                    "{em_full}",
                    "--output",
                    f"{SILVER}/EM_full_T3{suffix}",
                    *new_flag,
                    *CPU,
                ],
            ),
            "outputs": [f"{SILVER}/EM_full_T3{suffix}/shard_00.json"],
        }
        for suffix, flag, new_flag in (("", [], []), ("_shuf", ["--shuffle"], ["--swap"]))
    ],
    {
        "name": "templates",
        "tree": "small",
        "reference": ("gestaltheart.baselines.nonlearned", ["--mode", "build_templates", "--workers", "2"]),
        "rewrite": (
            "experiments.baselines.class_mean",
            [
                "build",
                "--points",
                "{points}",
                "--masks",
                "{masks}",
                "--split_file",
                "{split_file}",
                "--workers",
                "2",
                "--output",
                f"{EXTRA}/templates",
            ],
        ),
        "outputs": [f"{EXTRA}/templates/*/class_*.npz"],
        "patch": {
            "reference": {"gestaltheart.baselines.nonlearned": TEMPLATE_PATCH},
            "rewrite": {"experiments.baselines.class_mean": NEW_TEMPLATE_PATCH},
        },
    },
    {
        "name": "template_holdout",
        "tree": "small",
        "reference": ("gestaltheart.baselines.nonlearned", ["--mode", "template_holdout", "--split", "val"]),
        "rewrite": (
            "experiments.baselines.class_mean",
            [
                "holdout",
                "--points",
                "{points}",
                "--masks",
                "{masks}",
                "--split_file",
                "{split_file}",
                "--templates",
                f"{EXTRA}/templates",
                "--output",
                f"{EXTRA}/holdout/template",
            ],
        ),
        "outputs": [f"{EXTRA}/holdout/template/*/class_*.json"],
        "patch": {
            "reference": {"gestaltheart.baselines.nonlearned": TEMPLATE_PATCH},
            "rewrite": {"experiments.baselines.class_mean": NEW_TEMPLATE_PATCH},
        },
    },
    {
        "name": "template_silver",
        "tree": "small",
        "reference": ("gestaltheart.baselines.nonlearned", ["--mode", "template_ts_silver", "--split", "val"]),
        "rewrite": (
            "experiments.baselines.class_mean",
            [
                "silver",
                "--points",
                "{points}",
                "--masks",
                "{masks}",
                "--split_file",
                "{split_file}",
                "--templates",
                f"{EXTRA}/templates",
                "--silver",
                "{silver}",
                "--output",
                f"{SILVER}/template",
            ],
        ),
        "outputs": [f"{SILVER}/template/shard_00.json"],
        "patch": {
            "reference": {"gestaltheart.baselines.nonlearned": TEMPLATE_PATCH},
            "rewrite": {"experiments.baselines.class_mean": NEW_TEMPLATE_PATCH},
        },
    },
    {
        "name": "nearest_hd50",
        "tree": "small",
        "reference": (
            "gestaltheart.baselines.nonlearned",
            ["--mode", "nn_prepare", "--workers", "2", "--split", "val"],
        ),
        "rewrite": (
            "experiments.baselines.transplant",
            [
                "--points",
                "{points}",
                "--masks",
                "{masks}",
                "--split_file",
                "{split_file}",
                "--split",
                "val",
                "--workers",
                "2",
                "--output",
                f"{EXTRA}/nn_hd50/val.json",
            ],
        ),
        "outputs": [f"{EXTRA}/nn_hd50/val.json"],
    },
    _natmiss("template", [], [], "R1_template"),
    _natmiss("nn", [], [], "R1_nn"),
    _natmiss("geo", [], [], "R1_geo"),
    _natmiss("em_T3", [], [], "R1_em_T3"),
    _natmiss("shuffle", ["--checkpoint", "{model}", "--run_tag", "GH"], ["--model", "{model}"], "R1_shuffle_GH"),
    {
        "name": "complete_cases",
        "tree": "small",
        "reference": (
            "gestaltheart.baselines.complete_cases",
            [
                "--mode",
                "ts_silver",
                "--checkpoint",
                "{regression}",
                "--outdir",
                f"{SILVER}/VHS",
                "--split",
                "val",
                *CPU,
            ],
        ),
        "rewrite": (
            "experiments.baselines.complete_cases",
            [
                *NEW_DATA,
                "--model",
                "{regression}",
                "--silver",
                "{silver}",
                "--split_file",
                "{split_file}",
                "--split",
                "val",
                "--output",
                f"{SILVER}/VHS",
                *CPU,
            ],
        ),
        "outputs": [f"{SILVER}/VHS/shard_00.json"],
    },
    {
        "name": "export",
        "tree": "small",
        "reference": (
            "gestaltheart.evaluation.export_completions",
            [
                "--runs",
                "gh={model}",
                "rg={regression}",
                "--outdir",
                "{ws}/completions",
                "--split",
                "val",
                "--case_list",
                "{ws}/cases.json",
                "--num_samples",
                "2",
                *CPU,
            ],
        ),
        "rewrite": (
            "experiments.completion.export",
            [
                "--tokenizer",
                "{tokenizer}",
                "--points",
                "{points}",
                "--latents",
                "{latents}",
                "--runs",
                "gh={model}",
                "rg={regression}",
                "--case_list",
                "{ws}/cases.json",
                "--split",
                "val",
                "--num_samples",
                "2",
                "--output",
                "{ws}/completions",
                *CPU,
            ],
        ),
        "outputs": ["{ws}/completions/case_list.json", "{ws}/completions/*/*.npz"],
    },
    {
        "name": "export_baselines",
        "tree": "small",
        "reference": (
            "gestaltheart.evaluation.export_completions",
            [
                "--runs",
                "em=em:3",
                "cm=template",
                "nn=nn",
                "geo=geo",
                "--outdir",
                "{ws}/completions_baselines",
                "--split",
                "val",
                "--case_list",
                "{ws}/cases_baselines.json",
                *CPU,
            ],
        ),
        "rewrite": (
            "experiments.completion.export",
            [
                *NEW_DATA,
                "--runs",
                "em=em:3",
                "cm=template",
                "nn=nn",
                "geo=geo",
                "--case_list",
                "{ws}/cases_baselines.json",
                "--split",
                "val",
                "--templates",
                f"{EXTRA}/templates",
                "--transplant",
                f"{EXTRA}/nn_hd50/val.json",
                "--geometric",
                "{geometric}",
                "--ppca",
                "{em_full}",
                "--output",
                "{ws}/completions_baselines",
                *CPU,
            ],
        ),
        "outputs": ["{ws}/completions_baselines/case_list.json", "{ws}/completions_baselines/*/*.npz"],
        "patch": {
            "reference": {"gestaltheart.baselines.nonlearned": TEMPLATE_PATCH},
            "rewrite": {"experiments.baselines.class_mean": NEW_TEMPLATE_PATCH},
        },
    },
]

_FULL_DATA = [*NEW_DATA, "--split_file", "{split_file}"]


def _per_structure(structure: int) -> dict:
    output = f"{EVAL}/GH/B/class_{structure:02d}/fullres_b_a3.json"
    reference = ["--stage1_checkpoint", "{tokenizer}", "--stage2_checkpoint", "{model}", "--data_path", "{points}"]
    reference += ["--latent_cache_root", "{latents}", "--target_class_ids", str(structure), "--drop_mode", "single"]
    reference += ["--split", "val", "--split_file", "{split_file}", "--split_seed", "42", "--points_per_part", "16384"]
    reference += ["--num_steps", "64", "--num_samples", "2", "--chunk_size", "65536", "--criterion_d"]
    reference += ["--donor_policy", "same_source_same_mask", "--donor_seed", "42", "--output", output]
    rewrite = [*_FULL_DATA, "--model", "{model}", "--split", "val", "--structure", str(structure)]
    return {
        "name": f"per_structure_{structure}",
        "tree": "full",
        "reference": ("gestaltheart.evaluation.completion_fullres", [*reference, *CPU]),
        "rewrite": ("experiments.completion.per_structure", [*rewrite, "--num_samples", "2", "--output", output, *CPU]),
        "outputs": [output],
    }


def _holdout_sample(group: str, task: int, structure: int, model: str) -> dict:
    name = "chambers" if group == "G6" else "pv_laa"
    output = f"{HOLDOUT}/eval/ho{group}_GH"
    reference = ["--mode", "stage2_score", "--group", group, "--task_index", str(task), "--split", "val"]
    reference += ["--checkpoint", model, "--cache_root", "{latents}", "--outdir", output, "--num_samples", "2"]
    rewrite = ["sample", "--group", name, "--structure", str(structure), *_FULL_DATA, "--split", "val"]
    rewrite += ["--model", model, "--num_samples", "2", "--output", output]
    return {
        "name": f"holdout_{group}_{structure}",
        "tree": "full",
        "reference": ("gestaltheart.evaluation.holdout", [*reference, *CPU]),
        "rewrite": ("experiments.completion.holdout", [*rewrite, *CPU]),
        "outputs": [f"{output}/class_{structure:02d}.json"],
    }


def _controls(kind: str, structure: int, reference_flags: list[str], rewrite_flags: list[str], run: str) -> dict:
    output = f"{EXTRA}/holdout/{run}"
    reference = ["--mode", kind, "--group", "G6", "--task_index", str([3, 4, 5, 7, 9, 10].index(structure))]
    rewrite = [kind if kind != "stage2" else "sample", "--group", "chambers", "--structure", str(structure)]
    rewrite += [*_FULL_DATA, "--output", output]
    return {
        "name": f"controls_{run.replace('/', '_')}",
        "tree": "full",
        "reference": (
            "gestaltheart.evaluation.holdout_controls",
            [*reference, *reference_flags, "--outdir", output, *CPU],
        ),
        "rewrite": ("experiments.completion.holdout_controls", [*rewrite, *rewrite_flags, *CPU]),
        "outputs": [f"{output}/class_{structure:02d}.json"],
        "patch": {
            "reference": {"gestaltheart.evaluation.holdout": {"T_LIST": (0, 1)}},
            "rewrite": {"experiments.completion.holdout": {"T_LIST": (0, 1)}},
        },
    }


HOLDOUT_PATCH = {
    "reference": {"gestaltheart.evaluation.holdout": {"RANK": 2, "T_LIST": (0, 1)}},
    "rewrite": {"experiments.completion.holdout": {"RANK": 2, "T_LIST": (0, 1)}},
}

FULL = [
    _per_structure(4),
    _per_structure(10),
    {
        "name": "per_structure_summary",
        "tree": "full",
        "reference": (
            "gestaltheart.evaluation.aggregate_completion",
            [
                "--inputs",
                f"{EVAL}/GH/B/class_04/fullres_b_a3.json",
                f"{EVAL}/GH/B/class_10/fullres_b_a3.json",
                "--output",
                f"{EVAL}/GH/B/merged.json",
            ],
        ),
        "rewrite": (
            "experiments.completion.per_structure_summary",
            [
                "--inputs",
                f"{EVAL}/GH/B/class_04/fullres_b_a3.json",
                f"{EVAL}/GH/B/class_10/fullres_b_a3.json",
                "--output",
                f"{EVAL}/GH/B/merged.json",
            ],
        ),
        "outputs": [f"{EVAL}/GH/B/merged.json"],
    },
    _holdout_sample("G6", 0, 3, "{holdout_g6}"),
    _holdout_sample("G2", 1, 8, "{holdout_g2}"),
    {
        "name": "holdout_em_fit",
        "tree": "full",
        "reference": ("gestaltheart.evaluation.holdout", ["--mode", "em_write", "--group", "G6", "--split", "val"]),
        "rewrite": (
            "experiments.completion.holdout",
            [
                "em_fit",
                "--group",
                "chambers",
                "--latents",
                "{latents}",
                "--split_file",
                "{split_file}",
                "--split",
                "val",
                "--output",
                HOLDOUT,
            ],
        ),
        "outputs": [f"{HOLDOUT}/em/G6_T*/manifest.json", f"{HOLDOUT}/em/G6_T*/pred_latents/val/*/*.npy"],
        "patch": HOLDOUT_PATCH,
    },
    {
        "name": "holdout_em_score",
        "tree": "full",
        "reference": (
            "gestaltheart.evaluation.holdout",
            ["--mode", "em_score", "--group", "G6", "--task_index", "7", "--split", "val", *CPU],
        ),
        "rewrite": (
            "experiments.completion.holdout",
            [
                "em_score",
                "--group",
                "chambers",
                "--structure",
                "4",
                "--t",
                "1",
                *_FULL_DATA,
                "--split",
                "val",
                "--output",
                HOLDOUT,
                *CPU,
            ],
        ),
        "outputs": [f"{HOLDOUT}/em/G6_T1/fullres/class_04.json"],
        "patch": HOLDOUT_PATCH,
    },
    {
        "name": "holdout_table",
        "tree": "full",
        "reference": (
            "gestaltheart.evaluation.holdout",
            [
                "--mode",
                "collect",
                "--split",
                "val",
                "--stage2",
                f"G6/ho_GH={HOLDOUT}/eval/hoG6_GH,G2/ho_GH={HOLDOUT}/eval/hoG2_GH",
                "--output",
                f"{HOLDOUT}/table.json",
            ],
        ),
        "rewrite": (
            "experiments.completion.holdout",
            [
                "table",
                "--results",
                HOLDOUT,
                "--runs",
                f"G6/ho_GH={HOLDOUT}/eval/hoG6_GH",
                f"G2/ho_GH={HOLDOUT}/eval/hoG2_GH",
                "--split",
                "val",
                "--output",
                f"{HOLDOUT}/table.json",
            ],
        ),
        "outputs": [f"{HOLDOUT}/table.json"],
        "patch": HOLDOUT_PATCH,
    },
    _controls(
        "stage2",
        3,
        ["--checkpoint", "{holdout_g6}", "--shuffle", "--num_samples", "2"],
        ["--model", "{holdout_g6}", "--swap", "--num_samples", "2"],
        "shuffle/hoG6_GH",
    ),
    _controls(
        "stage2",
        4,
        ["--checkpoint", "{model}", "--allow_unheld", "--num_samples", "2"],
        ["--model", "{model}", "--allow_unheld", "--num_samples", "2"],
        "upper/GH_G6",
    ),
    _controls(
        "stage2",
        9,
        ["--checkpoint", "{regression}", "--allow_unheld", "--num_samples", "1"],
        ["--model", "{regression}", "--allow_unheld", "--num_samples", "1"],
        "upper/RG_G6",
    ),
    _controls(
        "em",
        3,
        ["--t", "0", "--predictions", "holdout", "--shuffle"],
        ["--t", "0", "--predictions", "holdout", "--holdout", HOLDOUT, "--swap"],
        "em_shuffle_new/G6_T0",
    ),
    _controls(
        "em",
        5,
        ["--t", "3", "--predictions", "full"],
        ["--t", "3", "--predictions", "full", "--ppca", "{em_full}"],
        "em_full_new/G6_T3",
    ),
    {
        "name": "controls_table",
        "tree": "full",
        "reference": (
            "gestaltheart.evaluation.holdout_controls",
            ["--mode", "collect", "--output", f"{EXTRA}/holdout/table.json"],
        ),
        "rewrite": (
            "experiments.completion.holdout_controls",
            [
                "table",
                "--holdout",
                HOLDOUT,
                "--controls",
                f"{EXTRA}/holdout",
                "--runs",  # the directories that the reference reads by name (completion_workspace.HOLDOUT_RUNS)
                "{ws}/holdout_runs.json",
                "--output",
                f"{EXTRA}/holdout/table.json",
            ],
        ),
        "outputs": [f"{EXTRA}/holdout/table.json"],
        # the reference averages the seeds over a set of keys: its last bits depend on the hash seed of the process
        "hash_seed": 0,
    },
]

SCENARIOS = {"small": SMALL, "full": FULL}


def fill(argv: list[str], paths: dict[str, str]) -> list[str]:
    """The arguments with the ``{name}`` fields replaced (repeatedly: a field may hold another)."""
    out = []
    for item in argv:
        for _ in range(3):
            item = item.format(**paths)
        out.append(item)
    return out
