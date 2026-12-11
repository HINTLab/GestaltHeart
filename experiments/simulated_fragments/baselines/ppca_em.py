r"""PPCA-EM on the simulated fragments (Table 2, Supp. D.2).  CPU; the decoding then runs on a GPU.

The model is the PPCA-EM of ``experiments.baselines.ppca``.  It treats the ten latents of a case as one vector and is
fitted with the structures that a training case does not show treated as missing.  A completion is the conditional
mean of the targets given the conditions: one deterministic prediction per request.  Rank, scale of the residual
variance and number of EM iterations are selected for each of the 14 tasks of the test requests (SD per target, C3,
C6, Myo only, Myo + LAA) by the rule of the four datasets, on held-out training cases:

- held-out cases must show both the conditions C and the targets T of a task, and no training case shows all ten
  structures.  So the task is restricted to the pseudo-dataset V (a visibility pattern of
  ``protocol/train_visibility.json``) with the most cases among those that share a structure with C and one with T:
  C' = C & V and T' = T & V;
- the training cases that show C' and T' are eligible.  ``round(n / 5)`` of them, the first of a permutation with
  seed 0, are held out.  Each candidate of ``GRID`` is fitted on all other training cases, on all ten structures;
- a candidate scores the relative squared error of each target of T' given C' (squared error over the mean square of
  the latent), averaged over the targets and then over the held-out cases.  The lowest score wins, the earlier
  candidate of the grid on a tie.  The selected parameters are refitted on all training cases.

Tasks restricted to the same pseudo-dataset share their held-out cases and fits: in the paper, 12 tasks use the 407
cases of eight structures, SD of PA the 56 of six and SD of LAA the 335 of three.

    python -m experiments.simulated_fragments.baselines.ppca_em select --latents L --out <workdir>/train/ppca_em/seed0 \
        [--group 8|6|3]
    python -m experiments.simulated_fragments.baselines.ppca_em predict --latents L --out <workdir>/train/ppca_em/seed0
    python -m experiments.simulated_fragments.decode --completed <workdir>/train/ppca_em/seed0/latents ...

``select`` writes ``<out>/selection/<task>.json`` (every candidate's score and the selected parameters) and takes
about 45 minutes for the group of eight on 32 cores.  ``predict`` refits the selected parameters on the 798 training
cases and writes ``<out>/fits.json`` and ``<out>/latents/<case>.npz``: the completed target latent of every request,
in the order of ``protocol/requests_test.jsonl``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from experiments.baselines import ppca
from experiments.simulated_fragments.data import read_split
from experiments.simulated_fragments.structures import (
    CHANNELS,
    POSITION,
    STRUCTURE_IDS,
    TOKENS,
    read_requests,
    read_visibility,
)

GRID = {"rank": (64, 128, 192, 256, 384), "iterations": (0, 1, 2, 3, 5, 10), "sigma_scale": (1, 4, 16, 64, 256, 1024)}
HOLDOUT_SHARE, MIN_HOLDOUT, HOLDOUT_SEED = 0.2, 8, 0
WIDTH = TOKENS * CHANNELS
ERRORS = (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError)
Samples = Mapping[str, Mapping[int, np.ndarray]]


def read_samples(latents: Path | str, split: str) -> dict[str, dict[int, np.ndarray]]:
    """The latents of the structures that each case of a split shows (``data.read_split``), case -> slot -> latent."""
    data = read_split(latents, split)
    return {
        case: {
            slot: data.latents[row, POSITION[slot]].numpy()
            for slot in STRUCTURE_IDS
            if bool(data.observed[row, POSITION[slot]])
        }
        for row, case in enumerate(data.cases)
    }


def task_key(row: dict) -> str:
    return f"SD_{row['target_id']:02d}" if row["family"] == "SD" else row["family"]


def tasks() -> dict[str, tuple[list[int], list[int]]]:
    """Task -> (conditions, targets) of its test requests, the same for every case."""
    found: dict[str, tuple[list[int], list[int]]] = {}
    for rows in read_requests("test").values():
        for row in rows:
            pair = (sorted(row["condition_ids"]), sorted(row["joint_target_ids"]))
            if found.setdefault(task_key(row), pair) != pair:
                raise ValueError(f"{task_key(row)}: requests with different conditions or targets")
    return found


def restrict(conditions: Sequence[int], targets: Sequence[int]) -> tuple[list[int], list[int], tuple[int, ...]]:
    """C & V, T & V and the pseudo-dataset V: the visibility pattern with the most training cases among those that
    share a structure with C and one with T."""
    patterns = Counter(tuple(slots) for slots in read_visibility().values())
    options = sorted(
        ((n, p) for p, n in patterns.items() if set(conditions) & set(p) and set(targets) & set(p)), reverse=True
    )
    if not options or (len(options) > 1 and options[0][0] == options[1][0]):
        raise ValueError(f"no single largest pseudo-dataset for {conditions} -> {targets}: {options}")
    pattern = options[0][1]
    return sorted(set(conditions) & set(pattern)), sorted(set(targets) & set(pattern)), pattern


def holdout(train: Sequence[str], eligible: Sequence[str]) -> tuple[list[str], list[str]]:
    """(fit cases, held-out cases): a fifth of the eligible cases, the first of a permutation with seed 0."""
    eligible = sorted(eligible)
    count = round(len(eligible) * HOLDOUT_SHARE)
    if count < MIN_HOLDOUT:
        raise ValueError(f"{count} held-out cases, at least {MIN_HOLDOUT} needed")
    order = np.random.default_rng(HOLDOUT_SEED).permutation(len(eligible))
    held = sorted(eligible[i] for i in order[:count])
    return [case for case in sorted(train) if case not in set(held)], held


def selection_scores(
    model: ppca.PPCAModel,
    heldout: Sequence[str],
    samples: Samples,
    conditions: Sequence[int],
    targets: Sequence[int],
    scales: Sequence[float],
) -> dict[float, float | str]:
    """Per variance scale, the score of the model (or why it failed): the conditional mean of ``ppca.predict`` in
    closed form, from the blocks of U of the conditions, computed once for every scale."""
    block = {slot: slice(k * WIDTH, (k + 1) * WIDTH) for k, slot in enumerate(model.slots)}
    variances = np.asarray(model.variances, np.float64)
    inverse = 1.0 / np.maximum(variances, 1e-12 * max(float(variances.max()), 1e-12))
    gram = sum(model.U[block[c]].T @ model.U[block[c]] for c in conditions)
    rhs = {
        case: sum(
            model.U[block[c]].T @ (np.asarray(samples[case][c], np.float64).ravel() - model.mean[block[c]])
            for c in conditions
        )
        for case in heldout
    }
    out: dict[float, float | str] = {}
    for scale in scales:
        try:
            sigma2 = max(float(model.sigma2_ml * scale), 1e-12)
            per_case = []
            for case in heldout:
                z = np.linalg.solve(gram / sigma2 + np.diag(inverse), rhs[case] / sigma2)
                errors = []
                for target in targets:
                    x = np.asarray(samples[case][target], np.float64).ravel()
                    error = np.mean((model.mean[block[target]] + model.U[block[target]] @ z - x) ** 2)
                    errors.append(float(error / max(float(np.mean(x**2)), 1e-12)))
                if not np.isfinite(errors).all():
                    raise FloatingPointError("nonfinite selection score")
                per_case.append(float(np.mean(errors)))
            out[scale] = float(np.mean(per_case))
        except ERRORS as exc:
            out[scale] = str(exc)
    return out


def groups() -> dict[int, dict]:
    """The tasks by the size of their pseudo-dataset.  A group has its ``tasks`` (conditions, targets, the
    pseudo-dataset and the restricted conditions and targets), its ``eligible`` training cases, and the ``fit_cases``
    and ``heldout_cases`` of the selection; all follow from the protocol."""
    shown = read_visibility()
    train = sorted(shown)
    found: dict[int, dict] = {}
    for key, (conditions, targets) in tasks().items():
        restricted_conditions, restricted_targets, pattern = restrict(conditions, targets)
        eligible = [case for case in train if set(restricted_conditions + restricted_targets) <= set(shown[case])]
        group = found.setdefault(len(pattern), {"eligible": eligible, "tasks": {}})
        if group["eligible"] != eligible:
            raise ValueError(f"{key}: the tasks of a group must have the same eligible cases")
        task = {"conditions": conditions, "targets": targets, "pseudo_dataset": list(pattern)}
        task |= {"restricted_conditions": restricted_conditions, "restricted_targets": restricted_targets}
        group["tasks"][key] = task
    for group in found.values():
        group["fit_cases"], group["heldout_cases"] = holdout(train, group["eligible"])
    return found


def select(samples: Samples, group: dict, out: Path) -> None:
    """Select the parameters of the tasks of one group (``groups``); writes ``<out>/selection/<task>.json``."""
    inner, held, tasks_of_group = group["fit_cases"], group["heldout_cases"], group["tasks"]
    candidates: dict[str, list[dict]] = {key: [] for key in tasks_of_group}
    best: dict[str, dict | None] = {key: None for key in tasks_of_group}
    fits = []
    for rank in GRID["rank"]:
        for iterations in GRID["iterations"]:
            started = time.monotonic()
            try:
                model = ppca.fit(samples, inner, STRUCTURE_IDS, rank=rank, iterations=iterations, sigma_scale=1.0)
                error = None
            except ERRORS as exc:
                model, error = None, str(exc)
            for key, t in tasks_of_group.items():
                scores = {}
                if model is not None:
                    restricted = (t["restricted_conditions"], t["restricted_targets"])
                    scores = selection_scores(model, held, samples, *restricted, GRID["sigma_scale"])
                for scale in GRID["sigma_scale"]:
                    score = scores.get(scale, error)
                    row = {"rank": rank, "iterations": iterations, "sigma_scale": scale}
                    scored = isinstance(score, float)
                    row |= {"score": score if scored else None, "error": None if scored else score}
                    candidates[key].append(row)
                    if row["score"] is not None and (best[key] is None or row["score"] < best[key]["score"]):
                        best[key] = row
            fits.append({"rank": rank, "iterations": iterations, "error": error, "seconds": time.monotonic() - started})
            print(json.dumps(fits[-1]), flush=True)
            del model
    (out / "selection").mkdir(parents=True, exist_ok=True)
    for key, t in tasks_of_group.items():
        if best[key] is None:
            raise ValueError(f"{key}: every candidate failed")
        selected = {name: best[key][name] for name in ("rank", "iterations", "sigma_scale")}
        record = {"task": key, **t, "eligible_cases": len(group["eligible"]), "fit_cases": inner, "heldout_cases": held}
        record |= {"candidates": candidates[key], "selected": selected, "score": best[key]["score"], "fits": fits}
        (out / "selection" / f"{key}.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")


def config_name(parameters: dict) -> str:
    return f"r{parameters['rank']}_T{parameters['iterations']}_s{parameters['sigma_scale']}"


def predict(latents: Path, out: Path) -> None:
    """Refit the selected parameters on all training cases; the conditional means of the test requests."""
    samples, test = read_samples(latents, "train"), read_samples(latents, "test")
    keys = tasks()
    selected = {key: json.loads((out / "selection" / f"{key}.json").read_text())["selected"] for key in keys}
    models, fits = {}, {}
    for name, parameters in sorted({config_name(p): p for p in selected.values()}.items()):
        started = time.monotonic()
        models[name] = ppca.fit(
            samples,
            sorted(samples),
            STRUCTURE_IDS,
            rank=parameters["rank"],
            iterations=parameters["iterations"],
            sigma_scale=parameters["sigma_scale"],
        )
        fits[name] = {"parameters": parameters, "seconds": time.monotonic() - started, "history": models[name].history}
        print(name, f"{fits[name]['seconds']:.0f} s", flush=True)
    (out / "fits.json").write_text(json.dumps({"tasks": selected, "fits": fits}, indent=1, allow_nan=False) + "\n")
    (out / "latents").mkdir(parents=True, exist_ok=True)
    for case, rows in read_requests("test").items():
        completed = np.empty((len(rows), TOKENS, CHANNELS), np.float32)
        cache: dict[str, dict[int, np.ndarray]] = {}
        for index, row in enumerate(rows):
            key = task_key(row)
            conditions, targets = keys[key]
            if key not in cache:
                model = models[config_name(selected[key])]
                cache[key] = ppca.predict(model, {slot: test[case][slot] for slot in conditions}, targets)
            completed[index] = np.asarray(cache[key][row["target_id"]], np.float32)
        if not np.isfinite(completed).all():
            raise FloatingPointError(f"{case}: nonfinite completion")
        np.savez(
            out / "latents" / f"{case}.npz",
            latents=completed,
            request_ids=np.array([row["request_id"] for row in rows]),
            target_ids=np.array([row["target_id"] for row in rows]),
        )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    selecting = commands.add_parser("select", help="the parameters of each task")
    predicting = commands.add_parser("predict", help="refit and the test conditional means")
    for command in (selecting, predicting):
        command.add_argument("--latents", required=True, type=Path, help="the latents of the simulated fragments")
        command.add_argument("--out", required=True, type=Path, help="<workdir>/train/ppca_em/seed0")
    selecting.add_argument("--group", type=int, default=None, help="size of the pseudo-dataset; default: every group")
    args = parser.parse_args(argv)
    if args.command == "predict":
        predict(args.latents, args.out)
        return
    found = groups()
    if args.group is not None and args.group not in found:
        raise ValueError(f"--group {args.group}: the pseudo-datasets have {sorted(found)} structures")
    samples = read_samples(args.latents, "train")
    for size, group in found.items():
        if args.group in (None, size):
            select(samples, group, args.out)


if __name__ == "__main__":
    main()
