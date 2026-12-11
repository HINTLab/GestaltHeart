r"""The table of the cutting co-occurrence with the frame estimated from the conditions (Supp. D.5).  CPU.

The indirect completions of the designs with bridge, without bridge and with the matched bridge (n_X = 40, three seeds
each) in the frame estimated from B (``experiments.visible_frame.cooccurrence sample``) and in the case's own frame
(``experiments.cooccurrence.complete``).  Per design and frame: the macro IoU, each request averaged over the seeds
first (``experiments.cooccurrence.table``), and the macro of each seed; the paired differences between designs within
a frame and the estimated minus the own frame of each design, as case bootstraps; the Class mean of the experiment in
both frames and the Class mean of the holdout chambers (fit on TotalSeg) restricted to X; and checks.  A design with a
missing or short file is reported incomplete and left out of the differences.

    python -m experiments.visible_frame.cooccurrence_table --rows_root R --runs runs.json --cooccurrence C \
        --cooccurrence_class_mean C/template/LRP_bridge_n40/rows.json --holdout_class_mean H \
        --holdout_oracle <frame_root>/score_stage2/<GestaltHeart seed 42> --frame_root F --split_file S \
        --output R/cooccurrence_table.json

``runs.json`` maps ``bridge``, ``cut`` and ``bridgeM`` to the names of the run directories of the three seeds, under
``<rows_root>/score`` and ``<cooccurrence>/score``.  Also writes ``table_e3.txt`` next to the output.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from experiments.cooccurrence.design import CONDITIONS, imagecas_cases, now
from experiments.cooccurrence.table import load_rows, macro, mean_over_seeds, paired
from experiments.visible_frame.cooccurrence import CONDITION, X, frame_cases
from experiments.visible_frame.definitions import COOCCURRENCE_TABLE
from experiments.visible_frame.holdout_table import interval

ARMS = ("bridge", "cut", "bridgeM")
PAIRS = (("bridge", "cut"), ("bridgeM", "cut"), ("bridge", "bridgeM"))
LABELS = {"bridge": "with bridge", "cut": "without bridge", "bridgeM": "matched bridge"}
FILES = [f"class_{s:02d}_{CONDITION}.json" for s in X]


def key_table(root: Path, key: str) -> dict[tuple[str, int, str], dict[str, float]]:
    """``key`` of the target rows of ``<root>/class_XX.json`` as a table of rows {(case, structure, condition): iou}."""
    out = {}
    for slot in X:
        path = Path(root) / f"class_{slot:02d}.json"
        if path.is_file():
            for row in json.loads(path.read_text()).get("target_rows", []):
                if row.get(key) is not None:
                    out[(row["case_id"], int(row["class_id"]), CONDITION)] = {"iou": float(row[key])}
    return out


def design_rows(found: dict, runs: dict, args: argparse.Namespace, cases: list[str], expected: int) -> dict:
    """The rows of every design in both frames; returns the seed-averaged tables of the complete ones."""
    merged: dict[str, dict] = {"est": {}, "true": {}}
    for arm in ARMS:
        for frame, base in (("est", args.rows_root / "score"), ("true", args.cooccurrence / "score")):
            tables = [load_rows([base / run / f for f in FILES]) for run in runs[arm]]
            entry: dict[str, Any] = {
                "runs": [str(base / run) for run in runs[arm]],
                "n_pairs": [len(t) for t in tables],
            }
            if all(len(t) == expected for t in tables):
                averaged = merged[frame][arm] = mean_over_seeds(tables)
                per_seed = [macro(t, cases, X, CONDITION) for t in tables]
                entry.update(complete=True, iou_macro=macro(averaged, cases, X, CONDITION), iou_macro_per_seed=per_seed)
                entry.update(iou_seed_sd=float(np.std(per_seed, ddof=1)))
                entry["assd_mm_macro"] = macro(averaged, cases, X, CONDITION, "assd_mm")
                entry["centroid_mm_macro"] = macro(averaged, cases, X, CONDITION, "centroid_mm")
                entry["per_class_iou"] = {str(s): macro(averaged, cases, (s,), CONDITION) for s in X}
            else:
                entry.update(complete=False, iou_macro=None)
            found["rows"].setdefault(arm, {})[frame] = entry
    return merged


def class_mean_rows(found: dict, merged: dict, args: argparse.Namespace, cases: list[str], expected: int) -> None:
    """The Class mean of the experiment in both frames (the own-frame placement checked against the stored rows)
    and the Class mean of the holdout chambers restricted to X."""
    stored = load_rows([args.cooccurrence_class_mean])
    table = {"true": {k: v for k, v in stored.items() if k[2] == CONDITION and k[1] in X}}
    new_file = args.rows_root / "template" / "rows.json"
    if new_file.is_file():
        new = json.loads(new_file.read_text())["rows"]
        table["est"] = {(r["case_id"], int(r["class_id"]), CONDITION): {"iou": float(r["iou"])} for r in new}
        own = {(r["case_id"], int(r["class_id"]), CONDITION): float(r["true_frame_iou"]) for r in new}
        common = [k for k in table["est"] if k in table["true"]]
        largest = max((abs(own[k] - table["true"][k]["iou"]) for k in own if k in table["true"]), default=None)
        found["checks"]["class_mean_own_frame_vs_stored"] = {"n_pairs": len(common), "max_abs_diff": largest}
    for frame in ("est", "true"):
        if len(table.get(frame, {})) == expected:
            entry = {"n_pairs": expected, "iou_macro": macro(table[frame], cases, X, CONDITION)}
            entry["per_class_iou"] = {str(s): macro(table[frame], cases, (s,), CONDITION) for s in X}
            found["class_mean"][frame] = entry
            for arm in merged[frame]:
                found["ours_minus_class_mean"][frame][arm] = paired(merged[frame][arm], table[frame], X, CONDITION)
    holdout = {"est": key_table(args.holdout_class_mean, "generated_iou")}
    holdout["true"] = key_table(args.holdout_class_mean, "true_frame_iou")
    for frame in ("est", "true"):
        if len(holdout[frame]) == expected:
            entry = {"source": str(args.holdout_class_mean), "n_pairs": expected}
            found["class_mean_s15"][frame] = entry | {"iou_macro": macro(holdout[frame], cases, X, CONDITION)}


def checks(found: dict, runs: dict, args: argparse.Namespace, cases: list[str]) -> None:
    """The oracle of these rows against the oracle of the holdout chambers in the same frame (same latents and
    decoder), the GPU type of every row file, and the error of the frame on the scored cases."""
    oracle = {(c, s): v["iou"] for (c, s, _), v in key_table(args.holdout_oracle, "oracle_est_iou").items()}
    for run in [run for arm in ARMS for run in runs[arm]]:
        new, gpus = {}, set()
        for slot in X:
            path = args.rows_root / "score" / run / f"class_{slot:02d}_{CONDITION}.json"
            if path.is_file():
                content = json.loads(path.read_text())
                gpus.add(str(content.get("gpu_name")))
                new.update({(r["case_id"], slot): float(r["oracle_iou"]) for r in content["rows"]})
        common = set(new) & set(oracle)
        largest = max((abs(new[c] - oracle[c]) for c in common), default=None)
        entry = {"gpu_names": sorted(gpus), "n_oracle_pairs": len(common), "max_abs_oracle_diff_vs_october": largest}
        found["checks"][run] = entry
    frames = frame_cases(args.frame_root)
    found["checks"]["frame"] = {
        "n_cases": len(frames),
        "center_err_mm_mean": float(np.mean([frames[c]["center_err_mm"] for c in cases])),
        "volume_ratio_est_over_true_mean": float(np.mean([frames[c]["volume_ratio_est_over_true"] for c in cases])),
    }


def table(args: argparse.Namespace) -> dict[str, Any]:
    runs = json.loads(args.runs.read_text())
    cases = imagecas_cases(args.split_file, "val")
    expected = len(cases) * len(X)
    found: dict[str, Any] = {"created_at": now(), "definition": COOCCURRENCE_TABLE, "classes": list(X)}
    found.update(condition=CONDITION, condition_class_ids=list(CONDITIONS[CONDITION]), frame_root=str(args.frame_root))
    found.update(n_expected_pairs=expected, rows={}, paired={"est": {}, "true": {}}, est_minus_true={}, class_mean={})
    found.update(ours_minus_class_mean={"est": {}, "true": {}}, class_mean_s15={}, checks={})
    merged = design_rows(found, runs, args, cases, expected)
    for frame in ("est", "true"):
        for a, b in PAIRS:
            if a in merged[frame] and b in merged[frame]:
                found["paired"][frame][f"{a} - {b}"] = paired(merged[frame][a], merged[frame][b], X, CONDITION)
    for arm in ARMS:
        if arm in merged["est"] and arm in merged["true"]:
            found["est_minus_true"][arm] = paired(merged["est"][arm], merged["true"][arm], X, CONDITION)
    class_mean_rows(found, merged, args, cases, expected)
    checks(found, runs, args, cases)
    return found


def percent(value: float | None) -> str:
    return "--" if value is None else f"{100 * value:.1f}"


def text_table(found: dict, n_cases: int) -> str:
    lines = [
        f"Indirect completion (X from B), IoU %, {n_cases} val cases, {found['n_expected_pairs']} targets, three seeds",
        f"{'':28s} {'own frame':>20s} {'frame from B':>20s} {'est - own':>22s}",
    ]
    for arm in ARMS:
        r = found["rows"][arm]
        lines.append(
            f"{'GestaltHeart, ' + LABELS[arm]:28s} {percent(r['true']['iou_macro']):>20s} "
            f"{percent(r['est']['iou_macro']):>20s} {interval(found['est_minus_true'].get(arm)):>22s}"
        )
    for name, key in (("Class mean (40 carriers)", "class_mean"), ("Class mean (chamber holdout)", "class_mean_s15")):
        cells = [percent((found[key].get(frame) or {}).get("iou_macro")) for frame in ("true", "est")]
        lines.append(f"{name:28s} {cells[0]:>20s} {cells[1]:>20s}")
    for a, b in PAIRS:
        cells = [interval(found["paired"][frame].get(f"{a} - {b}")) for frame in ("true", "est")]
        lines.append(f"{LABELS[a] + ' - ' + LABELS[b]:28s} {cells[0]:>20s} {cells[1]:>20s}")
    for arm in ARMS:
        cells = [interval(found["ours_minus_class_mean"][frame].get(arm)) for frame in ("true", "est")]
        lines.append(f"{LABELS[arm] + ' - Class mean':28s} {cells[0]:>20s} {cells[1]:>20s}")
    lines += [f"check {k}: {v}" for k, v in found["checks"].items()]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows_root", required=True, type=Path, help="score/ and template/ of the estimated frame")
    parser.add_argument("--runs", required=True, type=Path, help="runs.json: design -> run directories (3 seeds)")
    parser.add_argument("--cooccurrence", required=True, type=Path, help="the results of experiments.cooccurrence")
    parser.add_argument("--cooccurrence_class_mean", required=True, type=Path, help="its Class mean rows.json")
    parser.add_argument("--holdout_class_mean", required=True, type=Path, help="holdout_class_mean rows, TotalSeg fit")
    parser.add_argument("--holdout_oracle", required=True, type=Path, help="holdout rows of GestaltHeart in the fit")
    parser.add_argument("--frame_root", required=True, type=Path, help="the TotalSeg fit from B")
    parser.add_argument("--split_file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    found = table(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(found, indent=1) + "\n")
    text = text_table(found, len(imagecas_cases(args.split_file, "val")))
    (args.output.parent / "table_e3.txt").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
