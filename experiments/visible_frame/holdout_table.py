r"""The table of the holdout chambers with the frame estimated from the visible structures (Supp. D.4).  CPU.

Rows: GestaltHeart (three seeds), PPCA-EM (T = 30), GH (regression) (three seeds) and Class mean; columns: the case's
own frame and the frames estimated by the fit on ImageCAS and by the fit on TotalSeg.  Per row and column: the macro
IoU (mean over the six structures of the mean over the cases), each request averaged over the seeds first, and the
macro of each seed; GestaltHeart minus each other row and the estimated minus the own frame of each row, as paired
case bootstraps (``experiments.completion.holdout_stats.paired_bootstrap``).  A row with missing results stays null.

    python -m experiments.visible_frame.holdout_table --sources sources.json --output <dir>/holdout_table.json

``sources.json`` gives, per row (``ours``, ``ppca_em_T30``, ``regression``, ``class_mean``) and column (``original``,
``imagecas``, ``totalseg``), the directories of its ``class_XX.json`` files, the seeds of a learned row in the order
42, 43, 44.  Also writes ``table_s15.txt`` and the LaTeX rows ``table_s15_rows.tex`` next to the output.  The sums
over seed-averaged tables run in the order of a set, as in the reference: the last bits can differ between runs of
Python unless ``PYTHONHASHSEED`` is fixed.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from experiments.completion.holdout_stats import (
    macro_mean,
    mean_over_seeds,
    mean_sd,
    paired_bootstrap,
    read_holdout_table,
)
from experiments.cooccurrence.design import now
from experiments.visible_frame.definitions import HOLDOUT_TABLE
from experiments.visible_frame.frame import HOLDOUT

GROUP = HOLDOUT[1]
METHODS = ("ours", "ppca_em_T30", "regression", "class_mean")
FITS = ("imagecas", "totalseg")
COLUMNS = ("original", *FITS)
SEEDS = (42, 43, 44)
NAMES = {
    "ours": "GestaltHeart (J1b, 3 seeds)",
    "ppca_em_T30": "PPCA-EM (T=30)",
    "regression": "Regression (RJ1b, 3 seeds)",
    "class_mean": "Class mean",
}  # the names of the text table of the paper's run
TEX = {"ours": r"\ours", "ppca_em_T30": r"\mEM ($T{=}30$)", "regression": r"\mRegress", "class_mean": r"\mClassMean"}


def row_entry(roots: list[str], reference: dict) -> tuple[dict[str, Any], dict | None]:
    """A cell of the table and its seed-averaged table, None unless every seed has every request."""
    tables = [read_holdout_table(Path(r), GROUP) for r in roots]
    entry: dict[str, Any] = {"sources": [str(r) for r in roots], "n_pairs": [len(t) for t in tables]}
    if not all(set(t) == set(reference) for t in tables):
        reason = "not_run" if not any(tables) else "incomplete (pairs per run vs expected)"
        entry.update(complete=False, macro=None, reason=reason)
        return entry, None
    averaged = mean_over_seeds(tables) if len(tables) > 1 else tables[0]
    per_run = [macro_mean(t, GROUP) for t in tables]
    entry.update(complete=True, macro=macro_mean(averaged, GROUP), per_run_macro=per_run)
    entry["per_class"] = {str(s): macro_mean(averaged, [s]) for s in GROUP}
    if len(tables) > 1:
        entry["seed_mean_sd"] = mean_sd(per_run)
    return entry, averaged


def key_table(root: str | Path, key: str) -> dict[tuple[str, int], float]:
    """(case, structure) -> row[key] of the rows that have it."""
    out = {}
    for slot in GROUP:
        path = Path(root) / f"class_{slot:02d}.json"
        if path.is_file():
            for row in json.loads(path.read_text()).get("target_rows", []):
                if row.get(key) is not None:
                    out[(row["case_id"], int(row["class_id"]))] = float(row[key])
    return out


def largest_difference(left: dict, right: dict) -> dict[str, Any]:
    common = set(left) & set(right)
    return {"n_pairs": len(common), "max_abs_diff": max((abs(left[k] - right[k]) for k in common), default=None)}


def checks(sources: dict, tables: dict) -> dict[str, Any]:
    """The Class mean placed in the own frame against its holdout rows; the oracle of GH (regression) in an estimated
    frame against that of GestaltHeart seed 42 (same latents and decoder); the GPU type of every row file."""
    found: dict[str, Any] = {}
    for fit in FITS:
        rerendered = key_table(sources["class_mean"][fit][0], "true_frame_iou")
        difference = largest_difference(rerendered, tables.get(("class_mean", "original")) or {})
        found[f"class_mean_true_frame_rerender_{fit}"] = {
            "n_pairs": difference["n_pairs"],
            "max_abs_diff_vs_holdout_template": difference["max_abs_diff"],
        }
        ours = key_table(sources["ours"][fit][0], "oracle_est_iou")
        for seed, root in zip(SEEDS, sources["regression"][fit], strict=False):
            difference = largest_difference(key_table(root, "oracle_est_iou"), ours)
            found[f"oracle_est_regression_s{seed}_{fit}_vs_j1b_s42"] = difference
        for root in sources["regression"][fit]:
            gpus = set()
            for slot in GROUP:
                path = Path(root) / f"class_{slot:02d}.json"
                if path.is_file():
                    gpus.add(json.loads(path.read_text()).get("gpu_name"))
            found[f"gpu_name_{Path(root).name}_{fit}"] = sorted(str(g) for g in gpus)
    return found


def table(sources: dict) -> dict[str, Any]:
    reference = mean_over_seeds([read_holdout_table(Path(r), GROUP) for r in sources["ours"]["original"]])
    found: dict[str, Any] = {"created_at": now(), "definition": HOLDOUT_TABLE, "classes": list(GROUP)}
    found.update(n_expected_pairs=len(reference), n_expected_cases=len({c for c, _ in reference}), rows={})
    found.update(ours_minus={}, est_minus_original={}, checks={})
    tables = {}
    for method in METHODS:
        for column in COLUMNS:
            entry, averaged = row_entry(sources[method][column], reference)
            found["rows"].setdefault(method, {})[column] = entry
            if averaged is not None:
                tables[(method, column)] = averaged
    for method in METHODS[1:]:
        for column in COLUMNS:
            a, b = tables.get(("ours", column)), tables.get((method, column))
            found["ours_minus"].setdefault(method, {})[column] = paired_bootstrap(a, b, GROUP) if a and b else None
    for method in METHODS:
        for column in FITS:
            a, b = tables.get((method, column)), tables.get((method, "original"))
            difference = paired_bootstrap(a, b, GROUP) if a and b else None
            found["est_minus_original"].setdefault(method, {})[column] = difference
    found["checks"] = checks(sources, tables)
    return found


def percent(entry: dict) -> str:
    return "--" if entry.get("macro") is None else f"{100 * entry['macro']:.1f}"


def interval(block: dict | None) -> str:
    if not block:
        return "--"
    low, high = (100 * x for x in block["ci95"])
    return f"{100 * block['delta']:+.1f} [{low:.1f}, {high:.1f}]"


def text_table(found: dict) -> str:
    lines = [
        f"Holdout chambers, frame estimated from the visible structures (IoU %, n = {found['n_expected_cases']} "
        f"val cases, {found['n_expected_pairs']} targets)",
        f"{'':30s} {'original':>18s} {'fit ImageCAS':>18s} {'fit TotalSeg':>18s}",
    ]
    for method, by_column in found["rows"].items():
        lines.append(f"{NAMES[method]:30s} " + " ".join(f"{percent(by_column[c]):>18s}" for c in COLUMNS))
    for method, by_column in found["ours_minus"].items():
        name = "ours - " + NAMES[method].split(" (")[0]
        lines.append(f"{name:30s} " + " ".join(f"{interval(by_column[c]):>18s}" for c in COLUMNS))
    for method, by_column in found["est_minus_original"].items():
        name = "est - orig " + NAMES[method].split(" (")[0]
        lines.append(f"{name:30s} {'':>18s} " + " ".join(f"{interval(by_column[c]):>18s}" for c in FITS))
    lines += [f"check {k}: {v}" for k, v in found["checks"].items()]
    return "\n".join(lines) + "\n"


def tex_rows(found: dict) -> str:
    lines = [f"{TEX[m]} & " + " & ".join(percent(by[c]) for c in COLUMNS) + r" \\" for m, by in found["rows"].items()]
    for method, by_column in found["ours_minus"].items():
        cells = []
        for column in COLUMNS:
            b = by_column[column]
            cells.append(
                "--"
                if not b
                else f"${100 * b['delta']:+.1f}$ {{\\tiny[{100 * b['ci95'][0]:.1f}, {100 * b['ci95'][1]:.1f}]}}"
            )
        lines.append(rf"\ours$-${TEX[method]} & " + " & ".join(cells) + r" \\")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", required=True, type=Path, help="sources.json: row -> column -> directories")
    parser.add_argument("--output", required=True, type=Path, help="holdout_table.json")
    args = parser.parse_args(argv)
    found = table(json.loads(args.sources.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(found, indent=1) + "\n")
    (args.output.parent / "table_s15.txt").write_text(text_table(found))
    (args.output.parent / "table_s15_rows.tex").write_text(tex_rows(found))
    print(text_table(found), end="")


if __name__ == "__main__":
    main()
