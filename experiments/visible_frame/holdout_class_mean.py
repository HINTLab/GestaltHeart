r"""Class mean of the holdout chambers in the estimated frame (Supp. D.4).  CPU.

The templates of the Class mean row of the holdout (``experiments.baselines.class_mean build``, set G6: built without
the ImageCAS chamber labels) placed in each ImageCAS validation case by its estimated frame and, as a check, by its own
frame exactly as ``class_mean holdout`` places them.  One JSON line per case as it finishes (resumable).

    python -m experiments.visible_frame.holdout_class_mean --fit imagecas|totalseg --frame_root R --templates T \
        --points P --masks M --output_dir D [--workers 8]

writes ``<output_dir>/class_XX.json`` and ``<output_dir>/rows/cases.jsonl``.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from experiments.baselines.class_mean import Templates
from experiments.completion.scores import iou
from experiments.cooccurrence.class_mean import label
from experiments.cooccurrence.design import now, write
from experiments.visible_frame import rows as row_files
from experiments.visible_frame.frame import HOLDOUT, read_frames

KEY, GROUP = HOLDOUT
# How the rows were made, in the words of the files of the paper's runs.
RECORD = {
    "template": "extra/templates/G6 (nonlearned.build_templates; ImageCAS train chambers removed)",
    "frame": "estimated from visible",
    "render": "nonlearned.Template.render with (shifts_est, sf_est); true_frame_iou: with the case's own (shifts, "
    "scale_factor), as nonlearned.template_holdout",
    "gt": "nonlearned._gt (canonical_case_dir/class_XX.nii.gz)",
}
_TEMPLATES: dict[str, Templates] = {}


def case_rows(task: tuple[Path, Path, Path, str, dict]) -> dict[str, Any]:
    """The rows of one case: every withheld structure placed by the estimated and by the own frame."""
    templates, points, masks, case, frame = task
    if str(templates) not in _TEMPLATES:
        _TEMPLATES[str(templates)] = Templates(templates, KEY)
    template = _TEMPLATES[str(templates)]
    meta = json.loads((Path(points) / case / "metadata.json").read_text())
    found = []
    for slot in GROUP:
        truth = label(masks, case, slot)
        estimated = template.render(slot, frame["shifts_est"], float(frame["sf_est"]), truth.shape)
        own = template.render(slot, meta["shifts"], float(meta["scale_factor"]), truth.shape)
        row = {"case_id": case, "class_id": int(slot), "generated_iou": iou(estimated, truth)}
        row.update(generated_pred_voxels=int(estimated.sum()), gt_voxels=int(truth.sum()))
        row.update(true_frame_iou=iou(own, truth), true_frame_pred_voxels=int(own.sum()))
        row.update(center_err_mm=frame["center_err_mm"], volume_ratio_est_over_true=frame["volume_ratio_est_over_true"])
        found.append(row)
    return {"case_id": case, "rows": found}


def class_mean_rows(args: argparse.Namespace) -> None:
    frames = read_frames(args.frame_root)
    destination = row_files.outside(args.output_dir, args.frame_root)
    jsonl = destination / "rows" / "cases.jsonl"
    done = row_files.done_rows(jsonl)
    cases = sorted(frames)
    todo = [c for c in cases if c not in done]
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            tasks = [(args.templates, args.points, args.masks, c, frames[c]) for c in todo]
            for future in as_completed([pool.submit(case_rows, task) for task in tasks]):
                found = future.result()
                row_files.append_row(jsonl, found)
                done[found["case_id"]] = found
    for slot in GROUP:
        rows = [r for c in cases for r in done[c]["rows"] if r["class_id"] == slot]
        content = {"schema_version": "visible_frame_g6_template_v1", "created_at": now(), "group": KEY}
        content.update(class_id=slot, template=RECORD["template"], fit_source=args.fit, frame_root=str(args.frame_root))
        content.update(frame=RECORD["frame"], render=RECORD["render"], gt=RECORD["gt"], limit_cases=None)
        content.update(n_rows=len(rows), target_rows=rows)  # limit_cases: a key of the paper's files, always null
        write(destination / f"class_{slot:02d}.json", content)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit", required=True, choices=("imagecas", "totalseg"), help="recorded with the rows")
    parser.add_argument("--frame_root", required=True, type=Path, help="the directory of the fit (frames.json)")
    parser.add_argument("--templates", required=True, type=Path, help="the templates of class_mean build")
    parser.add_argument("--points", required=True, type=Path)
    parser.add_argument("--masks", required=True, type=Path)
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    class_mean_rows(parser.parse_args(argv))


if __name__ == "__main__":
    main()
