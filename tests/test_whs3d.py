"""WHS3D: case ids, the signs that decide the flips, and the checks of an orientation run."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from gestaltheart.data.datasets import whs3d


def test_case_ids_carry_the_subset() -> None:
    assert whs3d.case_id("2008_cct32", Path("dataset07/image07_segby_all29.nii.gz")) == "whs2008_ct_07"
    assert whs3d.case_id("ct30", Path("a005_whs.nii.gz")) == "whs2013_ct_a005"
    assert whs3d.case_id("mri30", Path("a010_whsseg.nii.gz")) == "whs_mri_a010"
    assert whs3d.case_id("result_mas", Path("image14_mas.nii.gz")) == "whs_result_mas_14"


def test_flips_reverse_their_signs_and_keep_si() -> None:
    """The self-check of the reference: AP and LR flips reverse their signs, S/I stays; LPS and LAS are the standard
    layout, PSR is not."""
    labels = np.zeros((10, 12, 14), dtype=np.int16)
    labels[2, 8, 5], labels[2, 3, 5], labels[7, 4, 6], labels[1, 4, 6], labels[4, 4, 10] = 600, 420, 500, 550, 850
    ap, lr, si = whs3d._signs(whs3d._centroids(labels, whs3d._SIGN_LABELS))
    assert ap > 0 and lr > 0
    flipped = whs3d._flip(labels, flip_ap=True, flip_lr=True)
    ap_flipped, lr_flipped, si_flipped = whs3d._signs(whs3d._centroids(flipped, whs3d._SIGN_LABELS))
    assert ap_flipped < 0 and lr_flipped < 0 and abs(si_flipped - si) < 1e-9
    assert whs3d._standard_layout("LPS") and whs3d._standard_layout("LAS") and not whs3d._standard_layout("PSR")


def _row(case: str, subset: str, *, layout_ok=True, flip_ap=False, signs_after=(1.0, 1.0, 1.0), la_lv=1.0) -> dict:
    return {
        "case": case,
        "subset": subset,
        "layout_ok": layout_ok,
        "flip_ap": flip_ap,
        "flip_lr": False,
        "signs_after": list(signs_after),
        "la_lv_on_si": la_lv,
    }


def test_orientation_problems_are_reported() -> None:
    assert whs3d.orientation_problems([_row("a", "ct30")], full_run=False) == []
    problems = whs3d.orientation_problems(
        [
            _row("a", "ct30", signs_after=(-1.0, 1.0, 1.0)),
            _row("b", "mri30", layout_ok=False, flip_ap=True),
            {"case": "c", "error": "ValueError()"},
        ],
        full_run=False,
    )
    assert len(problems) == 3
    assert any("ct30: cases" in p for p in whs3d.orientation_problems([_row("a", "ct30")], full_run=True))
