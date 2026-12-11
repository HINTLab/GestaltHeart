"""The texts that the reference wrote into the ``definition`` field of the result files of the cutting co-occurrence.

Each is the docstring of the reference module or function that wrote the file (``gestaltheart/evaluation/<module>.py``
of the tag ``reference``), kept verbatim so that the files stay the same.  They name modules and options of the
reference.
"""

from __future__ import annotations

# gestaltheart/evaluation/cooccurrence_cut.py (module)
TABLE = (
    "Cutting co-occurrence inside ImageCAS: completion of a structure X from conditions that are linked to X by a\n"
    "chain of co-annotated structures, or by none, scored against the labels.\n"
    "\n"
    "Training (visibility files and configs in configs/generative/cooccurrence/, read by\n"
    "gestaltheart.generative.data.case_visibility): ImageCAS training cases only, each exposing a fixed list of\n"
    'structures.  X = {RA 3, PA 5, LA 7} ("LRP") or the coronary arteries {13} ("Cor") is annotated in '
    "n_X carrier cases\n"
    "(N) together with A = {RV 4, LV 9, Myo 10}; B = {PV 6, LAA 8, aorta 15} co-occurs with A in other cases (M,\n"
    '"bridge") or never ("cut"); "bridgeM" = a bridge matched to the per-structure counts of the cut; '
    '"full10" = all ten\n'
    "ImageCAS labels (oracle).  The heart (14) is hidden in every run and is never a condition.\n"
    "Evaluation: the 100 ImageCAS validation cases, every X structure, one at a time, given\n"
    "  one_hop  condition = A           (X co-occurs with A in N)\n"
    "  two_hop  condition = B           (bridge: B -> M -> A -> N -> X;  cut: no path)\n"
    "K = 5 samples per request with completion_fullres.request_generator('single', split seed 42, "
    "validation case index,\n"
    "slot, k), so every run answers the same requests with the same noise; the target slot is decoded on the case's\n"
    "256^3 grid.  Per request: IoU, Dice, ASSD / HD95 (mm, evaluate_fullres.surface_distance_stats), "
    "centroid error (mm),\n"
    "volume ratio; Mean@K and the pairwise diversity.\n"
    "\n"
    "  --mode score --checkpoint RUN_DIR/last.pt --x LRP|Cor|all --task_index i --outdir OUT/score/<name of RUN_DIR>\n"
    "        (GPU; task i of the (structure, condition) pairs of the X group)\n"
    "  --mode em_write --visibility V.json --t_list 0:1:3:10:30\n"
    "        (CPU; PPCA-EM fitted with the same per-case visibility over the ten ImageCAS structures, rank 384,\n"
    "        residual-variance scale 256, T EM iterations for each T of the list; writes the conditional "
    "means of X given\n"
    "        A and given B for the ImageCAS validation cases)\n"
    "  --mode score_em --visibility V.json --t T --task_index i     (GPU)\n"
    "  --mode template --visibility V.json\n"
    "        (CPU; class-mean reference row: the mean shape of each X structure over the training cases that show it,\n"
    "        their labels moved into model coordinates and the mean occupancy thresholded so that the "
    "kept volume is the\n"
    "        median training volume, placed in each validation case's frame.  It sees the frame, which is set by the\n"
    "        heart, and the structure prior, not the condition.)\n"
    "  --mode collect [--runs_json RUNS.json] [--output F]\n"
    '        (CPU; RUNS.json maps "<visibility name>/s<seed>" to a run directory; macro scores per configuration and\n'
    "        condition, EM and template rows, and case-bootstrap 95% intervals of the paired differences)\n"
    "\n"
    "Every command is `python -m gestaltheart.evaluation.cooccurrence_cut --mode ...`; outputs go under "
    "OUT, the module\n"
    "constant.\n"
)


# gestaltheart/evaluation/cooccurrence_cut.py, template
CLASS_MEAN = (
    "Class-mean row: the mean shape of each X structure (from the training cases that show it) placed in each\n"
    "    validation case's frame; CPU."
)
