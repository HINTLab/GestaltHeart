"""The texts that the reference wrote into the ``definition`` field of the result files of the analyses of the frame.

Each is the docstring of the reference module or function that wrote the file (``gestaltheart/evaluation/<module>.py``
of the tag ``reference``), kept verbatim so that the files stay the same.  They name modules and options of the
reference.
"""

from __future__ import annotations

# gestaltheart/evaluation/visible_frame.py, collect_s15
HOLDOUT_TABLE = (
    "The table of the holdout chambers with the frame estimated from the visible structures.  Per row and column:\n"
    "    class-equal macro mean of the per-case values (learned rows: each request averaged over the "
    "three seeds first)\n"
    "    and the macro mean of each seed; GestaltHeart minus each other row, and the estimated minus the "
    "original frame of\n"
    "    each row, with holdout_stats.paired_boot (cases resampled, 5,000 draws, default_rng(42)).  Missing rows stay\n"
    "    null."
)


# gestaltheart/evaluation/visible_frame_cut.py, template
COOCCURRENCE_CLASS_MEAN = (
    "The Class mean row of the experiment in the estimated frame.  The template is built exactly as in\n"
    "    cooccurrence_cut --mode template (mean occupancy of the carriers of the structure in model "
    "coordinates on a 0.0125\n"
    "    grid, thresholded so that the kept volume is the median carrier volume) and placed in each "
    "validation case twice:\n"
    "    by the estimated frame (the row) and by the case's own frame (true_frame_iou, the check against "
    "the stored rows\n"
    "    of cooccurrence_cut)."
)


# gestaltheart/evaluation/visible_frame_cut.py, collect
COOCCURRENCE_TABLE = (
    "Indirect completion in the frame estimated from the conditions.  Per configuration and frame: class-equal macro\n"
    "    mean of the per-case values after averaging each request over the three seeds (cooccurrence_cut._seed_mean,\n"
    "    _macro) and the macro mean of each seed; paired differences between configurations within a "
    "frame, and estimated\n"
    "    minus own frame per configuration, with cooccurrence_cut._boot (cases resampled, 5,000 draws, "
    "default_rng(42)).\n"
    "    A configuration with a missing or short file is reported incomplete and left out of the differences."
)
