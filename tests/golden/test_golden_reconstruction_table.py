"""The reconstruction table, computed from the per-case scores of the paper's run, is the table of the paper
(Supp. D.1).  Needs the stored scores (``GESTALTHEART_REAL_DATA``, key ``reconstruction_scores``)."""

from __future__ import annotations

import pytest

from experiments.reconstruction.table import markdown, table
from tests.golden import real_cases
from tests.golden.reconstruction_reference import paper_scores

PATHS = real_cases.load_paths()
pytestmark = pytest.mark.skipif(
    PATHS is None or "reconstruction_scores" not in PATHS, reason="needs the scores of the paper's reconstruction run"
)

# The table of Supp. D.1: n, test IoU, validation IoU, volume ratio, ASSD.
PAPER = """
63 91.8 91.2 0.98 0.37
84 93.6 93.8 0.99 0.32
114 97.2 97.3 1.00 0.24
119 97.3 97.3 1.00 0.24
114 93.2 92.7 1.00 0.29
175 76.9 77.4 1.09 0.59
114 97.5 97.4 1.00 0.21
163 86.5 87.0 1.00 0.35
119 97.8 97.7 1.00 0.23
119 93.7 93.6 0.99 0.27
14 95.6 96.0 1.00 0.25
14 92.8 91.5 1.00 0.35
100 54.2 54.6 1.53 0.54
84 95.3 95.5 1.00 0.54
114 96.1 96.1 1.00 0.44
184 94.6 94.6 1.00 0.29
14 94.1 93.4 1.00 0.31
5 88.4 88.2 0.99 0.26
5 73.4 68.2 1.10 0.36
5 73.9 75.3 1.01 0.35
5 93.5 93.5 1.00 0.15
5 92.4 92.8 0.99 0.18
5 93.8 94.4 1.00 0.15
5 92.7 92.8 0.99 0.19
5 90.4 87.2 0.99 0.16
5 86.9 84.0 0.99 0.15
5 91.2 90.9 0.97 0.15
5 88.1 91.2 0.96 0.17
5 90.1 88.9 1.00 0.23
5 93.1 92.8 0.99 0.14
5 91.1 91.4 0.97 0.17
5 81.4 82.1 0.96 0.25
5 78.4 78.6 1.00 0.24
"""


def test_table_of_the_paper() -> None:
    prefix = PATHS["reconstruction_scores"]
    rows = table(paper_scores(prefix, "test"), paper_scores(prefix, "val"))
    printed = [line.strip("| ").split(" | ")[1:] for line in markdown(rows).splitlines()[2:]]
    assert [" ".join(cells) for cells in printed] == PAPER.strip().splitlines()
