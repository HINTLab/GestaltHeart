r"""Distribution scores of unconditional generation, per structure (Table 5, Supp. C.4).

Per structure, the six descriptors of ``shapes.describe``: the first five are standardized with the mean and
standard deviation of the calibration shapes (validation cases), the empty flag stays 0 or 1.  RBF kernel with
bandwidth^2 the median positive squared distance among the standardized calibration shapes.  Unbiased MMD^2
(negative estimates kept) and pooled leave-one-out 1-NN accuracy of the origin (ties broken at random, seed
``TIE_SEED``) against 1,000 label permutations (seed ``PERMUTATION_SEED``); the macro scores are unweighted means
over the structures.  Reference: the test cases decoded by the same tokenizer.

A structure is scored only on the cases that annotate it.  Structures with the same numbers of generated and
reference shapes share one permutation matrix.  The 16 structures that only HD50 annotates (five test cases) are
scored by the anatomical rules only.

    python -m experiments.generation.fidelity --generated shapes_gen_*.json --reference shapes_test_*.json \
        --calibration shapes_val_*.json --output scores.json
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.distance import cdist, pdist

from gestaltheart.structures import HD50_ONLY_STRUCTURE_IDS, IMAGING_STRUCTURE_IDS

PERMUTATIONS = 1000
PERMUTATION_SEED = 20260927
TIE_SEED = 8712


def distribution(x: np.ndarray, y: np.ndarray, calibration: np.ndarray, labels: np.ndarray):
    """MMD^2 and 1-NN accuracy of generated ``x`` against reference ``y``, with their permutation nulls.

    ``labels`` ``[P, m + n]``: permuted origins, 1 = generated.  Returns ``(result, mmd null, 1-NN null)``.
    """
    mean = calibration[:, :5].mean(0)
    scale = np.maximum(calibration[:, :5].std(0), 1e-6)

    def standardize(a):
        return np.column_stack(((a[:, :5] - mean) / scale, a[:, 5]))

    cx, a, b = standardize(calibration), standardize(x), standardize(y)
    distances = pdist(cx, "sqeuclidean")
    positive = distances[distances > 0]
    bandwidth = max(float(np.median(positive)) if len(positive) else 1.0, 1e-6)
    pooled = np.concatenate((a, b))
    squared = cdist(pooled, pooled, "sqeuclidean")
    kernel = np.exp(-squared / (2 * bandwidth))
    m, n = len(a), len(b)
    observed = np.r_[np.ones(m), np.zeros(n)]
    origins = np.vstack((observed, labels)).astype(np.float64)
    one = origins @ kernel
    yy = (one * origins).sum(1)
    row = one.sum(1)
    xx = kernel.sum() - 2 * row + yy
    cross = row - yy
    mmd = (yy - m) / (m * (m - 1)) + (xx - n) / (n * (n - 1)) - 2 * cross / (m * n)
    np.fill_diagonal(squared, np.inf)
    rng = np.random.default_rng(TIE_SEED)  # ties of the distances are broken without looking at the origins
    nearest = np.array([rng.choice(np.flatnonzero(np.isclose(r, r.min(), rtol=0, atol=1e-12))) for r in squared])
    accuracy = (origins[:, nearest] == origins).mean(1)
    null0 = (m * (m - 1) + n * (n - 1)) / ((m + n) * (m + n - 1))

    def p_value(null, statistic, two_sided=False):
        if two_sided:
            exceed = np.abs(null - null0) >= abs(statistic - null0) - 1e-12
        else:
            exceed = null >= statistic - 1e-12
        return float((exceed.sum() + 1) / (len(null) + 1))

    result = dict(
        generated_samples=m,
        reference_samples=n,
        calibration_samples=len(cx),
        kernel_bandwidth_squared=bandwidth,
        feature_mean=mean.tolist(),
        feature_std=scale.tolist(),
        mmd2=float(mmd[0]),
        mmd_null_ci95=np.quantile(mmd[1:], [0.025, 0.975]).tolist(),
        mmd_permutation_p_upper=p_value(mmd[1:], mmd[0]),
        one_nn=float(accuracy[0]),
        one_nn_null_expectation=null0,
        one_nn_null_ci95=np.quantile(accuracy[1:], [0.025, 0.975]).tolist(),
        one_nn_permutation_p_two_sided=p_value(accuracy[1:], accuracy[0], True),
        one_nn_generated=float((observed[nearest[:m]] == 1).mean()),
        one_nn_reference=float((observed[nearest[m:]] == 0).mean()),
    )
    return result, mmd[1:], accuracy[1:]


def permutation_labels(m: int, n: int, count: int = PERMUTATIONS, seed: int = PERMUTATION_SEED) -> np.ndarray:
    """``[count, m + n]`` permuted origins of m generated and n reference shapes, 1 = generated."""
    rng = np.random.default_rng(int(seed))
    return np.array([rng.permutation(np.r_[np.ones(m), np.zeros(n)]) for _ in range(int(count))])


def _features(rows: Sequence[dict], slot: int) -> np.ndarray:
    return np.array([r["classes"][str(slot)]["features"] for r in rows if str(slot) in r["classes"]], dtype=np.float64)


def score_structures(
    generated: Sequence[dict],
    reference: Sequence[dict],
    calibration: Sequence[dict],
    slots: Sequence[int],
    *,
    permutations: int = PERMUTATIONS,
    seed: int = PERMUTATION_SEED,
) -> dict[str, Any]:
    """The scores of every structure and their means over the scored structures, with the permutation nulls."""
    per_class: dict[str, Any] = {}
    nulls_mmd, nulls_nn, null0s = [], [], []
    matrices: dict[tuple[int, int], np.ndarray] = {}
    for slot in slots:
        x, y, c = _features(generated, slot), _features(reference, slot), _features(calibration, slot)
        if len(x) < 2 or len(y) < 2 or len(c) < 2:
            per_class[str(slot)] = dict(
                skipped="fewer than 2 generated / reference / calibration shapes",
                generated_samples=len(x),
                reference_samples=len(y),
                calibration_samples=len(c),
            )
            continue
        key = (len(x), len(y))
        if key not in matrices:
            matrices[key] = permutation_labels(*key, count=permutations, seed=seed)
        scored, mmd_null, nn_null = distribution(x, y, c, matrices[key])
        per_class[str(slot)] = scored
        nulls_mmd.append(mmd_null)
        nulls_nn.append(nn_null)
        null0s.append(scored["one_nn_null_expectation"])
    scored = {k: v for k, v in per_class.items() if "skipped" not in v}
    if not scored:
        return dict(per_class=per_class, scored_classes=[])
    mmd = float(np.mean([r["mmd2"] for r in scored.values()]))
    accuracy = float(np.mean([r["one_nn"] for r in scored.values()]))
    mmd_null, nn_null, null0 = np.mean(nulls_mmd, axis=0), np.mean(nulls_nn, axis=0), float(np.mean(null0s))
    return dict(
        per_class=per_class,
        scored_classes=[int(k) for k in scored],
        mmd2_macro=mmd,
        one_nn_macro=accuracy,
        one_nn_null_expectation=null0,
        mmd_null_ci95=np.quantile(mmd_null, [0.025, 0.975]).tolist(),
        one_nn_null_ci95=np.quantile(nn_null, [0.025, 0.975]).tolist(),
        mmd_permutation_p_upper=float((np.sum(mmd_null >= mmd - 1e-12) + 1) / (len(mmd_null) + 1)),
        one_nn_permutation_p_two_sided=float(
            (np.sum(np.abs(nn_null - null0) >= abs(accuracy - null0) - 1e-12) + 1) / (len(nn_null) + 1)
        ),
        permutation_sharing="classes with the same (n_generated, n_reference) share one label matrix (seed "
        f"{seed}); the macro null is the index-wise mean of the per-class nulls",
    )


def shape_summary(rows: Sequence[dict], slots: Sequence[int]) -> dict[str, Any]:
    """Per structure: shapes, empty ones, mean share of the largest piece, mean pieces of 10 voxels, border touches."""
    out = {}
    for slot in slots:
        records = [r["classes"][str(slot)] for r in rows if str(slot) in r["classes"]]
        lcc = [x["lcc"] for x in records if x["lcc"] is not None]
        out[str(slot)] = dict(
            shapes=len(records),
            empty_count=sum(x["empty"] for x in records),
            lcc=float(np.mean(lcc)) if lcc else None,
            lcc_valid=len(lcc),
            ncc10=float(np.mean([x["ncc10"] for x in records])) if records else None,
            touching_count=sum(x["touches_boundary"] for x in records),
        )
    return out


def read_rows(paths: Sequence[Path]) -> list[dict]:
    rows = [row for path in paths for row in json.loads(Path(path).read_text())["rows"]]
    if len({r["id"] for r in rows}) != len(rows):
        raise SystemExit("the same shape appears in two files")
    return rows


def summarize(generated, reference, calibration, slots, *, permutations=PERMUTATIONS, seed=PERMUTATION_SEED):
    if set(slots) & set(HD50_ONLY_STRUCTURE_IDS):
        raise SystemExit("the structures of HD50 have five test cases: they are scored by the anatomical rules only")
    result = score_structures(generated, reference, calibration, slots, permutations=permutations, seed=seed)
    result.update(
        n_generated=len(generated),
        n_reference_cases=len(reference),
        n_calibration_cases=len(calibration),
        permutations=int(permutations),
        permutation_seed=int(seed),
        structure=dict(generated=shape_summary(generated, slots), reference=shape_summary(reference, slots)),
    )
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--generated", nargs="+", required=True, type=Path, help="shapes of the samples")
    parser.add_argument("--reference", nargs="+", required=True, type=Path, help="shapes of the test cases")
    parser.add_argument("--calibration", nargs="+", required=True, type=Path, help="shapes of the validation cases")
    parser.add_argument("--slots", type=int, nargs="+", default=list(IMAGING_STRUCTURE_IDS))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    result = summarize(read_rows(args.generated), read_rows(args.reference), read_rows(args.calibration), args.slots)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(f"MMD^2 {result.get('mmd2_macro')}  1-NN {result.get('one_nn_macro')}")


if __name__ == "__main__":
    main()
