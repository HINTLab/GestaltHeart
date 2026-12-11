"""PPCA-EM: probabilistic PCA of the concatenated slot latents of a case, fitted with whole slots missing.

A case is one vector: the latents of the modeled slots, flattened and concatenated in slot order (``width``
coordinates per slot).  The model is x = mean + W z + eps, z ~ N(0, I_rank), eps ~ N(0, sigma2 I) (Tipping and
Bishop 1999).  With T EM iterations (Ilin and Raiko 2010) the E-step uses only the slots that a case carries and the
M-step never forms a d x d covariance.  T = 0 is the start of EM: every missing slot filled with its mean over the
cases that carry it, and PCA of the filled vectors through their n x n Gram matrix.  The completion of a case is the
conditional mean of the target slots given exactly the condition slots, with the fitted residual variance scaled by
``sigma_scale``.

    model = fit(samples, cases, slots, rank=384, iterations=T, sigma_scale=256.0)
    completed = predict(model, conditions, targets)

``samples[case][slot]`` is the latent of a slot that the case carries, of one shape for every slot.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

ALGORITHM = "historical_em_v3_alternating"  # the name of the fit in the manifests
NLL_TOLERANCE = 1e-6
PARAMETER_TOLERANCE = 1e-5
FLOOR = 1e-12

Samples = Mapping[str, Mapping[int, np.ndarray]]
Table = dict[int, dict[str, np.ndarray]]  # slot -> case -> flat float32 latent


@dataclass
class PPCAModel:
    """A fitted model.  ``U`` and ``variances`` are the form z ~ N(0, diag(variances)) of the same model: U
    diag(sqrt(variances)) equals W up to a rotation of z."""

    slots: tuple[int, ...]
    shape: tuple[int, ...]
    mean: np.ndarray
    W: np.ndarray
    U: np.ndarray
    variances: np.ndarray
    sigma2: float  # residual variance of the conditional mean: sigma2_ml x sigma_scale
    sigma2_ml: float  # maximum-likelihood residual variance
    history: list[dict] = field(default_factory=list)  # one record per EM iteration; the last says why EM stopped
    stopped: str | None = None  # "initialization_only" for T = 0
    fit_cases: list[str] = field(default_factory=list)
    ridge_frac: float = 0.0
    algorithm: str = ALGORITHM


def _require(test: bool, message: str) -> None:
    if not test:
        raise ValueError(message)


# ------------------------------------------------------------------------------------------- PCA through the Gram
def gram_eigh(centered: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eigenvalues (descending, clipped at 0) and eigenvectors of X X^T for centered rows X, and X in float32."""
    x = np.asarray(centered, dtype=np.float32)
    gram = np.asarray(x @ x.T, dtype=np.float64)
    values, vectors = np.linalg.eigh(gram)
    order = np.argsort(values)[::-1]
    return np.maximum(values[order], 0.0), vectors[:, order], x


def components(x: np.ndarray, values: np.ndarray, vectors: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    """U ``(d, rank)`` with near-orthonormal columns, and the sample-covariance eigenvalues ``(rank,)``."""
    scale = np.sqrt(np.maximum(values[:rank], 1e-12))
    u = (x.T.astype(np.float64) @ vectors[:, :rank]) / scale
    return u, values[:rank] / max(int(x.shape[0]) - 1, 1)


def residual_variance(values: np.ndarray, rank: int, n: int, d: int) -> float:
    """Mean of the discarded covariance eigenvalues: values[rank:] / (n - 1) spread over d - rank dimensions."""
    leftover = float(values[rank:].sum()) if rank < values.size else 0.0
    return max(leftover / max(float((n - 1) * (d - rank)), 1.0), FLOOR)


# --------------------------------------------------------------------------------------------- conditional mean
def posterior_z(
    observed_centered: np.ndarray, u_observed: np.ndarray, variances: np.ndarray, sigma2: float, ridge_frac: float
) -> np.ndarray:
    """Posterior mean of z: (Uo^T Uo / sigma2 + diag(1 / lam))^-1 Uo^T yo / sigma2, with lam = variances + ridge_frac
    x mean(variances), floored at 1e-12 x max(variances)."""
    variances = np.asarray(variances, dtype=np.float64)
    floor = 1e-12 * max(float(variances.max()), 1e-12)
    ridged = np.maximum(variances + float(ridge_frac) * float(variances.mean()), floor)
    sig2 = max(float(sigma2), FLOOR)
    system = u_observed.T @ u_observed / sig2 + np.diag(1.0 / ridged)
    return np.linalg.solve(system, (u_observed.T @ observed_centered) / sig2)


def complete_vector(
    x: np.ndarray,
    observed: np.ndarray,
    mean: np.ndarray,
    u: np.ndarray,
    variances: np.ndarray,
    sigma2: float,
    ridge_frac: float = 0.0,
) -> np.ndarray:
    """The conditional mean of the full vector given its observed coordinates, which are copied back unchanged."""
    observed = np.asarray(observed, dtype=bool)
    mean = np.asarray(mean, dtype=np.float64)
    if int(observed.sum()) < 1:
        return mean.copy()
    x = np.asarray(x, dtype=np.float64)
    u = np.asarray(u, dtype=np.float64)
    z = posterior_z(x[observed] - mean[observed], u[observed], variances, sigma2, ridge_frac)
    completed = mean + u @ z
    completed[observed] = x[observed]
    return completed


# ------------------------------------------------------------------------------------------------ T = 0 and EM
def _slot_means(cases: Sequence[str], table: Table, slots: Sequence[int], width: int) -> np.ndarray:
    """``(K, width)`` float64: the mean of each slot over the cases that carry it."""
    means = np.zeros((len(slots), width), dtype=np.float64)
    for k, slot in enumerate(slots):
        carried = [table[slot][c] for c in cases if c in table.get(slot, {})]
        if carried:
            means[k] = np.mean(np.stack(carried, axis=0), axis=0)
    return means


def _filled_case(case: str, table: Table, slots: Sequence[int], width: int, means: np.ndarray):
    """``(K, width)`` float64 latents of a case with its missing slots filled by their means, and the carried slots."""
    vector = means.copy()
    present = np.zeros(len(slots), dtype=bool)
    for k, slot in enumerate(slots):
        latent = table.get(int(slot), {}).get(case)
        if latent is not None:
            present[k] = True
            vector[k] = np.asarray(latent, dtype=np.float64).reshape(width)
    return vector, present


def _mean_filled_pca(cases: Sequence[str], table: Table, slots: Sequence[int], width: int, rank: int) -> dict:
    """The T = 0 model: PCA of the vectors with the missing slots filled by their means."""
    means = _slot_means(cases, table, slots, width)
    n, d = len(cases), len(slots) * width
    x = np.empty((n, d), dtype=np.float32)
    present = np.zeros((n, len(slots)), dtype=bool)
    for i, case in enumerate(cases):
        vector, present[i] = _filled_case(case, table, slots, width, means)
        x[i] = vector.reshape(-1).astype(np.float32)
    mean = means.reshape(-1)
    values, vectors, x32 = gram_eigh(x - mean.astype(np.float32))
    u, variances = components(x32, values, vectors, rank)
    w = u * np.sqrt(np.maximum(np.asarray(variances, dtype=np.float64), 1e-12))
    return {
        "mean": mean.astype(np.float64),
        "W": np.asarray(w, dtype=np.float64),
        "sigma2": float(residual_variance(values, rank, n, d)),
        "present": present,
    }


class _EM:
    """The state of PPCA-EM with whole slots missing."""

    def __init__(self, cases: Sequence[str], table: Table, slots: Sequence[int], width: int, rank: int) -> None:
        self.cases, self.table, self.slots, self.width, self.rank = list(cases), table, tuple(slots), width, rank
        start = _mean_filled_pca(cases, table, slots, width, rank)
        self.present = start["present"]
        self.mean = start["mean"]
        self.W = start["W"]
        self.sigma2 = max(float(start["sigma2"]), FLOOR)
        # the carried latents of each case, as (slot index, float64 vector)
        self.observed = [
            [(k, np.asarray(table[self.slots[k]][case], dtype=np.float64).reshape(width))
             for k in range(len(self.slots)) if bool(self.present[i, k])]
            for i, case in enumerate(self.cases)
        ]  # fmt: skip
        self.n_observed = sum(len(row) for row in self.observed) * width

    def block(self, k: int) -> slice:
        return slice(k * self.width, (k + 1) * self.width)

    def e_step(self, w_blocks: list[np.ndarray], mean_blocks: np.ndarray):
        """Posterior moments E[z] ``(n, rank)`` and E[z z^T] of every case, and the negative log-likelihood."""
        m = self.rank
        sig2 = max(float(self.sigma2), FLOOR)
        grams = [block.T @ block for block in w_blocks]
        ez = np.zeros((len(self.cases), m), dtype=np.float64)
        ezz = []
        nll = 0.0
        for i, row in enumerate(self.observed):
            precision = np.eye(m, dtype=np.float64)
            rhs = np.zeros(m, dtype=np.float64)
            squared = 0.0
            for k, vector in row:
                centered = vector - mean_blocks[k]
                precision += grams[k] / sig2
                rhs += (w_blocks[k].T @ centered) / sig2
                squared += float(centered @ centered)
            covariance = np.linalg.inv(precision)
            mean_z = covariance @ rhs
            ez[i] = mean_z
            ezz.append(covariance + np.outer(mean_z, mean_z))
            d_observed = len(row) * self.width
            sign, logdet = np.linalg.slogdet(precision)
            logdet_c = d_observed * math.log(sig2) + (logdet if sign > 0 else 0.0)
            nll += 0.5 * (d_observed * math.log(2.0 * math.pi) + logdet_c + (squared / sig2 - float(rhs @ mean_z)))
        return ez, ezz, nll

    def m_step(self, w_blocks: list[np.ndarray], ez: np.ndarray, ezz: list[np.ndarray]):
        """New W, slot means and residual variance (mean first, from the current W, as in factor analysis)."""
        m = self.rank
        new_w = np.zeros_like(self.W)
        new_means = np.zeros((len(self.slots), self.width), dtype=np.float64)
        residual = 0.0
        for k, slot in enumerate(self.slots):
            carriers = [i for i in range(len(self.cases)) if bool(self.present[i, k])]
            latents = np.stack(
                [np.asarray(self.table[slot][self.cases[i]], dtype=np.float64).reshape(self.width) for i in carriers],
                axis=0,
            )
            ez_k = ez[carriers]
            szz = np.zeros((m, m), dtype=np.float64)
            for i in carriers:
                szz += ezz[i]
            new_means[k] = (latents - ez_k @ w_blocks[k].T).mean(axis=0)
            centered = latents - new_means[k]
            sxz = centered.T @ ez_k  # exact: the latents of the carriers are observed
            new_w[self.block(k)] = np.linalg.solve(szz + 1e-8 * np.eye(m), sxz.T).T
            w_k = new_w[self.block(k)]
            # E||x - mean - W z||^2 over the carriers = ||Xc||^2 - 2 sum Xc . (W E[z]) + trace(W^T W Szz)
            residual += float((centered**2).sum())
            residual -= 2.0 * float(np.sum(centered * (ez_k @ w_k.T)))
            residual += float(np.trace(w_k.T @ w_k @ szz))
        return new_w, new_means, max(residual / float(self.n_observed), FLOOR)

    def run(self, iterations: int) -> list[dict]:
        """EM iterations until ``iterations``, or from the second on until the relative change of the negative
        log-likelihood is below ``NLL_TOLERANCE`` or that of the parameters below ``PARAMETER_TOLERANCE``."""
        history: list[dict] = []
        previous_nll = None
        mean_blocks = self.mean.reshape(len(self.slots), self.width)
        w_blocks = [self.W[self.block(k)] for k in range(len(self.slots))]
        for iteration in range(int(iterations)):
            ez, ezz, nll = self.e_step(w_blocks, mean_blocks)
            new_w, new_means, new_sigma2 = self.m_step(w_blocks, ez, ezz)
            new_mean = new_means.reshape(-1)
            change_w = float(np.linalg.norm(new_w - self.W) / max(float(np.linalg.norm(self.W)), 1e-12))
            change_mean = float(np.linalg.norm(new_mean - self.mean) / max(float(np.linalg.norm(self.mean)), 1e-12))
            change_sigma2 = abs(new_sigma2 - self.sigma2) / max(abs(self.sigma2), 1e-12)
            change = float(max(change_w, change_mean, change_sigma2))
            self.sigma2, mean_blocks, self.mean, self.W = new_sigma2, new_means, new_mean, new_w
            w_blocks = [self.W[self.block(k)] for k in range(len(self.slots))]
            record = {"iter": iteration + 1, "nll": float(nll), "sigma2": float(self.sigma2), "param_rel": change}
            history.append(record)
            if previous_nll is not None:
                relative = abs(previous_nll - nll) / max(abs(previous_nll), 1.0)
                record["rel_nll"] = float(relative)
                if relative < NLL_TOLERANCE or change < PARAMETER_TOLERANCE:
                    record["stopped"] = "nll_tol" if relative < NLL_TOLERANCE else "param_tol"
                    return history
            previous_nll = nll
        history[-1]["stopped"] = "max_iters"
        return history


# ------------------------------------------------------------------------------------------------ fit and predict
def _check_samples(samples: Samples, cases: list[str], slots: tuple[int, ...], rank: int) -> tuple[int, ...]:
    """Validate a fit request; returns the shape of a latent."""
    _require(bool(cases) and len(cases) == len(set(cases)), "invalid fit request")
    _require(set(cases) <= set(samples), "missing TRAIN case")
    carriers = {s: [np.asarray(samples[c][s]) for c in cases if s in samples[c]] for s in slots}
    _require(all(carriers.values()), "inner fit missing class carriers")
    shape = carriers[slots[0]][0].shape
    _require(all(a.shape == shape and np.isfinite(a).all() for v in carriers.values() for a in v), "invalid fit block")
    width = int(np.prod(shape))
    _require(type(rank) is int and 0 < rank < min(len(cases), len(slots) * width), "rank infeasible")
    _require(all(set(samples[c]) & set(slots) for c in cases), "no modeled observed block")
    return shape


def fit(
    samples: Samples,
    cases: Sequence[str],
    slots: Sequence[int],
    *,
    rank: int,
    iterations: int,
    sigma_scale: float,
    ridge_frac: float = 0.0,
) -> PPCAModel:
    """Fit PPCA with ``iterations`` EM iterations (T) on the latents of ``cases``; ``slots`` are modeled in sorted
    order.  The residual variance of the conditional mean is the maximum-likelihood one times ``sigma_scale``."""
    slots, cases = tuple(sorted(slots)), list(cases)
    shape = _check_samples(samples, cases, slots, rank)
    _require(type(iterations) is int and iterations >= 0, "invalid EM T")
    _require(np.isfinite(ridge_frac) and ridge_frac >= 0, "invalid ridge")
    _require(np.isfinite(sigma_scale) and sigma_scale > 0, "invalid sigma scale")
    width = int(np.prod(shape))
    # the fit works on float32 copies of the latents
    table = {s: {c: np.asarray(samples[c][s], np.float32).ravel() for c in cases if s in samples[c]} for s in slots}
    em = _EM(cases, table, slots, width, rank)
    history = em.run(iterations) if iterations > 0 else []
    u, singular, _ = np.linalg.svd(em.W, full_matrices=False)
    model = PPCAModel(
        slots=slots,
        shape=tuple(shape),
        mean=em.mean,
        W=em.W,
        U=u[:, :rank],
        variances=singular[:rank] ** 2,
        sigma2=float(em.sigma2) * sigma_scale,
        sigma2_ml=float(em.sigma2),
        history=history,
        stopped=None if iterations > 0 else "initialization_only",
        fit_cases=cases,
        ridge_frac=float(ridge_frac),
    )
    finite = all(np.isfinite(a).all() for a in (model.mean, model.U, model.variances)) and np.isfinite(model.sigma2)
    _require(finite, "nonfinite fitted model")
    return model


def predict(model: PPCAModel, conditions: Mapping[int, np.ndarray], targets: Sequence[int]) -> dict[int, np.ndarray]:
    """The conditional mean of the target slots given exactly the condition slots, float64, in the latent shape."""
    _require(not set(conditions) & set(targets), "exact C only")
    _require(set(conditions) | set(targets) <= set(model.slots), "unknown target")
    width = int(np.prod(model.shape))
    x = np.zeros(len(model.slots) * width)
    observed = np.zeros(len(x), bool)
    for k, slot in enumerate(model.slots):
        if slot in conditions:
            latent = np.asarray(conditions[slot])
            _require(latent.shape == tuple(model.shape) and np.isfinite(latent).all(), "invalid C")
            x[k * width : (k + 1) * width] = latent.ravel()
            observed[k * width : (k + 1) * width] = True
    completed = complete_vector(x, observed, model.mean, model.U, model.variances, model.sigma2, model.ridge_frac)
    return {
        slot: completed[k * width : (k + 1) * width].reshape(model.shape)
        for k, slot in enumerate(model.slots)
        if slot in targets
    }


# --------------------------------------------------------------------------------------------------------- latents
def read_manifest_shape(root: Path, slots: Sequence[int]) -> tuple[int, int]:
    """The (tokens, channels) shape of the latents; the latents must hold exactly ``slots``, derived parents too."""
    manifest: dict[str, Any] = json.loads((Path(root) / "manifest.json").read_text())
    if tuple(manifest["class_ids"]) != tuple(slots) or manifest.get("exclude_source_class_ids"):
        raise SystemExit("needs the 31-slot latent cache with derived parents")
    return int(manifest["tokens_per_part"]), int(manifest["channels"])
