"""ILRED-BASIC incremental eigendecomposition for symmetric matrices."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ilred_common import (
    build_y1,
    build_y2,
    compute_residual,
    eigendecompose_small,
    validate_update_inputs,
)


def initialize_basic(A: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Initialize ILRED-BASIC from the leading ``k`` eigenpairs of ``A``."""
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError("A must be a non-empty square matrix")
    if not np.all(np.isfinite(A)):
        raise ValueError("A must contain only finite values")
    if not np.allclose(A, A.T, rtol=1e-10, atol=1e-12):
        raise ValueError("A must be symmetric")
    if not 1 <= k <= A.shape[0]:
        raise ValueError("k must satisfy 1 <= k <= A.shape[0]")
    values, vectors = eigendecompose_small(A)
    return vectors[:, :k], np.diag(values[:k])


def ilred_basic(
    Q: np.ndarray,
    S: np.ndarray,
    a: np.ndarray,
    d: float,
    eps: float = 1e-8,
    eps_lambda: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Append one row/column and update a truncated symmetric eigendecomposition.

    The represented matrix is ``Q @ S @ Q.T``. The updated matrix appends
    ``a`` as its final column and row and ``d`` as its bottom-right entry.
    Eigenpairs are retained in descending algebraic order. The truncation
    rule follows the paper's positive-semidefinite input assumption.
    """
    Q, S, a, d, eps, eps_lambda = validate_update_inputs(
        Q, S, a, d, eps, eps_lambda
    )
    rank = Q.shape[1]

    residual, residual_norm = compute_residual(Q, a)

    if residual_norm <= eps:
        reduced = build_y1(Q, S, a, d)
        values, vectors = eigendecompose_small(reduced)
        new_rank = rank if values[rank] < eps_lambda else rank + 1
        updated_Q = np.vstack(
            [
                Q @ vectors[:rank, :new_rank],
                vectors[rank, :new_rank][None, :],
            ]
        )
        return updated_Q, np.diag(values[:new_rank])

    residual /= residual_norm
    reduced = build_y2(Q, S, a, d, residual, residual_norm)
    values, vectors = eigendecompose_small(reduced)
    new_rank = rank if values[rank] < eps_lambda else rank + 1
    basis = np.column_stack((Q, residual))
    updated_Q = np.vstack(
        [
            basis @ vectors[: rank + 1, :new_rank],
            vectors[rank + 1, :new_rank][None, :],
        ]
    )
    return updated_Q, np.diag(values[:new_rank])


def run_basic(
    initial_state: tuple[np.ndarray, np.ndarray],
    additions: Iterable[tuple[np.ndarray, float]],
    eps: float = 1e-8,
    eps_lambda: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply BASIC to an iterable of ``(alpha, d)`` vertex additions."""
    Q, S = initial_state
    Q, S = np.asarray(Q, dtype=np.float64), np.asarray(S, dtype=np.float64)
    for alpha, d in additions:
        Q, S = ilred_basic(Q, S, alpha, d, eps, eps_lambda)
    return Q, S
