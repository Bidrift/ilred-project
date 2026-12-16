"""ILRED-FAST factorized incremental eigendecomposition."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from ilred_common import (
    build_y1,
    build_y2,
    compute_residual,
    eigendecompose_small,
    updated_inverse_from_orthogonal_block,
    validate_update_inputs,
    validate_state,
)


def initialize_fast(
    Q: np.ndarray,
    S: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Initialize the factorized FAST state from a BASIC ``(Q, S)`` state."""
    Q, S = validate_state(Q, S)
    identity = np.eye(Q.shape[1], dtype=np.float64)
    return Q.copy(), S.copy(), identity, identity.copy()


def reconstruct_q(Q_tilde: np.ndarray, Q_hat: np.ndarray) -> np.ndarray:
    """Reconstruct the current eigenvectors from their FAST factors."""
    Q_tilde = np.asarray(Q_tilde, dtype=np.float64)
    Q_hat = np.asarray(Q_hat, dtype=np.float64)
    if Q_tilde.ndim != 2 or Q_hat.shape != (
        Q_tilde.shape[1],
        Q_tilde.shape[1],
    ):
        raise ValueError("Q_hat must be square and match Q_tilde's columns")
    return Q_tilde @ Q_hat


def ilred_fast(
    Q_tilde: np.ndarray,
    S: np.ndarray,
    Q_hat: np.ndarray,
    Q_hat_plus: np.ndarray,
    a: np.ndarray,
    d: float,
    eps: float = 1e-8,
    eps_lambda: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Append one row/column using ILRED-FAST's factorized eigenvector state.

    ``Q_tilde @ Q_hat`` is the current orthonormal eigenvector matrix, and
    ``Q_hat_plus`` is the pseudoinverse of ``Q_hat``. ``eps`` controls residual
    inclusion and ``eps_lambda`` controls eigenvalue truncation. The result
    preserves this factorization, increasing the represented rank by at most one.
    """
    Q_tilde = np.asarray(Q_tilde, dtype=np.float64)
    Q_hat = np.asarray(Q_hat, dtype=np.float64)
    Q_hat_plus = np.asarray(Q_hat_plus, dtype=np.float64)
    if Q_tilde.ndim != 2 or Q_tilde.shape[0] == 0 or Q_tilde.shape[1] == 0:
        raise ValueError("Q_tilde must be a non-empty 2-D matrix")
    rank = Q_tilde.shape[1]
    if Q_hat.shape != (rank, rank) or Q_hat_plus.shape != (rank, rank):
        raise ValueError("Q_hat and Q_hat_plus must match Q_tilde's column count")
    if not all(
        np.all(np.isfinite(matrix))
        for matrix in (Q_tilde, Q_hat, Q_hat_plus)
    ):
        raise ValueError("factorized basis matrices must contain only finite values")

    Q = Q_tilde @ Q_hat
    Q, S, a, d, eps, eps_lambda = validate_update_inputs(
        Q, S, a, d, eps, eps_lambda
    )

    residual, residual_norm = compute_residual(Q, a)

    if residual_norm <= eps:
        reduced = build_y1(Q, S, a, d)
        values, vectors = eigendecompose_small(reduced)
        new_rank = rank if values[rank] < eps_lambda else rank + 1

        if new_rank == rank:
            W = vectors[:rank, :rank]
            w = vectors[rank, :rank][None, :]
            updated_Q_hat = Q_hat @ W
            W_plus = updated_inverse_from_orthogonal_block(W, w)
            updated_Q_hat_plus = W_plus @ Q_hat_plus
            updated_Q_tilde = np.vstack(
                (Q_tilde, w @ updated_Q_hat_plus)
            )
        else:
            extended_Q_hat = np.eye(rank + 1, dtype=np.float64)
            extended_Q_hat[:rank, :rank] = Q_hat
            extended_Q_hat_plus = np.eye(rank + 1, dtype=np.float64)
            extended_Q_hat_plus[:rank, :rank] = Q_hat_plus
            updated_Q_hat = extended_Q_hat @ vectors
            updated_Q_hat_plus = vectors.T @ extended_Q_hat_plus
            updated_Q_tilde = np.zeros(
                (Q_tilde.shape[0] + 1, rank + 1),
                dtype=np.float64,
            )
            updated_Q_tilde[:-1, :-1] = Q_tilde
            updated_Q_tilde[-1, -1] = 1.0

        return (
            updated_Q_tilde,
            np.diag(values[:new_rank]),
            updated_Q_hat,
            updated_Q_hat_plus,
        )


    residual /= residual_norm
    reduced = build_y2(Q, S, a, d, residual, residual_norm)
    values, vectors = eigendecompose_small(reduced)
    new_rank = rank if values[rank] < eps_lambda else rank + 1

    if new_rank == rank:
        updated_Q_tilde = np.vstack(
            [
                Q_tilde @ (Q_hat @ vectors[:rank, :rank])
                + np.outer(residual, vectors[rank, :rank]),
                vectors[rank + 1, :rank],
            ]
        )
        updated_Q_hat = np.eye(rank, dtype=np.float64)
        updated_Q_hat_plus = np.eye(rank, dtype=np.float64)
    else:
        W = vectors[: rank + 1, : rank + 1]
        w = vectors[rank + 1, : rank + 1][None, :]
        extended_Q_hat = np.eye(rank + 1, dtype=np.float64)
        extended_Q_hat[:rank, :rank] = Q_hat
        extended_Q_hat_plus = np.eye(rank + 1, dtype=np.float64)
        extended_Q_hat_plus[:rank, :rank] = Q_hat_plus
        W_plus = updated_inverse_from_orthogonal_block(W, w)
        updated_Q_hat = extended_Q_hat @ W
        updated_Q_hat_plus = W_plus @ extended_Q_hat_plus
        updated_Q_tilde = np.vstack(
            [
                np.column_stack((Q_tilde, residual)),
                w @ updated_Q_hat_plus,
            ]
        )

    return (
        updated_Q_tilde,
        np.diag(values[:new_rank]),
        updated_Q_hat,
        updated_Q_hat_plus,
    )


def run_fast(
    initial_state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    additions: Iterable[tuple[np.ndarray, float]],
    eps: float = 1e-8,
    eps_lambda: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Apply FAST to an iterable of ``(alpha, d)`` vertex additions."""
    Q_tilde, S, Q_hat, Q_hat_plus = initial_state
    for alpha, d in additions:
        Q_tilde, S, Q_hat, Q_hat_plus = ilred_fast(
            Q_tilde,
            S,
            Q_hat,
            Q_hat_plus,
            alpha,
            d,
            eps,
            eps_lambda,
        )
    return Q_tilde, S, Q_hat, Q_hat_plus
