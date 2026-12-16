"""Shared mathematical operations for the incremental eigendecomposition updates."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def eigendecompose_small(matrix: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Return a symmetric eigendecomposition ordered by descending eigenvalue.

    The ILRED truncation rule is stated for positive-semidefinite matrices.
    Algebraic ordering preserves that rule rather than extending it to a
    largest-absolute-eigenvalue rule for indefinite inputs.
    """
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("matrix must contain only finite values")
    if not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
        raise ValueError("matrix must be symmetric")
    values, vectors = np.linalg.eigh(matrix)
    order = np.argsort(values, kind="stable")[::-1]
    return (
        np.asarray(values[order], dtype=np.float64),
        np.asarray(vectors[:, order], dtype=np.float64),
    )


def validate_state(
    Q: FloatArray,
    S: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Validate an orthonormal eigenbasis and its symmetric projection."""
    Q = np.asarray(Q, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64)
    if Q.ndim != 2 or Q.shape[0] == 0 or Q.shape[1] == 0:
        raise ValueError("Q must be a non-empty 2-D matrix")
    rank = Q.shape[1]
    if S.shape != (rank, rank):
        raise ValueError("S must be square and match Q's column count")
    if not np.all(np.isfinite(Q)) or not np.all(np.isfinite(S)):
        raise ValueError("Q and S must contain only finite values")
    if not np.allclose(S, S.T, rtol=1e-10, atol=1e-12):
        raise ValueError("S must be symmetric")
    if not np.allclose(
        Q.T @ Q,
        np.eye(rank),
        rtol=1e-8,
        atol=1e-10,
    ):
        raise ValueError("columns of Q must be orthonormal")
    return Q, S


def compute_residual(
    Q: FloatArray,
    alpha: FloatArray,
) -> tuple[FloatArray, float]:
    """Compute ``alpha - Q Q.T alpha`` and its Euclidean norm."""
    Q = np.asarray(Q, dtype=np.float64)
    alpha = np.asarray(alpha, dtype=np.float64)
    if Q.ndim != 2 or Q.shape[0] == 0 or Q.shape[1] == 0:
        raise ValueError("Q must be a non-empty 2-D matrix")
    if not np.all(np.isfinite(Q)):
        raise ValueError("Q must contain only finite values")
    if not np.allclose(Q.T @ Q, np.eye(Q.shape[1]), rtol=1e-8, atol=1e-10):
        raise ValueError("columns of Q must be orthonormal")
    if alpha.ndim == 2 and 1 in alpha.shape:
        alpha = alpha.reshape(-1)
    if alpha.ndim != 1 or alpha.size != Q.shape[0]:
        raise ValueError("alpha must contain one entry for each row of Q")
    if not np.all(np.isfinite(alpha)):
        raise ValueError("alpha must contain only finite values")
    residual = alpha - Q @ (Q.T @ alpha)
    return residual, float(np.linalg.norm(residual))


def build_y1(
    Q: FloatArray,
    S: FloatArray,
    alpha: FloatArray,
    d: float,
) -> FloatArray:
    """Construct the small-residual projected matrix ``Y1``."""
    Q, S = validate_state(Q, S)
    alpha = np.asarray(alpha, dtype=np.float64).reshape(-1)
    if alpha.size != Q.shape[0] or not np.all(np.isfinite(alpha)):
        raise ValueError("alpha must be finite and match Q's row count")
    d = float(d)
    if not np.isfinite(d):
        raise ValueError("d must be finite")
    projected = Q.T @ alpha
    return np.block(
        [
            [S, projected[:, None]],
            [projected[None, :], np.array([[d]], dtype=np.float64)],
        ]
    )


def build_y2(
    Q: FloatArray,
    S: FloatArray,
    alpha: FloatArray,
    d: float,
    residual: FloatArray,
    residual_norm: float,
) -> FloatArray:
    """Construct the large-residual projected matrix ``Y2``."""
    Q, S = validate_state(Q, S)
    alpha = np.asarray(alpha, dtype=np.float64).reshape(-1)
    residual = np.asarray(residual, dtype=np.float64).reshape(-1)
    if alpha.size != Q.shape[0] or residual.size != Q.shape[0]:
        raise ValueError("alpha and residual must match Q's row count")
    if not np.all(np.isfinite(alpha)) or not np.all(np.isfinite(residual)):
        raise ValueError("alpha and residual must contain only finite values")
    d = float(d)
    residual_norm = float(residual_norm)
    if not np.isfinite(d) or not np.isfinite(residual_norm) or residual_norm < 0:
        raise ValueError("d and residual_norm must be finite; residual_norm >= 0")
    rank = Q.shape[1]
    projected = Q.T @ alpha
    return np.block(
        [
            [S, np.zeros((rank, 1)), projected[:, None]],
            [
                np.zeros((1, rank)),
                np.zeros((1, 1)),
                np.array([[residual_norm]]),
            ],
            [projected[None, :], np.array([[residual_norm]]), np.array([[d]])],
        ]
    )


def validate_update_inputs(
    Q: FloatArray,
    S: FloatArray,
    alpha: FloatArray,
    d: float,
    eps: float,
    eps_lambda: float | None,
) -> tuple[FloatArray, FloatArray, FloatArray, float, float, float]:
    """Validate update arguments and normalize threshold defaults."""
    Q, S = validate_state(Q, S)
    alpha = np.asarray(alpha, dtype=np.float64)
    if alpha.ndim == 2 and 1 in alpha.shape:
        alpha = alpha.reshape(-1)
    if alpha.ndim != 1 or alpha.size != Q.shape[0]:
        raise ValueError("alpha must contain one entry for each row of Q")
    if not np.all(np.isfinite(alpha)):
        raise ValueError("alpha must contain only finite values")
    d = float(d)
    eps = float(eps)
    eps_lambda = eps if eps_lambda is None else float(eps_lambda)
    if not np.isfinite(d):
        raise ValueError("d must be finite")
    if not np.isfinite(eps) or eps < 0.0:
        raise ValueError("eps must be finite and nonnegative")
    if not np.isfinite(eps_lambda) or eps_lambda < 0.0:
        raise ValueError("eps_lambda must be finite and nonnegative")
    return Q, S, alpha, d, eps, eps_lambda


def updated_inverse_from_orthogonal_block(
    W: FloatArray,
    w: FloatArray,
) -> FloatArray:
    """Update W's inverse using the orthogonality of [W; w]."""
    denominator = 1.0 - float(np.sum(w * w))
    if denominator > np.sqrt(np.finfo(np.float64).eps):
        return W.T + (w.T @ (w @ W.T)) / denominator
    return np.linalg.pinv(W)
