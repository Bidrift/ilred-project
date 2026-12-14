"""D5.1 implementation: recover a retained projection after deletion.

The update identity is

    G = U.T @ B @ U
      = Lambda - J - J.T - D.T @ H @ D,
    J = U.T @ C @ D,

where A = [[B, C], [C.T, H]] and Q = [U; D].

`B` is deliberately not an input to :func:`recover_projection`; it is used
only by the validation experiment as a direct reference.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.distance import cdist
from sklearn.datasets import load_digits

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


class DeletionBlocks(NamedTuple):
    """Block matrices and basis partitions after deleting selected vertices."""

    keep_indices: IntArray
    deleted_indices: IntArray
    B: FloatArray
    C: FloatArray
    H: FloatArray
    U: FloatArray
    D: FloatArray


class RitzResult(NamedTuple):
    """Orthonormalized basis and eigendecomposition of its small projection."""

    Z: FloatArray
    T: FloatArray
    projected_matrix: FloatArray
    eigenvalues: FloatArray
    eigenvectors_small: FloatArray
    Q_ritz: FloatArray
    numerical_rank: int


def load_digits_kernel(
    n_samples: int = 240,
    seed: int = 42,
) -> tuple[FloatArray, FloatArray]:
    """Load normalized digits and build the course-guide Gaussian kernel.

    Pixel values are divided by 16. The kernel is

        A[i, j] = exp(-||x_i - x_j||_2^2 / 10).

    A deterministic subset is selected to make the experiment reproducible.
    """

    if n_samples <= 0:
        raise ValueError("n_samples must be positive")

    digits = load_digits()
    all_features = digits.data.astype(np.float64) / 16.0

    if n_samples > all_features.shape[0]:
        raise ValueError(
            f"Requested {n_samples} samples, but the dataset contains "
            f"only {all_features.shape[0]} samples."
        )

    rng = np.random.default_rng(seed)
    selected = rng.choice(
        all_features.shape[0],
        size=n_samples,
        replace=False,
    )
    X = np.asarray(all_features[selected], dtype=np.float64)

    squared_distances = cdist(X, X, metric="sqeuclidean")
    A = np.exp(-squared_distances / 10.0)

    # Remove any insignificant asymmetry caused by floating-point operations.
    A = 0.5 * (A + A.T)
    return X, A


def initialize_basis(
    A: FloatArray,
    r: int = 100,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute an initial rank-r eigenspace and its actual projection.

    Eigenpairs are ordered by decreasing absolute eigenvalue. Lambda is
    explicitly computed as Q.T @ A @ Q, rather than assumed diagonal.

    Returns:
        Q:        (n, r) orthonormal basis.
        Lambda:   (r, r) actual projected matrix Q.T @ A @ Q.
        values:   (r,) selected eigenvalues in the same order as Q's columns.
    """

    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square matrix")
    if not np.allclose(A, A.T, rtol=1e-10, atol=1e-12):
        raise ValueError("A must be symmetric")
    if not 1 <= r <= A.shape[0]:
        raise ValueError("r must satisfy 1 <= r <= A.shape[0]")

    values_all, vectors_all = np.linalg.eigh(A)
    order = np.argsort(np.abs(values_all))[::-1][:r]

    values = np.asarray(values_all[order], dtype=np.float64)
    Q = np.asarray(vectors_all[:, order], dtype=np.float64)

    Lambda = Q.T @ A @ Q
    Lambda = 0.5 * (Lambda + Lambda.T)
    return Q, Lambda, values


def split_after_deletion(
    A: FloatArray,
    Q: FloatArray,
    deleted_indices: NDArray[np.integer] | list[int],
) -> DeletionBlocks:
    """Partition A and Q into retained/deleted blocks.

    The returned ordering is `[retained indices, deleted indices]`. The
    ordering of `deleted_indices` supplied by the caller is preserved.
    """

    A = np.asarray(A, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)

    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be square")
    if Q.ndim != 2 or Q.shape[0] != A.shape[0]:
        raise ValueError("Q must have one row for each row/column of A")

    deleted = np.asarray(deleted_indices, dtype=np.int64).reshape(-1)
    n = A.shape[0]

    if deleted.size == 0:
        raise ValueError("At least one vertex must be deleted")
    if np.unique(deleted).size != deleted.size:
        raise ValueError("deleted_indices must not contain duplicates")
    if np.any(deleted < 0) or np.any(deleted >= n):
        raise ValueError("deleted_indices contains an out-of-range index")
    if deleted.size >= n:
        raise ValueError("At least one vertex must remain")

    deleted_mask = np.zeros(n, dtype=bool)
    deleted_mask[deleted] = True
    keep = np.flatnonzero(~deleted_mask).astype(np.int64)

    B = A[np.ix_(keep, keep)]
    C = A[np.ix_(keep, deleted)]
    H = A[np.ix_(deleted, deleted)]
    U = Q[keep, :]
    D = Q[deleted, :]

    return DeletionBlocks(
        keep_indices=keep,
        deleted_indices=deleted.copy(),
        B=np.asarray(B, dtype=np.float64),
        C=np.asarray(C, dtype=np.float64),
        H=np.asarray(H, dtype=np.float64),
        U=np.asarray(U, dtype=np.float64),
        D=np.asarray(D, dtype=np.float64),
    )


def recover_projection(
    Lambda: FloatArray,
    U: FloatArray,
    C: FloatArray,
    H: FloatArray,
    D: FloatArray,
) -> FloatArray:
    """Recover G = U.T @ B @ U without receiving or forming B.

    Uses the block identity

        Lambda = U.T B U + U.T C D + D.T C.T U + D.T H D.

    A final symmetrization suppresses tiny floating-point asymmetry.
    """

    Lambda = np.asarray(Lambda, dtype=np.float64)
    U = np.asarray(U, dtype=np.float64)
    C = np.asarray(C, dtype=np.float64)
    H = np.asarray(H, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)

    if Lambda.ndim != 2 or Lambda.shape[0] != Lambda.shape[1]:
        raise ValueError("Lambda must be square")
    n_retained, rank = U.shape
    n_deleted = D.shape[0]

    if D.shape[1] != rank:
        raise ValueError("U and D must have the same number of columns")
    if Lambda.shape != (rank, rank):
        raise ValueError("Lambda shape must match the number of columns in U")
    if C.shape != (n_retained, n_deleted):
        raise ValueError("C has an incompatible shape")
    if H.shape != (n_deleted, n_deleted):
        raise ValueError("H has an incompatible shape")

    J = U.T @ C @ D
    G = Lambda - J - J.T - D.T @ H @ D
    return np.asarray(0.5 * (G + G.T), dtype=np.float64)


def orthonormalize_and_diagonalize(
    U: FloatArray,
    G: FloatArray,
    rank_tolerance: float | None = None,
) -> RitzResult:
    """Orthonormalize U by compact SVD and diagonalize the small projection.

    For U = U_s S V.T, define T = V S^{-1} and Z = U T = U_s.
    Then Z.T Z = I and Z.T B Z = T.T G T. The function diagonalizes
    this reduced symmetric matrix and forms Q_ritz = Z R.

    Ritz pairs are ordered by decreasing absolute eigenvalue, as specified
    for the D5 experiments in the course guide.
    """

    U = np.asarray(U, dtype=np.float64)
    G = np.asarray(G, dtype=np.float64)

    if U.ndim != 2 or G.ndim != 2 or G.shape[0] != G.shape[1]:
        raise ValueError("U must be 2-D and G must be square")
    if G.shape != (U.shape[1], U.shape[1]):
        raise ValueError("G shape must match the number of columns in U")
    if U.shape[1] == 0 or min(U.shape) == 0:
        raise ValueError("U must have at least one row and one column")
    if not np.allclose(G, G.T, rtol=1e-10, atol=1e-12):
        raise ValueError("G must be symmetric")

    Us, singular_values, Vh = np.linalg.svd(U, full_matrices=False)
    if singular_values.size == 0 or singular_values[0] == 0.0:
        raise ValueError("U has numerical rank zero")

    if rank_tolerance is None:
        cutoff = max(U.shape) * np.finfo(np.float64).eps * singular_values[0]
    else:
        if rank_tolerance < 0:
            raise ValueError("rank_tolerance must be nonnegative")
        cutoff = float(rank_tolerance)

    numerical_rank = int(np.count_nonzero(singular_values > cutoff))
    if numerical_rank == 0:
        raise ValueError("U has no singular values above the rank tolerance")

    # The compact SVD gives U = Us @ diag(s) @ Vh.
    # T = V @ diag(1/s), so U @ T = Us = Z.
    Z = Us[:, :numerical_rank]
    T = Vh[:numerical_rank, :].T / singular_values[:numerical_rank][None, :]

    projected = T.T @ G @ T
    projected = 0.5 * (projected + projected.T)

    eigenvalues, R = np.linalg.eigh(projected)
    order = np.argsort(np.abs(eigenvalues))[::-1]
    eigenvalues = np.asarray(eigenvalues[order], dtype=np.float64)
    R = np.asarray(R[:, order], dtype=np.float64)

    Q_ritz = Z @ R

    return RitzResult(
        Z=np.asarray(Z, dtype=np.float64),
        T=np.asarray(T, dtype=np.float64),
        projected_matrix=np.asarray(projected, dtype=np.float64),
        eigenvalues=eigenvalues,
        eigenvectors_small=R,
        Q_ritz=np.asarray(Q_ritz, dtype=np.float64),
        numerical_rank=numerical_rank,
    )


def relative_frobenius_error(
    reference: FloatArray,
    approximation: FloatArray,
) -> float:
    """Return ||reference - approximation||_F / ||reference||_F."""

    reference = np.asarray(reference, dtype=np.float64)
    approximation = np.asarray(approximation, dtype=np.float64)
    if reference.shape != approximation.shape:
        raise ValueError("Matrices must have the same shape")

    denominator = np.linalg.norm(reference, ord="fro")
    numerator = np.linalg.norm(reference - approximation, ord="fro")
    if denominator == 0.0:
        return 0.0 if numerator == 0.0 else float("inf")
    return float(numerator / denominator)
