"""Tests for D5.1 projection update and basis invariants."""

import numpy as np

from ilred_d5.d51 import (
    initialize_basis,
    orthonormalize_and_diagonalize,
    recover_projection,
    relative_frobenius_error,
    split_after_deletion,
)


def make_symmetric_psd_matrix(n: int = 18, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, n))
    A = X @ X.T
    return 0.5 * (A + A.T)


def test_projection_recovery_matches_direct_projection() -> None:
    A = make_symmetric_psd_matrix()
    Q, Lambda, _ = initialize_basis(A, r=8)
    deleted = np.array([1, 4, 9, 13])
    blocks = split_after_deletion(A, Q, deleted)

    G_direct = blocks.U.T @ blocks.B @ blocks.U
    G_updated = recover_projection(
        Lambda,
        blocks.U,
        blocks.C,
        blocks.H,
        blocks.D,
    )

    assert relative_frobenius_error(G_direct, G_updated) < 1e-12


def test_svd_basis_is_orthonormal_and_consistent() -> None:
    A = make_symmetric_psd_matrix(n=20, seed=11)
    Q, Lambda, _ = initialize_basis(A, r=9)
    blocks = split_after_deletion(A, Q, [0, 3, 8])
    G = recover_projection(
        Lambda,
        blocks.U,
        blocks.C,
        blocks.H,
        blocks.D,
    )

    result = orthonormalize_and_diagonalize(blocks.U, G)
    identity = np.eye(result.numerical_rank)

    assert np.linalg.norm(result.Z.T @ result.Z - identity, ord="fro") < 1e-12
    assert np.linalg.norm(blocks.U @ result.T - result.Z, ord="fro") < 1e-12


def test_ritz_projection_invariant() -> None:
    A = make_symmetric_psd_matrix(n=22, seed=19)
    Q, Lambda, _ = initialize_basis(A, r=10)
    blocks = split_after_deletion(A, Q, [2, 5, 7, 16])
    G = recover_projection(
        Lambda,
        blocks.U,
        blocks.C,
        blocks.H,
        blocks.D,
    )
    result = orthonormalize_and_diagonalize(blocks.U, G)

    direct_ritz_projection = result.Q_ritz.T @ blocks.B @ result.Q_ritz
    expected = np.diag(result.eigenvalues)

    assert relative_frobenius_error(expected, direct_ritz_projection) < 1e-11


def test_split_rejects_duplicate_deletion_indices() -> None:
    A = make_symmetric_psd_matrix(n=10)
    Q, _, _ = initialize_basis(A, r=5)

    try:
        split_after_deletion(A, Q, [2, 2])
    except ValueError as exc:
        assert "duplicates" in str(exc)
    else:
        raise AssertionError("Expected duplicate deletion indices to fail")


def test_rank_deficient_retained_basis_is_rejected() -> None:
    U = np.zeros((6, 4), dtype=np.float64)
    G = np.eye(4, dtype=np.float64)

    try:
        orthonormalize_and_diagonalize(U, G)
    except ValueError as exc:
        assert "rank zero" in str(exc)
    else:
        raise AssertionError("Expected a rank-deficient basis to fail")


def test_approximate_projection_difference_is_reported() -> None:
    A = make_symmetric_psd_matrix(n=20, seed=23)
    Q, Lambda, _ = initialize_basis(A, r=8)
    blocks = split_after_deletion(A, Q, [1, 5, 11])

    G_direct = blocks.U.T @ blocks.B @ blocks.U
    G_updated = recover_projection(
        Lambda,
        blocks.U,
        blocks.C,
        blocks.H,
        blocks.D,
    )

    perturbation = np.eye(Lambda.shape[0], dtype=np.float64) * 1e-8
    G_approximate = recover_projection(
        Lambda + perturbation,
        blocks.U,
        blocks.C,
        blocks.H,
        blocks.D,
    )

    exact_error = relative_frobenius_error(G_direct, G_updated)
    approximate_error = relative_frobenius_error(G_direct, G_approximate)

    assert exact_error < 1e-12
    assert approximate_error > exact_error
