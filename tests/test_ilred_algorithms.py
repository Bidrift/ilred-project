import numpy as np
import pytest

from ilred_basic import ilred_basic, initialize_basic, run_basic
from ilred_fast import (
    ilred_fast,
    initialize_fast,
    reconstruct_q,
    run_fast,
)


@pytest.mark.parametrize(
    ("eigenvalue", "residual", "diagonal", "tolerance", "expected_rank"),
    [
        (3.0, 0.05, 0.0, 0.1, 1),
        (3.0, 0.05, 1.0, 0.1, 2),
        (0.01, 1.0, 100.0, 0.5, 1),
        (3.0, 1.0, 0.0, 0.5, 2),
    ],
)
def test_basic_and_fast_updates_match(
    eigenvalue: float,
    residual: float,
    diagonal: float,
    tolerance: float,
    expected_rank: int,
) -> None:
    Q = np.array([[1.0], [0.0], [0.0]])
    S = np.array([[eigenvalue]])
    a = np.array([0.0, residual, 0.0])

    basic_Q, basic_S = ilred_basic(Q, S, a, diagonal, tolerance)
    fast_tilde, fast_S, fast_hat, fast_hat_plus = ilred_fast(
        Q,
        S,
        np.eye(1),
        np.eye(1),
        a,
        diagonal,
        tolerance,
    )
    fast_Q = fast_tilde @ fast_hat

    assert basic_Q.shape[1] == expected_rank
    assert fast_Q.shape[1] == expected_rank
    assert np.allclose(
        basic_Q @ basic_S @ basic_Q.T,
        fast_Q @ fast_S @ fast_Q.T,
        atol=1e-10,
    )
    assert np.allclose(fast_Q.T @ fast_Q, np.eye(expected_rank), atol=1e-10)
    assert np.allclose(fast_hat_plus @ fast_hat, np.eye(expected_rank), atol=1e-10)


def test_basic_full_basis_matches_augmented_matrix_eigendecomposition() -> None:
    Q = np.eye(3)
    S = np.diag([5.0, 2.0, 0.5])
    a = np.array([0.3, -0.4, 0.2])
    d = 1.25
    updated_Q, updated_S = ilred_basic(Q, S, a, d, eps=1e-10)

    matrix = np.block([[S, a[:, None]], [a[None, :], np.array([[d]])]])
    reconstructed = updated_Q @ updated_S @ updated_Q.T

    assert updated_Q.shape == (4, 4)
    assert np.allclose(reconstructed, matrix, atol=1e-10)
    assert np.allclose(updated_Q.T @ updated_Q, np.eye(4), atol=1e-10)


def test_fast_can_be_applied_repeatedly() -> None:
    Q = np.array([[1.0], [0.0], [0.0]])
    S = np.array([[3.0]])
    Q_tilde = Q.copy()
    Q_hat = np.eye(1)
    Q_hat_plus = np.eye(1)
    batches = [
        (np.array([0.0, 0.05, 0.0]), 1.0),
        (np.array([0.1, 0.0, 0.3, 0.0]), 0.8),
    ]

    for a, d in batches:
        Q_tilde, S, Q_hat, Q_hat_plus = ilred_fast(
            Q_tilde,
            S,
            Q_hat,
            Q_hat_plus,
            a,
            d,
            eps=0.1,
        )
        Q_current = Q_tilde @ Q_hat
        assert np.allclose(Q_current.T @ Q_current, np.eye(S.shape[0]), atol=1e-9)
        assert np.allclose(
            Q_hat_plus @ Q_hat,
            np.eye(S.shape[0]),
            atol=1e-9,
        )


def test_update_rejects_non_orthonormal_basis() -> None:
    with pytest.raises(ValueError, match="orthonormal"):
        ilred_basic(
            np.array([[1.0], [1.0]]),
            np.array([[1.0]]),
            np.array([0.0, 1.0]),
            0.0,
        )


def test_residual_and_eigenvalue_thresholds_are_independent() -> None:
    Q = np.array([[1.0], [0.0]])
    S = np.array([[3.0]])
    a = np.array([0.0, 0.05])

    updated_Q, updated_S = ilred_basic(
        Q,
        S,
        a,
        d=0.0,
        eps=0.1,
        eps_lambda=0.0,
    )
    fast_state = ilred_fast(
        Q,
        S,
        np.eye(1),
        np.eye(1),
        a,
        d=0.0,
        eps=0.1,
        eps_lambda=0.0,
    )

    assert updated_Q.shape[1] == 2
    assert updated_S.shape == (2, 2)
    assert fast_state[1].shape == (2, 2)


def test_full_rank_updates_match_the_original_matrix() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(6, 6))
    matrix = X @ X.T
    initial_Q, initial_S = initialize_basic(matrix[:4, :4], k=4)
    additions = [
        (matrix[:4, 4], matrix[4, 4]),
        (matrix[:5, 5], matrix[5, 5]),
    ]

    basic_Q, basic_S = run_basic(
        (initial_Q, initial_S),
        additions,
        eps=1e-10,
        eps_lambda=1e-12,
    )
    fast_state = run_fast(
        initialize_fast(initial_Q, initial_S),
        additions,
        eps=1e-10,
        eps_lambda=1e-12,
    )
    fast_Q = reconstruct_q(fast_state[0], fast_state[2])

    assert np.allclose(basic_Q @ basic_S @ basic_Q.T, matrix, atol=1e-9)
    assert np.allclose(fast_Q @ fast_state[1] @ fast_Q.T, matrix, atol=1e-9)
