import numpy as np

from ilred_common import (
    build_y1,
    build_y2,
    compute_residual,
    eigendecompose_small,
    validate_state,
)


def test_shared_small_matrix_construction() -> None:
    Q = np.eye(2)
    S = np.diag([3.0, 1.0])
    alpha = np.array([0.2, 0.1, 0.3])
    Q_pad = np.vstack((Q, np.zeros((1, 2))))

    residual, residual_norm = compute_residual(Q_pad, alpha)
    Y1 = build_y1(Q_pad, S, alpha, d=0.5)
    Y2 = build_y2(
        Q_pad,
        S,
        alpha,
        d=0.5,
        residual=residual,
        residual_norm=residual_norm,
    )

    assert Y1.shape == (3, 3)
    assert Y2.shape == (4, 4)
    assert np.allclose(Y1, Y1.T)
    assert np.allclose(Y2, Y2.T)


def test_small_eigendecomposition_is_descending_and_orthonormal() -> None:
    matrix = np.array([[2.0, 1.0], [1.0, 2.0]])
    values, vectors = eigendecompose_small(matrix)

    assert np.all(values[:-1] >= values[1:])
    assert np.allclose(vectors.T @ vectors, np.eye(2))
    assert np.allclose(vectors @ np.diag(values) @ vectors.T, matrix)


def test_state_validation_accepts_an_orthonormal_basis() -> None:
    Q, S = validate_state(np.eye(2), np.diag([2.0, 1.0]))
    assert Q.shape == (2, 2)
    assert S.shape == (2, 2)
