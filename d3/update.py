"""Indices refer to the current graph. Retained rows keep their order."""
from typing import NamedTuple
import numpy as np
from scipy.linalg import orth

class Spaces(NamedTuple):
    B: np.ndarray
    X: np.ndarray
    Z: np.ndarray

def spaces(A, Q, deleted):
    """Build the restricted and edge-corrected trial spaces."""
    A, Q = np.asarray(A, float), np.asarray(Q, float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or not np.allclose(A,A.T):
        raise ValueError("A must be symmetric and square")
    if Q.ndim != 2 or len(Q) != len(A) or not Q.shape[1]:
        raise ValueError("Q must have one row per vertex and at least one column")
    j = np.atleast_1d(deleted)
    if (j.ndim != 1 or j.dtype.kind not in 'iu' or not 0 < j.size < len(A)
            or np.any(j < 0) or np.any(j >= len(A)) or len(np.unique(j)) != j.size):
        raise ValueError("Delete a nonempty proper subset of distinct vertex indices")
    i = np.setdiff1d(np.arange(len(A)), j)
    B = A[np.ix_(i,i)]
    X = orth(Q[i])
    E = A[np.ix_(i,j)] @ Q[j]
    # Normalize the block before SVD so global units do not dominate rank.
    scale = np.linalg.norm(E)
    Z = orth(np.column_stack((X,E/scale))) if scale else X
    return Spaces(B,X,Z)

def ritz(B, Z, k):
    """Return orthonormal columns and signed values, largest magnitude first."""
    if not isinstance(k,(int,np.integer)) or not 1 <= k <= Z.shape[1]:
        raise ValueError("Requested rank exceeds available directions or is invalid")
    H = Z.T @ (B @ Z)
    w, V = np.linalg.eigh((H + H.T)/2)
    order = np.argsort(-abs(w))[:k]
    return Z @ V[:,order], w[order]

def delete_vertices(A, Q, deleted, k):
    """D3 update. Supply the pre-deletion matrix and old n-by-r basis."""
    B, _, Z = spaces(A,Q,deleted)
    return ritz(B,Z,k)
