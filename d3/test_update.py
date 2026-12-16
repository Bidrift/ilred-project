import numpy as np
import pytest
from scipy.linalg import orth
from .update import spaces, delete_vertices, ritz

def test_krylov_and_ritz():
    A = np.random.default_rng(42).normal(size=(30,30))
    A += A.T
    Q = np.linalg.eigh(A)[1][:,-7:]
    B,X,Z = spaces(A,Q,[1,7,9])
    K = orth(np.c_[X,B@X])
    assert np.allclose(Z@Z.T,K@K.T)
    Y,w = delete_vertices(A,Q,[1,7,9],4)
    assert np.allclose(Y.T@Y,np.eye(4))
    assert np.allclose(Z.T@(B@Y-Y*w),0.)
    assert np.all(np.diff(abs(w))<=0)

def test_missed_edge():
    A = np.array([[0,3,0,0],[3,0,0,0],[0,0,0,2],[0,0,2,0]])
    Q = np.array([[1],[1],[0],[0]])/np.sqrt(2)
    B,X,Z = spaces(A,Q,[0])
    Y,w = ritz(B,Z,1)
    assert X.shape[1] == 1 and np.allclose(B@Y-Y*w,0)
    assert np.isclose(w[0],0) and np.isclose(np.linalg.eigvalsh(B)[-1],2)

def test_rank_loss():
    A = np.diag([3.,-4.,1.])
    Q = np.eye(3)[:,:2]
    assert delete_vertices(A,Q,[0],1)[1][0] == -4.
    with pytest.raises(ValueError):
        delete_vertices(A,Q,[0],2)

def test_approximate_pairs():
    rng = np.random.default_rng(3)
    A = rng.normal(size=(20,20))
    A += A.T
    Q = orth(rng.normal(size=(20,5)))
    B,X,Z = spaces(A,Q,[18,19])
    U,D = Q[:18],Q[18:]
    T = np.linalg.pinv(U)@X
    E = A@Q-Q@(Q.T@A@Q)
    P = np.eye(18)-X@X.T
    assert np.allclose(P@B@X,P@(E[:18]-A[:18,18:]@D)@T)

@pytest.mark.parametrize('bad', [[1,1],[-1],[3],[],[0,1,2]])
def test_indices(bad):
    with pytest.raises(ValueError):
        spaces(np.eye(3),np.eye(3),bad)
