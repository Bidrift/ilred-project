"""Run from the repository root with python -m d3.experiment."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.linalg import subspace_angles
from scipy.spatial.distance import cdist
from .update import spaces, ritz

def leading(A, k):
    vals, vecs = np.linalg.eigh(A)
    return vecs[:, np.argsort(-abs(vals))[:k]]

def trial(data, seed):
    # Same sampling and Gaussian kernel as D5.1.
    idx = np.random.default_rng(seed).choice(len(data),240,replace=False)
    x = data[idx]/16.
    A = np.exp(-cdist(x,x,'sqeuclidean')/10.)
    Q = leading(A,12)
    perm = np.random.default_rng(seed+1000).permutation(len(A))
    hubs = np.argsort(-A.sum(axis=1))[:8]
    for b in (1,4,16):
        B,X,Z = spaces(A,Q,perm[:b])
        BX = B @ X
        R = BX - X @ (X.T @ BX)
        rank = np.linalg.matrix_rank(R,tol=1e-10)
        leakage = np.linalg.norm(R-Z@(Z.T@R))/max(np.linalg.norm(R),1e-15)
        assert rank <= min(b,12,len(B)-X.shape[1]) and leakage < 1e-9
        yield [seed,'rank',b,Z.shape[1],rank,leakage,'','']
    for label,deleted in [('random',perm[:8]),('hubs',hubs)]:
        B,X,Z = spaces(A,Q,deleted)
        ref = leading(B,6)
        errors = []
        for basis in (X,Z):
            Y,_ = ritz(B,basis,6)
            errors.append(np.sin(subspace_angles(ref,Y)).max())
        yield [seed,label,8,Z.shape[1],'','',*errors]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--digits', type=Path, help='Optional sklearn digits.csv.gz')
    parser.add_argument('--runs', type=int, default=20)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('runs must be positive')
    if args.digits:
        data = np.loadtxt(args.digits,delimiter=',')[:,:64]
    else:
        from sklearn.datasets import load_digits
        data = load_digits().data
    rows = [row for seed in range(42,42+args.runs) for row in trial(data,seed)]
    with Path(__file__).with_name('metrics.csv').open('w',newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['seed','case','b','dimension','rank_R','relative_leakage',
                         'sin_max_X','sin_max_Z'])
        writer.writerows(rows)
    for label in ('random','hubs'):
        errors = np.array([row[-2:] for row in rows if row[1]==label])
        print(label, 'mean X, Z:', errors.mean(axis=0),
              'improved:', sum(errors[:,1]<errors[:,0]),'/',len(errors))
    print('max leakage:',max(row[5] for row in rows if row[1]=='rank'))

if __name__ == '__main__':
    main()
