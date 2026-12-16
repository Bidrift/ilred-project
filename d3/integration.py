"""Experiment 4: approximate ILRED input followed by D3 deletion."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import subspace_angles
from scipy.spatial.distance import cdist

from ilred_basic import initialize_basic, run_basic
from ilred_fast import initialize_fast, reconstruct_q, run_fast
from .experiment import leading
from .update import spaces, ritz


def trial(data, seed):
    sample = np.random.default_rng(seed).choice(len(data), 240, replace=False)
    x = data[sample] / 16.
    A = np.exp(-cdist(x, x, 'sqeuclidean') / 10.)
    Q, S = initialize_basic(A[:232, :232], 12)
    additions = [(A[:i, i].copy(), A[i, i]) for i in range(232, 240)]
    basic, _ = run_basic((Q.copy(), S.copy()), additions)
    fast = run_fast(initialize_fast(Q, S), additions)
    bases = {'BASIC': basic, 'FAST': reconstruct_q(fast[0], fast[2])}
    cases = {
        'random': np.random.default_rng(seed + 1000).permutation(240)[:8],
        'hubs': np.argsort(-A.sum(axis=1))[:8],
    }
    for case, deleted in cases.items():
        keep = np.delete(np.arange(240), deleted)
        reference = leading(A[np.ix_(keep, keep)], 6)
        for method, basis in bases.items():
            B, X, Z = spaces(A, basis, deleted)
            errors = []
            for space in (X, Z):
                Y, _ = ritz(B, space, 6)
                errors.append(float(np.sin(subspace_angles(reference, Y)).max()))
            yield dict(seed=seed, method=method, case=case, initial_rank=12,
                       ilred_rank=basis.shape[1], dim_X=X.shape[1], dim_Z=Z.shape[1],
                       k=6, sin_max_X=errors[0], sin_max_Z=errors[1])


def summarize(rows):
    for method in ('BASIC', 'FAST'):
        for case in ('random', 'hubs'):
            group = [r for r in rows if r['method'] == method and r['case'] == case]
            x = np.array([r['sin_max_X'] for r in group])
            z = np.array([r['sin_max_Z'] for r in group])
            yield dict(method=method, case=case, runs=len(x), mean_X=x.mean(),
                       mean_Z=z.mean(), reduction_pct=100*(1-z.mean()/x.mean()),
                       improved=int((z < x).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--digits', type=Path, help='Local sklearn digits.csv.gz')
    args = parser.parse_args()
    if args.digits:
        data = np.loadtxt(args.digits, delimiter=',')[:, :64]
    else:
        from sklearn.datasets import load_digits
        data = load_digits().data
    rows = [r for seed in range(42, 62) for r in trial(data, seed)]
    summary = list(summarize(rows))
    for filename, records in [('integration.csv', rows), ('integration_summary.csv', summary)]:
        with Path(__file__).with_name(filename).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(records)
    for row in summary:
        print(row)


if __name__ == '__main__':
    main()
