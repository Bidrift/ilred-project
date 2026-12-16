# ILRED D5 — Choosing K after vertex deletion

> **Scope note:** This repository also contains a separate implementation of
> the original ILRED-BASIC and ILRED-FAST incremental eigendecomposition
> algorithms. The `ilred_d5/` package remains the D5 vertex-deletion work and
> is not a substitute for those core algorithms.

## Original ILRED algorithms

`ilred_basic.py` and `ilred_fast.py` implement the row/column update algorithms
from Deng et al., *Efficient Eigen-Decomposition for Low-Rank Symmetric
Matrices in Graph Signal Processing: An Incremental Approach* (IEEE
Transactions on Signal Processing, 2024, doi:
[10.1109/TSP.2024.3438676](https://doi.org/10.1109/TSP.2024.3438676)).
Both functions update the eigendecomposition after appending a vector `a` and
diagonal value `d` to the represented symmetric matrix. They follow the paper's
positive-semidefinite input assumption and use descending algebraic eigenvalue
ordering. `eps` controls residual inclusion and `eps_lambda` controls rank
truncation.

```python
Q, S = ilred_basic(Q, S, a, d, eps=1e-8, eps_lambda=1e-8)
Q_tilde, S, Q_hat, Q_hat_plus = ilred_fast(
    Q_tilde, S, Q_hat, Q_hat_plus, a, d, eps=1e-8, eps_lambda=1e-8
)
```

For ILRED-FAST, the current eigenvector matrix is `Q_tilde @ Q_hat`, and
`Q_hat_plus` is the pseudoinverse of `Q_hat`. The D5 implementation and experiment
instructions below remain separate.

Run the reproducible synthetic PSD-matrix comparison with:

```powershell
python scripts/run_ilred_benchmark.py --size 120 --initial-fraction 0.9 --rank 24 --seed 42
```

The script reports runtime, reconstruction error, eigenvalue error, subspace
error, and BASIC-versus-FAST difference. Pass `--output results/ilred_metrics.csv`
to save the metrics.

This repository implements the team project **D5: Choosing K after vertex deletion**.
The project updates the small projected matrix after vertices are deleted, chooses the
fewest Ritz pairs that satisfy the 5% relative Frobenius error tolerance, and flags
when the available subspace is too small.

The implementation is divided into three team assignments:

| Assignment | Responsible work |
| --- | --- |
| D5.1 | Recover the retained projection using deleted blocks, orthonormalize the retained basis, and verify Ritz projection invariants |
| D5.2 | Derive and implement the exact rank criterion, Frobenius error formula, and infeasibility test |
| D5.3 | Implement repeated deletions and spare-capacity retention across updates |

## Implementation status

| Area | Status | TODO |
| --- | --- | --- |
| D5.1 implementation | Done | Rank-deficient and approximate-projection edge cases are covered |
| D5.1 mathematical proofs | Done | Proofs are formatted consistently with compact-SVD notation |
| D5.1 numerical experiment | Done | Supports multi-seed execution and seed metrics |
| D5.2 exact rank criterion | Todo | Implement the Frobenius norm formula, smallest feasible K, and infeasibility detection |
| D5.2 proofs | Todo | Complete D5.2 L1–L3 |
| D5.2 numerical experiment | Todo | Compare ranks 12, 30, and 100 with a full eigendecomposition |
| D5.3 repeated deletions | Todo | Implement spare capacity p and repeated-deletion state updates |
| D5.3 proofs | Todo | Complete D5.3 L1–L3 |
| D5.3 numerical experiment | Todo | Reproduce six deletion steps and count infeasible steps |
| Integration | Todo | Add one shared end-to-end D5 pipeline and submission report |

## Team tasks

### Team member 1 — D5.1

- Implement `recover_projection` and `orthonormalize_and_diagonalize`.
- Complete D5.1 L1–L3 proofs.
- Run the single-deletion digits experiment.
- Add projection, orthonormality, and Ritz-invariant tests.

### Team member 2 — D5.2

- Split the Frobenius norm by the four matrix blocks and derive `F = ||B||F^2`.
- Use `Y.T @ B @ Y = Theta` to obtain `||B - Y @ Theta @ Y.T||F^2 = F - sum(theta_i^2)`.
- Select the smallest feasible K and return a clear infeasibility flag.
- Complete D5.2 L1–L3 proofs and the rank comparison experiment.

### Team member 3 — D5.3

- Implement repeated deletions and nested-basis updates.
- Analyze perturbation sensitivity and basis growth.
- Use retained rank `r' = min(r, K + p)` with configurable spare capacity `p`.
- Complete D5.3 L1–L3 proofs and repeated-deletion experiment.

## Requirements

- Python 3.10 or newer
- Dependencies listed in `requirements.txt`

## Setup

### Windows PowerShell

```powershell
py -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The `.venv` directory is local and excluded from version control.

## Run the D5.1 experiment

```bash
python scripts/run_d51.py
```

Optional arguments:

```bash
python scripts/run_d51.py \
  --samples 240 \
  --rank 100 \
  --delete-count 20 \
  --data-seed 42 \
  --deletion-seed 123 \
  --output results/d51_metrics.csv \
  --runs 5 \
  --seed-output results/d51_seed_metrics.csv
```

## Run tests

```bash
python -m pytest -q
```

## Repository files

- `ilred_d5/d51.py`: D5.1 projection recovery and basis implementation.
- `ilred_d5/rank_selection.py`: D5.2 template for rank selection.
- `ilred_d5/repeated_deletion.py`: D5.3 template for repeated deletions.
- `scripts/run_d51.py`: D5.1 reproducible experiment and CSV output.
- `scripts/run_rank_selection.py`: D5.2 experiment template.
- `scripts/run_repeated_deletion.py`: D5.3 experiment template.
- `tests/test_d51.py`: D5.1 projection and basis tests.
- `tests/test_rank_selection.py`: D5.2 test template.
- `tests/test_repeated_deletion.py`: D5.3 test template.
- `proofs/d51_proofs.md`: D5.1 proofs.
- `proofs/d52_proofs.md`: D5.2 proof template.
- `proofs/d53_proofs.md`: D5.3 proof template.
