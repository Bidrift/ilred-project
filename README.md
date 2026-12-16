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

### Local ILRED validation

The 20-run benchmark used one warm-up per configuration, seeds 42–61, and
measured update time only. Results are hardware- and load-dependent; the
standard deviations are substantial, so these runs do not establish a reliable
speed advantage for either implementation.

| Matrix size | Initial rank | BASIC update time (s) | FAST update time (s) | Reconstruction error | BASIC–FAST difference |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 120 | 24 | 0.00906 ± 0.00185 | 0.00998 ± 0.00176 | 0.42531 | 8.37e-15 |
| 300 | 60 | 0.11539 ± 0.11160 | 0.13317 ± 0.15010 | 0.42604 | 1.61e-14 |
| 500 | 100 | 0.85415 ± 0.53620 | 0.93744 ± 0.89020 | 0.42559 | 2.21e-14 |
| 1,000 | 150 | 2.92656 ± 1.97300 | 3.38042 ± 1.69500 | 0.51394 | 3.39e-14 |

The [summary CSV](./results/ilred_20run_summary.csv) also records eigenvalue
and subspace errors; [the plot](./results/ilred_20run_validation.svg) shows
the benchmark metrics. BASIC was faster on average in these runs, but the
timing variability does not support a consistent performance claim.

For the seed-42, 120-by-120, rank-36 result, the relative reconstruction error
was 0.42129, compared with the optimal rank-36 error of 0.34976. This is a
reasonable approximation, but it is not optimal.

All four update branches were checked locally against direct eigendecompositions
truncated to the rank returned by each branch. The largest BASIC–FAST difference
in those checks was 1.43e-13. A separate full-rank, small-residual BASIC check
matched the complete updated matrix to 1.57e-15 relative error. In the
large-residual path, the projected problem has dimension `k + 2`, while the
algorithm returns at most `k + 1` eigenpairs; exact reconstruction of the whole
augmented matrix is therefore not expected unless the omitted eigenvalue is
zero.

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

## Team roles from the call

These are the roles discussed for reproducing the original ILRED paper and
adding extensions. They are separate from the course-guide D5.1/D5.2/D5.3
assignments listed above; confirm the overall scope with the instructor if
needed.



| Team member | Responsibility |
| --- | --- |
| Yassine | Implement ILRED-BASIC and ILRED-FAST from the paper, shared mathematical operations, and correctness/performance validation. |
| Ilia | Implement the adaptive-rank-selection extension, split the F norm by the four matrix blocks and derive $F = \|B\|_F^2$. Use $Y^T B Y = \Theta$ to obtain $\|B - Y \Theta Y^T\|_F^2 = F - \sum \theta_i^2$, Select the smallest feasible K and return a clear infeasibility flag, Complete D5.2 L1–L3 proofs and the rank comparison experiment. |
| Artyom | Implement the vertex-deletion extension. Implement repeated deletions and nested-basis updates, Analyze perturbation sensitivity and basis growth, Use retained rank $r' = \min(r, K + p)$ with configurable spare capacity $p$, Complete D5.3 L1–L3 proofs and repeated-deletion experiment. |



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

The checked-in [D5.1 example metrics](./results/d51_metrics.csv) use 240 samples,
initial rank 100, and 20 deletions. The projection relative error is 4.15e-16,
the orthonormality error is 1.25e-14, and the Ritz projection relative error is
4.16e-15. These results validate D5.1 only; they are separate from the original
ILRED benchmark above.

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
