# D5.2 — Exact rank criterion

## L1 — Frobenius norm of the retained block

TODO: split `||A||F^2` into `||B||F^2`, `||C||F^2`, and `||H||F^2`.
Explain why the contribution of `H` is subtracted exactly once.

## L2 — Truncation error from the retained Ritz vectors

TODO: for `Y` containing the first `k` Ritz vectors, prove

\[
\|B-Y\Theta Y^T\|_F^2=F-\sum_{i\le k}\theta_i^2
\]

using `Y.T @ B @ Y = Theta`.

## L3 — Smallest feasible rank and infeasibility

TODO: prove the rule in the course guide selects the smallest feasible rank in
the available Ritz subspace. Explain why that rank is a global lower bound for
the span. Add a test that flags infeasibility if no `K` satisfies the tolerance.
