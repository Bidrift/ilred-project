"""D5.2 templates: exact rank selection after vertex deletion.

TODO:
- derive and implement the Frobenius norm of B;
- select the smallest K satisfying
  ||B - Y @ Theta @ Y.T||F / ||B||F <= tolerance;
- return a clear infeasibility result when no K in the available subspace qualifies;
- implement the digits rank comparison experiment for r = 12, 30, and 100.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class RankSelectionResult:
    """Result of exact rank selection."""

    rank: int | None
    relative_error: float
    feasible: bool


def frobenius_norm_squared(B: FloatArray) -> float:
    """TODO: implement F = ||B||F^2 from the D5.2 derivation."""
    raise NotImplementedError("D5.2: implement the exact Frobenius norm formula")


def select_smallest_feasible_rank(
    eigenvalues: FloatArray,
    frobenius_norm_squared_B: float,
    tolerance: float = 0.05,
) -> RankSelectionResult:
    """Return the smallest feasible K in the available Ritz subspace.

    The student implementation must consider the eigenvalues in decreasing
    magnitude and keep summing squared values until the relative error is no
    greater than tolerance.
    """
    raise NotImplementedError("D5.2: implement smallest-feasible-rank selection")