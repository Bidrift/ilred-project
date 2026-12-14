"""D5.3 templates: repeated deletions and spare capacity.

TODO:
- implement repeated vertex deletions;
- retain r' = min(r, K + p) directions after rank selection;
- flag infeasible steps when the available subspace is too small;
- compare fixed-r behavior with p = 0, 5, and 20.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class RepeatedDeletionResult:
    """State after one or more deletions."""

    ranks: list[int]
    infeasible_steps: list[int]
    retained_rank: int


def delete_repeatedly(
    A: FloatArray,
    Q: FloatArray,
    deletion_batches: list[IntArray] | list[list[int]],
    spare_capacity: int = 0,
    rank_selector: Callable[..., int] | None = None,
) -> RepeatedDeletionResult:
    """TODO: run repeated deletions and return rank/infeasibility history.

    The implementation should preserve only the directions needed for the
    next update and the configured spare capacity.
    """
    raise NotImplementedError("D5.3: implement repeated deletion state updates")