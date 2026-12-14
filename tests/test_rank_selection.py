"""D5.2 tests for exact rank selection."""

import numpy as np
import pytest

from ilred_d5.rank_selection import select_smallest_feasible_rank


@pytest.mark.skip(reason="D5.2 implementation is pending")
def test_exact_rank_selection_is_the_smallest_feasible_rank() -> None:
    eigenvalues = np.array([4.0, 2.0, 1.0, 0.5])
    result = select_smallest_feasible_rank(
        eigenvalues=eigenvalues,
        frobenius_norm_squared_B=21.25,
        tolerance=0.12,
    )
    assert result.feasible
    assert result.rank == 3
