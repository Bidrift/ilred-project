"""D5.3 tests for repeated deletions and spare capacity."""

import pytest

from ilred_d5.repeated_deletion import delete_repeatedly


@pytest.mark.skip(reason="D5.3 implementation is pending")
def test_repeated_deletion_tracks_infeasible_steps() -> None:
    result = delete_repeatedly(
        A=None,
        Q=None,
        deletion_batches=[],
        spare_capacity=5,
    )
    assert result.infeasible_steps == []
