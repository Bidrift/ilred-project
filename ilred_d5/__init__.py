"""ILRED D5 implementation package."""

from .d51 import (
    initialize_basis,
    load_digits_kernel,
    orthonormalize_and_diagonalize,
    recover_projection,
    relative_frobenius_error,
    split_after_deletion,
)
from .rank_selection import select_smallest_feasible_rank
from .repeated_deletion import delete_repeatedly

__all__ = [
    "initialize_basis",
    "load_digits_kernel",
    "orthonormalize_and_diagonalize",
    "recover_projection",
    "relative_frobenius_error",
    "split_after_deletion",
    "select_smallest_feasible_rank",
    "delete_repeatedly",
]
