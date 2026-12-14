"""Run D5.1 single-deletion validation experiment."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

# Allow running this script directly from the repository root without an
# editable package installation.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ilred_d5.d51 import (  # noqa: E402
    initialize_basis,
    load_digits_kernel,
    orthonormalize_and_diagonalize,
    recover_projection,
    relative_frobenius_error,
    split_after_deletion,
)


def run_experiment(
    n_samples: int = 240,
    initial_rank: int = 100,
    delete_count: int = 20,
    data_seed: int = 42,
    deletion_seed: int = 123,
) -> dict[str, float | int]:
    """Run one deletion and measure only D5.1 invariants."""

    if not 1 <= delete_count < n_samples:
        raise ValueError("delete_count must be between 1 and n_samples - 1")
    if not 1 <= initial_rank <= n_samples:
        raise ValueError("initial_rank must be between 1 and n_samples")

    _, A = load_digits_kernel(n_samples=n_samples, seed=data_seed)
    Q, Lambda, _ = initialize_basis(A, r=initial_rank)

    rng = np.random.default_rng(deletion_seed)
    deleted = np.sort(
        rng.choice(n_samples, size=delete_count, replace=False)
    )

    blocks = split_after_deletion(A, Q, deleted)

    # Direct use of B is only the validation reference.
    G_direct = blocks.U.T @ blocks.B @ blocks.U

    # This is the actual D5.1 update; B is not an argument.
    G_updated = recover_projection(
        Lambda=Lambda,
        U=blocks.U,
        C=blocks.C,
        H=blocks.H,
        D=blocks.D,
    )

    ritz = orthonormalize_and_diagonalize(blocks.U, G_updated)

    identity = np.eye(ritz.numerical_rank, dtype=np.float64)
    orthogonality_error = float(
        np.linalg.norm(ritz.Z.T @ ritz.Z - identity, ord="fro")
    )
    transform_error = float(
        np.linalg.norm(blocks.U @ ritz.T - ritz.Z, ord="fro")
    )

    diagonal = np.diag(ritz.eigenvalues)
    ritz_projection = ritz.Q_ritz.T @ blocks.B @ ritz.Q_ritz
    ritz_projection_error = relative_frobenius_error(
        diagonal,
        ritz_projection,
    )

    metrics: dict[str, float | int] = {
        "n_samples": n_samples,
        "initial_rank": initial_rank,
        "delete_count": delete_count,
        "retained_vertices": blocks.B.shape[0],
        "numerical_rank_after_svd": ritz.numerical_rank,
        "initial_orthogonality_error": float(
            np.linalg.norm(Q.T @ Q - np.eye(initial_rank), ord="fro")
        ),
        "projection_relative_error": relative_frobenius_error(
            G_direct,
            G_updated,
        ),
        "orthonormality_error": orthogonality_error,
        "transform_error": transform_error,
        "ritz_projection_relative_error": ritz_projection_error,
    }
    return metrics


def write_metrics(path: Path, metrics: dict[str, float | int]) -> None:
    """Write one experiment's metrics as a two-column CSV."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "value"])
        writer.writerows(metrics.items())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate D5.1 projection update."
    )
    parser.add_argument("--samples", type=int, default=240)
    parser.add_argument("--rank", type=int, default=100)
    parser.add_argument("--delete-count", type=int, default=20)
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument("--deletion-seed", type=int, default=123)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "d51_metrics.csv",
    )
    args = parser.parse_args()

    metrics = run_experiment(
        n_samples=args.samples,
        initial_rank=args.rank,
        delete_count=args.delete_count,
        data_seed=args.data_seed,
        deletion_seed=args.deletion_seed,
    )
    write_metrics(args.output, metrics)

    print("D5.1 single-deletion validation")
    print("-" * 52)
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:38s}: {value:.6e}")
        else:
            print(f"{key:38s}: {value}")
    print(f"\nCSV written to: {args.output}")


if __name__ == "__main__":
    main()
