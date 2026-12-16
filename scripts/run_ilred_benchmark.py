"""Compare ILRED-BASIC and ILRED-FAST with a full eigendecomposition."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ilred_basic import initialize_basic, run_basic  # noqa: E402
from ilred_common import eigendecompose_small  # noqa: E402
from ilred_fast import initialize_fast, reconstruct_q, run_fast  # noqa: E402


def run_benchmark(
    size: int = 120,
    initial_fraction: float = 0.9,
    initial_rank: int = 24,
    seed: int = 42,
    eps: float = 1e-8,
    eps_lambda: float = 1e-8,
) -> dict[str, float | int]:
    """Run sequential additions on a reproducible synthetic PSD matrix."""
    if size < 2:
        raise ValueError("size must be at least 2")
    if not 0.0 < initial_fraction < 1.0:
        raise ValueError("initial_fraction must be between 0 and 1")
    initial_size = int(size * initial_fraction)
    if initial_size < 1:
        raise ValueError("initial_fraction leaves no initial vertices")
    if not 1 <= initial_rank <= initial_size:
        raise ValueError("initial_rank must be between 1 and initial_size")

    rng = np.random.default_rng(seed)
    samples = rng.standard_normal((size, size))
    matrix = samples @ samples.T / size
    initial_Q, initial_S = initialize_basic(
        matrix[:initial_size, :initial_size],
        initial_rank,
    )
    additions = [
        (matrix[:index, index].copy(), float(matrix[index, index]))
        for index in range(initial_size, size)
    ]

    start = perf_counter()
    basic_Q, basic_S = run_basic(
        (initial_Q.copy(), initial_S.copy()),
        additions,
        eps,
        eps_lambda,
    )
    basic_seconds = perf_counter() - start

    start = perf_counter()
    fast_state = run_fast(
        initialize_fast(initial_Q, initial_S),
        additions,
        eps,
        eps_lambda,
    )
    fast_seconds = perf_counter() - start
    fast_Q = reconstruct_q(fast_state[0], fast_state[2])

    exact_values, exact_vectors = eigendecompose_small(matrix)
    basic_approximation = basic_Q @ basic_S @ basic_Q.T
    fast_approximation = fast_Q @ fast_state[1] @ fast_Q.T
    matrix_norm = np.linalg.norm(matrix, ord="fro")
    basic_rank = min(basic_Q.shape[1], exact_vectors.shape[1])
    fast_rank = min(fast_Q.shape[1], exact_vectors.shape[1])

    def relative_error(approximation: np.ndarray) -> float:
        return float(
            np.linalg.norm(matrix - approximation, ord="fro") / matrix_norm
        )

    return {
        "size": size,
        "initial_size": initial_size,
        "initial_rank": initial_rank,
        "basic_final_rank": basic_Q.shape[1],
        "fast_final_rank": fast_Q.shape[1],
        "basic_seconds": basic_seconds,
        "fast_seconds": fast_seconds,
        "basic_reconstruction_error": relative_error(basic_approximation),
        "fast_reconstruction_error": relative_error(fast_approximation),
        "basic_eigenvalue_error": float(
            np.linalg.norm(
                np.diag(basic_S) - exact_values[: basic_Q.shape[1]]
            )
        ),
        "fast_eigenvalue_error": float(
            np.linalg.norm(
                np.diag(fast_state[1]) - exact_values[: fast_Q.shape[1]]
            )
        ),
        "basic_subspace_error": float(
            np.linalg.norm(
                basic_Q @ basic_Q.T
                - exact_vectors[:, :basic_rank] @ exact_vectors[:, :basic_rank].T,
                ord="fro",
            )
        ),
        "fast_subspace_error": float(
            np.linalg.norm(
                fast_Q @ fast_Q.T
                - exact_vectors[:, :fast_rank] @ exact_vectors[:, :fast_rank].T,
                ord="fro",
            )
        ),
        "basic_fast_relative_difference": float(
            np.linalg.norm(basic_approximation - fast_approximation, ord="fro")
            / max(np.linalg.norm(basic_approximation, ord="fro"), np.finfo(float).tiny)
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark ILRED-BASIC and ILRED-FAST against full EIG."
    )
    parser.add_argument("--size", type=int, default=120)
    parser.add_argument("--initial-fraction", type=float, default=0.9)
    parser.add_argument("--rank", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--eps-lambda", type=float, default=1e-8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    metrics = run_benchmark(
        size=args.size,
        initial_fraction=args.initial_fraction,
        initial_rank=args.rank,
        seed=args.seed,
        eps=args.eps,
        eps_lambda=args.eps_lambda,
    )
    for name, value in metrics.items():
        print(f"{name:38s}: {value:.6e}" if isinstance(value, float) else f"{name:38s}: {value}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(metrics))
            writer.writeheader()
            writer.writerow(metrics)
        print(f"\nMetrics written to: {args.output}")


if __name__ == "__main__":
    main()
