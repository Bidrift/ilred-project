"""D5.3 experiment template for repeated vertex deletions."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the D5.3 repeated-deletion experiment."
    )
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--delete-count", type=int, default=10)
    parser.add_argument("--spare", nargs="+", type=int, default=[0, 5, 20])
    args = parser.parse_args()

    raise NotImplementedError(
        "TODO: implement D5.3 repeated deletion for "
        f"{args.steps} steps, {args.delete_count} vertices per step, "
        f"and spare capacities {args.spare}"
    )


if __name__ == "__main__":
    main()
