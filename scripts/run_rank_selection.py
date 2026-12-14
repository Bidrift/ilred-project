"""D5.2 experiment template for exact rank selection."""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the D5.2 rank-selection experiment."
    )
    parser.add_argument("--ranks", nargs="+", type=int, default=[12, 30, 100])
    parser.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args()

    raise NotImplementedError(
        "TODO: implement D5.2 digits experiment for ranks "
        f"{args.ranks} at tolerance {args.tolerance}"
    )


if __name__ == "__main__":
    main()
