from __future__ import annotations

import argparse
from pathlib import Path

from d1.analysis.policy_summary import write_policy_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/policy_comparison.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/policy_summary.md"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    write_policy_summary(input_csv=args.input, output_md=args.output)


if __name__ == "__main__":
    main()
