from __future__ import annotations

import argparse
from pathlib import Path

from d1.analysis.plots import plot_policy_comparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/policy_comparison.csv"))
    parser.add_argument("--output", type=Path, default=Path("figures/memory_vs_step_time.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    plot_policy_comparison(args.input, args.output)


if __name__ == "__main__":
    main()
