from __future__ import annotations

import argparse
from pathlib import Path

from d1.analysis.baseline_merge import merge_baseline_csvs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, default=Path("results/baseline_gpu.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merge_baseline_csvs(input_paths=args.input, output_path=args.output)


if __name__ == "__main__":
    main()
