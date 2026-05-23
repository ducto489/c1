from __future__ import annotations

import argparse
import csv
from pathlib import Path

from d1.analysis.policy_comparison import comparison_fieldnames, load_and_compare_policies
from d1.profiling.memory_utils import ensure_parent_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-csv", type=Path, default=Path("results/baseline_gpu.csv"))
    parser.add_argument("--policy-plan-json", type=Path, default=Path("results/policy_plan.json"))
    parser.add_argument("--activation-csv", type=Path, default=Path("results/activation_breakdown_gpu.csv"))
    parser.add_argument("--transfer-csv", type=Path, default=Path("results/transfer_latency.csv"))
    parser.add_argument("--bubble-csv", type=Path, default=Path("results/pipeline_bubble.csv"))
    parser.add_argument("--output", type=Path, default=Path("results/policy_comparison.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_and_compare_policies(
        baseline_csv=args.baseline_csv,
        policy_plan_json=args.policy_plan_json,
        activation_csv=args.activation_csv,
        transfer_csv=args.transfer_csv,
        bubble_csv=args.bubble_csv,
    )
    ensure_parent_dir(args.output)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=comparison_fieldnames())
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


if __name__ == "__main__":
    main()
