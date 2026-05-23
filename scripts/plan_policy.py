from __future__ import annotations

import argparse
import json
from pathlib import Path

from d1.planner.cost_model import load_csv_rows
from d1.planner.greedy_3action_policy import Greedy3ActionPlanner
from d1.profiling.memory_utils import ensure_parent_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--activation-csv", type=Path, default=Path("results/activation_breakdown_gpu.csv"))
    parser.add_argument("--transfer-csv", type=Path, default=Path("results/transfer_latency.csv"))
    parser.add_argument("--bubble-csv", type=Path, default=Path("results/pipeline_bubble.csv"))
    parser.add_argument("--memory-budget-mb", type=float, default=512.0)
    parser.add_argument("--small-activation-threshold-mb", type=float, default=1.0)
    parser.add_argument(
        "--runtime-granularity",
        choices=("profile_point", "attention_ffn"),
        default="profile_point",
        help="Planner granularity: profile_point preserves the original tensor-level estimates; attention_ffn emits runtime-compatible grouped recompute decisions.",
    )
    parser.add_argument("--output", type=Path, default=Path("results/policy_plan.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    planner = Greedy3ActionPlanner(
        memory_budget_mb=args.memory_budget_mb,
        small_activation_threshold_mb=args.small_activation_threshold_mb,
        runtime_granularity=args.runtime_granularity,
    )
    result = planner.plan(
        activation_rows=load_csv_rows(args.activation_csv),
        transfer_rows=load_csv_rows(args.transfer_csv),
        bubble_rows=load_csv_rows(args.bubble_csv),
    )
    ensure_parent_dir(args.output)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(result.to_dict(), handle, indent=2)


if __name__ == "__main__":
    main()
