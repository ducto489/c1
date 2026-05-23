from __future__ import annotations

import argparse
from pathlib import Path

import torch

from d1.benchmark import benchmark_single_device
from d1.model.transformer import TransformerConfig
from d1.profiling.memory_utils import write_csv_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ffn-hidden-size", type=int, default=1024)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--policy-plan-json", type=Path)
    parser.add_argument(
        "--include-grouped-recompute",
        action="store_true",
        help="Also measure attention_recompute, ffn_recompute, and attention_ffn_recompute grouped checkpoint baselines.",
    )
    parser.add_argument(
        "--include-uniform-offload",
        action="store_true",
        help="Also emit the current uniform_offload runtime-primitive smoke row.",
    )
    parser.add_argument(
        "--include-stream-offload",
        action="store_true",
        help="Also emit uniform_offload_hooks and uniform_offload_streams rows for side-by-side offload comparison.",
    )
    parser.add_argument("--output", type=Path, default=Path("results/baseline.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TransformerConfig(
        num_layers=args.num_layers,
        hidden_size=args.hidden_size,
        num_heads=args.num_heads,
        ffn_hidden_size=args.ffn_hidden_size,
        max_seq_len=args.seq_len,
    )
    device = torch.device(args.device)
    rows = []
    policy_names = ["save_all", "full_layer_recompute"]
    if args.include_grouped_recompute:
        policy_names.extend(["attention_recompute", "ffn_recompute", "attention_ffn_recompute"])
    if args.include_uniform_offload:
        policy_names.append("uniform_offload")
    if args.include_stream_offload:
        policy_names.extend(["uniform_offload_hooks", "uniform_offload_streams"])
    if args.policy_plan_json is not None:
        policy_names.append("planned_selective_recompute")
    for policy_name in policy_names:
        metrics = benchmark_single_device(
            config,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            policy_name=policy_name,
            policy_plan_path=args.policy_plan_json,
            warmup_steps=args.warmup_steps,
            measure_steps=args.steps,
            device=device,
        )
        rows.append(metrics.to_row())
    write_csv_rows(args.output, rows, fieldnames=list(rows[0].keys()))


if __name__ == "__main__":
    main()
