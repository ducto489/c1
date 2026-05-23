from __future__ import annotations

import argparse
from pathlib import Path

import torch

from d1.benchmark import benchmark_pipeline_bubble
from d1.model.transformer import TransformerConfig
from d1.profiling.memory_utils import write_csv_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=512)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ffn-hidden-size", type=int, default=2048)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--microbatch-count", type=int, default=2)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--device0", default="cuda:0" if torch.cuda.device_count() > 0 else "cpu")
    parser.add_argument("--device1", default="cuda:1" if torch.cuda.device_count() > 1 else "cpu")
    parser.add_argument("--output", type=Path, default=Path("results/pipeline_bubble.csv"))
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
    metrics = benchmark_pipeline_bubble(
        config,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        microbatch_count=args.microbatch_count,
        warmup_steps=args.warmup_steps,
        measure_steps=args.steps,
        device0=torch.device(args.device0),
        device1=torch.device(args.device1),
    )
    row = metrics.to_row()
    write_csv_rows(args.output, [row], fieldnames=list(row.keys()))


if __name__ == "__main__":
    main()
