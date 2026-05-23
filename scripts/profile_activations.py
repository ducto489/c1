from __future__ import annotations

import argparse
from pathlib import Path

import torch

from d1.analysis.plots import plot_activation_breakdown
from d1.model.transformer import D1Transformer, TransformerConfig
from d1.profiling.activation_profiler import ActivationProfiler
from d1.profiling.memory_utils import write_csv_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=8)
    parser.add_argument("--ffn-hidden-size", type=int, default=1024)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, default=Path("results/activation_breakdown.csv"))
    parser.add_argument("--figure-output", type=Path, default=Path("figures/activation_breakdown.png"))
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
    model = D1Transformer(config).to(device)
    model.eval()
    tokens = torch.randint(0, config.vocab_size, (args.batch_size, args.seq_len), device=device)
    with ActivationProfiler(model, config_id=f"layers{config.num_layers}_hidden{config.hidden_size}_seq{args.seq_len}") as profiler:
        model(tokens)
    rows = profiler.summary_records()
    write_csv_rows(args.output, rows, fieldnames=list(rows[0].keys()))
    plot_activation_breakdown(args.output, args.figure_output)


if __name__ == "__main__":
    main()
