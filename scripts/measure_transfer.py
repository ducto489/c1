from __future__ import annotations

import argparse
from pathlib import Path

import torch

from d1.profiling.memory_utils import write_csv_rows
from d1.profiling.transfer_profiler import benchmark_transfer, require_cuda_devices


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes-mb", type=int, nargs="+", default=[16, 32, 64, 128, 256])
    parser.add_argument("--num-trials", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("results/transfer_latency.csv"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    require_cuda_devices(2)
    paths = [
        ("gpu0_to_cpu", torch.device("cuda:0"), torch.device("cpu")),
        ("cpu_to_gpu0", torch.device("cpu"), torch.device("cuda:0")),
        ("gpu1_to_cpu", torch.device("cuda:1"), torch.device("cpu")),
        ("cpu_to_gpu1", torch.device("cpu"), torch.device("cuda:1")),
        ("gpu0_to_gpu1", torch.device("cuda:0"), torch.device("cuda:1")),
        ("gpu1_to_gpu0", torch.device("cuda:1"), torch.device("cuda:0")),
    ]
    rows = []
    for tensor_mb in args.sizes_mb:
        for path_name, source_device, target_device in paths:
            measurement = benchmark_transfer(
                path_name=path_name,
                tensor_mb=tensor_mb,
                source_device=source_device,
                target_device=target_device,
                num_trials=args.num_trials,
            )
            rows.append(measurement.to_row())
    write_csv_rows(args.output, rows, fieldnames=list(rows[0].keys()))


if __name__ == "__main__":
    main()
