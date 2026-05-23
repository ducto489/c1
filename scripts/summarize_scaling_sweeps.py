from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

from d1.profiling.memory_utils import write_csv_rows


POLICY_ORDER = [
    "save_all",
    "full_layer_recompute",
    "attention_recompute",
    "ffn_recompute",
    "attention_ffn_recompute",
    "uniform_offload",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-csv", type=Path, default=Path("results/scaling_sweep_seq.csv"))
    parser.add_argument("--layers-csv", type=Path, default=Path("results/scaling_sweep_layers.csv"))
    parser.add_argument("--hidden-csv", type=Path, default=Path("results/scaling_sweep_hidden.csv"))
    parser.add_argument("--summary-output", type=Path, default=Path("results/scaling_summary.csv"))
    parser.add_argument("--seq-figure-output", type=Path, default=Path("figures/scaling_seq_memory_time.png"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for csv_path in [args.seq_csv, args.layers_csv, args.hidden_csv]:
        rows.extend(load_rows(csv_path))
    summary_rows = summarize(rows)
    write_csv_rows(args.summary_output, summary_rows, fieldnames=list(summary_rows[0].keys()))
    plot_sequence_summary(summary_rows, args.seq_figure_output)


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def summarize(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, int, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["sweep_name"], int(row["sweep_value"]), row["policy_name"])].append(row)

    summary = []
    for (sweep_name, sweep_value, policy_name), group_rows in sorted(
        grouped.items(),
        key=lambda item: (item[0][0], item[0][1], POLICY_ORDER.index(item[0][2]) if item[0][2] in POLICY_ORDER else 99),
    ):
        measured = [row for row in group_rows if row["oom_flag"] != "True" and row["step_time_ms"]]
        oom_count = sum(row["oom_flag"] == "True" for row in group_rows)
        step_times = [float(row["step_time_ms"]) for row in measured]
        peak_mems = [float(row["peak_memory_gpu0_mb"]) for row in measured]
        summary.append(
            {
                "sweep_name": sweep_name,
                "sweep_value": sweep_value,
                "policy_name": policy_name,
                "repeat_count": len(group_rows),
                "measured_count": len(measured),
                "oom_count": oom_count,
                "step_time_mean_ms": mean(step_times),
                "peak_memory_mean_mb": mean(peak_mems),
                "step_time_min_ms": min(step_times) if step_times else "",
                "peak_memory_min_mb": min(peak_mems) if peak_mems else "",
            }
        )
    return summary


def mean(values: list[float]) -> float | str:
    if not values:
        return ""
    return sum(values) / len(values)


def plot_sequence_summary(summary_rows: list[dict[str, object]], output_path: Path) -> None:
    seq_rows = [row for row in summary_rows if row["sweep_name"] == "seq"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_time, ax_mem) = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
    for policy_name in POLICY_ORDER:
        policy_rows = [row for row in seq_rows if row["policy_name"] == policy_name]
        xs = [int(row["sweep_value"]) for row in policy_rows if row["measured_count"]]
        step = [float(row["step_time_mean_ms"]) for row in policy_rows if row["measured_count"]]
        mem = [float(row["peak_memory_mean_mb"]) for row in policy_rows if row["measured_count"]]
        if not xs:
            continue
        ax_time.plot(xs, step, marker="o", label=policy_name)
        ax_mem.plot(xs, mem, marker="o", label=policy_name)

    for row in seq_rows:
        if int(row["oom_count"]) > 0:
            ax_time.scatter([int(row["sweep_value"])], [0], marker="x", color="black")

    ax_time.set_ylabel("step time mean (ms)")
    ax_time.set_xscale("log", base=2)
    ax_time.grid(True, alpha=0.25)
    ax_time.legend(fontsize=8)
    ax_mem.set_ylabel("peak GPU memory mean (MB)")
    ax_mem.set_xlabel("sequence length")
    ax_mem.set_xscale("log", base=2)
    ax_mem.grid(True, alpha=0.25)
    fig.suptitle("D1 sequence-length scaling on cuda:0")
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
