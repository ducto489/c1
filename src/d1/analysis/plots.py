from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from d1.profiling.memory_utils import ensure_parent_dir


def plot_activation_breakdown(csv_path: Path, output_path: Path) -> None:
    frame = pd.read_csv(csv_path)
    grouped = frame.groupby("submodule_name", as_index=False)["activation_mb"].mean().sort_values("activation_mb", ascending=False)
    ensure_parent_dir(output_path)
    plt.figure(figsize=(10, 5))
    plt.bar(grouped["submodule_name"], grouped["activation_mb"])
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("Mean activation MB")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_policy_comparison(csv_path: Path, output_path: Path) -> None:
    frame = pd.read_csv(csv_path)
    required_columns = {"policy_name", "result_kind", "step_time_ms"}
    missing_columns = required_columns - set(frame.columns)
    if missing_columns:
        raise ValueError(f"policy comparison csv missing columns: {sorted(missing_columns)}")
    peak_memory_column = "max_peak_memory_mb" if "max_peak_memory_mb" in frame.columns else "peak_memory_mb"
    if peak_memory_column not in frame.columns:
        raise ValueError("policy comparison csv missing columns: ['max_peak_memory_mb' or 'peak_memory_mb']")

    ensure_parent_dir(output_path)
    plt.figure(figsize=(8, 5))

    style_by_kind = {
        "measured": {"color": "#1f77b4", "marker": "o", "label": "measured"},
        "planner_estimated": {"color": "#ff7f0e", "marker": "s", "label": "planner estimated"},
    }
    used_labels: set[str] = set()

    for _, row in frame.iterrows():
        result_kind = str(row["result_kind"])
        style = style_by_kind.get(result_kind, {"color": "#7f7f7f", "marker": "x", "label": result_kind})
        label = style["label"] if style["label"] not in used_labels else None
        if label is not None:
            used_labels.add(label)
        plt.scatter(
            float(row[peak_memory_column]),
            float(row["step_time_ms"]),
            color=style["color"],
            marker=style["marker"],
            s=80,
            label=label,
        )
        plt.annotate(
            str(row["policy_name"]),
            (float(row[peak_memory_column]), float(row["step_time_ms"])),
            textcoords="offset points",
            xytext=(6, 6),
            ha="left",
        )

    plt.xlabel("Peak memory (MB)")
    plt.ylabel("Step time (ms)")
    plt.title("Memory vs step time")
    if used_labels:
        plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_oom_regime_policy_bars(output_path: Path) -> None:
    """Plot the seq=4096 policy comparison used in the follow-up memo."""
    policies = [
        "full_layer_recompute",
        "planned_selective_recompute",
        "uniform_offload_hooks",
        "uniform_offload_streams",
    ]
    step_time_ms = [1976.97, 1936.38, 35158.09, 33461.31]
    step_time_stderr_ms = [6.98, 4.32, 184.71, 4.82]
    peak_memory_mb = [15619.80, 17157.80, 14963.64, 14963.64]
    colors = ["#4c78a8", "#54a24b", "#e45756", "#f58518"]

    ensure_parent_dir(output_path)
    fig, (time_ax, memory_ax) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)

    time_ax.bar(policies, step_time_ms, yerr=step_time_stderr_ms, capsize=4, color=colors)
    time_ax.set_yscale("log")
    time_ax.set_ylabel("Step time (ms, log; stderr)")
    time_ax.set_title("OOM-pressure regime: seq=4096, layers=8, hidden=1024")
    time_ax.text(
        -0.35,
        54000,
        "save_all: OOM in 3/3 repeats",
        fontsize=10,
        color="#333333",
    )
    for index, value in enumerate(step_time_ms):
        label = f"{value / 1000:.2f}s" if value >= 1000 else f"{value:.0f}ms"
        time_ax.annotate(label, (index, value), textcoords="offset points", xytext=(0, 4), ha="center")

    memory_ax.bar(policies, peak_memory_mb, color=colors)
    memory_ax.set_ylabel("Peak GPU memory (MB)")
    memory_ax.set_ylim(0, max(peak_memory_mb) * 1.18)
    for index, value in enumerate(peak_memory_mb):
        memory_ax.annotate(f"{value / 1024:.1f}GB", (index, value), textcoords="offset points", xytext=(0, 4), ha="center")

    memory_ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_selective_scaling_summary(output_path: Path) -> None:
    """Plot selective recompute against save_all and full recompute at measured scaling points."""
    labels = ["seq=2048", "layers=16", "hidden=1024"]
    save_all = [749.75, 506.01, 306.12]
    full_recompute = [879.16, 616.90, 377.13]
    selective = [707.50, 512.24, 311.22]

    ensure_parent_dir(output_path)
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x_positions = list(range(len(labels)))
    width = 0.24
    series = [
        ("save_all", save_all, "#4c78a8", -width),
        ("full_layer_recompute", full_recompute, "#f58518", 0.0),
        ("planned_selective_recompute", selective, "#54a24b", width),
    ]
    for name, values, color, offset in series:
        xs = [x + offset for x in x_positions]
        ax.bar(xs, values, width=width, label=name, color=color)
        for x, value in zip(xs, values, strict=True):
            ax.annotate(f"{value:.0f}", (x, value), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=9)

    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Step time (ms)")
    ax.set_title("Runtime selective recompute at non-toy scaling points")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
