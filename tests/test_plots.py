from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

from d1.analysis.plots import plot_oom_regime_policy_bars, plot_policy_comparison


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_plot_policy_comparison_writes_png(tmp_path: Path) -> None:
    csv_path = tmp_path / "policy_comparison.csv"
    output_path = tmp_path / "policy_comparison.png"
    _write_csv(
        csv_path,
        ["policy_name", "result_kind", "max_peak_memory_mb", "step_time_ms"],
        [
            {"policy_name": "save_all", "result_kind": "measured", "max_peak_memory_mb": 100.0, "step_time_ms": 20.0},
            {"policy_name": "full_layer_recompute", "result_kind": "measured", "max_peak_memory_mb": 90.0, "step_time_ms": 25.0},
            {"policy_name": "greedy_3action", "result_kind": "planner_estimated", "max_peak_memory_mb": 40.0, "step_time_ms": 21.0},
        ],
    )

    plot_policy_comparison(csv_path, output_path)

    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_plot_oom_regime_policy_bars_writes_png(tmp_path: Path) -> None:
    output_path = tmp_path / "oom_policy_bars.png"

    plot_oom_regime_policy_bars(output_path)

    assert output_path.exists()
    assert output_path.stat().st_size > 0


def test_plot_policy_comparison_script_writes_png(tmp_path: Path) -> None:
    csv_path = tmp_path / "policy_comparison.csv"
    output_path = tmp_path / "policy_comparison.png"
    _write_csv(
        csv_path,
        ["policy_name", "result_kind", "max_peak_memory_mb", "step_time_ms"],
        [
            {"policy_name": "save_all", "result_kind": "measured", "max_peak_memory_mb": 100.0, "step_time_ms": 20.0},
            {"policy_name": "greedy_3action", "result_kind": "planner_estimated", "max_peak_memory_mb": 40.0, "step_time_ms": 21.0},
        ],
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run(
        [
            sys.executable,
            "scripts/plot_policy_comparison.py",
            "--input",
            str(csv_path),
            "--output",
            str(output_path),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        env=env,
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0
