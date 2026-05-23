from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

from d1.analysis.policy_summary import build_policy_summary_markdown, load_policy_comparison_rows


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_build_policy_summary_markdown_includes_measured_and_estimated_sections(tmp_path: Path) -> None:
    csv_path = tmp_path / "policy_comparison.csv"
    _write_csv(
        csv_path,
        [
            "config_id",
            "policy_name",
            "result_kind",
            "peak_memory_mb",
            "peak_memory_kind",
            "step_time_ms",
            "step_time_kind",
            "tokens_per_sec",
            "estimated_overhead_ms",
            "memory_budget_mb",
            "reference_policy_name",
            "save_count",
            "recompute_count",
            "offload_count",
            "source_baseline_csv",
            "source_policy_plan_json",
            "source_activation_csv",
            "source_transfer_csv",
            "source_bubble_csv",
            "notes",
        ],
        [
            {
                "config_id": "cfg",
                "policy_name": "save_all",
                "result_kind": "measured",
                "peak_memory_mb": 100.0,
                "peak_memory_kind": "measured_peak_gpu0_allocated_mb",
                "step_time_ms": 20.0,
                "step_time_kind": "measured_train_step_ms",
                "tokens_per_sec": 12800.0,
                "estimated_overhead_ms": "",
                "memory_budget_mb": "",
                "reference_policy_name": "",
                "save_count": "",
                "recompute_count": "",
                "offload_count": "",
                "source_baseline_csv": "baseline.csv",
                "source_policy_plan_json": "plan.json",
                "source_activation_csv": "activation.csv",
                "source_transfer_csv": "transfer.csv",
                "source_bubble_csv": "bubble.csv",
                "notes": "",
            },
            {
                "config_id": "cfg",
                "policy_name": "greedy_3action",
                "result_kind": "planner_estimated",
                "peak_memory_mb": 12.5,
                "peak_memory_kind": "planner_estimated_saved_activation_mb",
                "step_time_ms": 21.0,
                "step_time_kind": "save_all_measured_plus_estimated_overhead",
                "tokens_per_sec": 12190.48,
                "estimated_overhead_ms": 1.0,
                "memory_budget_mb": 64.0,
                "reference_policy_name": "save_all",
                "save_count": 2,
                "recompute_count": 1,
                "offload_count": 0,
                "source_baseline_csv": "baseline.csv",
                "source_policy_plan_json": "plan.json",
                "source_activation_csv": "activation.csv",
                "source_transfer_csv": "transfer.csv",
                "source_bubble_csv": "bubble.csv",
                "notes": "estimated from save_all baseline",
            },
        ],
    )

    markdown = build_policy_summary_markdown(load_policy_comparison_rows(csv_path))

    assert "# Policy Summary" in markdown
    assert "## What Is Measured" in markdown
    assert "`save_all`: `20.00 ms/step`" in markdown
    assert "## What Is Estimated" in markdown
    assert "`greedy_3action`: estimated `21.00 ms/step`" in markdown
    assert "Planner action mix at `64.00 MB` budget" in markdown
    assert "## What This Does Not Establish Yet" in markdown
    assert "planner row is an estimate" in markdown


def test_write_policy_summary_script_emits_markdown(tmp_path: Path) -> None:
    csv_path = tmp_path / "policy_comparison.csv"
    output_path = tmp_path / "policy_summary.md"
    _write_csv(
        csv_path,
        [
            "config_id",
            "policy_name",
            "result_kind",
            "peak_memory_mb",
            "peak_memory_kind",
            "step_time_ms",
            "step_time_kind",
            "tokens_per_sec",
            "estimated_overhead_ms",
            "memory_budget_mb",
            "reference_policy_name",
            "save_count",
            "recompute_count",
            "offload_count",
            "source_baseline_csv",
            "source_policy_plan_json",
            "source_activation_csv",
            "source_transfer_csv",
            "source_bubble_csv",
            "notes",
        ],
        [
            {
                "config_id": "cfg",
                "policy_name": "save_all",
                "result_kind": "measured",
                "peak_memory_mb": 100.0,
                "peak_memory_kind": "measured_peak_gpu0_allocated_mb",
                "step_time_ms": 20.0,
                "step_time_kind": "measured_train_step_ms",
                "tokens_per_sec": 12800.0,
                "estimated_overhead_ms": "",
                "memory_budget_mb": "",
                "reference_policy_name": "",
                "save_count": "",
                "recompute_count": "",
                "offload_count": "",
                "source_baseline_csv": "baseline.csv",
                "source_policy_plan_json": "plan.json",
                "source_activation_csv": "activation.csv",
                "source_transfer_csv": "transfer.csv",
                "source_bubble_csv": "bubble.csv",
                "notes": "",
            },
            {
                "config_id": "cfg",
                "policy_name": "greedy_3action",
                "result_kind": "planner_estimated",
                "peak_memory_mb": 12.5,
                "peak_memory_kind": "planner_estimated_saved_activation_mb",
                "step_time_ms": 21.0,
                "step_time_kind": "save_all_measured_plus_estimated_overhead",
                "tokens_per_sec": 12190.48,
                "estimated_overhead_ms": 1.0,
                "memory_budget_mb": 64.0,
                "reference_policy_name": "save_all",
                "save_count": 2,
                "recompute_count": 1,
                "offload_count": 0,
                "source_baseline_csv": "baseline.csv",
                "source_policy_plan_json": "plan.json",
                "source_activation_csv": "activation.csv",
                "source_transfer_csv": "transfer.csv",
                "source_bubble_csv": "bubble.csv",
                "notes": "",
            },
        ],
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run(
        [
            sys.executable,
            "scripts/write_policy_summary.py",
            "--input",
            str(csv_path),
            "--output",
            str(output_path),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        env=env,
    )

    content = output_path.read_text(encoding="utf-8")
    assert "## What Is Measured" in content
    assert "## What Is Estimated" in content
    assert "## What This Does Not Establish Yet" in content
