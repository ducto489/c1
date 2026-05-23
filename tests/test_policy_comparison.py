from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from d1.analysis.policy_comparison import compare_policies, comparison_fieldnames


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_compare_policies_emits_measured_and_estimated_rows() -> None:
    rows = compare_policies(
        baseline_rows=[
            {
                "config_id": "cfg",
                "model_name": "d1_transformer",
                "num_layers": 4,
                "hidden_size": 256,
                "microbatch_count": 1,
                "policy_name": "save_all",
                "pipeline_degree": 1,
                "batch_size": 2,
                "seq_len": 128,
                "peak_memory_gpu0_mb": 100.0,
                "peak_memory_gpu1_mb": 0.0,
                "step_time_ms": 20.0,
                "tokens_per_sec": 12800.0,
                "notes": "",
            },
            {
                "config_id": "cfg",
                "model_name": "d1_transformer",
                "num_layers": 4,
                "hidden_size": 256,
                "microbatch_count": 1,
                "policy_name": "full_layer_recompute",
                "pipeline_degree": 1,
                "batch_size": 2,
                "seq_len": 128,
                "peak_memory_gpu0_mb": 110.0,
                "peak_memory_gpu1_mb": 0.0,
                "step_time_ms": 25.0,
                "tokens_per_sec": 10240.0,
                "notes": "checkpoint baseline",
            },
            {
                "config_id": "cfg",
                "model_name": "d1_transformer",
                "num_layers": 4,
                "hidden_size": 256,
                "microbatch_count": 1,
                "policy_name": "attention_recompute",
                "pipeline_degree": 1,
                "batch_size": 2,
                "seq_len": 128,
                "peak_memory_gpu0_mb": 104.0,
                "peak_memory_gpu1_mb": 0.0,
                "step_time_ms": 21.0,
                "tokens_per_sec": 12190.47,
                "notes": "attention grouped checkpoint",
            },
            {
                "config_id": "cfg",
                "model_name": "d1_transformer",
                "num_layers": 4,
                "hidden_size": 256,
                "microbatch_count": 1,
                "policy_name": "ffn_recompute",
                "pipeline_degree": 1,
                "batch_size": 2,
                "seq_len": 128,
                "peak_memory_gpu0_mb": 103.0,
                "peak_memory_gpu1_mb": 0.0,
                "step_time_ms": 23.0,
                "tokens_per_sec": 11130.43,
                "notes": "ffn grouped checkpoint",
            },
            {
                "config_id": "cfg",
                "model_name": "d1_transformer",
                "num_layers": 4,
                "hidden_size": 256,
                "microbatch_count": 1,
                "policy_name": "attention_ffn_recompute",
                "pipeline_degree": 1,
                "batch_size": 2,
                "seq_len": 128,
                "peak_memory_gpu0_mb": 106.0,
                "peak_memory_gpu1_mb": 0.0,
                "step_time_ms": 24.0,
                "tokens_per_sec": 10666.67,
                "notes": "attention+ffn grouped checkpoint",
            },
            {
                "config_id": "cfg",
                "model_name": "d1_transformer",
                "num_layers": 4,
                "hidden_size": 256,
                "microbatch_count": 1,
                "policy_name": "uniform_offload",
                "pipeline_degree": 1,
                "batch_size": 2,
                "seq_len": 128,
                "peak_memory_gpu0_mb": 101.0,
                "peak_memory_gpu1_mb": 0.0,
                "step_time_ms": 26.0,
                "tokens_per_sec": 9846.15,
                "notes": "offload runtime primitive smoke",
            },
            {
                "config_id": "cfg",
                "model_name": "d1_transformer",
                "num_layers": 4,
                "hidden_size": 256,
                "microbatch_count": 1,
                "policy_name": "planned_selective_recompute",
                "pipeline_degree": 1,
                "batch_size": 2,
                "seq_len": 128,
                "peak_memory_gpu0_mb": 105.0,
                "peak_memory_gpu1_mb": 0.0,
                "step_time_ms": 22.0,
                "tokens_per_sec": 11636.36,
                "notes": "runtime selective checkpoint",
            },
            {
                "config_id": "cfg_pp2",
                "model_name": "d1_transformer_pipeline",
                "num_layers": 8,
                "hidden_size": 512,
                "microbatch_count": 2,
                "policy_name": "save_all",
                "pipeline_degree": 2,
                "batch_size": 4,
                "seq_len": 512,
                "peak_memory_gpu0_mb": 999.0,
                "peak_memory_gpu1_mb": 500.0,
                "step_time_ms": 900.0,
                "tokens_per_sec": 2000.0,
                "notes": "pipeline row should be ignored",
            },
        ],
        plan_payload={
            "config_id": "cfg",
            "memory_budget_mb": 64.0,
            "estimated_peak_memory_mb": 12.5,
            "estimated_overhead_ms": 3.0,
            "policy": [
                {"action": "save"},
                {"action": "save"},
                {"layer_id": 1, "submodule_name": "qkv_projection_output", "action": "recompute"},
                {"layer_id": 2, "submodule_name": "ffn_intermediate", "action": "recompute"},
                {"layer_id": 2, "submodule_name": "ffn_output", "action": "recompute"},
            ],
        },
        source_baseline_csv="baseline.csv",
        source_policy_plan_json="policy_plan.json",
        source_activation_csv="activation.csv",
        source_transfer_csv="transfer.csv",
        source_bubble_csv="bubble.csv",
    )

    assert [row["policy_name"] for row in rows] == [
        "save_all",
        "full_layer_recompute",
        "attention_recompute",
        "ffn_recompute",
        "attention_ffn_recompute",
        "uniform_offload",
        "planned_selective_recompute",
        "greedy_3action",
    ]
    assert rows[0]["result_kind"] == "measured"
    assert rows[0]["peak_memory_kind"] == "measured_peak_gpu0_allocated_mb"
    assert rows[0]["model_name"] == "d1_transformer"
    assert rows[0]["max_peak_memory_mb"] == 100.0
    assert rows[0]["memory_reduction_vs_save_all_pct"] == 0.0
    assert rows[0]["overhead_vs_save_all_pct"] == 0.0
    assert rows[1]["notes"] == "checkpoint baseline"
    assert rows[1]["max_peak_memory_mb"] == 110.0
    assert rows[1]["memory_reduction_vs_save_all_pct"] == pytest.approx(-10.0)
    assert rows[1]["overhead_vs_save_all_pct"] == pytest.approx(25.0)
    assert rows[2]["policy_name"] == "attention_recompute"
    assert rows[2]["notes"] == "attention grouped checkpoint"
    assert rows[2]["overhead_vs_save_all_pct"] == pytest.approx(5.0)
    assert rows[5]["result_kind"] == "measured"
    assert rows[5]["policy_name"] == "uniform_offload"
    assert rows[5]["notes"] == "offload runtime primitive smoke"
    assert rows[5]["overhead_vs_save_all_pct"] == pytest.approx(30.0)
    assert rows[6]["result_kind"] == "measured"
    assert rows[6]["step_time_ms"] == 22.0
    assert rows[6]["notes"] == "runtime selective checkpoint"
    assert rows[6]["max_peak_memory_mb"] == 105.0
    assert rows[6]["memory_reduction_vs_save_all_pct"] == pytest.approx(-5.0)
    assert rows[6]["overhead_vs_save_all_pct"] == pytest.approx(10.0)
    assert rows[6]["allocator_peak_memory_mb"] == 105.0
    assert rows[6]["planner_saved_activation_mb"] == 12.5
    assert rows[6]["runtime_checkpoint_units"] == (
        "qkv_projection=[1]; attention_core=[]; attention_projection=[]; ffn=[2]"
    )
    assert rows[7]["result_kind"] == "planner_estimated"
    assert rows[7]["peak_memory_mb"] == 12.5
    assert rows[7]["peak_memory_gpu0_mb"] == 12.5
    assert rows[7]["peak_memory_gpu1_mb"] == 0.0
    assert rows[7]["max_peak_memory_mb"] == 12.5
    assert rows[7]["allocator_peak_memory_mb"] == ""
    assert rows[7]["planner_saved_activation_mb"] == 12.5
    assert rows[7]["runtime_checkpoint_units"] == (
        "qkv_projection=[1]; attention_core=[]; attention_projection=[]; ffn=[2]"
    )
    assert rows[7]["step_time_ms"] == 23.0
    assert rows[7]["estimated_overhead_ms"] == 3.0
    assert rows[7]["tokens_per_sec"] == pytest.approx((2 * 128) / (23.0 / 1000.0))
    assert rows[7]["memory_reduction_vs_save_all_pct"] == pytest.approx(87.5)
    assert rows[7]["overhead_vs_save_all_pct"] == pytest.approx(15.0)
    assert rows[7]["save_count"] == 2
    assert rows[7]["recompute_count"] == 3
    assert rows[7]["offload_count"] == 0
    assert rows[7]["source_transfer_csv"] == "transfer.csv"
    assert "save=2" in str(rows[7]["notes"])


def test_compare_policies_requires_single_device_baselines() -> None:
    with pytest.raises(ValueError, match="expected exactly one"):
        compare_policies(
            baseline_rows=[
                {
                    "config_id": "cfg",
                    "model_name": "d1_transformer",
                    "num_layers": 4,
                    "hidden_size": 256,
                    "microbatch_count": 1,
                    "policy_name": "save_all",
                    "pipeline_degree": 2,
                    "batch_size": 2,
                    "seq_len": 128,
                    "peak_memory_gpu0_mb": 100.0,
                    "peak_memory_gpu1_mb": 0.0,
                    "step_time_ms": 20.0,
                    "tokens_per_sec": 12800.0,
                    "notes": "",
                }
            ],
            plan_payload={
                "config_id": "cfg",
                "memory_budget_mb": 64.0,
                "estimated_peak_memory_mb": 12.5,
                "estimated_overhead_ms": 3.0,
                "policy": [],
            },
            source_baseline_csv="baseline.csv",
            source_policy_plan_json="policy_plan.json",
        )


def test_compare_policies_script_emits_csv(tmp_path: Path) -> None:
    baseline_csv = tmp_path / "baseline.csv"
    plan_json = tmp_path / "policy_plan.json"
    activation_csv = tmp_path / "activation.csv"
    transfer_csv = tmp_path / "transfer.csv"
    bubble_csv = tmp_path / "bubble.csv"
    output_csv = tmp_path / "policy_comparison.csv"

    _write_csv(
        baseline_csv,
        [
            "config_id",
            "model_name",
            "num_layers",
            "hidden_size",
            "microbatch_count",
            "policy_name",
            "pipeline_degree",
            "batch_size",
            "seq_len",
            "peak_memory_gpu0_mb",
            "peak_memory_gpu1_mb",
            "step_time_ms",
            "tokens_per_sec",
            "notes",
        ],
        [
            {
                "config_id": "cfg",
                "model_name": "d1_transformer",
                "num_layers": 4,
                "hidden_size": 256,
                "microbatch_count": 1,
                "policy_name": "save_all",
                "pipeline_degree": 1,
                "batch_size": 2,
                "seq_len": 128,
                "peak_memory_gpu0_mb": 100.0,
                "peak_memory_gpu1_mb": 0.0,
                "step_time_ms": 20.0,
                "tokens_per_sec": 12800.0,
                "notes": "",
            },
            {
                "config_id": "cfg",
                "model_name": "d1_transformer",
                "num_layers": 4,
                "hidden_size": 256,
                "microbatch_count": 1,
                "policy_name": "full_layer_recompute",
                "pipeline_degree": 1,
                "batch_size": 2,
                "seq_len": 128,
                "peak_memory_gpu0_mb": 110.0,
                "peak_memory_gpu1_mb": 0.0,
                "step_time_ms": 25.0,
                "tokens_per_sec": 10240.0,
                "notes": "",
            },
        ],
    )
    plan_json.write_text(
        json.dumps(
            {
                "config_id": "cfg",
                "memory_budget_mb": 64.0,
                "estimated_peak_memory_mb": 12.5,
                "estimated_overhead_ms": 3.0,
                "policy": [{"action": "save"}, {"action": "offload"}],
            }
        ),
        encoding="utf-8",
    )
    _write_csv(activation_csv, ["config_id"], [{"config_id": "cfg"}])
    _write_csv(transfer_csv, ["path"], [{"path": "gpu0_to_cpu"}])
    _write_csv(bubble_csv, ["estimated_bubble_ms"], [{"estimated_bubble_ms": 5.0}])

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run(
        [
            sys.executable,
            "scripts/compare_policies.py",
            "--baseline-csv",
            str(baseline_csv),
            "--policy-plan-json",
            str(plan_json),
            "--activation-csv",
            str(activation_csv),
            "--transfer-csv",
            str(transfer_csv),
            "--bubble-csv",
            str(bubble_csv),
            "--output",
            str(output_csv),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        env=env,
    )

    with output_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert rows[0]["policy_name"] == "save_all"
    assert rows[2]["policy_name"] == "greedy_3action"
    assert rows[2]["result_kind"] == "planner_estimated"
    assert rows[2]["memory_budget_mb"] == "64.0"
    assert rows[2]["offload_count"] == "1"
    assert rows[2]["max_peak_memory_mb"] == "12.5"
    assert rows[2]["memory_reduction_vs_save_all_pct"] == "87.5"
    assert rows[2]["overhead_vs_save_all_pct"] == "15.0"
    assert rows[2]["source_activation_csv"] == str(activation_csv)
    assert rows[2]["step_time_kind"] == "save_all_measured_plus_estimated_overhead"
    assert list(rows[0].keys()) == comparison_fieldnames()
