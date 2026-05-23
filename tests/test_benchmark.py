from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from d1.benchmark import baseline_row, benchmark_single_device, estimate_pipeline_bubble, pipeline_bubble_row
from d1.model.transformer import TransformerConfig


def test_baseline_row_contains_required_metrics() -> None:
    row = baseline_row(
        config_id="cfg",
        model_name="toy",
        num_layers=4,
        hidden_size=128,
        seq_len=64,
        batch_size=2,
        microbatch_count=1,
        pipeline_degree=1,
        policy_name="save_all",
        peak_memory_gpu0_mb=10.0,
        peak_memory_gpu1_mb=0.0,
        step_time_ms=5.0,
        tokens_per_sec=25600.0,
        notes="",
    )

    assert row["config_id"] == "cfg"
    assert row["policy_name"] == "save_all"
    assert row["step_time_ms"] == 5.0
    assert "peak_memory_gpu0_mb" in row


def test_pipeline_bubble_row_contains_required_metrics() -> None:
    row = pipeline_bubble_row(
        config_id="cfg_pp2",
        model_name="toy_pipeline",
        num_layers=8,
        hidden_size=256,
        seq_len=128,
        batch_size=4,
        microbatch_count=2,
        pipeline_degree=2,
        stage0_forward_ms=10.0,
        stage1_forward_ms=14.0,
        sequential_forward_ms=24.0,
        estimated_pipeline_forward_ms=19.0,
        estimated_bubble_ms=5.0,
        estimated_bubble_fraction=5.0 / 24.0,
        backward_ms=9.0,
        total_step_ms=33.0,
        peak_memory_gpu0_mb=100.0,
        peak_memory_gpu1_mb=120.0,
        notes="",
    )

    assert row["config_id"] == "cfg_pp2"
    assert row["estimated_bubble_ms"] == 5.0
    assert row["microbatch_count"] == 2
    assert "estimated_bubble_fraction" in row


def test_estimate_pipeline_bubble_uses_fill_drain_gap() -> None:
    sequential_forward_ms, estimated_pipeline_forward_ms, estimated_bubble_ms, estimated_bubble_fraction = estimate_pipeline_bubble(
        10.0,
        14.0,
        microbatch_count=2,
    )

    assert sequential_forward_ms == 24.0
    assert estimated_pipeline_forward_ms == 19.0
    assert estimated_bubble_ms == 5.0
    assert estimated_bubble_fraction == pytest.approx(5.0 / 24.0)


def test_benchmark_single_device_requires_matching_plan_config(tmp_path) -> None:
    plan_path = tmp_path / "policy_plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "config_id": "different_cfg",
                "policy": [{"layer_id": 0, "submodule_name": "ffn_intermediate", "action": "recompute"}],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="does not match benchmark config_id"):
        benchmark_single_device(
            TransformerConfig(
                vocab_size=64,
                num_layers=1,
                hidden_size=16,
                num_heads=4,
                ffn_hidden_size=32,
                max_seq_len=16,
                dropout=0.0,
            ),
            batch_size=1,
            seq_len=8,
            policy_name="planned_selective_recompute",
            policy_plan_path=plan_path,
            warmup_steps=0,
            measure_steps=1,
            device=torch.device("cpu"),
        )


def test_benchmark_single_device_notes_submodule_checkpoint_sets(tmp_path) -> None:
    config = TransformerConfig(
        vocab_size=64,
        num_layers=2,
        hidden_size=16,
        num_heads=4,
        ffn_hidden_size=32,
        max_seq_len=16,
        dropout=0.0,
    )
    plan_path = tmp_path / "policy_plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "config_id": "layers2_hidden16_seq8",
                "policy": [
                    {"layer_id": 0, "submodule_name": "attention_output", "action": "recompute"},
                    {"layer_id": 1, "submodule_name": "ffn_intermediate", "action": "recompute"},
                    {"layer_id": 1, "submodule_name": "residual_output", "action": "offload"},
                ],
            }
        ),
        encoding="utf-8",
    )

    metrics = benchmark_single_device(
        config,
        batch_size=1,
        seq_len=8,
        policy_name="planned_selective_recompute",
        policy_plan_path=plan_path,
        warmup_steps=0,
        measure_steps=1,
        device=torch.device("cpu"),
    )

    assert "checkpoint_qkv_projection_layers=[]" in metrics.notes
    assert "checkpoint_attention_core_layers=[0]" in metrics.notes
    assert "checkpoint_attention_projection_layers=[]" in metrics.notes
    assert "checkpoint_attention_layers=[0]" not in metrics.notes
    assert "checkpoint_ffn_layers=[1]" in metrics.notes
    assert "unsupported_entries=['1:residual_output:offload']" in metrics.notes
    assert "checkpoint_layers=" not in metrics.notes


def test_benchmark_single_device_supports_grouped_recompute_policies() -> None:
    config = TransformerConfig(
        vocab_size=64,
        num_layers=2,
        hidden_size=16,
        num_heads=4,
        ffn_hidden_size=32,
        max_seq_len=16,
        dropout=0.0,
    )

    attention_metrics = benchmark_single_device(
        config,
        batch_size=1,
        seq_len=8,
        policy_name="attention_recompute",
        warmup_steps=0,
        measure_steps=1,
        device=torch.device("cpu"),
    )
    ffn_metrics = benchmark_single_device(
        config,
        batch_size=1,
        seq_len=8,
        policy_name="ffn_recompute",
        warmup_steps=0,
        measure_steps=1,
        device=torch.device("cpu"),
    )
    attention_ffn_metrics = benchmark_single_device(
        config,
        batch_size=1,
        seq_len=8,
        policy_name="attention_ffn_recompute",
        warmup_steps=0,
        measure_steps=1,
        device=torch.device("cpu"),
    )

    assert attention_metrics.notes == "checkpoint_attention_layers=[0, 1]; checkpoint_ffn_layers=[]"
    assert ffn_metrics.notes == "checkpoint_attention_layers=[]; checkpoint_ffn_layers=[0, 1]"
    assert attention_ffn_metrics.notes == "checkpoint_attention_layers=[0, 1]; checkpoint_ffn_layers=[0, 1]"


def test_uniform_offload_policy_smoke_is_reported() -> None:
    config = TransformerConfig(
        vocab_size=64,
        num_layers=1,
        hidden_size=16,
        num_heads=4,
        ffn_hidden_size=32,
        max_seq_len=16,
        dropout=0.0,
    )

    metrics = benchmark_single_device(
        config,
        batch_size=1,
        seq_len=8,
        policy_name="uniform_offload",
        warmup_steps=0,
        measure_steps=1,
        device=torch.device("cpu"),
    )

    assert metrics.policy_name == "uniform_offload"
    assert "uniform saved-tensor offload via saved_tensors_hooks" in metrics.notes
    assert "offloaded_tensors=0" in metrics.notes


def test_uniform_offload_hook_policy_name_is_reported() -> None:
    config = TransformerConfig(
        vocab_size=64,
        num_layers=1,
        hidden_size=16,
        num_heads=4,
        ffn_hidden_size=32,
        max_seq_len=16,
        dropout=0.0,
    )

    metrics = benchmark_single_device(
        config,
        batch_size=1,
        seq_len=8,
        policy_name="uniform_offload_hooks",
        warmup_steps=0,
        measure_steps=1,
        device=torch.device("cpu"),
    )

    assert metrics.policy_name == "uniform_offload_hooks"
    assert "uniform saved-tensor offload via saved_tensors_hooks" in metrics.notes
    assert "offloaded_tensors=0" in metrics.notes


def test_uniform_offload_stream_policy_name_is_reported() -> None:
    config = TransformerConfig(
        vocab_size=64,
        num_layers=1,
        hidden_size=16,
        num_heads=4,
        ffn_hidden_size=32,
        max_seq_len=16,
        dropout=0.0,
    )

    metrics = benchmark_single_device(
        config,
        batch_size=1,
        seq_len=8,
        policy_name="uniform_offload_streams",
        warmup_steps=0,
        measure_steps=1,
        device=torch.device("cpu"),
    )

    assert metrics.policy_name == "uniform_offload_streams"
    assert "uniform saved-tensor offload via dedicated CUDA streams" in metrics.notes
    assert "offloaded_tensors=0" in metrics.notes


def test_run_baseline_1gpu_script_can_include_grouped_recompute_rows(tmp_path: Path) -> None:
    output_csv = tmp_path / "baseline.csv"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")

    subprocess.run(
        [
            sys.executable,
            "scripts/run_baseline_1gpu.py",
            "--device",
            "cpu",
            "--num-layers",
            "1",
            "--hidden-size",
            "16",
            "--num-heads",
            "4",
            "--ffn-hidden-size",
            "32",
            "--seq-len",
            "8",
            "--batch-size",
            "1",
            "--warmup-steps",
            "0",
            "--steps",
            "1",
            "--include-grouped-recompute",
            "--output",
            str(output_csv),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        env=env,
    )

    with output_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert [row["policy_name"] for row in rows] == [
        "save_all",
        "full_layer_recompute",
        "attention_recompute",
        "ffn_recompute",
        "attention_ffn_recompute",
    ]


def test_run_baseline_1gpu_script_can_include_stream_offload_rows(tmp_path: Path) -> None:
    output_csv = tmp_path / "baseline.csv"
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")

    subprocess.run(
        [
            sys.executable,
            "scripts/run_baseline_1gpu.py",
            "--device",
            "cpu",
            "--num-layers",
            "1",
            "--hidden-size",
            "16",
            "--num-heads",
            "4",
            "--ffn-hidden-size",
            "32",
            "--seq-len",
            "8",
            "--batch-size",
            "1",
            "--warmup-steps",
            "0",
            "--steps",
            "1",
            "--include-stream-offload",
            "--output",
            str(output_csv),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        env=env,
    )

    with output_csv.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert [row["policy_name"] for row in rows] == [
        "save_all",
        "full_layer_recompute",
        "uniform_offload_hooks",
        "uniform_offload_streams",
    ]
