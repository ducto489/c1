from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

from d1.planner.greedy_3action_policy import Greedy3ActionPlanner


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def test_small_activation_chooses_save() -> None:
    planner = Greedy3ActionPlanner(
        small_activation_threshold_mb=1.0,
        memory_budget_mb=1.0,
    )

    result = planner.plan(
        activation_rows=[
                {
                    "config_id": "cfg",
                    "layer_id": 0,
                    "submodule_name": "ffn_output",
                    "activation_mb": 0.5,
                    "estimated_recompute_time_ms": 5.0,
                }
        ],
        transfer_rows=[],
        bubble_rows=[{"estimated_bubble_ms": 0.1}],
    )

    assert result.policy[0].action == "save"
    assert "small activation" in result.policy[0].reason


def test_memory_pressure_can_recompute_small_runtime_eligible_activation() -> None:
    planner = Greedy3ActionPlanner(
        small_activation_threshold_mb=1.0,
        memory_budget_mb=1.0,
    )

    result = planner.plan(
        activation_rows=[
                {
                    "config_id": "cfg",
                    "layer_id": -1,
                    "submodule_name": "runtime_ineligible_large",
                    "activation_mb": 0.5,
                    "estimated_recompute_time_ms": 1.0,
                },
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "ffn_intermediate",
                "activation_mb": 0.75,
                "estimated_recompute_time_ms": 0.5,
            },
        ],
        transfer_rows=[
            {"path": "gpu0_to_cpu", "tensor_mb": 1, "p90_ms": 5.0, "mean_ms": 5.0},
            {"path": "cpu_to_gpu0", "tensor_mb": 1, "p90_ms": 5.0, "mean_ms": 5.0},
        ],
        bubble_rows=[{"estimated_bubble_ms": 0.1}],
    )

    actions = {entry.submodule_name: entry.action for entry in result.policy}
    assert actions["runtime_ineligible_large"] == "save"
    assert actions["ffn_intermediate"] == "recompute"


def test_profile_point_runtime_granularity_saves_unsupported_points_under_pressure() -> None:
    planner = Greedy3ActionPlanner(
        small_activation_threshold_mb=1.0,
        memory_budget_mb=1.0,
        runtime_granularity="profile_point",
    )

    result = planner.plan(
        activation_rows=[
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "layernorm_input",
                "activation_mb": 8.0,
                "estimated_recompute_time_ms": 0.1,
            },
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "residual_output",
                "activation_mb": 8.0,
                "estimated_recompute_time_ms": 0.1,
            },
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "attention_output",
                "activation_mb": 2.0,
                "estimated_recompute_time_ms": 0.5,
            },
        ],
        transfer_rows=[
            {"path": "gpu0_to_cpu", "tensor_mb": 8, "p90_ms": 20.0, "mean_ms": 20.0},
            {"path": "cpu_to_gpu0", "tensor_mb": 8, "p90_ms": 20.0, "mean_ms": 20.0},
        ],
        bubble_rows=[{"estimated_bubble_ms": 0.1}],
    )

    actions = {entry.submodule_name: entry.action for entry in result.policy}
    assert actions["layernorm_input"] == "save"
    assert actions["residual_output"] == "save"
    assert actions["attention_output"] == "save"
    assert result.estimated_peak_memory_mb == 18.0
    assert "unsupported by profile-point runtime" in result.policy[0].reason
    assert "budget unreachable" in result.policy[2].reason


def test_profile_point_runtime_granularity_uses_marginal_recompute_selector() -> None:
    planner = Greedy3ActionPlanner(
        small_activation_threshold_mb=0.0,
        memory_budget_mb=15.0,
        runtime_granularity="profile_point",
    )

    result = planner.plan(
        activation_rows=[
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "layernorm_input",
                "activation_mb": 8.0,
                "estimated_recompute_time_ms": 0.1,
            },
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "qkv_projection_output",
                "activation_mb": 4.0,
                "estimated_recompute_time_ms": 8.0,
            },
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "ffn_intermediate",
                "activation_mb": 3.0,
                "estimated_recompute_time_ms": 1.0,
            },
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "attention_output",
                "activation_mb": 3.0,
                "estimated_recompute_time_ms": 6.0,
            },
        ],
        transfer_rows=[
            {"path": "gpu0_to_cpu", "tensor_mb": 8, "p90_ms": 20.0, "mean_ms": 20.0},
            {"path": "cpu_to_gpu0", "tensor_mb": 8, "p90_ms": 20.0, "mean_ms": 20.0},
        ],
        bubble_rows=[{"estimated_bubble_ms": 0.1}],
    )

    actions = {entry.submodule_name: entry.action for entry in result.policy}
    assert actions["layernorm_input"] == "save"
    assert actions["ffn_intermediate"] == "recompute"
    assert actions["qkv_projection_output"] == "save"
    assert actions["attention_output"] == "save"
    assert result.estimated_peak_memory_mb == 15.0
    assert result.estimated_overhead_ms == 1.0
    assert "marginal selector" in result.policy[2].reason


def test_profile_point_runtime_granularity_ranks_ffn_as_runtime_group() -> None:
    planner = Greedy3ActionPlanner(
        small_activation_threshold_mb=0.0,
        memory_budget_mb=14.0,
        runtime_granularity="profile_point",
    )

    result = planner.plan(
        activation_rows=[
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "layernorm_input",
                "activation_mb": 8.0,
                "estimated_recompute_time_ms": 0.1,
            },
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "qkv_projection_output",
                "activation_mb": 3.0,
                "estimated_recompute_time_ms": 2.0,
            },
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "ffn_intermediate",
                "activation_mb": 3.0,
                "estimated_recompute_time_ms": 1.0,
            },
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "ffn_output",
                "activation_mb": 3.0,
                "estimated_recompute_time_ms": 100.0,
            },
        ],
        transfer_rows=[
            {"path": "gpu0_to_cpu", "tensor_mb": 8, "p90_ms": 20.0, "mean_ms": 20.0},
            {"path": "cpu_to_gpu0", "tensor_mb": 8, "p90_ms": 20.0, "mean_ms": 20.0},
        ],
        bubble_rows=[{"estimated_bubble_ms": 0.1}],
    )

    actions = {entry.submodule_name: entry.action for entry in result.policy}
    assert actions["qkv_projection_output"] == "recompute"
    assert actions["ffn_intermediate"] == "save"
    assert actions["ffn_output"] == "save"
    assert result.estimated_peak_memory_mb == 14.0
    assert result.estimated_overhead_ms == 2.0
    assert "runtime unit qkv_projection" in result.policy[1].reason


def test_profile_point_runtime_granularity_does_not_recompute_when_budget_is_unreachable() -> None:
    planner = Greedy3ActionPlanner(
        small_activation_threshold_mb=0.0,
        memory_budget_mb=4.0,
        runtime_granularity="profile_point",
    )

    result = planner.plan(
        activation_rows=[
            {
                "config_id": "cfg",
                "layer_id": -1,
                "submodule_name": "logits_or_lm_head_output",
                "activation_mb": 16.0,
                "estimated_recompute_time_ms": 0.1,
            },
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "ffn_intermediate",
                "activation_mb": 8.0,
                "estimated_recompute_time_ms": 1.0,
            },
        ],
        transfer_rows=[
            {"path": "gpu0_to_cpu", "tensor_mb": 8, "p90_ms": 20.0, "mean_ms": 20.0},
            {"path": "cpu_to_gpu0", "tensor_mb": 8, "p90_ms": 20.0, "mean_ms": 20.0},
        ],
        bubble_rows=[{"estimated_bubble_ms": 0.1}],
    )

    actions = {entry.submodule_name: entry.action for entry in result.policy}
    assert actions["logits_or_lm_head_output"] == "save"
    assert actions["ffn_intermediate"] == "save"
    assert result.estimated_peak_memory_mb == 24.0
    assert result.estimated_overhead_ms == 0.0
    assert "budget unreachable" in result.policy[1].reason


def test_attention_ffn_runtime_granularity_groups_supported_points_and_saves_unsupported() -> None:
    planner = Greedy3ActionPlanner(
        small_activation_threshold_mb=1.0,
        memory_budget_mb=1.0,
        runtime_granularity="attention_ffn",
    )

    result = planner.plan(
        activation_rows=[
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "qkv_projection_output",
                "activation_mb": 0.75,
                "estimated_recompute_time_ms": 0.3,
            },
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "attention_output",
                "activation_mb": 0.25,
                "estimated_recompute_time_ms": 0.2,
            },
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "ffn_intermediate",
                "activation_mb": 1.0,
                "estimated_recompute_time_ms": 0.4,
            },
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "residual_output",
                "activation_mb": 8.0,
                "estimated_recompute_time_ms": 0.1,
            },
        ],
        transfer_rows=[
            {"path": "gpu0_to_cpu", "tensor_mb": 1, "p90_ms": 5.0, "mean_ms": 5.0},
            {"path": "cpu_to_gpu0", "tensor_mb": 1, "p90_ms": 5.0, "mean_ms": 5.0},
        ],
        bubble_rows=[{"estimated_bubble_ms": 0.1}],
    )

    actions = {entry.submodule_name: entry.action for entry in result.policy}
    assert actions["qkv_projection_output"] == "recompute"
    assert actions["attention_output"] == "recompute"
    assert actions["ffn_intermediate"] == "recompute"
    assert actions["residual_output"] == "save"
    assert result.estimated_peak_memory_mb == 8.0
    assert result.estimated_overhead_ms == 0.9
    assert "runtime attention group" in result.policy[0].reason
    assert "unsupported by attention/FFN runtime" in result.policy[3].reason


def test_cheap_recompute_chooses_recompute() -> None:
    planner = Greedy3ActionPlanner(memory_budget_mb=100.0)

    result = planner.plan(
        activation_rows=[
                {
                    "config_id": "cfg",
                    "layer_id": 0,
                    "submodule_name": "ffn_intermediate",
                    "activation_mb": 8.0,
                    "estimated_recompute_time_ms": 3.0,
                }
        ],
        transfer_rows=[
            {"path": "gpu0_to_cpu", "tensor_mb": 8, "p90_ms": 8.0, "mean_ms": 8.0},
            {"path": "cpu_to_gpu0", "tensor_mb": 8, "p90_ms": 8.0, "mean_ms": 8.0},
        ],
        bubble_rows=[{"estimated_bubble_ms": 2.0}],
    )

    assert result.policy[0].action == "recompute"
    assert "cheaper than offload" in result.policy[0].reason


def test_transfer_fitting_bubble_chooses_offload() -> None:
    planner = Greedy3ActionPlanner(memory_budget_mb=100.0)

    result = planner.plan(
        activation_rows=[
                {
                    "config_id": "cfg",
                    "layer_id": 1,
                    "submodule_name": "attention_output",
                    "activation_mb": 4.0,
                    "estimated_recompute_time_ms": 10.0,
                }
        ],
        transfer_rows=[
            {"path": "gpu0_to_cpu", "tensor_mb": 4, "p90_ms": 2.0, "mean_ms": 2.0},
            {"path": "cpu_to_gpu0", "tensor_mb": 4, "p90_ms": 2.0, "mean_ms": 2.0},
        ],
        bubble_rows=[{"estimated_bubble_ms": 5.0}],
    )

    assert result.policy[0].action == "offload"
    assert "fits within bubble" in result.policy[0].reason


def test_runtime_ineligible_activation_chooses_save() -> None:
    planner = Greedy3ActionPlanner(memory_budget_mb=1.0)

    result = planner.plan(
        activation_rows=[
            {
                "config_id": "cfg",
                "layer_id": -1,
                "submodule_name": "logits_or_lm_head_output",
                "activation_mb": 64.0,
                "estimated_recompute_time_ms": 1.0,
            }
        ],
        transfer_rows=[
            {"path": "gpu0_to_cpu", "tensor_mb": 64, "p90_ms": 20.0, "mean_ms": 20.0},
            {"path": "cpu_to_gpu0", "tensor_mb": 64, "p90_ms": 20.0, "mean_ms": 20.0},
        ],
        bubble_rows=[{"estimated_bubble_ms": 0.1}],
    )

    assert result.policy[0].action == "save"
    assert "not executable by current runtime" in result.policy[0].reason


def test_fallback_respects_memory_pressure() -> None:
    planner = Greedy3ActionPlanner(memory_budget_mb=12.0)

    result = planner.plan(
        activation_rows=[
                {
                    "config_id": "cfg",
                    "layer_id": 0,
                    "submodule_name": "qkv_projection_output",
                    "activation_mb": 10.0,
                    "estimated_recompute_time_ms": 80.0,
                },
                {
                    "config_id": "cfg",
                    "layer_id": 1,
                    "submodule_name": "ffn_intermediate",
                    "activation_mb": 10.0,
                    "estimated_recompute_time_ms": 80.0,
                },
        ],
        transfer_rows=[
            {"path": "gpu0_to_cpu", "tensor_mb": 10, "p90_ms": 30.0, "mean_ms": 30.0},
            {"path": "cpu_to_gpu0", "tensor_mb": 10, "p90_ms": 30.0, "mean_ms": 30.0},
        ],
        bubble_rows=[{"estimated_bubble_ms": 5.0}],
    )

    actions = {entry.submodule_name: entry.action for entry in result.policy}
    assert actions["qkv_projection_output"] == "recompute"
    assert actions["ffn_intermediate"] == "save"


def test_plan_policy_script_emits_required_json(tmp_path: Path) -> None:
    activation_csv = tmp_path / "activation.csv"
    transfer_csv = tmp_path / "transfer.csv"
    bubble_csv = tmp_path / "bubble.csv"
    output_json = tmp_path / "plan.json"

    _write_csv(
        activation_csv,
        [
            "config_id",
            "layer_id",
            "submodule_name",
            "activation_mb",
            "estimated_recompute_time_ms",
        ],
        [
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "small",
                "activation_mb": 0.5,
                "estimated_recompute_time_ms": 1.0,
            },
            {
                "config_id": "cfg",
                "layer_id": 1,
                "submodule_name": "large",
                "activation_mb": 4.0,
                "estimated_recompute_time_ms": 9.0,
            },
        ],
    )
    _write_csv(
        transfer_csv,
        ["path", "tensor_mb", "p90_ms", "mean_ms"],
        [
            {"path": "gpu0_to_cpu", "tensor_mb": 4, "p90_ms": 2.0, "mean_ms": 2.0},
            {"path": "cpu_to_gpu0", "tensor_mb": 4, "p90_ms": 2.0, "mean_ms": 2.0},
        ],
    )
    _write_csv(
        bubble_csv,
        ["estimated_bubble_ms"],
        [{"estimated_bubble_ms": 5.0}],
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run(
        [
            sys.executable,
            "scripts/plan_policy.py",
            "--activation-csv",
            str(activation_csv),
            "--transfer-csv",
            str(transfer_csv),
            "--bubble-csv",
            str(bubble_csv),
            "--memory-budget-mb",
            "32",
            "--runtime-granularity",
            "profile_point",
            "--output",
            str(output_json),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        env=env,
    )

    payload = json.loads(output_json.read_text(encoding="utf-8"))

    assert payload["config_id"] == "cfg"
    assert payload["memory_budget_mb"] == 32.0
    assert len(payload["policy"]) == 2
    assert {entry["action"] for entry in payload["policy"]} <= {"save", "recompute", "offload"}
    assert "estimated_peak_memory_mb" in payload
    assert "estimated_overhead_ms" in payload
    assert all("reason" in entry for entry in payload["policy"])


def test_plan_policy_script_supports_attention_ffn_runtime_granularity(tmp_path: Path) -> None:
    activation_csv = tmp_path / "activation.csv"
    transfer_csv = tmp_path / "transfer.csv"
    bubble_csv = tmp_path / "bubble.csv"
    output_json = tmp_path / "plan.json"

    _write_csv(
        activation_csv,
        [
            "config_id",
            "layer_id",
            "submodule_name",
            "activation_mb",
            "estimated_recompute_time_ms",
        ],
        [
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "qkv_projection_output",
                "activation_mb": 2.0,
                "estimated_recompute_time_ms": 1.0,
            },
            {
                "config_id": "cfg",
                "layer_id": 0,
                "submodule_name": "layernorm_input",
                "activation_mb": 2.0,
                "estimated_recompute_time_ms": 0.1,
            },
        ],
    )
    _write_csv(
        transfer_csv,
        ["path", "tensor_mb", "p90_ms", "mean_ms"],
        [
            {"path": "gpu0_to_cpu", "tensor_mb": 2, "p90_ms": 4.0, "mean_ms": 4.0},
            {"path": "cpu_to_gpu0", "tensor_mb": 2, "p90_ms": 4.0, "mean_ms": 4.0},
        ],
    )
    _write_csv(bubble_csv, ["estimated_bubble_ms"], [{"estimated_bubble_ms": 1.0}])

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run(
        [
            sys.executable,
            "scripts/plan_policy.py",
            "--activation-csv",
            str(activation_csv),
            "--transfer-csv",
            str(transfer_csv),
            "--bubble-csv",
            str(bubble_csv),
            "--memory-budget-mb",
            "1",
            "--runtime-granularity",
            "attention_ffn",
            "--output",
            str(output_json),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        env=env,
    )

    payload = json.loads(output_json.read_text(encoding="utf-8"))

    actions = {entry["submodule_name"]: entry["action"] for entry in payload["policy"]}
    assert actions["qkv_projection_output"] == "recompute"
    assert actions["layernorm_input"] == "save"
