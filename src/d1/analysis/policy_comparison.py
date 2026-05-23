from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from d1.planner.cost_model import load_csv_rows


@dataclass(slots=True)
class PolicyComparisonRow:
    config_id: str
    policy_name: str
    model_name: str
    num_layers: int
    hidden_size: int
    seq_len: int
    batch_size: int
    microbatch_count: int
    pipeline_degree: int
    result_kind: str
    peak_memory_gpu0_mb: float
    peak_memory_gpu1_mb: float
    max_peak_memory_mb: float
    peak_memory_mb: float
    peak_memory_kind: str
    allocator_peak_memory_mb: float | None
    planner_saved_activation_mb: float | None
    runtime_checkpoint_units: str
    step_time_ms: float
    step_time_kind: str
    tokens_per_sec: float | None
    memory_reduction_vs_save_all_pct: float
    overhead_vs_save_all_pct: float
    estimated_overhead_ms: float | None
    memory_budget_mb: float | None
    reference_policy_name: str
    save_count: int | None
    recompute_count: int | None
    offload_count: int | None
    source_baseline_csv: str
    source_policy_plan_json: str
    source_activation_csv: str
    source_transfer_csv: str
    source_bubble_csv: str
    notes: str

    def to_row(self) -> dict[str, object]:
        row = asdict(self)
        return {key: ("" if value is None else value) for key, value in row.items()}


def comparison_fieldnames() -> list[str]:
    return list(PolicyComparisonRow.__dataclass_fields__.keys())


def load_policy_plan(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError("policy plan json must contain an object")
    return payload


def compare_policies(
    *,
    baseline_rows: list[Mapping[str, object]],
    plan_payload: Mapping[str, object],
    source_baseline_csv: str,
    source_policy_plan_json: str,
    source_activation_csv: str = "",
    source_transfer_csv: str = "",
    source_bubble_csv: str = "",
) -> list[dict[str, object]]:
    config_id = str(plan_payload["config_id"])
    save_all = _find_baseline_row(baseline_rows, config_id=config_id, policy_name="save_all")
    full_recompute = _find_baseline_row(baseline_rows, config_id=config_id, policy_name="full_layer_recompute")

    plan_rows = plan_payload.get("policy")
    if not isinstance(plan_rows, list):
        raise ValueError("policy plan must include a list under 'policy'")
    action_counts = Counter(str(entry["action"]) for entry in plan_rows)

    save_all_max_peak_mb = _max_peak_memory_mb(save_all)
    estimated_overhead_ms = float(plan_payload["estimated_overhead_ms"])
    estimated_step_time_ms = float(save_all["step_time_ms"]) + estimated_overhead_ms
    tokens_per_step = float(save_all["batch_size"]) * float(save_all["seq_len"])
    estimated_tokens_per_sec = 0.0 if estimated_step_time_ms == 0.0 else tokens_per_step / (estimated_step_time_ms / 1000.0)
    memory_budget_mb = float(plan_payload["memory_budget_mb"])
    estimated_peak_memory_mb = float(plan_payload["estimated_peak_memory_mb"])
    runtime_checkpoint_units = _runtime_checkpoint_units(plan_rows)

    planner_notes = (
        "estimated from measured save_all baseline plus planner overhead; "
        f"actions save={action_counts.get('save', 0)}, "
        f"recompute={action_counts.get('recompute', 0)}, "
        f"offload={action_counts.get('offload', 0)}"
    )

    rows = [
        _measured_row(
            baseline_row=save_all,
            source_baseline_csv=source_baseline_csv,
            source_policy_plan_json=source_policy_plan_json,
            source_activation_csv=source_activation_csv,
            source_transfer_csv=source_transfer_csv,
            source_bubble_csv=source_bubble_csv,
            save_all_max_peak_mb=save_all_max_peak_mb,
            save_all_step_time_ms=float(save_all["step_time_ms"]),
            planner_saved_activation_mb=None,
            runtime_checkpoint_units="",
        ),
        _measured_row(
            baseline_row=full_recompute,
            source_baseline_csv=source_baseline_csv,
            source_policy_plan_json=source_policy_plan_json,
            source_activation_csv=source_activation_csv,
            source_transfer_csv=source_transfer_csv,
            source_bubble_csv=source_bubble_csv,
            save_all_max_peak_mb=save_all_max_peak_mb,
            save_all_step_time_ms=float(save_all["step_time_ms"]),
            planner_saved_activation_mb=None,
            runtime_checkpoint_units="",
        ),
    ]
    optional_measured_policy_names = [
        "attention_recompute",
        "ffn_recompute",
        "attention_ffn_recompute",
        "uniform_offload",
        "planned_selective_recompute",
    ]
    for policy_name in optional_measured_policy_names:
        baseline_row = _find_optional_baseline_row(
            baseline_rows,
            config_id=config_id,
            policy_name=policy_name,
        )
        if baseline_row is None:
            continue
        rows.append(
            _measured_row(
                baseline_row=baseline_row,
                source_baseline_csv=source_baseline_csv,
                source_policy_plan_json=source_policy_plan_json,
                source_activation_csv=source_activation_csv,
                source_transfer_csv=source_transfer_csv,
                source_bubble_csv=source_bubble_csv,
                save_all_max_peak_mb=save_all_max_peak_mb,
                save_all_step_time_ms=float(save_all["step_time_ms"]),
                planner_saved_activation_mb=estimated_peak_memory_mb
                if policy_name == "planned_selective_recompute"
                else None,
                runtime_checkpoint_units=runtime_checkpoint_units
                if policy_name == "planned_selective_recompute"
                else "",
            )
        )
    rows.append(
        PolicyComparisonRow(
            config_id=config_id,
            policy_name="greedy_3action",
            model_name=str(save_all["model_name"]),
            num_layers=int(save_all["num_layers"]),
            hidden_size=int(save_all["hidden_size"]),
            seq_len=int(save_all["seq_len"]),
            batch_size=int(save_all["batch_size"]),
            microbatch_count=int(save_all["microbatch_count"]),
            pipeline_degree=int(save_all["pipeline_degree"]),
            result_kind="planner_estimated",
            peak_memory_gpu0_mb=estimated_peak_memory_mb,
            peak_memory_gpu1_mb=0.0,
            max_peak_memory_mb=estimated_peak_memory_mb,
            peak_memory_mb=estimated_peak_memory_mb,
            peak_memory_kind="planner_estimated_saved_activation_mb",
            allocator_peak_memory_mb=None,
            planner_saved_activation_mb=estimated_peak_memory_mb,
            runtime_checkpoint_units=runtime_checkpoint_units,
            step_time_ms=estimated_step_time_ms,
            step_time_kind="save_all_measured_plus_estimated_overhead",
            tokens_per_sec=estimated_tokens_per_sec,
            memory_reduction_vs_save_all_pct=_memory_reduction_pct(
                reference_peak_mb=save_all_max_peak_mb,
                candidate_peak_mb=estimated_peak_memory_mb,
            ),
            overhead_vs_save_all_pct=_overhead_pct(
                reference_step_time_ms=float(save_all["step_time_ms"]),
                candidate_step_time_ms=estimated_step_time_ms,
            ),
            estimated_overhead_ms=estimated_overhead_ms,
            memory_budget_mb=memory_budget_mb,
            reference_policy_name="save_all",
            save_count=action_counts.get("save", 0),
            recompute_count=action_counts.get("recompute", 0),
            offload_count=action_counts.get("offload", 0),
            source_baseline_csv=source_baseline_csv,
            source_policy_plan_json=source_policy_plan_json,
            source_activation_csv=source_activation_csv,
            source_transfer_csv=source_transfer_csv,
            source_bubble_csv=source_bubble_csv,
            notes=planner_notes,
        ).to_row()
    )
    return rows


def load_and_compare_policies(
    *,
    baseline_csv: Path,
    policy_plan_json: Path,
    activation_csv: Path | None = None,
    transfer_csv: Path | None = None,
    bubble_csv: Path | None = None,
) -> list[dict[str, object]]:
    return compare_policies(
        baseline_rows=load_csv_rows(baseline_csv),
        plan_payload=load_policy_plan(policy_plan_json),
        source_baseline_csv=str(baseline_csv),
        source_policy_plan_json=str(policy_plan_json),
        source_activation_csv="" if activation_csv is None else str(activation_csv),
        source_transfer_csv="" if transfer_csv is None else str(transfer_csv),
        source_bubble_csv="" if bubble_csv is None else str(bubble_csv),
    )


def _find_baseline_row(
    rows: list[Mapping[str, object]],
    *,
    config_id: str,
    policy_name: str,
) -> Mapping[str, object]:
    baseline_row = _find_optional_baseline_row(rows, config_id=config_id, policy_name=policy_name)
    if baseline_row is None:
        raise ValueError(
            f"expected exactly one pipeline_degree=1 baseline row for config_id={config_id} policy_name={policy_name}, "
            "found 0"
        )
    return baseline_row


def _find_optional_baseline_row(
    rows: list[Mapping[str, object]],
    *,
    config_id: str,
    policy_name: str,
) -> Mapping[str, object] | None:
    matches = [
        row
        for row in rows
        if str(row["config_id"]) == config_id
        and str(row["policy_name"]) == policy_name
        and int(row["pipeline_degree"]) == 1
    ]
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(
            f"expected exactly one pipeline_degree=1 baseline row for config_id={config_id} policy_name={policy_name}, "
            f"found {len(matches)}"
        )
    return matches[0]


def _measured_row(
    *,
    baseline_row: Mapping[str, object],
    source_baseline_csv: str,
    source_policy_plan_json: str,
    source_activation_csv: str,
    source_transfer_csv: str,
    source_bubble_csv: str,
    save_all_max_peak_mb: float,
    save_all_step_time_ms: float,
    planner_saved_activation_mb: float | None,
    runtime_checkpoint_units: str,
) -> dict[str, object]:
    max_peak_memory_mb = _max_peak_memory_mb(baseline_row)
    return PolicyComparisonRow(
        config_id=str(baseline_row["config_id"]),
        policy_name=str(baseline_row["policy_name"]),
        model_name=str(baseline_row["model_name"]),
        num_layers=int(baseline_row["num_layers"]),
        hidden_size=int(baseline_row["hidden_size"]),
        seq_len=int(baseline_row["seq_len"]),
        batch_size=int(baseline_row["batch_size"]),
        microbatch_count=int(baseline_row["microbatch_count"]),
        pipeline_degree=int(baseline_row["pipeline_degree"]),
        result_kind="measured",
        peak_memory_gpu0_mb=float(baseline_row["peak_memory_gpu0_mb"]),
        peak_memory_gpu1_mb=float(baseline_row["peak_memory_gpu1_mb"]),
        max_peak_memory_mb=max_peak_memory_mb,
        peak_memory_mb=max_peak_memory_mb,
        peak_memory_kind="measured_peak_gpu0_allocated_mb",
        allocator_peak_memory_mb=max_peak_memory_mb,
        planner_saved_activation_mb=planner_saved_activation_mb,
        runtime_checkpoint_units=runtime_checkpoint_units,
        step_time_ms=float(baseline_row["step_time_ms"]),
        step_time_kind="measured_train_step_ms",
        tokens_per_sec=float(baseline_row["tokens_per_sec"]),
        memory_reduction_vs_save_all_pct=_memory_reduction_pct(
            reference_peak_mb=save_all_max_peak_mb,
            candidate_peak_mb=max_peak_memory_mb,
        ),
        overhead_vs_save_all_pct=_overhead_pct(
            reference_step_time_ms=save_all_step_time_ms,
            candidate_step_time_ms=float(baseline_row["step_time_ms"]),
        ),
        estimated_overhead_ms=None,
        memory_budget_mb=None,
        reference_policy_name="",
        save_count=None,
        recompute_count=None,
        offload_count=None,
        source_baseline_csv=source_baseline_csv,
        source_policy_plan_json=source_policy_plan_json,
        source_activation_csv=source_activation_csv,
        source_transfer_csv=source_transfer_csv,
        source_bubble_csv=source_bubble_csv,
        notes=str(baseline_row.get("notes", "")),
    ).to_row()
def _max_peak_memory_mb(row: Mapping[str, object]) -> float:
    return max(float(row["peak_memory_gpu0_mb"]), float(row["peak_memory_gpu1_mb"]))


def _memory_reduction_pct(*, reference_peak_mb: float, candidate_peak_mb: float) -> float:
    if reference_peak_mb == 0.0:
        return 0.0
    return ((reference_peak_mb - candidate_peak_mb) / reference_peak_mb) * 100.0


def _overhead_pct(*, reference_step_time_ms: float, candidate_step_time_ms: float) -> float:
    if reference_step_time_ms == 0.0:
        return 0.0
    return ((candidate_step_time_ms - reference_step_time_ms) / reference_step_time_ms) * 100.0


def _runtime_checkpoint_units(plan_rows: list[object]) -> str:
    qkv_layers: set[int] = set()
    attention_core_layers: set[int] = set()
    attention_projection_layers: set[int] = set()
    ffn_layers: set[int] = set()
    for raw_entry in plan_rows:
        if not isinstance(raw_entry, Mapping):
            continue
        if str(raw_entry.get("action", "save")) == "save":
            continue
        if "layer_id" not in raw_entry or "submodule_name" not in raw_entry:
            continue
        layer_id = int(raw_entry["layer_id"])
        submodule_name = str(raw_entry["submodule_name"])
        if submodule_name == "qkv_projection_output":
            qkv_layers.add(layer_id)
        elif submodule_name == "attention_output":
            attention_core_layers.add(layer_id)
        elif submodule_name == "attention_projection_output":
            attention_projection_layers.add(layer_id)
        elif submodule_name in {"ffn_intermediate", "ffn_output"}:
            ffn_layers.add(layer_id)
    return (
        f"qkv_projection={sorted(qkv_layers)}; "
        f"attention_core={sorted(attention_core_layers)}; "
        f"attention_projection={sorted(attention_projection_layers)}; "
        f"ffn={sorted(ffn_layers)}"
    )
