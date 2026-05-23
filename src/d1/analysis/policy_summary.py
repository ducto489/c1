from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


@dataclass(slots=True)
class PolicySummaryRow:
    config_id: str
    policy_name: str
    result_kind: str
    peak_memory_mb: float
    peak_memory_kind: str
    allocator_peak_memory_mb: float | None
    planner_saved_activation_mb: float | None
    runtime_checkpoint_units: str
    step_time_ms: float
    step_time_kind: str
    tokens_per_sec: float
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


def load_policy_comparison_rows(path: Path) -> list[PolicySummaryRow]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [_parse_row(row) for row in reader]


def build_policy_summary_markdown(rows: list[PolicySummaryRow]) -> str:
    if not rows:
        raise ValueError("policy comparison csv must contain at least one row")

    measured_rows = [row for row in rows if row.result_kind == "measured"]
    estimated_rows = [row for row in rows if row.result_kind == "planner_estimated"]
    if not measured_rows:
        raise ValueError("policy comparison csv must contain at least one measured row")
    if not estimated_rows:
        raise ValueError("policy comparison csv must contain at least one planner_estimated row")

    config_id = rows[0].config_id
    baseline_source = measured_rows[0].source_baseline_csv
    plan_source = estimated_rows[0].source_policy_plan_json
    estimated = estimated_rows[0]

    lines = [
        "# Policy Summary",
        "",
        f"Config: `{config_id}`",
        "",
        f"Measured baselines come from `{baseline_source}`. Planner estimates come from `{plan_source}` and inherit transfer, activation, and bubble assumptions from the linked source artifacts.",
        "",
        "## What Is Measured",
        "",
    ]

    for row in measured_rows:
        line = (
            f"- `{row.policy_name}`: `{row.step_time_ms:.2f} ms/step`, `{row.tokens_per_sec:.2f} tokens/s`, "
            f"`{row.peak_memory_mb:.2f} MB` peak memory (`{row.peak_memory_kind}`)"
        )
        if row.planner_saved_activation_mb is not None:
            line += f", `{row.planner_saved_activation_mb:.2f} MB` planner saved-activation memory"
        if row.runtime_checkpoint_units:
            line += f", runtime units `{row.runtime_checkpoint_units}`"
        lines.append(line)

    lines.extend(
        [
            "",
            "## What Is Estimated",
            "",
            (
                f"- `{estimated.policy_name}`: estimated `{estimated.step_time_ms:.2f} ms/step`, "
                f"`{estimated.tokens_per_sec:.2f} tokens/s`, `{estimated.peak_memory_mb:.2f} MB` "
                f"under `{estimated.peak_memory_kind}`"
            ),
            f"- Runtime checkpoint units: `{estimated.runtime_checkpoint_units}`",
            (
                f"- Estimate construction: measured `{estimated.reference_policy_name}` baseline plus "
                f"`{_format_optional_float(estimated.estimated_overhead_ms)} ms` planner overhead"
            ),
            (
                f"- Planner action mix at `{_format_optional_float(estimated.memory_budget_mb)} MB` budget: "
                f"`{_format_optional_int(estimated.save_count)}` save, "
                f"`{_format_optional_int(estimated.recompute_count)}` recompute, "
                f"`{_format_optional_int(estimated.offload_count)}` offload"
            ),
        ]
    )

    if estimated.notes:
        lines.extend(["", f"Planner note: {estimated.notes}"])

    lines.extend(
        [
            "",
            "## What This Does Not Establish Yet",
            "",
            "- It does not prove that the planner policy beats measured baselines at runtime, because the planner row is an estimate rather than an executed training path.",
            "- It does not make measured peak-memory rows directly comparable to the planner memory row, because the baseline rows track allocator peak while the planner row tracks estimated saved-activation memory.",
            "- It does not justify a final research conclusion about offload viability beyond this toy configuration and these current transfer and bubble measurements.",
            "",
        ]
    )

    return "\n".join(lines)


def write_policy_summary(
    *,
    input_csv: Path,
    output_md: Path,
) -> None:
    markdown = build_policy_summary_markdown(load_policy_comparison_rows(input_csv))
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(markdown, encoding="utf-8")


def _parse_row(row: Mapping[str, str]) -> PolicySummaryRow:
    return PolicySummaryRow(
        config_id=row["config_id"],
        policy_name=row["policy_name"],
        result_kind=row["result_kind"],
        peak_memory_mb=float(row["peak_memory_mb"]),
        peak_memory_kind=row["peak_memory_kind"],
        allocator_peak_memory_mb=_parse_optional_float(row.get("allocator_peak_memory_mb", "")),
        planner_saved_activation_mb=_parse_optional_float(row.get("planner_saved_activation_mb", "")),
        runtime_checkpoint_units=row.get("runtime_checkpoint_units", ""),
        step_time_ms=float(row["step_time_ms"]),
        step_time_kind=row["step_time_kind"],
        tokens_per_sec=float(row["tokens_per_sec"]),
        estimated_overhead_ms=_parse_optional_float(row["estimated_overhead_ms"]),
        memory_budget_mb=_parse_optional_float(row["memory_budget_mb"]),
        reference_policy_name=row["reference_policy_name"],
        save_count=_parse_optional_int(row["save_count"]),
        recompute_count=_parse_optional_int(row["recompute_count"]),
        offload_count=_parse_optional_int(row["offload_count"]),
        source_baseline_csv=row["source_baseline_csv"],
        source_policy_plan_json=row["source_policy_plan_json"],
        source_activation_csv=row["source_activation_csv"],
        source_transfer_csv=row["source_transfer_csv"],
        source_bubble_csv=row["source_bubble_csv"],
        notes=row["notes"],
    )


def _parse_optional_float(value: str) -> float | None:
    if value == "":
        return None
    return float(value)


def _parse_optional_int(value: str) -> int | None:
    if value == "":
        return None
    return int(value)


def _format_optional_float(value: float | None) -> str:
    if value is None:
        return "unknown"
    return f"{value:.2f}"


def _format_optional_int(value: int | None) -> str:
    if value is None:
        return "unknown"
    return str(value)
