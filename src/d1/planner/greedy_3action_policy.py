from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from d1.planner.cost_model import available_bubble_ms, estimate_transfer_ms, parse_activation_rows, parse_bubble_rows, parse_transfer_rows
from d1.planner.policy_types import ActivationInput, PolicyDecision, PolicyPlan
from d1.planner.runtime_policy import ATTENTION_PROFILE_POINTS, FFN_PROFILE_POINTS


RuntimeGranularity = Literal["profile_point", "attention_ffn"]
SUPPORTED_PROFILE_POINT_RUNTIME_POINTS = ATTENTION_PROFILE_POINTS | FFN_PROFILE_POINTS


@dataclass(frozen=True, slots=True)
class _RuntimeUnit:
    key: tuple[int, str]
    name: str
    activations: tuple[ActivationInput, ...]

    @property
    def activation_mb(self) -> float:
        return sum(activation.activation_mb for activation in self.activations)

    @property
    def recompute_time_ms(self) -> float:
        return sum(activation.estimated_recompute_time_ms for activation in self.activations)


class Greedy3ActionPlanner:
    def __init__(
        self,
        *,
        memory_budget_mb: float,
        small_activation_threshold_mb: float = 1.0,
        offload_outbound_path: str = "gpu0_to_cpu",
        offload_return_path: str = "cpu_to_gpu0",
        runtime_granularity: RuntimeGranularity = "profile_point",
    ) -> None:
        if runtime_granularity not in ("profile_point", "attention_ffn"):
            raise ValueError("runtime_granularity must be 'profile_point' or 'attention_ffn'")
        self.memory_budget_mb = memory_budget_mb
        self.small_activation_threshold_mb = small_activation_threshold_mb
        self.offload_outbound_path = offload_outbound_path
        self.offload_return_path = offload_return_path
        self.runtime_granularity = runtime_granularity

    def plan(
        self,
        *,
        activation_rows: list[Mapping[str, object]],
        transfer_rows: list[Mapping[str, object]],
        bubble_rows: list[Mapping[str, object]],
    ) -> PolicyPlan:
        activations = parse_activation_rows(activation_rows)
        transfers = parse_transfer_rows(transfer_rows)
        bubble_ms = available_bubble_ms(parse_bubble_rows(bubble_rows))
        decisions = self._plan_decisions(activations, transfers, bubble_ms)
        config_id = activations[0].config_id if activations else "unknown"
        estimated_peak_memory_mb = sum(entry.activation_mb for entry in decisions if entry.action == "save")
        estimated_overhead_ms = sum(
            entry.estimated_recompute_time_ms
            if entry.action == "recompute"
            else entry.estimated_transfer_round_trip_ms
            if entry.action == "offload"
            else 0.0
            for entry in decisions
        )
        return PolicyPlan(
            config_id=config_id,
            memory_budget_mb=self.memory_budget_mb,
            estimated_peak_memory_mb=estimated_peak_memory_mb,
            estimated_overhead_ms=estimated_overhead_ms,
            policy=decisions,
        )

    def _plan_decisions(
        self,
        activations: list[ActivationInput],
        transfers,
        bubble_ms: float,
    ) -> list[PolicyDecision]:
        if self.runtime_granularity == "attention_ffn":
            return self._plan_attention_ffn_runtime_decisions(activations, bubble_ms)

        return self._plan_profile_point_runtime_decisions(activations, transfers, bubble_ms)

    def _plan_profile_point_runtime_decisions(
        self,
        activations: list[ActivationInput],
        transfers,
        bubble_ms: float,
    ) -> list[PolicyDecision]:
        current_saved_mb = sum(activation.activation_mb for activation in activations)
        if current_saved_mb <= self.memory_budget_mb:
            planned: dict[int, PolicyDecision] = {}
            for activation in sorted(activations, key=lambda item: (-item.activation_mb, item.row_index)):
                decision = self._choose_action(
                    activation=activation,
                    transfers=transfers,
                    bubble_ms=bubble_ms,
                    current_saved_mb=current_saved_mb,
                )
                planned[activation.row_index] = decision
                if decision.action != "save":
                    current_saved_mb -= activation.activation_mb
            return [planned[index] for index in sorted(planned)]

        planned = {}
        supported: list[ActivationInput] = []
        unsupported_saved_mb = 0.0
        for activation in activations:
            if self._is_supported_profile_point_activation(activation):
                supported.append(activation)
            else:
                unsupported_saved_mb += activation.activation_mb
                planned[activation.row_index] = self._save_unsupported_profile_point_decision(
                    activation=activation,
                    bubble_ms=bubble_ms,
                )

        if unsupported_saved_mb > self.memory_budget_mb:
            for activation in supported:
                planned[activation.row_index] = PolicyDecision(
                    layer_id=activation.layer_id,
                    submodule_name=activation.submodule_name,
                    activation_mb=activation.activation_mb,
                    estimated_recompute_time_ms=activation.estimated_recompute_time_ms,
                    estimated_transfer_one_way_ms=0.0,
                    estimated_transfer_round_trip_ms=0.0,
                    available_bubble_ms=bubble_ms,
                    action="save",
                    reason=(
                        "budget unreachable by runtime-supported profile points: "
                        f"forced-save activations require {unsupported_saved_mb:.2f} MB"
                    ),
                )
            return [planned[index] for index in sorted(planned)]

        bytes_to_save_mb = current_saved_mb - self.memory_budget_mb
        selected_recompute_units: set[tuple[int, str]] = set()
        units = self._profile_point_runtime_units(supported)
        candidates = sorted(
            units,
            key=lambda unit: (
                -(unit.activation_mb / max(unit.recompute_time_ms, 1e-12)),
                -unit.activation_mb,
                min(activation.row_index for activation in unit.activations),
            ),
        )
        for unit in candidates:
            if bytes_to_save_mb <= 0.0:
                break
            selected_recompute_units.add(unit.key)
            bytes_to_save_mb -= unit.activation_mb

        for activation in supported:
            unit_name = self._profile_point_runtime_unit_name(activation)
            unit_key = (activation.layer_id, unit_name)
            if unit_key in selected_recompute_units:
                planned[activation.row_index] = PolicyDecision(
                    layer_id=activation.layer_id,
                    submodule_name=activation.submodule_name,
                    activation_mb=activation.activation_mb,
                    estimated_recompute_time_ms=activation.estimated_recompute_time_ms,
                    estimated_transfer_one_way_ms=0.0,
                    estimated_transfer_round_trip_ms=0.0,
                    available_bubble_ms=bubble_ms,
                    action="recompute",
                    reason=(
                        f"profile-point runtime unit {unit_name} marginal selector recompute: "
                        "best memory saved per recompute cost"
                    ),
                )
            else:
                planned[activation.row_index] = PolicyDecision(
                    layer_id=activation.layer_id,
                    submodule_name=activation.submodule_name,
                    activation_mb=activation.activation_mb,
                    estimated_recompute_time_ms=activation.estimated_recompute_time_ms,
                    estimated_transfer_one_way_ms=0.0,
                    estimated_transfer_round_trip_ms=0.0,
                    available_bubble_ms=bubble_ms,
                    action="save",
                    reason="profile-point marginal selector save: memory target already met by cheaper candidates",
                )

        return [planned[index] for index in sorted(planned)]

    def _plan_attention_ffn_runtime_decisions(
        self,
        activations: list[ActivationInput],
        bubble_ms: float,
    ) -> list[PolicyDecision]:
        current_saved_mb = sum(activation.activation_mb for activation in activations)
        planned: dict[int, PolicyDecision] = {}
        grouped: dict[tuple[int, str], list[ActivationInput]] = {}

        for activation in activations:
            group_name = self._attention_ffn_group_name(activation)
            if group_name is None:
                planned[activation.row_index] = self._save_unsupported_runtime_group_decision(
                    activation=activation,
                    bubble_ms=bubble_ms,
                )
                continue
            grouped.setdefault((activation.layer_id, group_name), []).append(activation)

        group_items = sorted(
            grouped.items(),
            key=lambda item: (-sum(activation.activation_mb for activation in item[1]), min(activation.row_index for activation in item[1])),
        )
        for (_layer_id, group_name), group_activations in group_items:
            group_activation_mb = sum(activation.activation_mb for activation in group_activations)
            group_recompute_ms = sum(activation.estimated_recompute_time_ms for activation in group_activations)
            if group_activation_mb <= self.small_activation_threshold_mb and current_saved_mb <= self.memory_budget_mb:
                action = "save"
                reason = f"runtime {group_name} group save: small group <= {self.small_activation_threshold_mb:.2f} MB threshold"
            elif current_saved_mb > self.memory_budget_mb:
                action = "recompute"
                reason = f"runtime {group_name} group recompute: memory pressure exceeds budget"
            else:
                action = "save"
                reason = f"runtime {group_name} group save: memory budget allows saving grouped subgraph"

            for activation in group_activations:
                planned[activation.row_index] = PolicyDecision(
                    layer_id=activation.layer_id,
                    submodule_name=activation.submodule_name,
                    activation_mb=activation.activation_mb,
                    estimated_recompute_time_ms=activation.estimated_recompute_time_ms,
                    estimated_transfer_one_way_ms=0.0,
                    estimated_transfer_round_trip_ms=0.0,
                    available_bubble_ms=bubble_ms,
                    action=action,
                    reason=reason,
                )
            if action != "save":
                current_saved_mb -= group_activation_mb

        return [planned[index] for index in sorted(planned)]

    def _attention_ffn_group_name(self, activation: ActivationInput) -> str | None:
        if activation.layer_id < 0:
            return None
        if activation.submodule_name in ATTENTION_PROFILE_POINTS:
            return "attention"
        if activation.submodule_name in FFN_PROFILE_POINTS:
            return "ffn"
        return None

    def _save_unsupported_runtime_group_decision(
        self,
        *,
        activation: ActivationInput,
        bubble_ms: float,
    ) -> PolicyDecision:
        return PolicyDecision(
            layer_id=activation.layer_id,
            submodule_name=activation.submodule_name,
            activation_mb=activation.activation_mb,
            estimated_recompute_time_ms=activation.estimated_recompute_time_ms,
            estimated_transfer_one_way_ms=0.0,
            estimated_transfer_round_trip_ms=0.0,
            available_bubble_ms=bubble_ms,
            action="save",
            reason="activation is unsupported by attention/FFN runtime granularity",
        )

    def _is_supported_profile_point_activation(self, activation: ActivationInput) -> bool:
        return activation.layer_id >= 0 and activation.submodule_name in SUPPORTED_PROFILE_POINT_RUNTIME_POINTS

    def _profile_point_runtime_unit_name(self, activation: ActivationInput) -> str:
        if activation.submodule_name == "qkv_projection_output":
            return "qkv_projection"
        if activation.submodule_name == "attention_output":
            return "attention_core"
        if activation.submodule_name == "attention_projection_output":
            return "attention_projection"
        if activation.submodule_name in FFN_PROFILE_POINTS:
            return "ffn"
        raise ValueError(f"unsupported profile-point runtime activation {activation.submodule_name!r}")

    def _profile_point_runtime_units(self, activations: list[ActivationInput]) -> list[_RuntimeUnit]:
        grouped: dict[tuple[int, str], list[ActivationInput]] = {}
        for activation in activations:
            unit_name = self._profile_point_runtime_unit_name(activation)
            grouped.setdefault((activation.layer_id, unit_name), []).append(activation)
        return [
            _RuntimeUnit(key=key, name=key[1], activations=tuple(group_activations))
            for key, group_activations in grouped.items()
        ]

    def _save_unsupported_profile_point_decision(
        self,
        *,
        activation: ActivationInput,
        bubble_ms: float,
    ) -> PolicyDecision:
        reason = (
            "activation is not executable by current runtime policy path"
            if activation.layer_id < 0
            else "activation is unsupported by profile-point runtime granularity"
        )
        return PolicyDecision(
            layer_id=activation.layer_id,
            submodule_name=activation.submodule_name,
            activation_mb=activation.activation_mb,
            estimated_recompute_time_ms=activation.estimated_recompute_time_ms,
            estimated_transfer_one_way_ms=0.0,
            estimated_transfer_round_trip_ms=0.0,
            available_bubble_ms=bubble_ms,
            action="save",
            reason=reason,
        )

    def _choose_action(
        self,
        *,
        activation: ActivationInput,
        transfers,
        bubble_ms: float,
        current_saved_mb: float,
    ) -> PolicyDecision:
        if not self._is_supported_profile_point_activation(activation):
            return self._save_unsupported_profile_point_decision(activation=activation, bubble_ms=bubble_ms)

        if activation.activation_mb <= self.small_activation_threshold_mb and current_saved_mb <= self.memory_budget_mb:
            return PolicyDecision(
                layer_id=activation.layer_id,
                submodule_name=activation.submodule_name,
                activation_mb=activation.activation_mb,
                estimated_recompute_time_ms=activation.estimated_recompute_time_ms,
                estimated_transfer_one_way_ms=0.0,
                estimated_transfer_round_trip_ms=0.0,
                available_bubble_ms=bubble_ms,
                action="save",
                reason=f"small activation <= {self.small_activation_threshold_mb:.2f} MB threshold",
            )

        outbound_ms = estimate_transfer_ms(
            transfers,
            path=self.offload_outbound_path,
            tensor_mb=activation.activation_mb,
        )
        return_ms = estimate_transfer_ms(
            transfers,
            path=self.offload_return_path,
            tensor_mb=activation.activation_mb,
        )
        one_way_ms = max(outbound_ms, return_ms)
        round_trip_ms = outbound_ms + return_ms

        if activation.estimated_recompute_time_ms < round_trip_ms:
            return PolicyDecision(
                layer_id=activation.layer_id,
                submodule_name=activation.submodule_name,
                activation_mb=activation.activation_mb,
                estimated_recompute_time_ms=activation.estimated_recompute_time_ms,
                estimated_transfer_one_way_ms=one_way_ms,
                estimated_transfer_round_trip_ms=round_trip_ms,
                available_bubble_ms=bubble_ms,
                action="recompute",
                reason="recompute is cheaper than offload round trip",
            )

        if round_trip_ms <= bubble_ms:
            return PolicyDecision(
                layer_id=activation.layer_id,
                submodule_name=activation.submodule_name,
                activation_mb=activation.activation_mb,
                estimated_recompute_time_ms=activation.estimated_recompute_time_ms,
                estimated_transfer_one_way_ms=one_way_ms,
                estimated_transfer_round_trip_ms=round_trip_ms,
                available_bubble_ms=bubble_ms,
                action="offload",
                reason="round-trip transfer fits within bubble budget",
            )

        if one_way_ms <= bubble_ms:
            return PolicyDecision(
                layer_id=activation.layer_id,
                submodule_name=activation.submodule_name,
                activation_mb=activation.activation_mb,
                estimated_recompute_time_ms=activation.estimated_recompute_time_ms,
                estimated_transfer_one_way_ms=one_way_ms,
                estimated_transfer_round_trip_ms=round_trip_ms,
                available_bubble_ms=bubble_ms,
                action="offload",
                reason="one-way transfer fits within bubble budget",
            )

        if current_saved_mb > self.memory_budget_mb:
            return PolicyDecision(
                layer_id=activation.layer_id,
                submodule_name=activation.submodule_name,
                activation_mb=activation.activation_mb,
                estimated_recompute_time_ms=activation.estimated_recompute_time_ms,
                estimated_transfer_one_way_ms=one_way_ms,
                estimated_transfer_round_trip_ms=round_trip_ms,
                available_bubble_ms=bubble_ms,
                action="recompute",
                reason="memory pressure exceeds budget and offload does not fit bubble",
            )

        return PolicyDecision(
            layer_id=activation.layer_id,
            submodule_name=activation.submodule_name,
            activation_mb=activation.activation_mb,
            estimated_recompute_time_ms=activation.estimated_recompute_time_ms,
            estimated_transfer_one_way_ms=one_way_ms,
            estimated_transfer_round_trip_ms=round_trip_ms,
            available_bubble_ms=bubble_ms,
            action="save",
            reason="memory budget allows saving despite offload not fitting bubble",
        )
