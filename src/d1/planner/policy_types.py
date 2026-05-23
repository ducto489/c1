from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal


ActionName = Literal["save", "recompute", "offload"]


@dataclass(slots=True)
class ActivationInput:
    row_index: int
    config_id: str
    layer_id: int
    submodule_name: str
    activation_mb: float
    estimated_recompute_time_ms: float


@dataclass(slots=True)
class TransferInput:
    path: str
    tensor_mb: float
    conservative_ms: float


@dataclass(slots=True)
class BubbleInput:
    estimated_bubble_ms: float


@dataclass(slots=True)
class PolicyDecision:
    layer_id: int
    submodule_name: str
    activation_mb: float
    estimated_recompute_time_ms: float
    estimated_transfer_one_way_ms: float
    estimated_transfer_round_trip_ms: float
    available_bubble_ms: float
    action: ActionName
    reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class PolicyPlan:
    config_id: str
    memory_budget_mb: float
    estimated_peak_memory_mb: float
    estimated_overhead_ms: float
    policy: list[PolicyDecision]

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["policy"] = [entry.to_dict() for entry in self.policy]
        return payload
