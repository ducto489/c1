from __future__ import annotations

import statistics
import time
from dataclasses import dataclass

import torch


@dataclass(slots=True)
class TransferMeasurement:
    path: str
    tensor_mb: int
    direction: str
    condition: str
    latency_ms: float
    effective_gbps: float
    num_trials: int
    mean_ms: float
    p50_ms: float
    p90_ms: float
    p99_ms: float
    notes: str

    def to_row(self) -> dict[str, object]:
        return {
            "path": self.path,
            "tensor_mb": self.tensor_mb,
            "direction": self.direction,
            "condition": self.condition,
            "latency_ms": round(self.latency_ms, 6),
            "effective_gbps": round(self.effective_gbps, 6),
            "num_trials": self.num_trials,
            "mean_ms": round(self.mean_ms, 6),
            "p50_ms": round(self.p50_ms, 6),
            "p90_ms": round(self.p90_ms, 6),
            "p99_ms": round(self.p99_ms, 6),
            "notes": self.notes,
        }


def require_cuda_devices(count: int) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for transfer benchmarking")
    if torch.cuda.device_count() < count:
        raise RuntimeError(f"expected at least {count} CUDA devices, found {torch.cuda.device_count()}")


def _percentile(values: list[float], pct: float) -> float:
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    index = int(round((len(ordered) - 1) * pct))
    return ordered[index]


def benchmark_transfer(
    *,
    path_name: str,
    tensor_mb: int,
    source_device: torch.device,
    target_device: torch.device,
    num_trials: int,
    condition: str = "idle",
) -> TransferMeasurement:
    num_elements = (tensor_mb * 1024 * 1024) // 4
    if source_device.type == "cpu":
        source = torch.empty(num_elements, dtype=torch.float32, pin_memory=True)
    else:
        source = torch.randn(num_elements, dtype=torch.float32, device=source_device)
    latencies: list[float] = []

    for _ in range(num_trials):
        if source_device.type == "cuda":
            torch.cuda.synchronize(source_device)
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
        start = time.perf_counter()
        target = source.to(target_device, non_blocking=True)
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
        elif source_device.type == "cuda":
            torch.cuda.synchronize(source_device)
        latencies.append((time.perf_counter() - start) * 1000.0)
        del target

    mean_ms = statistics.mean(latencies)
    gib_per_s = (tensor_mb / 1024) / (mean_ms / 1000.0)
    return TransferMeasurement(
        path=path_name,
        tensor_mb=tensor_mb,
        direction=f"{source_device}->{target_device}",
        condition=condition,
        latency_ms=latencies[-1],
        effective_gbps=gib_per_s * 8,
        num_trials=num_trials,
        mean_ms=mean_ms,
        p50_ms=_percentile(latencies, 0.5),
        p90_ms=_percentile(latencies, 0.9),
        p99_ms=_percentile(latencies, 0.99),
        notes="",
    )
