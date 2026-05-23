from __future__ import annotations

import csv
from pathlib import Path
from typing import Mapping

from d1.planner.policy_types import ActivationInput, BubbleInput, TransferInput


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_activation_rows(rows: list[Mapping[str, object]]) -> list[ActivationInput]:
    parsed: list[ActivationInput] = []
    for row_index, row in enumerate(rows):
        parsed.append(
            ActivationInput(
                row_index=row_index,
                config_id=str(row["config_id"]),
                layer_id=int(row["layer_id"]),
                submodule_name=str(row["submodule_name"]),
                activation_mb=float(row["activation_mb"]),
                estimated_recompute_time_ms=float(row["estimated_recompute_time_ms"]),
            )
        )
    return parsed


def parse_transfer_rows(rows: list[Mapping[str, object]]) -> list[TransferInput]:
    parsed: list[TransferInput] = []
    for row in rows:
        conservative_value = row.get("p90_ms") or row.get("mean_ms")
        if conservative_value in (None, ""):
            raise ValueError("transfer rows must include p90_ms or mean_ms")
        parsed.append(
            TransferInput(
                path=str(row["path"]),
                tensor_mb=float(row["tensor_mb"]),
                conservative_ms=float(conservative_value),
            )
        )
    return parsed


def parse_bubble_rows(rows: list[Mapping[str, object]]) -> list[BubbleInput]:
    return [BubbleInput(estimated_bubble_ms=float(row["estimated_bubble_ms"])) for row in rows]


def available_bubble_ms(rows: list[BubbleInput]) -> float:
    if not rows:
        raise ValueError("bubble csv must contain at least one row")
    return max(row.estimated_bubble_ms for row in rows)


def estimate_transfer_ms(samples: list[TransferInput], *, path: str, tensor_mb: float) -> float:
    candidates = sorted((sample for sample in samples if sample.path == path), key=lambda sample: sample.tensor_mb)
    if not candidates:
        raise ValueError(f"missing transfer measurements for path {path}")

    if tensor_mb <= candidates[0].tensor_mb:
        return candidates[0].conservative_ms * (tensor_mb / candidates[0].tensor_mb)
    if tensor_mb >= candidates[-1].tensor_mb:
        return candidates[-1].conservative_ms * (tensor_mb / candidates[-1].tensor_mb)

    for left, right in zip(candidates, candidates[1:], strict=True):
        if left.tensor_mb <= tensor_mb <= right.tensor_mb:
            span_mb = right.tensor_mb - left.tensor_mb
            if span_mb == 0:
                return max(left.conservative_ms, right.conservative_ms)
            ratio = (tensor_mb - left.tensor_mb) / span_mb
            return left.conservative_ms + ratio * (right.conservative_ms - left.conservative_ms)

    raise RuntimeError("unreachable transfer interpolation state")
