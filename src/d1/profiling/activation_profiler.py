from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass(slots=True)
class ActivationRecord:
    config_id: str
    layer_id: int
    submodule_name: str
    activation_shape: str
    activation_numel: int
    activation_dtype: str
    activation_mb: float
    forward_time_ms: float
    estimated_recompute_time_ms: float
    lifetime_ms: float
    device: str
    notes: str = ""

    def to_row(self) -> dict[str, object]:
        return {
            "config_id": self.config_id,
            "layer_id": self.layer_id,
            "submodule_name": self.submodule_name,
            "activation_shape": self.activation_shape,
            "activation_numel": self.activation_numel,
            "activation_dtype": self.activation_dtype,
            "activation_mb": round(self.activation_mb, 6),
            "forward_time_ms": round(self.forward_time_ms, 6),
            "estimated_recompute_time_ms": round(self.estimated_recompute_time_ms, 6),
            "lifetime_ms": round(self.lifetime_ms, 6),
            "device": self.device,
            "notes": self.notes,
        }


class ActivationProfiler(AbstractContextManager["ActivationProfiler"]):
    def __init__(self, model: nn.Module, *, config_id: str) -> None:
        self.model = model
        self.config_id = config_id
        self._records: list[ActivationRecord] = []
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._starts: dict[str, float] = {}

    def __enter__(self) -> "ActivationProfiler":
        for module_path, module in self.model.named_modules():
            profile_name = getattr(module, "d1_profile_name", None)
            if not profile_name:
                continue
            self._handles.append(module.register_forward_pre_hook(self._make_pre_hook(module_path)))
            self._handles.append(module.register_forward_hook(self._make_post_hook(module_path, profile_name)))
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._starts.clear()

    def _make_pre_hook(self, module_path: str):
        def pre_hook(module: nn.Module, inputs: tuple[object, ...]) -> None:
            self._starts[module_path] = time.perf_counter()

        return pre_hook

    def _make_post_hook(self, module_path: str, profile_name: str):
        def post_hook(module: nn.Module, inputs: tuple[object, ...], output: object) -> None:
            if not isinstance(output, Tensor):
                return
            elapsed_ms = (time.perf_counter() - self._starts.pop(module_path, time.perf_counter())) * 1000.0
            self._records.append(
                ActivationRecord(
                    config_id=self.config_id,
                    layer_id=self._layer_id_from_path(module_path),
                    submodule_name=profile_name,
                    activation_shape=str(tuple(output.shape)),
                    activation_numel=output.numel(),
                    activation_dtype=str(output.dtype).replace("torch.", ""),
                    activation_mb=(output.numel() * output.element_size()) / (1024 * 1024),
                    forward_time_ms=elapsed_ms,
                    estimated_recompute_time_ms=elapsed_ms,
                    lifetime_ms=0.0,
                    device=str(output.device),
                )
            )

        return post_hook

    @staticmethod
    def _layer_id_from_path(module_path: str) -> int:
        parts = module_path.split(".")
        for index, part in enumerate(parts):
            if part == "blocks" and index + 1 < len(parts) and parts[index + 1].isdigit():
                return int(parts[index + 1])
        return -1

    def records(self) -> Iterator[ActivationRecord]:
        return iter(self._records)

    def summary_records(self) -> list[dict[str, object]]:
        return [record.to_row() for record in self._records]
