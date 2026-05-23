from __future__ import annotations

from dataclasses import dataclass

import torch

from d1.runtime.pinned_buffer import PinnedBufferPool


@dataclass(frozen=True, slots=True)
class OffloadRecord:
    activation_id: str
    slot: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    stage_event: torch.cuda.Event


@dataclass(frozen=True, slots=True)
class _PrefetchRecord:
    tensor: torch.Tensor
    event: torch.cuda.Event


class OffloadManager:
    """Coordinates activation copies between GPU tensors and pinned CPU slots."""

    def __init__(self, pinned_pool: PinnedBufferPool, offload_stream: torch.cuda.Stream | None) -> None:
        self.pool = pinned_pool
        self.offload_stream = offload_stream
        self._registered_offloads: dict[str, OffloadRecord] = {}
        self._prefetched: dict[str, _PrefetchRecord] = {}

    def register_offload(self, activation_id: str, tensor: torch.Tensor) -> OffloadRecord:
        if activation_id in self._registered_offloads:
            raise ValueError(f"activation id {activation_id!r} is already registered")
        if self.offload_stream is None:
            raise RuntimeError("register_offload requires a CUDA offload stream")
        if tensor.device.type != "cuda":
            raise ValueError("register_offload requires a CUDA tensor")

        slot = self.pool.acquire_slot(tuple(tensor.shape), tensor.dtype)
        try:
            stage_event = self.pool.stage_from_gpu(slot, tensor, self.offload_stream)
        except Exception:
            self.pool.release_slot(slot)
            raise

        record = OffloadRecord(
            activation_id=activation_id,
            slot=slot,
            shape=tuple(tensor.shape),
            dtype=tensor.dtype,
            stage_event=stage_event,
        )
        self._registered_offloads[activation_id] = record
        return record

    def prefetch(self, activation_id: str, gpu_device: torch.device) -> torch.Tensor:
        record = self._registered_record(activation_id)
        if self.offload_stream is None:
            raise RuntimeError("prefetch requires a CUDA offload stream")
        if gpu_device.type != "cuda":
            raise ValueError("prefetch requires a CUDA destination device")
        if activation_id in self._prefetched:
            return self._prefetched[activation_id].tensor

        restored = torch.empty(record.shape, dtype=record.dtype, device=gpu_device)
        self.offload_stream.wait_event(record.stage_event)
        fetch_event = self.pool.fetch_to_gpu(record.slot, restored, self.offload_stream)
        self._prefetched[activation_id] = _PrefetchRecord(tensor=restored, event=fetch_event)
        return restored

    def consume(self, activation_id: str) -> torch.Tensor:
        self._registered_record(activation_id)
        if activation_id not in self._prefetched:
            raise RuntimeError(f"activation id {activation_id!r} has not been prefetched")

        prefetch = self._prefetched.pop(activation_id)
        prefetch.event.synchronize()
        record = self._registered_offloads.pop(activation_id)
        self.pool.release_slot(record.slot)
        return prefetch.tensor

    def _registered_record(self, activation_id: str) -> OffloadRecord:
        try:
            return self._registered_offloads[activation_id]
        except KeyError as exc:
            raise KeyError(f"unknown activation id {activation_id!r}") from exc
