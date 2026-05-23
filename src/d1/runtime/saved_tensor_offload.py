from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import Iterator, Literal

import torch


@dataclass(slots=True)
class SavedTensorOffloadStats:
    offloaded_tensor_count: int = 0
    offloaded_bytes: int = 0


@dataclass(frozen=True, slots=True)
class _OffloadedSavedTensor:
    cpu_tensor: torch.Tensor
    device: torch.device
    event: torch.cuda.Event


@dataclass(frozen=True, slots=True)
class _StreamOffloadedSavedTensor:
    cpu_tensor: torch.Tensor
    device: torch.device
    stage_event: torch.cuda.Event


def _tensor_nbytes(tensor: torch.Tensor) -> int:
    return tensor.numel() * tensor.element_size()


@contextmanager
def saved_tensor_offload_hooks(
    *,
    enabled: bool,
    mode: Literal["hooks", "streams"] = "hooks",
) -> Iterator[SavedTensorOffloadStats]:
    """Offload CUDA tensors saved for backward to pinned CPU memory."""

    stats = SavedTensorOffloadStats()
    if not enabled:
        with nullcontext():
            yield stats
        return
    if mode not in {"hooks", "streams"}:
        raise ValueError(f"unknown saved tensor offload mode {mode!r}")
    if mode == "streams":
        with _stream_saved_tensor_offload_hooks(stats):
            yield stats
        return

    def pack(tensor: torch.Tensor) -> torch.Tensor | _OffloadedSavedTensor:
        if tensor.device.type != "cuda":
            return tensor
        if tensor.is_leaf and tensor.requires_grad:
            return tensor

        cpu_tensor = torch.empty_like(tensor, device="cpu", pin_memory=True, memory_format=torch.preserve_format)
        cpu_tensor.copy_(tensor.detach(), non_blocking=True)
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(tensor.device))
        stats.offloaded_tensor_count += 1
        stats.offloaded_bytes += _tensor_nbytes(tensor)
        return _OffloadedSavedTensor(cpu_tensor=cpu_tensor, device=tensor.device, event=event)

    def unpack(payload: torch.Tensor | _OffloadedSavedTensor) -> torch.Tensor:
        if isinstance(payload, _OffloadedSavedTensor):
            payload.event.synchronize()
            return payload.cpu_tensor.to(payload.device, non_blocking=True)
        return payload

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield stats


@contextmanager
def _stream_saved_tensor_offload_hooks(stats: SavedTensorOffloadStats) -> Iterator[None]:
    streams: dict[torch.device, torch.cuda.Stream] = {}

    def stream_for(device: torch.device) -> torch.cuda.Stream:
        if device not in streams:
            streams[device] = torch.cuda.Stream(device=device)
        return streams[device]

    def pack(tensor: torch.Tensor) -> torch.Tensor | _StreamOffloadedSavedTensor:
        if tensor.device.type != "cuda":
            return tensor
        if tensor.is_leaf and tensor.requires_grad:
            return tensor

        detached = tensor.detach()
        offload_stream = stream_for(tensor.device)
        offload_stream.wait_stream(torch.cuda.current_stream(tensor.device))
        cpu_tensor = torch.empty_like(tensor, device="cpu", pin_memory=True, memory_format=torch.preserve_format)
        with torch.cuda.stream(offload_stream):
            cpu_tensor.copy_(detached, non_blocking=True)
            stage_event = torch.cuda.Event()
            stage_event.record(offload_stream)
        detached.record_stream(offload_stream)
        stats.offloaded_tensor_count += 1
        stats.offloaded_bytes += _tensor_nbytes(tensor)
        return _StreamOffloadedSavedTensor(cpu_tensor=cpu_tensor, device=tensor.device, stage_event=stage_event)

    def unpack(payload: torch.Tensor | _StreamOffloadedSavedTensor) -> torch.Tensor:
        if isinstance(payload, _StreamOffloadedSavedTensor):
            offload_stream = stream_for(payload.device)
            restored = torch.empty_like(payload.cpu_tensor, device=payload.device, memory_format=torch.preserve_format)
            offload_stream.wait_event(payload.stage_event)
            with torch.cuda.stream(offload_stream):
                restored.copy_(payload.cpu_tensor, non_blocking=True)
                fetch_event = torch.cuda.Event()
                fetch_event.record(offload_stream)
            current_stream = torch.cuda.current_stream(payload.device)
            current_stream.wait_event(fetch_event)
            restored.record_stream(current_stream)
            return restored
        return payload

    with torch.autograd.graph.saved_tensors_hooks(pack, unpack):
        yield
