from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class _SlotState:
    shape: tuple[int, ...]
    dtype: torch.dtype
    numel: int


class PinnedBufferPool:
    """Fixed-size slot pool backed by one contiguous CPU tensor."""

    def __init__(
        self,
        *,
        total_size_bytes: int,
        num_slots: int,
        dtype: torch.dtype = torch.float32,
        pin_memory: bool = True,
    ) -> None:
        if total_size_bytes <= 0:
            raise ValueError("total_size_bytes must be positive")
        if num_slots <= 0:
            raise ValueError("num_slots must be positive")

        element_size = torch.empty((), dtype=dtype).element_size()
        total_elements = total_size_bytes // element_size
        if total_elements < num_slots:
            raise ValueError("total_size_bytes must provide at least one element per slot")

        self.dtype = dtype
        self.num_slots = num_slots
        self.slot_numel = total_elements // num_slots
        self.slot_capacity_bytes = self.slot_numel * element_size
        self._buffer = torch.empty(total_elements, dtype=dtype, device="cpu", pin_memory=pin_memory)
        self._free_slots: set[int] = set(range(num_slots))
        self._slot_state: dict[int, _SlotState] = {}

    @property
    def available_slots(self) -> int:
        return len(self._free_slots)

    @property
    def is_pinned(self) -> bool:
        return bool(self._buffer.is_pinned())

    def acquire_slot(self, shape: tuple[int, ...], dtype: torch.dtype) -> int:
        if dtype != self.dtype:
            raise ValueError(f"PinnedBufferPool only supports dtype {self.dtype}, got {dtype}")

        numel = math.prod(shape)
        required_bytes = numel * torch.empty((), dtype=dtype).element_size()
        if required_bytes > self.slot_capacity_bytes:
            raise ValueError(
                f"requested tensor requires {required_bytes} bytes but slot capacity is {self.slot_capacity_bytes} bytes"
            )
        if not self._free_slots:
            raise RuntimeError("no free pinned buffer slots available")

        slot = min(self._free_slots)
        self._free_slots.remove(slot)
        self._slot_state[slot] = _SlotState(shape=tuple(shape), dtype=dtype, numel=numel)
        return slot

    def stage_from_gpu(self, slot: int, gpu_tensor: torch.Tensor, stream: torch.cuda.Stream) -> torch.cuda.Event:
        self._validate_slot_tensor(slot, gpu_tensor)
        if gpu_tensor.device.type != "cuda":
            raise ValueError("stage_from_gpu requires a CUDA source tensor")

        stream.wait_stream(torch.cuda.current_stream(gpu_tensor.device))
        with torch.cuda.stream(stream):
            self._slot_view(slot).copy_(gpu_tensor.detach(), non_blocking=True)
            event = torch.cuda.Event()
            event.record(stream)
        return event

    def fetch_to_gpu(self, slot: int, gpu_tensor: torch.Tensor, stream: torch.cuda.Stream) -> torch.cuda.Event:
        self._validate_slot_tensor(slot, gpu_tensor)
        if gpu_tensor.device.type != "cuda":
            raise ValueError("fetch_to_gpu requires a CUDA destination tensor")

        with torch.cuda.stream(stream):
            gpu_tensor.copy_(self._slot_view(slot), non_blocking=True)
            event = torch.cuda.Event()
            event.record(stream)
        return event

    def release_slot(self, slot: int) -> None:
        if slot not in self._slot_state:
            raise ValueError(f"slot {slot} is not currently acquired")
        del self._slot_state[slot]
        self._free_slots.add(slot)

    def _slot_view(self, slot: int) -> torch.Tensor:
        state = self._slot_state[slot]
        start = slot * self.slot_numel
        return self._buffer.narrow(0, start, state.numel).view(state.shape)

    def _validate_slot_tensor(self, slot: int, tensor: torch.Tensor) -> None:
        if slot not in self._slot_state:
            raise ValueError(f"slot {slot} is not currently acquired")
        state = self._slot_state[slot]
        if tuple(tensor.shape) != state.shape:
            raise ValueError(f"slot {slot} expects shape {state.shape}, got {tuple(tensor.shape)}")
        if tensor.dtype != state.dtype:
            raise ValueError(f"slot {slot} expects dtype {state.dtype}, got {tensor.dtype}")
