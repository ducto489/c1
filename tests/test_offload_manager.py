from __future__ import annotations

import pytest
import torch

from d1.runtime.offload_manager import OffloadManager
from d1.runtime.pinned_buffer import PinnedBufferPool


def test_offload_manager_rejects_missing_prefetch() -> None:
    pool = PinnedBufferPool(total_size_bytes=1024, num_slots=2, dtype=torch.float32, pin_memory=False)
    manager = OffloadManager(pool, offload_stream=None)

    with pytest.raises(KeyError, match="unknown activation id"):
        manager.prefetch("missing", torch.device("cpu"))


def test_offload_manager_rejects_missing_consume() -> None:
    pool = PinnedBufferPool(total_size_bytes=1024, num_slots=2, dtype=torch.float32, pin_memory=False)
    manager = OffloadManager(pool, offload_stream=None)

    with pytest.raises(KeyError, match="unknown activation id"):
        manager.consume("missing")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for offload manager transfer test")
def test_offload_manager_round_trips_activation_on_cuda_stream() -> None:
    device = torch.device("cuda:0")
    pool = PinnedBufferPool(total_size_bytes=4096, num_slots=2, dtype=torch.float32, pin_memory=True)
    manager = OffloadManager(pool, offload_stream=torch.cuda.Stream(device=device))
    source = torch.arange(16, device=device, dtype=torch.float32).reshape(4, 4)

    record = manager.register_offload("layer0.ffn", source)
    record.stage_event.synchronize()
    restored = manager.prefetch("layer0.ffn", device)
    consumed = manager.consume("layer0.ffn")

    assert restored is consumed
    assert torch.equal(consumed, source)
    assert pool.available_slots == 2


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for offload manager duplicate test")
def test_offload_manager_rejects_duplicate_activation_id() -> None:
    device = torch.device("cuda:0")
    pool = PinnedBufferPool(total_size_bytes=4096, num_slots=2, dtype=torch.float32, pin_memory=True)
    manager = OffloadManager(pool, offload_stream=torch.cuda.Stream(device=device))
    source = torch.arange(16, device=device, dtype=torch.float32).reshape(4, 4)

    manager.register_offload("layer0.ffn", source)

    with pytest.raises(ValueError, match="already registered"):
        manager.register_offload("layer0.ffn", source)
