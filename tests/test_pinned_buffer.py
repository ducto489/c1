from __future__ import annotations

import pytest
import torch

from d1.runtime.pinned_buffer import PinnedBufferPool


def test_pinned_buffer_pool_allocates_and_reuses_slots() -> None:
    pool = PinnedBufferPool(total_size_bytes=1024, num_slots=2, dtype=torch.float32, pin_memory=False)

    first = pool.acquire_slot((4,), torch.float32)
    second = pool.acquire_slot((4,), torch.float32)

    assert {first, second} == {0, 1}
    assert pool.available_slots == 0
    pool.release_slot(first)
    assert pool.available_slots == 1
    assert pool.acquire_slot((4,), torch.float32) == first


def test_pinned_buffer_pool_rejects_oversized_slot_request() -> None:
    pool = PinnedBufferPool(total_size_bytes=128, num_slots=2, dtype=torch.float32, pin_memory=False)

    with pytest.raises(ValueError, match="requires .* bytes but slot capacity is"):
        pool.acquire_slot((32,), torch.float32)


def test_pinned_buffer_pool_rejects_dtype_mismatch() -> None:
    pool = PinnedBufferPool(total_size_bytes=1024, num_slots=2, dtype=torch.float32, pin_memory=False)

    with pytest.raises(ValueError, match="only supports dtype"):
        pool.acquire_slot((4,), torch.float16)


def test_pinned_buffer_pool_rejects_invalid_release() -> None:
    pool = PinnedBufferPool(total_size_bytes=1024, num_slots=2, dtype=torch.float32, pin_memory=False)

    with pytest.raises(ValueError, match="not currently acquired"):
        pool.release_slot(0)


def test_pinned_buffer_pool_reports_pinned_state() -> None:
    pool = PinnedBufferPool(total_size_bytes=1024, num_slots=2, dtype=torch.float32, pin_memory=False)

    assert pool.is_pinned is False


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for pinned-buffer transfer test")
def test_pinned_buffer_pool_round_trips_gpu_tensor_on_cuda_stream() -> None:
    device = torch.device("cuda:0")
    source = torch.arange(16, device=device, dtype=torch.float32).reshape(4, 4)
    restored = torch.empty_like(source)
    pool = PinnedBufferPool(total_size_bytes=1024, num_slots=2, dtype=torch.float32, pin_memory=True)
    stream = torch.cuda.Stream(device=device)

    slot = pool.acquire_slot(tuple(source.shape), source.dtype)
    stage_event = pool.stage_from_gpu(slot, source, stream)
    stage_event.synchronize()
    fetch_event = pool.fetch_to_gpu(slot, restored, stream)
    fetch_event.synchronize()

    assert pool.is_pinned is True
    assert torch.equal(restored, source)
