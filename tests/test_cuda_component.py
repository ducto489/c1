from __future__ import annotations

from pathlib import Path


def test_cuda_batched_activation_copy_component_exists() -> None:
    source = Path("cuda/batched_activation_copy.cu")

    text = source.read_text(encoding="utf-8")

    assert "__global__ void pack_activation_chunks" in text
    assert "__global__ void unpack_activation_chunks" in text
    assert "extern \"C\"" in text
