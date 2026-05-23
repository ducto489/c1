from __future__ import annotations

import pytest
import torch

from d1.runtime.saved_tensor_offload import saved_tensor_offload_hooks


def test_saved_tensor_offload_hooks_pass_through_on_cpu() -> None:
    stats = None
    tensor = torch.randn(4, 4, requires_grad=True)
    weight = torch.randn(4, 4, requires_grad=True)

    with saved_tensor_offload_hooks(enabled=True) as active_stats:
        stats = active_stats
        loss = (tensor @ weight).sum()
    loss.backward()

    assert stats.offloaded_tensor_count == 0
    assert stats.offloaded_bytes == 0
    assert tensor.grad is not None
    assert weight.grad is not None


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for saved tensor offload test")
def test_saved_tensor_offload_hooks_preserve_cuda_gradients() -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    baseline = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 4)).to(device)
    candidate = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 4)).to(device)
    candidate.load_state_dict(baseline.state_dict())
    inputs = torch.randn(3, 8, device=device)

    baseline_loss = baseline(inputs).pow(2).mean()
    baseline_loss.backward()
    baseline_grads = [parameter.grad.detach().clone() for parameter in baseline.parameters()]

    with saved_tensor_offload_hooks(enabled=True) as stats:
        candidate_loss = candidate(inputs).pow(2).mean()
    candidate_loss.backward()
    candidate_grads = [parameter.grad.detach().clone() for parameter in candidate.parameters()]

    assert stats.offloaded_tensor_count > 0
    assert stats.offloaded_bytes > 0
    for baseline_grad, candidate_grad in zip(baseline_grads, candidate_grads, strict=True):
        assert torch.allclose(candidate_grad, baseline_grad, atol=1e-5, rtol=1e-5)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for saved tensor stream offload test")
def test_saved_tensor_stream_offload_preserves_cuda_gradients() -> None:
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    baseline = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 4)).to(device)
    candidate = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Linear(16, 4)).to(device)
    candidate.load_state_dict(baseline.state_dict())
    inputs = torch.randn(3, 8, device=device)

    baseline_loss = baseline(inputs).pow(2).mean()
    baseline_loss.backward()
    baseline_grads = [parameter.grad.detach().clone() for parameter in baseline.parameters()]

    with saved_tensor_offload_hooks(enabled=True, mode="streams") as stats:
        candidate_loss = candidate(inputs).pow(2).mean()
    candidate_loss.backward()
    candidate_grads = [parameter.grad.detach().clone() for parameter in candidate.parameters()]

    assert stats.offloaded_tensor_count > 0
    assert stats.offloaded_bytes > 0
    for baseline_grad, candidate_grad in zip(baseline_grads, candidate_grads, strict=True):
        assert torch.allclose(candidate_grad, baseline_grad, atol=1e-5, rtol=1e-5)
