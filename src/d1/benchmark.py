from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass

import torch
from torch import nn

from d1.model.pipeline_model import PipelineTransformer
from d1.model.transformer import D1Transformer, TransformerConfig
from d1.planner.runtime_policy import load_selective_recompute_policy
from d1.runtime.saved_tensor_offload import saved_tensor_offload_hooks


HOOK_OFFLOAD_POLICIES = {"uniform_offload", "uniform_offload_hooks"}
STREAM_OFFLOAD_POLICIES = {"uniform_offload_streams"}


@dataclass(slots=True)
class BaselineMetrics:
    config_id: str
    model_name: str
    num_layers: int
    hidden_size: int
    seq_len: int
    batch_size: int
    microbatch_count: int
    pipeline_degree: int
    policy_name: str
    peak_memory_gpu0_mb: float
    peak_memory_gpu1_mb: float
    step_time_ms: float
    tokens_per_sec: float
    notes: str

    def to_row(self) -> dict[str, object]:
        return asdict(self)


@dataclass(slots=True)
class PipelineBubbleMetrics:
    config_id: str
    model_name: str
    num_layers: int
    hidden_size: int
    seq_len: int
    batch_size: int
    microbatch_count: int
    pipeline_degree: int
    stage0_forward_ms: float
    stage1_forward_ms: float
    sequential_forward_ms: float
    estimated_pipeline_forward_ms: float
    estimated_bubble_ms: float
    estimated_bubble_fraction: float
    backward_ms: float
    total_step_ms: float
    peak_memory_gpu0_mb: float
    peak_memory_gpu1_mb: float
    notes: str

    def to_row(self) -> dict[str, object]:
        return asdict(self)


def baseline_row(**kwargs: object) -> dict[str, object]:
    return BaselineMetrics(**kwargs).to_row()


def pipeline_bubble_row(**kwargs: object) -> dict[str, object]:
    return PipelineBubbleMetrics(**kwargs).to_row()


def config_id_for(config: TransformerConfig, *, seq_len: int) -> str:
    return f"layers{config.num_layers}_hidden{config.hidden_size}_seq{seq_len}"


def _device_peak_memory_mb(device: torch.device) -> float:
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / (1024 * 1024)


def _maybe_reset_peak_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _synchronize(devices: list[torch.device]) -> None:
    for device in devices:
        if device.type == "cuda":
            torch.cuda.synchronize(device)


def _timed_pipeline_step(
    model: PipelineTransformer,
    tokens: torch.Tensor,
    targets: torch.Tensor,
    *,
    microbatch_count: int,
) -> tuple[torch.Tensor, torch.Tensor | None, float, float]:
    token_chunks = tokens.chunk(microbatch_count, dim=0)
    target_chunks = targets.chunk(microbatch_count, dim=0)
    logits_parts: list[torch.Tensor] = []
    losses: list[torch.Tensor] = []
    stage0_forward_ms = 0.0
    stage1_forward_ms = 0.0

    for token_chunk, target_chunk in zip(token_chunks, target_chunks, strict=True):
        stage0_input = token_chunk.to(model.device0)
        stage0_start = time.perf_counter()
        stage0_out = model.stage0(stage0_input)
        _synchronize([model.device0])
        stage0_forward_ms += (time.perf_counter() - stage0_start) * 1000.0

        transfer_out = stage0_out.to(model.device1)
        stage1_target = target_chunk.to(model.device1)
        stage1_start = time.perf_counter()
        logits, loss = model.stage1(transfer_out, stage1_target)
        _synchronize([model.device1])
        stage1_forward_ms += (time.perf_counter() - stage1_start) * 1000.0

        logits_parts.append(logits.to(tokens.device))
        if loss is not None:
            losses.append(loss.to(tokens.device))

    logits = torch.cat(logits_parts, dim=0)
    mean_loss = torch.stack(losses).mean() if losses else None
    return logits, mean_loss, stage0_forward_ms, stage1_forward_ms


def estimate_pipeline_bubble(
    stage0_forward_ms: float,
    stage1_forward_ms: float,
    *,
    microbatch_count: int,
) -> tuple[float, float, float, float]:
    if microbatch_count <= 0:
        raise ValueError("microbatch_count must be positive")

    sequential_forward_ms = stage0_forward_ms + stage1_forward_ms
    avg_stage0_ms = stage0_forward_ms / microbatch_count
    avg_stage1_ms = stage1_forward_ms / microbatch_count
    estimated_pipeline_forward_ms = avg_stage0_ms + avg_stage1_ms + (microbatch_count - 1) * max(avg_stage0_ms, avg_stage1_ms)
    estimated_bubble_ms = max(0.0, sequential_forward_ms - estimated_pipeline_forward_ms)
    estimated_bubble_fraction = 0.0 if sequential_forward_ms == 0.0 else estimated_bubble_ms / sequential_forward_ms
    return sequential_forward_ms, estimated_pipeline_forward_ms, estimated_bubble_ms, estimated_bubble_fraction


def synthetic_batch(
    config: TransformerConfig,
    *,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
    targets = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
    return tokens, targets


def benchmark_single_device(
    config: TransformerConfig,
    *,
    batch_size: int,
    seq_len: int,
    policy_name: str,
    policy_plan_path=None,
    warmup_steps: int,
    measure_steps: int,
    device: torch.device,
) -> BaselineMetrics:
    selective_checkpoint_attention_layer_ids: frozenset[int] = frozenset()
    selective_checkpoint_qkv_projection_layer_ids: frozenset[int] = frozenset()
    selective_checkpoint_attention_core_layer_ids: frozenset[int] = frozenset()
    selective_checkpoint_attention_projection_layer_ids: frozenset[int] = frozenset()
    selective_checkpoint_ffn_layer_ids: frozenset[int] = frozenset()
    notes = ""
    config_id = config_id_for(config, seq_len=seq_len)
    if policy_name == "planned_selective_recompute":
        if policy_plan_path is None:
            raise ValueError("policy_plan_path is required for planned_selective_recompute")
        runtime_policy = load_selective_recompute_policy(policy_plan_path)
        if runtime_policy.config_id != config_id:
            raise ValueError(
                f"policy plan config_id {runtime_policy.config_id!r} does not match benchmark config_id {config_id!r}"
            )
        selective_checkpoint_attention_layer_ids = runtime_policy.checkpoint_attention_layer_ids
        selective_checkpoint_qkv_projection_layer_ids = runtime_policy.checkpoint_qkv_projection_layer_ids
        selective_checkpoint_attention_core_layer_ids = runtime_policy.checkpoint_attention_core_layer_ids
        selective_checkpoint_attention_projection_layer_ids = runtime_policy.checkpoint_attention_projection_layer_ids
        selective_checkpoint_ffn_layer_ids = runtime_policy.checkpoint_ffn_layer_ids
        notes = (
            f"runtime selective checkpoint from {policy_plan_path}; "
            f"checkpoint_qkv_projection_layers={sorted(selective_checkpoint_qkv_projection_layer_ids)}; "
            f"checkpoint_attention_core_layers={sorted(selective_checkpoint_attention_core_layer_ids)}; "
            f"checkpoint_attention_projection_layers={sorted(selective_checkpoint_attention_projection_layer_ids)}; "
            f"checkpoint_ffn_layers={sorted(selective_checkpoint_ffn_layer_ids)}; "
            f"unsupported_entries={list(runtime_policy.unsupported_entries)}"
        )
    elif policy_name in {"attention_recompute", "ffn_recompute", "attention_ffn_recompute"}:
        all_layer_ids = frozenset(range(config.num_layers))
        if policy_name in {"attention_recompute", "attention_ffn_recompute"}:
            selective_checkpoint_attention_layer_ids = all_layer_ids
        if policy_name in {"ffn_recompute", "attention_ffn_recompute"}:
            selective_checkpoint_ffn_layer_ids = all_layer_ids
        notes = (
            f"checkpoint_attention_layers={sorted(selective_checkpoint_attention_layer_ids)}; "
            f"checkpoint_ffn_layers={sorted(selective_checkpoint_ffn_layer_ids)}"
        )
    elif policy_name in HOOK_OFFLOAD_POLICIES:
        notes = "uniform saved-tensor offload via saved_tensors_hooks"
    elif policy_name in STREAM_OFFLOAD_POLICIES:
        notes = "uniform saved-tensor offload via dedicated CUDA streams"

    model = D1Transformer(
        config,
        use_activation_checkpointing=(policy_name == "full_layer_recompute"),
        selective_checkpoint_attention_layer_ids=selective_checkpoint_attention_layer_ids,
        selective_checkpoint_qkv_projection_layer_ids=selective_checkpoint_qkv_projection_layer_ids,
        selective_checkpoint_attention_core_layer_ids=selective_checkpoint_attention_core_layer_ids,
        selective_checkpoint_attention_projection_layer_ids=selective_checkpoint_attention_projection_layer_ids,
        selective_checkpoint_ffn_layer_ids=selective_checkpoint_ffn_layer_ids,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tokens, targets = synthetic_batch(config, batch_size=batch_size, seq_len=seq_len, device=device)

    model.train()
    for _ in range(warmup_steps):
        optimizer.zero_grad(set_to_none=True)
        context = _offload_context_for_policy(policy_name)
        with context:
            _, loss = model(tokens, targets)
        assert loss is not None
        loss.backward()
        optimizer.step()

    _maybe_reset_peak_memory(device)
    timings: list[float] = []
    offloaded_tensor_count = 0
    offloaded_bytes = 0
    for _ in range(measure_steps):
        optimizer.zero_grad(set_to_none=True)
        start = time.perf_counter()
        context = _offload_context_for_policy(policy_name)
        with context as offload_stats:
            _, loss = model(tokens, targets)
        assert loss is not None
        loss.backward()
        if offload_stats is not None:
            offloaded_tensor_count += offload_stats.offloaded_tensor_count
            offloaded_bytes += offload_stats.offloaded_bytes
        optimizer.step()
        _synchronize([device])
        timings.append((time.perf_counter() - start) * 1000.0)

    mean_step_time_ms = sum(timings) / len(timings)
    tokens_per_sec = (batch_size * seq_len) / (mean_step_time_ms / 1000.0)
    if policy_name in HOOK_OFFLOAD_POLICIES:
        notes = (
            "uniform saved-tensor offload via saved_tensors_hooks; "
            f"offloaded_tensors={offloaded_tensor_count}; "
            f"offloaded_mb={offloaded_bytes / (1024 * 1024):.2f}; "
            "leaf parameter tensors remain on GPU"
        )
    elif policy_name in STREAM_OFFLOAD_POLICIES:
        notes = (
            "uniform saved-tensor offload via dedicated CUDA streams; "
            f"offloaded_tensors={offloaded_tensor_count}; "
            f"offloaded_mb={offloaded_bytes / (1024 * 1024):.2f}; "
            "leaf parameter tensors remain on GPU"
        )
    return BaselineMetrics(
        config_id=config_id,
        model_name="d1_transformer",
        num_layers=config.num_layers,
        hidden_size=config.hidden_size,
        seq_len=seq_len,
        batch_size=batch_size,
        microbatch_count=1,
        pipeline_degree=1,
        policy_name=policy_name,
        peak_memory_gpu0_mb=_device_peak_memory_mb(device),
        peak_memory_gpu1_mb=0.0,
        step_time_ms=mean_step_time_ms,
        tokens_per_sec=tokens_per_sec,
        notes=notes,
    )


def _offload_context_for_policy(policy_name: str):
    if policy_name in HOOK_OFFLOAD_POLICIES:
        return saved_tensor_offload_hooks(enabled=True, mode="hooks")
    if policy_name in STREAM_OFFLOAD_POLICIES:
        return saved_tensor_offload_hooks(enabled=True, mode="streams")
    return nullcontext(None)


def benchmark_pipeline(
    config: TransformerConfig,
    *,
    batch_size: int,
    seq_len: int,
    microbatch_count: int,
    warmup_steps: int,
    measure_steps: int,
    device0: torch.device,
    device1: torch.device,
) -> BaselineMetrics:
    model = PipelineTransformer(
        config,
        split_index=max(1, config.num_layers // 2),
        device0=device0,
        device1=device1,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tokens, targets = synthetic_batch(config, batch_size=batch_size, seq_len=seq_len, device=torch.device("cpu"))

    model.train()
    for _ in range(warmup_steps):
        optimizer.zero_grad(set_to_none=True)
        _, loss = model(tokens, targets, microbatch_count=microbatch_count)
        assert loss is not None
        loss.backward()
        optimizer.step()

    _maybe_reset_peak_memory(device0)
    _maybe_reset_peak_memory(device1)
    timings: list[float] = []
    for _ in range(measure_steps):
        optimizer.zero_grad(set_to_none=True)
        start = time.perf_counter()
        _, loss = model(tokens, targets, microbatch_count=microbatch_count)
        assert loss is not None
        loss.backward()
        optimizer.step()
        _synchronize([device0, device1])
        timings.append((time.perf_counter() - start) * 1000.0)

    mean_step_time_ms = sum(timings) / len(timings)
    tokens_per_sec = (batch_size * seq_len) / (mean_step_time_ms / 1000.0)
    return BaselineMetrics(
        config_id=f"{config_id_for(config, seq_len=seq_len)}_pp2",
        model_name="d1_transformer_pipeline",
        num_layers=config.num_layers,
        hidden_size=config.hidden_size,
        seq_len=seq_len,
        batch_size=batch_size,
        microbatch_count=microbatch_count,
        pipeline_degree=2,
        policy_name="save_all",
        peak_memory_gpu0_mb=_device_peak_memory_mb(device0),
        peak_memory_gpu1_mb=_device_peak_memory_mb(device1),
        step_time_ms=mean_step_time_ms,
        tokens_per_sec=tokens_per_sec,
        notes="sequential microbatch pipeline baseline",
    )


def benchmark_pipeline_bubble(
    config: TransformerConfig,
    *,
    batch_size: int,
    seq_len: int,
    microbatch_count: int,
    warmup_steps: int,
    measure_steps: int,
    device0: torch.device,
    device1: torch.device,
) -> PipelineBubbleMetrics:
    model = PipelineTransformer(
        config,
        split_index=max(1, config.num_layers // 2),
        device0=device0,
        device1=device1,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    tokens, targets = synthetic_batch(config, batch_size=batch_size, seq_len=seq_len, device=torch.device("cpu"))

    model.train()
    for _ in range(warmup_steps):
        optimizer.zero_grad(set_to_none=True)
        _, loss, _, _ = _timed_pipeline_step(model, tokens, targets, microbatch_count=microbatch_count)
        assert loss is not None
        loss.backward()
        optimizer.step()

    _maybe_reset_peak_memory(device0)
    _maybe_reset_peak_memory(device1)
    stage0_forward_timings: list[float] = []
    stage1_forward_timings: list[float] = []
    backward_timings: list[float] = []
    total_step_timings: list[float] = []
    for _ in range(measure_steps):
        optimizer.zero_grad(set_to_none=True)
        step_start = time.perf_counter()
        _, loss, stage0_forward_ms, stage1_forward_ms = _timed_pipeline_step(
            model,
            tokens,
            targets,
            microbatch_count=microbatch_count,
        )
        assert loss is not None
        backward_start = time.perf_counter()
        loss.backward()
        optimizer.step()
        _synchronize([device0, device1])
        backward_timings.append((time.perf_counter() - backward_start) * 1000.0)
        total_step_timings.append((time.perf_counter() - step_start) * 1000.0)
        stage0_forward_timings.append(stage0_forward_ms)
        stage1_forward_timings.append(stage1_forward_ms)

    mean_stage0_forward_ms = sum(stage0_forward_timings) / len(stage0_forward_timings)
    mean_stage1_forward_ms = sum(stage1_forward_timings) / len(stage1_forward_timings)
    mean_backward_ms = sum(backward_timings) / len(backward_timings)
    mean_total_step_ms = sum(total_step_timings) / len(total_step_timings)
    sequential_forward_ms, estimated_pipeline_forward_ms, estimated_bubble_ms, estimated_bubble_fraction = estimate_pipeline_bubble(
        mean_stage0_forward_ms,
        mean_stage1_forward_ms,
        microbatch_count=microbatch_count,
    )

    return PipelineBubbleMetrics(
        config_id=f"layers{config.num_layers}_hidden{config.hidden_size}_seq{seq_len}_pp2",
        model_name="d1_transformer_pipeline",
        num_layers=config.num_layers,
        hidden_size=config.hidden_size,
        seq_len=seq_len,
        batch_size=batch_size,
        microbatch_count=microbatch_count,
        pipeline_degree=2,
        stage0_forward_ms=mean_stage0_forward_ms,
        stage1_forward_ms=mean_stage1_forward_ms,
        sequential_forward_ms=sequential_forward_ms,
        estimated_pipeline_forward_ms=estimated_pipeline_forward_ms,
        estimated_bubble_ms=estimated_bubble_ms,
        estimated_bubble_fraction=estimated_bubble_fraction,
        backward_ms=mean_backward_ms,
        total_step_ms=mean_total_step_ms,
        peak_memory_gpu0_mb=_device_peak_memory_mb(device0),
        peak_memory_gpu1_mb=_device_peak_memory_mb(device1),
        notes="estimated 2-stage forward bubble from per-microbatch stage timings",
    )
