from __future__ import annotations

import torch

from d1.model.pipeline_model import PipelineTransformer
from d1.model.transformer import D1Transformer, TransformerConfig
from d1.profiling.activation_profiler import ActivationProfiler


def test_transformer_forward_returns_logits_and_loss() -> None:
    model = D1Transformer(
        TransformerConfig(
            vocab_size=128,
            num_layers=2,
            hidden_size=32,
            num_heads=4,
            ffn_hidden_size=64,
            max_seq_len=32,
            dropout=0.0,
        )
    )
    tokens = torch.randint(0, 128, (2, 8))
    targets = torch.randint(0, 128, (2, 8))

    logits, loss = model(tokens, targets)

    assert logits.shape == (2, 8, 128)
    assert loss is not None
    loss.backward()


def test_activation_profiler_collects_named_submodule_records() -> None:
    model = D1Transformer(
        TransformerConfig(
            vocab_size=64,
            num_layers=1,
            hidden_size=16,
            num_heads=4,
            ffn_hidden_size=32,
            max_seq_len=16,
            dropout=0.0,
        )
    )
    profiler = ActivationProfiler(model, config_id="unit")
    tokens = torch.randint(0, 64, (1, 4))

    with profiler:
        model(tokens)

    records = profiler.summary_records()
    names = {record["submodule_name"] for record in records}

    assert "embedding_output" in names
    assert "qkv_projection_output" in names
    assert "ffn_intermediate" in names
    assert all(record["activation_mb"] >= 0.0 for record in records)


def test_pipeline_transformer_runs_on_cpu() -> None:
    config = TransformerConfig(
        vocab_size=96,
        num_layers=4,
        hidden_size=32,
        num_heads=4,
        ffn_hidden_size=64,
        max_seq_len=32,
        dropout=0.0,
    )
    model = PipelineTransformer(config, split_index=2, device0=torch.device("cpu"), device1=torch.device("cpu"))
    tokens = torch.randint(0, 96, (2, 8))
    targets = torch.randint(0, 96, (2, 8))

    logits, loss = model(tokens, targets, microbatch_count=2)

    assert logits.shape == (2, 8, 96)
    assert loss is not None
