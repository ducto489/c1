from __future__ import annotations

import json
from pathlib import Path

import torch

from d1.model.transformer import D1Transformer, TransformerConfig
from d1.planner.runtime_policy import load_selective_recompute_policy


def test_load_selective_recompute_policy_maps_non_save_actions_to_attention_and_ffn(tmp_path: Path) -> None:
    plan_path = tmp_path / "policy_plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "config_id": "cfg",
                "policy": [
                    {"layer_id": 0, "submodule_name": "embedding_output", "action": "save"},
                    {"layer_id": 1, "submodule_name": "ffn_intermediate", "action": "recompute"},
                    {"layer_id": 3, "submodule_name": "attention_output", "action": "offload"},
                    {"layer_id": 4, "submodule_name": "qkv_projection_output", "action": "recompute"},
                    {"layer_id": 5, "submodule_name": "ffn_output", "action": "offload"},
                ],
            }
        ),
        encoding="utf-8",
    )

    runtime_policy = load_selective_recompute_policy(plan_path)

    assert runtime_policy.config_id == "cfg"
    assert runtime_policy.checkpoint_attention_layer_ids == frozenset({3, 4})
    assert runtime_policy.checkpoint_qkv_projection_layer_ids == frozenset({4})
    assert runtime_policy.checkpoint_attention_core_layer_ids == frozenset({3})
    assert runtime_policy.checkpoint_attention_projection_layer_ids == frozenset()
    assert runtime_policy.checkpoint_ffn_layer_ids == frozenset({1, 5})
    assert runtime_policy.checkpoint_layer_ids == frozenset({1, 3, 4, 5})
    assert runtime_policy.unsupported_entries == ()


def test_load_selective_recompute_policy_marks_unsupported_runtime_points(tmp_path: Path) -> None:
    plan_path = tmp_path / "policy_plan.json"
    plan_path.write_text(
        json.dumps(
            {
                "config_id": "cfg",
                "policy": [
                    {"layer_id": -1, "submodule_name": "logits_or_lm_head_output", "action": "recompute"},
                    {"layer_id": 0, "submodule_name": "layernorm_input", "action": "recompute"},
                    {"layer_id": 1, "submodule_name": "residual_output", "action": "offload"},
                    {"layer_id": 2, "submodule_name": "ffn_intermediate", "action": "recompute"},
                ],
            }
        ),
        encoding="utf-8",
    )

    runtime_policy = load_selective_recompute_policy(plan_path)

    assert runtime_policy.checkpoint_layer_ids == frozenset({2})
    assert runtime_policy.checkpoint_attention_layer_ids == frozenset()
    assert runtime_policy.checkpoint_ffn_layer_ids == frozenset({2})
    assert runtime_policy.unsupported_entries == (
        "-1:logits_or_lm_head_output:recompute",
        "0:layernorm_input:recompute",
        "1:residual_output:offload",
    )


def test_transformer_runs_with_selective_checkpoint_layers() -> None:
    model = D1Transformer(
        TransformerConfig(
            vocab_size=128,
            num_layers=3,
            hidden_size=32,
            num_heads=4,
            ffn_hidden_size=64,
            max_seq_len=32,
            dropout=0.0,
        ),
        selective_checkpoint_layer_ids={1},
    )
    model.train()
    tokens = torch.randint(0, 128, (2, 8))
    targets = torch.randint(0, 128, (2, 8))

    logits, loss = model(tokens, targets)

    assert logits.shape == (2, 8, 128)
    assert loss is not None
    assert model.should_checkpoint_layer(0) is False
    assert model.should_checkpoint_layer(1) is True
    loss.backward()


def test_transformer_runs_with_attention_only_checkpointing() -> None:
    model = D1Transformer(
        TransformerConfig(
            vocab_size=128,
            num_layers=3,
            hidden_size=32,
            num_heads=4,
            ffn_hidden_size=64,
            max_seq_len=32,
            dropout=0.0,
        ),
        selective_checkpoint_attention_layer_ids={1},
    )
    model.train()
    tokens = torch.randint(0, 128, (2, 8))
    targets = torch.randint(0, 128, (2, 8))

    logits, loss = model(tokens, targets)

    assert logits.shape == (2, 8, 128)
    assert loss is not None
    assert model.should_checkpoint_attention(0) is False
    assert model.should_checkpoint_attention(1) is True
    assert model.should_checkpoint_ffn(1) is False
    loss.backward()


def test_transformer_runs_with_fine_attention_checkpointing() -> None:
    model = D1Transformer(
        TransformerConfig(
            vocab_size=128,
            num_layers=3,
            hidden_size=32,
            num_heads=4,
            ffn_hidden_size=64,
            max_seq_len=32,
            dropout=0.0,
        ),
        selective_checkpoint_qkv_projection_layer_ids={0},
        selective_checkpoint_attention_core_layer_ids={1},
        selective_checkpoint_attention_projection_layer_ids={2},
    )
    model.train()
    tokens = torch.randint(0, 128, (2, 8))
    targets = torch.randint(0, 128, (2, 8))

    logits, loss = model(tokens, targets)

    assert logits.shape == (2, 8, 128)
    assert loss is not None
    assert model.should_checkpoint_qkv_projection(0) is True
    assert model.should_checkpoint_attention_core(1) is True
    assert model.should_checkpoint_attention_projection(2) is True
    assert model.should_checkpoint_attention(1) is False
    loss.backward()


def test_transformer_runs_with_ffn_only_checkpointing() -> None:
    model = D1Transformer(
        TransformerConfig(
            vocab_size=128,
            num_layers=3,
            hidden_size=32,
            num_heads=4,
            ffn_hidden_size=64,
            max_seq_len=32,
            dropout=0.0,
        ),
        selective_checkpoint_ffn_layer_ids={2},
    )
    model.train()
    tokens = torch.randint(0, 128, (2, 8))
    targets = torch.randint(0, 128, (2, 8))

    logits, loss = model(tokens, targets)

    assert logits.shape == (2, 8, 128)
    assert loss is not None
    assert model.should_checkpoint_attention(2) is False
    assert model.should_checkpoint_ffn(1) is False
    assert model.should_checkpoint_ffn(2) is True
    loss.backward()


def test_transformer_full_layer_checkpointing_still_works() -> None:
    model = D1Transformer(
        TransformerConfig(
            vocab_size=128,
            num_layers=2,
            hidden_size=32,
            num_heads=4,
            ffn_hidden_size=64,
            max_seq_len=32,
            dropout=0.0,
        ),
        use_activation_checkpointing=True,
    )
    model.train()
    tokens = torch.randint(0, 128, (2, 8))
    targets = torch.randint(0, 128, (2, 8))

    logits, loss = model(tokens, targets)

    assert logits.shape == (2, 8, 128)
    assert loss is not None
    assert model.should_checkpoint_layer(0) is True
    loss.backward()
