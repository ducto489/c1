from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(slots=True)
class TransformerConfig:
    vocab_size: int = 50257
    num_layers: int = 8
    hidden_size: int = 512
    num_heads: int = 8
    ffn_hidden_size: int = 2048
    max_seq_len: int = 1024
    dropout: float = 0.1


class ProfilePoint(nn.Module):
    def __init__(self, profile_name: str) -> None:
        super().__init__()
        self.d1_profile_name = profile_name

    def forward(self, tensor: Tensor) -> Tensor:
        return tensor


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        if config.hidden_size % config.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.num_heads = config.num_heads
        self.head_dim = config.hidden_size // config.num_heads
        self.qkv = nn.Linear(config.hidden_size, config.hidden_size * 3)
        self.out_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.qkv_profile = ProfilePoint("qkv_projection_output")
        self.attn_profile = ProfilePoint("attention_output")
        self.out_profile = ProfilePoint("attention_projection_output")

    def _project_qkv(self, hidden_states: Tensor) -> Tensor:
        return self.qkv_profile(self.qkv(hidden_states))

    def _attention_core(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        weights = F.softmax(scores, dim=-1)
        weights = self.dropout(weights)
        attended = torch.matmul(weights, value)
        attended = attended.transpose(1, 2).contiguous()
        batch_size, _, seq_len, _ = value.shape
        hidden_size = self.num_heads * self.head_dim
        attended = attended.view(batch_size, seq_len, hidden_size)
        return self.attn_profile(attended)

    def _project_attention_output(self, attended: Tensor) -> Tensor:
        return self.out_profile(self.out_proj(attended))

    def forward(
        self,
        hidden_states: Tensor,
        *,
        checkpoint_qkv_projection: bool = False,
        checkpoint_attention_core: bool = False,
        checkpoint_attention_projection: bool = False,
    ) -> Tensor:
        batch_size, seq_len, hidden_size = hidden_states.shape
        if self.training and checkpoint_qkv_projection:
            qkv = checkpoint(self._project_qkv, hidden_states, use_reentrant=False)
        else:
            qkv = self._project_qkv(hidden_states)
        qkv = qkv.view(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv.unbind(0)
        if self.training and checkpoint_attention_core:
            attended = checkpoint(self._attention_core, query, key, value, use_reentrant=False)
        else:
            attended = self._attention_core(query, key, value)
        if self.training and checkpoint_attention_projection:
            return checkpoint(self._project_attention_output, attended, use_reentrant=False)
        return self._project_attention_output(attended)


class FeedForward(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.fc1 = nn.Linear(config.hidden_size, config.ffn_hidden_size)
        self.fc2 = nn.Linear(config.ffn_hidden_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.intermediate_profile = ProfilePoint("ffn_intermediate")
        self.output_profile = ProfilePoint("ffn_output")

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states = self.intermediate_profile(F.gelu(self.fc1(hidden_states)))
        hidden_states = self.dropout(hidden_states)
        return self.output_profile(self.fc2(hidden_states))


class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(config.hidden_size)
        self.ln2 = nn.LayerNorm(config.hidden_size)
        self.attn = MultiHeadSelfAttention(config)
        self.ffn = FeedForward(config)
        self.layernorm_input_profile = ProfilePoint("layernorm_input")
        self.residual_profile = ProfilePoint("residual_output")

    def forward(
        self,
        hidden_states: Tensor,
        *,
        checkpoint_attention: bool = False,
        checkpoint_qkv_projection: bool = False,
        checkpoint_attention_core: bool = False,
        checkpoint_attention_projection: bool = False,
        checkpoint_ffn: bool = False,
    ) -> Tensor:
        residual = hidden_states
        hidden_states = self.layernorm_input_profile(hidden_states)
        hidden_states = self.ln1(hidden_states)
        if self.training and checkpoint_attention:
            hidden_states = residual + checkpoint(self.attn, hidden_states, use_reentrant=False)
        else:
            hidden_states = residual + self.attn(
                hidden_states,
                checkpoint_qkv_projection=checkpoint_qkv_projection,
                checkpoint_attention_core=checkpoint_attention_core,
                checkpoint_attention_projection=checkpoint_attention_projection,
            )
        residual = self.residual_profile(hidden_states)
        hidden_states = self.ln2(hidden_states)
        if self.training and checkpoint_ffn:
            hidden_states = residual + checkpoint(self.ffn, hidden_states, use_reentrant=False)
        else:
            hidden_states = residual + self.ffn(hidden_states)
        return self.residual_profile(hidden_states)


class D1Transformer(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        use_activation_checkpointing: bool = False,
        selective_checkpoint_layer_ids: set[int] | frozenset[int] | None = None,
        selective_checkpoint_attention_layer_ids: set[int] | frozenset[int] | None = None,
        selective_checkpoint_qkv_projection_layer_ids: set[int] | frozenset[int] | None = None,
        selective_checkpoint_attention_core_layer_ids: set[int] | frozenset[int] | None = None,
        selective_checkpoint_attention_projection_layer_ids: set[int] | frozenset[int] | None = None,
        selective_checkpoint_ffn_layer_ids: set[int] | frozenset[int] | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.use_activation_checkpointing = use_activation_checkpointing
        self.selective_checkpoint_layer_ids = frozenset(selective_checkpoint_layer_ids or ())
        self.selective_checkpoint_attention_layer_ids = frozenset(selective_checkpoint_attention_layer_ids or ())
        self.selective_checkpoint_qkv_projection_layer_ids = frozenset(selective_checkpoint_qkv_projection_layer_ids or ())
        self.selective_checkpoint_attention_core_layer_ids = frozenset(selective_checkpoint_attention_core_layer_ids or ())
        self.selective_checkpoint_attention_projection_layer_ids = frozenset(
            selective_checkpoint_attention_projection_layer_ids or ()
        )
        self.selective_checkpoint_ffn_layer_ids = frozenset(selective_checkpoint_ffn_layer_ids or ())
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embedding_profile = ProfilePoint("embedding_output")
        self.position_embedding = nn.Embedding(config.max_seq_len, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.num_layers)])
        self.final_norm = nn.LayerNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.logits_profile = ProfilePoint("logits_or_lm_head_output")
        self.loss_profile = ProfilePoint("loss_or_cross_entropy_buffer")

    def should_checkpoint_layer(self, layer_index: int) -> bool:
        return self.use_activation_checkpointing or layer_index in self.selective_checkpoint_layer_ids

    def should_checkpoint_attention(self, layer_index: int) -> bool:
        return layer_index in self.selective_checkpoint_attention_layer_ids

    def should_checkpoint_qkv_projection(self, layer_index: int) -> bool:
        return layer_index in self.selective_checkpoint_qkv_projection_layer_ids

    def should_checkpoint_attention_core(self, layer_index: int) -> bool:
        return layer_index in self.selective_checkpoint_attention_core_layer_ids

    def should_checkpoint_attention_projection(self, layer_index: int) -> bool:
        return layer_index in self.selective_checkpoint_attention_projection_layer_ids

    def should_checkpoint_ffn(self, layer_index: int) -> bool:
        return layer_index in self.selective_checkpoint_ffn_layer_ids

    def forward(self, input_ids: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        batch_size, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError("input sequence exceeds max_seq_len")
        positions = torch.arange(seq_len, device=input_ids.device)
        hidden_states = self.token_embedding(input_ids) + self.position_embedding(positions)[None, :, :]
        hidden_states = self.embedding_profile(self.dropout(hidden_states))
        for layer_index, block in enumerate(self.blocks):
            if self.training and self.should_checkpoint_layer(layer_index):
                hidden_states = checkpoint(block, hidden_states, use_reentrant=False)
            else:
                hidden_states = block(
                    hidden_states,
                    checkpoint_attention=self.should_checkpoint_attention(layer_index),
                    checkpoint_qkv_projection=self.should_checkpoint_qkv_projection(layer_index),
                    checkpoint_attention_core=self.should_checkpoint_attention_core(layer_index),
                    checkpoint_attention_projection=self.should_checkpoint_attention_projection(layer_index),
                    checkpoint_ffn=self.should_checkpoint_ffn(layer_index),
                )
        hidden_states = self.final_norm(hidden_states)
        logits = self.logits_profile(self.lm_head(hidden_states))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(batch_size * seq_len, self.config.vocab_size),
                targets.reshape(batch_size * seq_len),
            )
            loss = self.loss_profile(loss)
        return logits, loss
