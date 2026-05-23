from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from d1.model.transformer import ProfilePoint, TransformerBlock, TransformerConfig


@dataclass(slots=True)
class PipelineStageOutput:
    hidden_states: Tensor


class PipelineStage0(nn.Module):
    def __init__(self, config: TransformerConfig, blocks: list[TransformerBlock]) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.hidden_size)
        self.position_embedding = nn.Embedding(config.max_seq_len, config.hidden_size)
        self.embedding_profile = ProfilePoint("embedding_output")
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(blocks)

    def forward(self, input_ids: Tensor) -> Tensor:
        _, seq_len = input_ids.shape
        positions = torch.arange(seq_len, device=input_ids.device)
        hidden_states = self.token_embedding(input_ids) + self.position_embedding(positions)[None, :, :]
        hidden_states = self.embedding_profile(self.dropout(hidden_states))
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return hidden_states


class PipelineStage1(nn.Module):
    def __init__(self, config: TransformerConfig, blocks: list[TransformerBlock], lm_head: nn.Linear) -> None:
        super().__init__()
        self.config = config
        self.blocks = nn.ModuleList(blocks)
        self.final_norm = nn.LayerNorm(config.hidden_size)
        self.lm_head = lm_head

    def forward(self, hidden_states: Tensor, targets: Tensor | None = None) -> tuple[Tensor, Tensor | None]:
        for block in self.blocks:
            hidden_states = block(hidden_states)
        hidden_states = self.final_norm(hidden_states)
        logits = self.lm_head(hidden_states)
        loss = None
        if targets is not None:
            batch_size, seq_len, _ = logits.shape
            loss = F.cross_entropy(
                logits.reshape(batch_size * seq_len, self.config.vocab_size),
                targets.reshape(batch_size * seq_len),
            )
        return logits, loss


class PipelineTransformer(nn.Module):
    def __init__(
        self,
        config: TransformerConfig,
        *,
        split_index: int,
        device0: torch.device,
        device1: torch.device,
    ) -> None:
        super().__init__()
        if split_index <= 0 or split_index >= config.num_layers:
            raise ValueError("split_index must be between 1 and num_layers - 1")
        stage0_blocks = [TransformerBlock(config) for _ in range(split_index)]
        stage1_blocks = [TransformerBlock(config) for _ in range(config.num_layers - split_index)]
        self.stage0 = PipelineStage0(config, stage0_blocks).to(device0)
        self.stage1 = PipelineStage1(config, stage1_blocks, nn.Linear(config.hidden_size, config.vocab_size, bias=False)).to(
            device1
        )
        self.config = config
        self.device0 = device0
        self.device1 = device1

    def forward(
        self,
        input_ids: Tensor,
        targets: Tensor | None = None,
        *,
        microbatch_count: int = 1,
    ) -> tuple[Tensor, Tensor | None]:
        token_chunks = input_ids.chunk(microbatch_count, dim=0)
        target_chunks = targets.chunk(microbatch_count, dim=0) if targets is not None else [None] * len(token_chunks)
        logits_parts: list[Tensor] = []
        losses: list[Tensor] = []

        for token_chunk, target_chunk in zip(token_chunks, target_chunks, strict=True):
            stage0_out = self.stage0(token_chunk.to(self.device0))
            stage1_input = stage0_out.to(self.device1)
            logits, loss = self.stage1(stage1_input, None if target_chunk is None else target_chunk.to(self.device1))
            logits_parts.append(logits.to(input_ids.device))
            if loss is not None:
                losses.append(loss.to(input_ids.device))

        logits = torch.cat(logits_parts, dim=0)
        mean_loss = torch.stack(losses).mean() if losses else None
        return logits, mean_loss
