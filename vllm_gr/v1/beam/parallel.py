# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Rank-local LM-head projection and synchronization for Beam workers."""

from __future__ import annotations

from typing import Any

import torch

from vllm_gr.models import projection_capabilities


class BeamVocabShard:
    """The real rows of a native vLLM head, in ascending global token order."""

    @classmethod
    def for_runner(cls, runner: Any) -> BeamVocabShard | None:
        parallel = getattr(getattr(runner, "vllm_config", None), "parallel_config", None)
        tp = getattr(parallel, "tensor_parallel_size", 1)
        if tp == 1:
            return None
        from vllm.distributed import get_tp_group
        from vllm.model_executor.layers.logits_processor import LogitsProcessor

        model = runner.get_model()
        group = get_tp_group()
        if (
            group.world_size != tp
            or not projection_capabilities(model).indexed_stage
            or type(model.logits_processor) is not LogitsProcessor
            or model.logits_processor.logits_as_input
            or model.lm_head.tp_size != group.world_size
            or model.lm_head.tp_rank != group.rank_in_group
            or model.lm_head.num_added_embeddings
        ):
            raise ValueError(
                "Beam TP requires a native sharded Qwen3 or Qwen3 MoE head without added tokens"
            )
        return cls(model, group, runner.vllm_config.model_config.get_vocab_size())

    def __init__(self, model: Any, group: Any, vocab_size: int) -> None:
        self.group = group
        self.head = model.lm_head
        self.processor = model.logits_processor
        indices = self.head.shard_indices
        self.start = min(indices.org_vocab_start_index, vocab_size)
        self.end = min(indices.org_vocab_end_index, vocab_size)
        if vocab_size > self.processor.org_vocab_size or vocab_size > self.head.org_vocab_size:
            raise ValueError("Beam vocabulary exceeds the output head")
        self.token_ids = torch.arange(self.start, self.end, device=self.head.weight.device)

    def project(self, hidden: torch.Tensor) -> torch.Tensor:
        # Keep vLLM's head dtype, soft cap and scale. skip_gather retains padding.
        logits = self.processor(self.head, hidden, skip_gather=True)
        return logits[:, : self.end - self.start]

    def window(
        self, logits: torch.Tensor, offset: int, size: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Intersect a shared catalog window with this rank, including empty overlaps."""
        left = max(offset - self.start, 0)
        right = max(offset + size - self.start, 0)
        return logits[:, left:right], self.token_ids[left:right]

    def synchronize(self, *tensors: torch.Tensor | None) -> None:
        """Make rank zero's decision authoritative before any local KV gather."""
        broadcast_rows(self.group, *tensors)


class BeamContextGroup:
    """Keep one authoritative TP group for candidates and parent history."""

    @classmethod
    def for_runner(cls, runner: Any, shard: BeamVocabShard | None) -> BeamContextGroup | None:
        parallel = getattr(getattr(runner, "vllm_config", None), "parallel_config", None)
        if getattr(parallel, "prefill_context_parallel_size", 1) == 1:
            return None
        from vllm.distributed.parallel_state import get_pcp_group

        return cls(get_pcp_group(), shard)

    def __init__(self, group: Any, shard: BeamVocabShard | None):
        self.group = group
        self.shard = shard
        self.primary = group.rank_in_group == 0

    def synchronize(self, *tensors: torch.Tensor | None) -> None:
        if self.primary and self.shard is not None:
            self.shard.synchronize(*tensors)
        broadcast_rows(self.group, *tensors)


def broadcast_rows(group: Any, *tensors: torch.Tensor | None) -> None:
    for tensor in tensors:
        if tensor is None or not tensor.numel():
            continue
        buffer = tensor.contiguous()
        group.broadcast(buffer, src=0)
        if buffer is not tensor:
            tensor.copy_(buffer)
