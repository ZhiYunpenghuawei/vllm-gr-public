# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Causal Prefill query partitions with replicated prompt KV."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import torch


class PrefillPartition:
    """Split flattened uncached rows, retaining global positions and request order."""

    def __init__(self, total: int, group: Any) -> None:
        size, rank = group.world_size, group.rank_in_group
        if total < 0 or not 0 <= rank < size:
            raise ValueError("Invalid Prefill row count or context rank")
        self.group = group
        self.total = total
        self.chunk = (total + size - 1) // size
        self.paired = self.chunk >= 256 and total % (2 * size) == 0
        self.spans: tuple[tuple[int, int], ...]
        if self.paired:
            # Pair early and late queries so every rank sees equal causal work.
            half = self.chunk // 2
            self.spans = (
                (rank * half, (rank + 1) * half),
                (total - (rank + 1) * half, total - rank * half),
            )
        else:
            start = rank * self.chunk
            self.spans = ((start, min(start + self.chunk, total)),)

    @classmethod
    def for_config(cls, config: Any, total: int) -> PrefillPartition | None:
        parallel = getattr(config, "parallel_config", None)
        # A short cache hit costs less to replicate than to exchange every layer.
        if total <= 128 or getattr(parallel, "prefill_context_parallel_size", 1) == 1:
            return None
        from vllm.distributed.parallel_state import get_pcp_group

        return cls(total, get_pcp_group())

    def local(self, tensor: torch.Tensor) -> torch.Tensor:
        """Pad the tail, including ranks which own no real query rows."""
        if tensor.shape[0] != self.total:
            raise ValueError("Expected all uncached Prefill rows")
        if self.paired:
            return torch.cat([tensor[left:right] for left, right in self.spans])
        start, stop = self.spans[0]
        rows = tensor[start:stop]
        missing = self.chunk - rows.shape[0]
        if not missing:
            return rows.contiguous()
        padding = tensor.new_zeros((missing, *tensor.shape[1:]))
        return torch.cat((rows, padding), dim=0)

    def rank_major(self, slots: torch.Tensor) -> torch.Tensor:
        """Permute slots once per forward instead of reordering every layer's KV."""
        if not self.paired:
            return slots
        early, late = slots.view(2, self.group.world_size, -1).unbind(0)
        return torch.stack((early, late.flip(0)), dim=1).flatten()

    def gather(self, tensor: torch.Tensor, *, rank_major: bool = False) -> torch.Tensor:
        """Restore global rows for KV writes, dropping communication padding."""
        if tensor.shape[0] != self.chunk:
            raise ValueError("Expected a padded local Prefill shard")
        if not self.total:
            return tensor
        gathered: torch.Tensor = self.group.all_gather(tensor.contiguous(), dim=0)
        if self.paired and not rank_major:
            early, late = gathered.view(
                self.group.world_size, 2, self.chunk // 2, *tensor.shape[1:]
            ).unbind(1)
            return torch.cat((early, late.flip(0))).flatten(0, 1)
        return gathered[: self.total]

    def select(self, hidden: torch.Tensor, indices: torch.Tensor | None) -> torch.Tensor:
        """Restore the requested global rows once, before projecting the LM head."""
        if indices is None:
            return self.gather(hidden)
        if hidden.shape[0] != self.chunk or indices.ndim != 1:
            raise ValueError("Expected local hidden states and flat global logits indices")
        if not indices.numel():
            return hidden[:0]
        # Every rank uses the same logical request order. Only the owner of a
        # request's last real token contributes to the sum, even on prefix hits.
        start, stop = self.spans[0]
        offsets = indices - start
        inactive = (offsets < 0) | (indices >= stop)
        if self.paired:
            start, stop = self.spans[1]
            offsets = torch.where(indices >= start, indices - start + self.chunk // 2, offsets)
            inactive = inactive & ((indices < start) | (indices >= stop))
        selected = hidden.index_select(0, offsets.masked_fill(inactive, 0))
        selected.masked_fill_(inactive.view((-1,) + (1,) * (hidden.ndim - 1)), 0)
        result: torch.Tensor = self.group.all_reduce(selected)
        return result

    def segments(
        self, query_start_loc: tuple[int, ...], seq_lens: tuple[int, ...]
    ) -> Iterator[tuple[int, int, int, int, int]]:
        """Yield request, local query bounds, global query start and visible KV length."""
        if (
            len(query_start_loc) != len(seq_lens) + 1
            or query_start_loc[0] != 0
            or query_start_loc[-1] != self.total
        ):
            raise ValueError("Prefill request boundaries must cover all uncached rows")
        offset = 0
        for start, stop in self.spans:
            for request, length in enumerate(seq_lens):
                begin, end = query_start_loc[request : request + 2]
                if not 0 <= end - begin <= length:
                    raise ValueError("Invalid Prefill query or prefix length")
                left = max(start, begin)
                right = min(stop, end)
                if left < right:
                    # Right-down causal masking includes the cached prefix.
                    visible = length - (end - right)
                    yield request, offset + left - start, offset + right - start, begin, visible
            offset += stop - start

    def query_layout(self, starts, lengths, table):
        """Map each local run to its owner's full page table and causal end."""
        local = list(self.segments(starts, lengths))
        rows = [table[i : i + 1] for i, *_ in local]
        pages = torch.cat(rows) if len(rows) > 1 else rows[0]
        return [row[2] for row in local], [row[4] for row in local], pages
