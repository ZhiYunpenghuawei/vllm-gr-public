# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Split parent Beams within each request and restore global Beam order."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch

from ..ops.xllm.beam import BeamDecision
from .state import BeamState

if TYPE_CHECKING:
    from ..attention.metadata import BeamDecodeMetadata


def share_decision(group, decision, *, batch, width, steps, parents, grouped, device):
    """Send only the winners and the physical KV reorder indices in one broadcast."""
    if decision is not None:
        packed = decision.state.pack(include_parents=parents, include_scores=True)
        fields = [packed, decision.parent_indices.to(torch.int32).unsqueeze(-1)]
        if grouped:
            fields.append(decision.group_prefix_sums.to(torch.int32).unsqueeze(-1))
        payload = torch.cat(fields, dim=-1)
    else:
        cols = steps * (1 + int(parents)) + 3 + int(grouped)
        payload = torch.empty((batch, width, cols), device=device, dtype=torch.int32)
    group.synchronize(payload)
    if decision is not None:
        return decision
    end = steps * (1 + int(parents))
    state = BeamState(
        payload[..., :steps].contiguous(),
        payload[..., end].contiguous().view(torch.float32),
        payload[..., steps:end].contiguous() if parents else None,
        payload[..., end + 1].bool(),
    )
    return BeamDecision(
        state,
        payload[..., end + 2].contiguous(),
        payload[..., end + 3].contiguous() if grouped else None,
    )


def partition_decode(
    ids: torch.Tensor, positions: torch.Tensor, metadata: BeamDecodeMetadata, group: Any
) -> tuple[torch.Tensor, torch.Tensor, BeamDecodeMetadata, Callable[[torch.Tensor], torch.Tensor]]:
    """Bind local XAttention banks for all layers, then publish two dense collectives."""
    storage = metadata.suffix_storage
    if storage is None:
        raise ValueError("Beam partition requires a packed suffix bank")
    _, layers, batch, width, heads, steps, dim = storage.shape
    size, rank = group.world_size, group.rank_in_group
    if not 0 <= rank < size or not width or len(metadata.suffix_caches) != layers:
        raise ValueError("Invalid Beam partition or suffix geometry")
    chunk = (width + size - 1) // size
    start = min(rank * chunk, width)
    live = min(width - start, chunk)

    def local_rows(rows: torch.Tensor) -> torch.Tensor:
        # The full bank packs K/V, layer and request into the first dimension.
        # A single request can bind each layer directly to its owned Beam rows.
        if live == chunk:
            owned = rows.narrow(1, start, chunk)
            return owned if batch == 1 else owned.contiguous()
        padded = rows.new_zeros((rows.shape[0], chunk, *rows.shape[2:]))
        if live:
            padded[:, :live].copy_(rows[:, start : start + live])
        return padded

    planes, stride = 2 * layers * batch, heads * steps * dim
    bank = storage.view(planes, width, stride)
    local = local_rows(bank).view(2, layers, batch, chunk, heads, steps, dim)
    caches = {name: (local[0, i], local[1, i]) for i, name in enumerate(metadata.suffix_caches)}
    local_metadata = replace(metadata, suffix_caches=caches, suffix_storage=local)

    def restore(hidden: torch.Tensor) -> torch.Tensor:
        # XAttention updates the live step in place. Replay can change the
        # device step without changing any of these graph bindings.
        packed = local.view(planes, chunk, stride).contiguous()
        gathered = group.all_gather(packed, dim=0)
        ordered = gathered.view(size, planes, chunk, stride).transpose(0, 1)
        if width == size * chunk:
            bank.view(planes, size, chunk, stride).copy_(ordered)
        else:
            bank.copy_(ordered.flatten(1, 2)[:, :width])

        rows: torch.Tensor = group.all_gather(hidden.contiguous(), dim=0)
        if batch == 1:
            return rows[:width]
        rows = rows.view(size, batch, chunk, -1).transpose(0, 1).flatten(1, 2)
        return rows[:, :width].reshape(batch * width, -1).contiguous()

    return (
        local_rows(ids.view(batch, width)).reshape(-1),
        local_rows(positions.view(batch, width)).reshape(-1),
        local_metadata,
        restore,
    )
