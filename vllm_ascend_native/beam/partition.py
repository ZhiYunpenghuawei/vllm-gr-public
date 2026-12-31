# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Distribute one Beam decision to the context groups."""

from __future__ import annotations

import torch

from ..ops.xllm.beam import BeamDecision
from .state import BeamState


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
