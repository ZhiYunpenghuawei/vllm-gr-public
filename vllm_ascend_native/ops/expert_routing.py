# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Local dispatch for eager expert parallelism with replicated token rows."""

from collections.abc import Callable

import torch


def apply_local_experts(
    hidden: torch.Tensor,
    expert_ids: torch.Tensor,
    weights: torch.Tensor,
    expert_map: torch.Tensor,
    local_experts: int,
    run_experts: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Compute this rank's weighted contribution, preserving every token/slot pair."""
    local = expert_map.index_select(0, expert_ids.reshape(-1))
    # The compact dispatch has a data-dependent length. Only eager execution
    # can use it. Idle ranks still contribute zeros to the runner's reduction.
    slots = (local >= 0).nonzero().flatten()
    if slots.numel() == 0:
        return torch.zeros_like(hidden)

    experts, order = local.index_select(0, slots).sort(stable=True)
    slots = slots.index_select(0, order)
    boundaries = torch.arange(local_experts + 1, device=experts.device, dtype=experts.dtype)
    starts = torch.searchsorted(experts, boundaries)
    counts = starts[1:] - starts[:-1]
    rows = hidden.index_select(0, slots // expert_ids.shape[1])
    values = run_experts(rows, counts)

    # Scatter by unique route slot rather than accumulating duplicate token
    # indices with floating-point atomics. Preserve the global routing weights.
    restored = values.new_zeros((expert_ids.numel(), hidden.shape[1]))
    restored.index_copy_(0, slots, values)
    return torch.bmm(
        weights.to(values.dtype).unsqueeze(1), restored.view(*expert_ids.shape, hidden.shape[1])
    ).squeeze(1)
