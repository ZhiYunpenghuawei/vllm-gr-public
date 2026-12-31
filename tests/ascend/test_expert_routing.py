# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import pytest
import torch

from vllm_ascend_native.ops.expert_routing import apply_local_experts

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_local_experts_preserve_skewed_routes_and_idle_ranks() -> None:
    # Identical Beam rows have different routes. Expert 2 is always selected,
    # expert 3 is idle on a busy rank, and the last rank receives no tokens.
    hidden = torch.tensor([[2.0, -1.0], [3.0, 5.0], [2.0, -1.0], [-1.0, 7.0]])
    ids = torch.tensor([[2, 4], [0, 2], [2, 1], [4, 2]])
    weights = torch.tensor([[0.7, 0.3], [0.6, 0.4], [0.75, 0.25], [0.8, 0.2]])
    factors = torch.arange(1, 8, dtype=hidden.dtype)
    expected = (factors[ids] * weights).sum(dim=1, keepdim=True) * hidden
    combined = torch.zeros_like(hidden)
    routed = 0

    def run_experts(rows: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
        nonlocal routed
        assert rows.numel() > 0
        assert counts.dtype == torch.int64
        assert counts.tolist() == [int((ids == expert).sum()) for expert in owned]
        routed += rows.shape[0]
        return rows * factors[owned].repeat_interleave(counts).unsqueeze(1)

    for owned in ([4, 3, 2], [0, 1], [5, 6]):
        expert_map = torch.full((len(factors),), -1, dtype=torch.int32)
        expert_map[owned] = torch.arange(len(owned), dtype=torch.int32)
        contribution = apply_local_experts(
            hidden, ids, weights, expert_map, len(owned), run_experts
        )
        if owned == [5, 6]:
            assert not contribution.any()
        combined += contribution

    assert routed == ids.numel()
    torch.testing.assert_close(combined, expected)
