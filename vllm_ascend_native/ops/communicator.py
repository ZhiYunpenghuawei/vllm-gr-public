# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""HCCL collectives for Ascend model parallel groups."""

import torch
from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)


class AscendCommunicator(DeviceCommunicatorBase):
    stable_reductions = False

    def all_reduce(self, input_: torch.Tensor) -> torch.Tensor:
        # Even deterministic HCCL can change its tree with message length.
        # A single different rounding in a router input can switch experts.
        # Sum in TP-rank order regardless of where PCP placed this row.
        size = self.world_size
        if not self.stable_reductions or size <= 2 or input_.dtype != torch.bfloat16:
            return super().all_reduce(input_)

        flat = input_.flatten().contiguous()
        # Large reductions distribute the sum itself. Each owner receives
        # its contiguous slice in source-rank order, then publishes one
        # rounded result. Avoid the extra collective for small Decode rows.
        if flat.numel() >= 2**21 and flat.numel() % size == 0:
            result = super().all_gather(self.reduce_scatter(flat, dim=0), dim=0)
        else:
            result = self._ordered_sum(super().all_gather(flat, dim=0))
        return result.view(input_.shape)

    def reduce_scatter(self, input_: torch.Tensor, dim: int = -1) -> torch.Tensor:
        # Sequence-parallel norms consume the same per-rank sum that a
        # replicated AllReduce would gather before the normalization.
        size = self.world_size
        if not (
            dim == 0 and self.stable_reductions and size > 2 and input_.dtype == torch.bfloat16
        ):
            return super().reduce_scatter(input_, dim)
        if input_.shape[0] % size:
            raise ValueError("TP ReduceScatter requires an equal number of rows per rank")
        flat = input_.flatten().contiguous()
        parts = torch.empty_like(flat)
        torch.distributed.all_to_all_single(parts, flat, group=self.device_group)
        return self._ordered_sum(parts).view(input_.shape[0] // size, *input_.shape[1:])

    def _ordered_sum(self, parts):
        if parts.device.type == "npu":
            from .triton.ordered_sum import ordered_sum

            return ordered_sum(parts, self.world_size)
        shards = parts.view(self.world_size, -1).unbind(0)
        total = shards[0].float()
        for shard in shards[1:]:
            total.add_(shard)
        return total.bfloat16()
