# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_stable_projection_keeps_the_weight_layout_and_restores_leading_dims(monkeypatch):
    import sys

    from vllm_ascend_native.ops.projections import StableLinear

    def grouped(*, x, weight, group_list, split_item, group_list_type, group_type):
        assert (split_item, group_list_type, group_type) == (2, 1, 0)
        assert group_list.tolist() == [6]
        assert weight[0].shape == (1, 4, 8)
        return [x[0] @ weight[0][0]]

    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu_grouped_matmul=grouped))
    x = torch.arange(24, dtype=torch.float32).reshape(3, 2, 4)
    weight = torch.arange(32, dtype=x.dtype).reshape(8, 4)
    bias = torch.arange(8, dtype=x.dtype)
    assert torch.equal(StableLinear.project(x, weight, bias), x @ weight.T + bias)
    assert StableLinear.project(x[:0], weight).shape == (0, 2, 8)


@pytest.mark.parametrize("size,enabled", [(2, True), (4, True), (4, False)])
def test_stable_tp_reduction_widens_only_multistep_bf16(monkeypatch, size, enabled):
    from vllm.distributed.device_communicators.base_device_communicator import (
        DeviceCommunicatorBase,
    )

    from vllm_ascend_native.ops.communicator import AscendCommunicator

    communicator = object.__new__(AscendCommunicator)
    communicator.world_size = size
    communicator.stable_reductions = enabled
    seen = []

    def reduce(group, x):
        seen.append(x.dtype)
        return x * 2

    def gather(group, x, dim):
        assert group.world_size == 4 and dim == 0 and x.dtype == torch.bfloat16
        # BF16 sums would lose the unit between the two large terms.
        return torch.cat((x * 512, x, -x * 512, x))

    monkeypatch.setattr(DeviceCommunicatorBase, "all_reduce", reduce)
    monkeypatch.setattr(DeviceCommunicatorBase, "all_gather", gather)
    for dtype in (torch.bfloat16, torch.float32, torch.float16):
        x = torch.ones(8, dtype=dtype)
        result = communicator.all_reduce(x)
        assert result.dtype == dtype and torch.equal(result, x * 2)
    assert seen == ([] if enabled and size > 2 else [torch.bfloat16]) + [
        torch.float32,
        torch.float16,
    ]


def test_stable_tp_exchanges_slices_before_gathering_large_results(monkeypatch):
    from vllm.distributed.device_communicators.base_device_communicator import (
        DeviceCommunicatorBase,
    )

    from vllm_ascend_native.ops.communicator import AscendCommunicator

    communicator = object.__new__(AscendCommunicator)
    communicator.world_size = 4
    communicator.stable_reductions = True
    communicator.device_group = object()
    x = torch.ones(1024, 2048, dtype=torch.bfloat16)

    def exchange(parts, source, *, group):
        assert group is communicator.device_group and source.numel() == x.numel()
        for dst, value in zip(parts.chunk(4), (2**25, 1, -(2**25), 1), strict=True):
            dst.fill_(value)

    def gather(group, shard, dim):
        assert dim == 0 and shard.numel() == x.numel() // 4
        return shard.repeat(4)

    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)
    monkeypatch.setattr(DeviceCommunicatorBase, "all_gather", gather)
    assert torch.equal(communicator.all_reduce(x), x)
