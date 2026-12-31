# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_ascend_native.attention.context import PrefillPartition

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


def test_prefill_segments_preserve_prefix_and_hide_future_tokens() -> None:
    # The second request has six cached tokens and straddles the rank boundary.
    starts = (0, 2, 6, 7)
    lengths = (3, 10, 1)
    left, right = (
        PrefillPartition(7, SimpleNamespace(world_size=2, rank_in_group=rank)) for rank in range(2)
    )
    assert list(left.segments(starts, lengths)) == [(0, 0, 2, 0, 3), (1, 2, 4, 2, 8)]
    assert list(right.segments(starts, lengths)) == [(1, 0, 2, 2, 10), (2, 2, 3, 6, 1)]
    positions = torch.tensor([1, 2, 6, 7, 8, 9, 0])
    assert left.local(positions).tolist() == [1, 2, 6, 7]
    assert right.local(positions).tolist() == [8, 9, 0, 0]


def test_restore_prefill_kv_and_select_only_last_rows_in_logical_order() -> None:
    hidden = torch.arange(21, dtype=torch.float32).reshape(7, 3)
    packed = torch.cat((hidden, torch.zeros(1, 3)))
    indices = torch.tensor([6, 1, 5, 1])
    expected = hidden[indices]
    contributions = []
    for rank in range(2):
        group = SimpleNamespace(
            world_size=2,
            rank_in_group=rank,
            all_gather=Mock(return_value=packed),
            all_reduce=Mock(return_value=expected),
        )
        partition = PrefillPartition(7, group)
        local = partition.local(hidden)
        torch.testing.assert_close(local, packed.chunk(2)[rank])
        torch.testing.assert_close(partition.select(local, None), hidden)
        group.all_gather.assert_called_once_with(local, dim=0)
        assert partition.select(local, indices) is expected
        group.all_gather.assert_called_once()
        contributions.append(group.all_reduce.call_args.args[0])
    torch.testing.assert_close(torch.stack(contributions).sum(0), expected)


def test_idle_rank_participates_without_contributing_padding() -> None:
    group = SimpleNamespace(world_size=4, rank_in_group=3, all_reduce=Mock())
    partition = PrefillPartition(1, group)
    assert partition.local(torch.tensor([16])).tolist() == [0]
    assert list(partition.segments((0, 1), (17,))) == []
    partition.select(torch.full((1, 4), float("nan")), torch.tensor([0]))
    assert group.all_reduce.call_args.args[0].tolist() == [[0.0] * 4]


def test_four_way_prefill_balances_causal_work_and_writes_prompt_order() -> None:
    rows = torch.arange(10240)
    shards = [
        PrefillPartition(len(rows), SimpleNamespace(world_size=4, rank_in_group=r))
        for r in range(4)
    ]
    local = [p.local(rows) for p in shards]
    packed = torch.cat(local)
    contributions = []
    indices = torch.tensor([10239, 0, 5119, 5120, 7681])
    for p, query in zip(shards, local, strict=True):
        assert query.numel() == 2560
        assert (query + 1).sum() * 4 == (rows + 1).sum()
        assert torch.equal(p.rank_major(rows), packed)
        p.group.all_gather = Mock(return_value=packed)
        assert torch.equal(p.gather(query), rows)
        p.group.all_reduce = Mock()
        p.select(query, indices)
        contributions.append(p.group.all_reduce.call_args.args[0])
        ends, visible, pages = p.query_layout((0, 10240), (10368,), torch.tensor([[7, 3]]))
        assert ends == [1280, 2560]
        assert visible == [query[i - 1].item() + 129 for i in ends]
        assert pages.tolist() == [[7, 3], [7, 3]]
    assert torch.equal(sum(contributions), rows[indices])


def test_paired_prefill_crosses_request_boundary_without_sharing_pages() -> None:
    p = PrefillPartition(512, SimpleNamespace(world_size=2, rank_in_group=1))
    ends, visible, pages = p.query_layout((0, 257, 512), (385, 255), torch.tensor([[3], [9]]))
    assert ends == [128, 129, 256]
    assert visible == [384, 385, 127]
    assert pages.tolist() == [[3], [3], [9]]


@pytest.mark.parametrize("total", [1, 17, 32, 513, 10239, 10240])
def test_final_query_preserves_real_causal_end_across_padding(total):
    from vllm_ascend_native.graph.prefill import FinalQuery

    tail = FinalQuery(torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long), 0)
    last_ptr, offset_ptr = tail.last.data_ptr(), tail.offset.data_ptr()
    for rows in (total, 10240, total):
        tail.bind(rows, rows + 128)
        assert tail.last.item() == rows - 1
        assert tail.kv_length - tail.rows + tail.offset.item() == 128 + rows - 1
        assert (tail.last.data_ptr(), tail.offset.data_ptr()) == (last_ptr, offset_ptr)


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


def test_overlap_capture_restores_instance_methods_on_error() -> None:
    from vllm_ascend_native.attention.overlap import overlap_projections

    original = Mock()
    projection = SimpleNamespace(bias=None, quant_method=object())
    a = SimpleNamespace(qkv_proj=projection, forward=original)
    b = SimpleNamespace(qkv_proj=projection)
    layers = [SimpleNamespace(self_attn=attn) for attn in (a, b)]
    model = SimpleNamespace(model=SimpleNamespace(layers=layers))
    entry = SimpleNamespace(partition=object(), batch=2)
    with pytest.raises(RuntimeError, match="capture"), overlap_projections(model, entry):
        assert a.forward is not original and hasattr(b, "forward")
        raise RuntimeError("capture")
    assert a.forward is original and not hasattr(b, "forward")


def test_prefill_keeps_one_projection_and_waits_after_query_norm(monkeypatch):
    from vllm_ascend_native.attention import overlap

    calls = []
    x = torch.arange(16, dtype=torch.float32).view(2, 8)

    def gather(out, local, *, group, async_op):
        assert group == "pcp" and async_op
        calls.append("launch")
        out.copy_(local.repeat(2, 1, 1))
        return SimpleNamespace(wait=lambda: calls.append("wait"))

    def query_norm(q):
        calls.append("query")
        return q

    def attention(q, k, v):
        calls.append("attention")
        assert torch.equal(k, x[:, 4:6].repeat(2, 1))
        assert torch.equal(v, x[:, 6:].repeat(2, 1))
        return q

    monkeypatch.setattr(overlap.dist, "all_gather_into_tensor", gather)
    partition = SimpleNamespace(total=4, group=SimpleNamespace(device_group="pcp"))
    layer = SimpleNamespace(
        q_size=4,
        kv_size=2,
        num_heads=2,
        num_kv_heads=1,
        head_dim=2,
        qkv_proj=Mock(return_value=(x, None)),
        k_norm=lambda k: k,
        q_norm=query_norm,
        rotary_emb=lambda pos, q, k: (q, k),
        attn=attention,
        o_proj=lambda y: (y, None),
    )
    actual = overlap._forward(layer, partition, torch.arange(2), x)
    layer.qkv_proj.assert_called_once_with(x)
    assert calls == ["launch", "query", "wait", "attention"]
    assert torch.equal(actual, x[:, :4])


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
