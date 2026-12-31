# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from unittest.mock import Mock

import pytest
import torch

from vllm_ascend_native.beam.partition import partition_decode
from vllm_ascend_native.beam.state import PackedSuffixKV

pytestmark = [pytest.mark.cpu_test, pytest.mark.l1]


@pytest.mark.parametrize(  # type: ignore[misc]
    "size,batch,width", [(2, 1, 8), (4, 1, 8), (2, 2, 7), (4, 2, 3), (2, 2, 8)]
)
def test_decode_restores_cross_rank_parents(size: int, batch: int, width: int) -> None:
    from vllm_ascend_native.attention.metadata import BeamDecodeMetadata

    names = ("first", "last")
    banks = [
        PackedSuffixKV(names, batch, width, 1, 3, 2, device="cpu", dtype=torch.float32)
        for _ in range(size)
    ]
    expected = torch.zeros_like(banks[0].storage)
    chunk = (width + size - 1) // size
    table = torch.arange(batch, dtype=torch.int32).view(batch, 1)
    lengths = torch.arange(batch, dtype=torch.int32) + 100
    for step in range(2):
        ids = torch.arange(batch * width) + 1 + 20 * step
        positions = (lengths.long() + step).repeat_interleave(width)
        hidden = torch.stack((ids, positions), dim=1).float()
        for plane in range(2):
            for layer in range(len(names)):
                expected[plane, layer, :, :, 0, step] = (
                    hidden.view(batch, width, 2) + 100 * plane + 10 * layer
                )
        shards = []
        for rank, bank in enumerate(banks):
            group = Mock(world_size=size, rank_in_group=rank)
            step_tensor = torch.tensor([step + 1], dtype=torch.int32)
            meta = BeamDecodeMetadata(
                table, lengths, bank.caches, 0, step_tensor=step_tensor, suffix_storage=bank.storage
            )
            tokens, pos, local, restore = partition_decode(ids, positions, meta, group)
            assert local.block_table is table and local.step_tensor is step_tensor
            assert tokens.shape == pos.shape == (batch * chunk,)
            assert tokens.is_contiguous() and pos.is_contiguous()
            part = torch.stack((tokens, pos), dim=1).float()
            storage = local.suffix_storage
            assert storage is not None
            if batch == 1 and width % size == 0:
                assert (
                    storage.untyped_storage().data_ptr()
                    == bank.storage.untyped_storage().data_ptr()
                )
            for layer, pair in enumerate(local.suffix_caches.values()):
                for plane, cache in enumerate(pair):
                    assert cache.is_contiguous()
                    cache[:, :, 0, step] = part.view(batch, chunk, 2) + 100 * plane + 10 * layer
            # Materialize the local payloads before any rank restores its bank.
            packed = storage.reshape(2 * len(names) * batch, chunk, -1).clone()
            shards.append((group, restore, packed, part))
        all_suffix = torch.cat([shard[2] for shard in shards])
        all_hidden = torch.cat([shard[3] for shard in shards])
        for bank, (group, restore, packed, part) in zip(banks, shards, strict=True):
            group.all_gather.side_effect = [all_suffix, all_hidden]
            torch.testing.assert_close(restore(part), hidden)
            torch.testing.assert_close(bank.storage, expected)
            calls = group.all_gather.call_args_list
            assert len(calls) == 2
            for call, payload in zip(calls, (packed, part), strict=True):
                assert call.kwargs == {"dim": 0} and call.args[0].is_contiguous()
                torch.testing.assert_close(call.args[0], payload)
        if step == 0:
            # Duplicate a remote winner and reverse parent order across groups.
            parents = torch.arange(width - 1, -1, -1).repeat(batch, 1)
            parents[:, 1] = parents[:, 0]
            expected = expected.index_select(3, parents[0])
            for bank in banks:
                bank.reorder_to(bank, parents, bank.new_scratch())


@pytest.mark.parametrize("parents,grouped", [(False, False), (True, True), (True, False)])
def test_winner_broadcast_preserves_score_bits_and_physical_indices(parents, grouped):
    from vllm_ascend_native.beam.partition import share_decision
    from vllm_ascend_native.beam.state import BeamState
    from vllm_ascend_native.ops.xllm.beam import BeamDecision

    group = Mock()
    tokens = torch.arange(12, dtype=torch.int32).view(2, 3, 2)
    scores = torch.tensor([[-0.0, -1.2, -float("inf")], [-2.5, -2.7, -3.1]])
    state = BeamState(tokens, scores, tokens % 3, scores.isfinite())
    ids = torch.tensor([[2, 0, 2], [1, 1, 1]], dtype=torch.int32)
    source = BeamDecision(state, ids, ids + 1 if grouped else None)
    kwargs = dict(batch=2, width=3, steps=2, parents=parents, grouped=grouped, device="cpu")
    assert share_decision(group, source, **kwargs) is source
    group.synchronize.assert_called_once()
    packet = group.synchronize.call_args.args[0]
    group.synchronize.side_effect = lambda out: out.copy_(packet)
    result = share_decision(group, None, **kwargs)
    assert torch.equal(result.state.scores.view(torch.int32), scores.view(torch.int32))
    assert torch.equal(result.state.sequences, tokens)
    assert torch.equal(result.state.valid_mask, scores.isfinite())
    assert torch.equal(result.parent_indices, ids)
    if parents:
        assert torch.equal(result.state.parent_history, state.parent_history)
    else:
        assert result.state.parent_history is None
    if grouped:
        assert torch.equal(result.group_prefix_sums, ids + 1)
    else:
        assert result.group_prefix_sums is None
