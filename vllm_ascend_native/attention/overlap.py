# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Overlap Q processing with the prompt KV exchange during FULL capture."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from functools import partial

import torch
import torch.distributed as dist

from ..ops.projections import StableLinear


def _forward(layer, partition, positions, hidden_states, *, last=None):
    q_size, kv_size = layer.q_size, layer.kv_size
    projection = layer.qkv_proj
    if last is None:
        # Splitting this GEMM reads the whole hidden state twice. Keep the
        # native projection and defer Q normalization and RoPE until HCCL runs.
        qkv, _ = projection(hidden_states)
        query, key, value = qkv.split((q_size, kv_size, kv_size), dim=-1)
    else:
        # Only the final output row needs Q. Every rank still contributes KV.
        kv = StableLinear.project(hidden_states, projection.weight[q_size:])
        key, value = kv.split(kv_size, dim=-1)
    normalize = getattr(layer, "qk_norm", True)
    if normalize:
        key = layer.k_norm(key.view(-1, layer.num_kv_heads, layer.head_dim)).view_as(key)
    # Use the same paired RoPE kernel as the non-sharded model. The first
    # output is discarded here, and the second in the Q-only invocation.
    _, key = layer.rotary_emb(positions, key, key)
    packed = torch.stack((key, value), dim=1)
    gathered = packed.new_empty(partition.total, 2, kv_size)
    work = dist.all_gather_into_tensor(
        gathered, packed, group=partition.group.device_group, async_op=True
    )
    try:
        if last is not None and partition.group.rank_in_group != 0:
            query = hidden_states.new_empty((0, q_size))
        else:
            if last is not None:
                query = StableLinear.project(last[0], projection.weight[:q_size])
                positions = last[1]
            if normalize:
                query = layer.q_norm(query.view(-1, layer.num_heads, layer.head_dim)).view_as(query)
            query, _ = layer.rotary_emb(positions, query, key[: len(query)])
            if last is not None:
                # Only one row contributes. Replicate Q to keep the long-query
                # FIA tiling, then take the row with the correct causal end.
                query = query.expand(last[2].rows, -1).contiguous()
    finally:
        work.wait()
    key, value = gathered.unbind(1)
    result = layer.attn(query, key, value)
    if last is not None:
        if not query.shape[0]:
            return None
        result = result.index_select(0, last[2].offset)
    return layer.o_proj(result)[0]


def _last_block(block, entry, positions, hidden_states, residual):
    tail = entry.final_query
    partition = entry.partition
    if residual is None:
        residual = hidden_states
        hidden_states = block.input_layernorm(hidden_states)
    else:
        hidden_states, residual = block.input_layernorm(hidden_states, residual)
    last = partition.select(hidden_states, tail.last)
    residual = partition.select(residual, tail.last)
    position = entry.positions.index_select(0, tail.last)
    output = _forward(
        block.self_attn, partition, positions, hidden_states, last=(last, position, tail)
    )
    if output is None:
        return torch.zeros_like(last), torch.zeros_like(residual)
    # On A2, 2048-wide BF16 AddRMSNorm uses a different reduction for
    # small row counts. Keep both remaining norms on the full-row kernel,
    # but pay for precisely one token in the expert MLP.
    rows = 64 if last.shape[-1] == 2048 else 1
    output, residual = block.post_attention_layernorm(
        output.expand(rows, -1).contiguous(), residual.expand(rows, -1).contiguous()
    )
    return block.mlp(output[:1]).expand(rows, -1).contiguous(), residual


@contextmanager
def overlap_projections(model, entry):
    """Limit the adapter to the capture forward on this worker's own model."""
    from ..graph.prefill import FinalQuery

    with ExitStack() as cleanup:
        for block in model.model.layers:
            layer = block.self_attn
            if layer.qkv_proj.bias is not None:
                continue
            if (
                block is model.model.layers[-1]
                and entry.batch == 1
                and isinstance(layer.qkv_proj.quant_method, StableLinear)
            ):
                entry.final_query = FinalQuery(
                    entry.ids.new_full((1,), entry.capacity - 1),
                    entry.ids.new_full((1,), FinalQuery.rows - 1),
                    entry.capacity,
                )
                layer = block
                forward = partial(_last_block, block, entry)
            else:
                forward = partial(_forward, layer, entry.partition)
            if "forward" in vars(layer):
                cleanup.callback(setattr, layer, "forward", layer.forward)
            else:
                cleanup.callback(delattr, layer, "forward")
            layer.forward = forward
        yield
