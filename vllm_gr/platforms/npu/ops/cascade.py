# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Eager Beam Decode using the public TorchNPU fused attention operator."""

from __future__ import annotations

import torch

DECODE_MODE = "cascade"


def is_available() -> bool:
    try:
        import torch_npu
    except (ImportError, OSError):
        return False
    return callable(getattr(torch_npu, "npu_fused_infer_attention_score_v2", None))


def merge_tnd_attention_outputs(
    prefix: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix: torch.Tensor,
    suffix_lse: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge independently normalized shared prefix and per-beam suffix."""
    max_lse = torch.maximum(prefix_lse, suffix_lse).clamp(min=-10000.0)
    prefix_weight = torch.exp(prefix_lse - max_lse)
    suffix_weight = torch.exp(suffix_lse - max_lse)
    total = prefix_weight + suffix_weight
    total = torch.where(total == 0.0, 1.0, total)
    merged = (prefix_weight * prefix + suffix_weight * suffix) / total
    return merged.to(dtype=prefix.dtype), max_lse + torch.log(total)


def decode(query, key, value, paged_kv, suffix_k, suffix_v, metadata, scale, output):
    import torch_npu

    batch, width, heads, steps, dim = suffix_k.shape
    step = metadata.decode_step
    prefix_lens = metadata.prefix_lens_cpu
    if (
        not 0 <= step < steps
        or prefix_lens is None
        or len(prefix_lens) != batch
        or metadata.step_tensor is not None
    ):
        raise ValueError("Cascade decode requires eager execution and host prefix lengths")
    suffix_k[:, :, :, step, :].copy_(key.reshape(batch, width, heads, dim))
    suffix_v[:, :, :, step, :].copy_(value.reshape(batch, width, heads, dim))
    kwargs = dict(
        input_layout="TND",
        num_key_value_heads=heads,
        num_query_heads=query.shape[1],
        softmax_scale=scale,
        return_softmax_lse=True,
        sparse_mode=0,
    )
    prefix, prefix_lse = torch_npu.npu_fused_infer_attention_score_v2(
        query,
        paged_kv[0].flatten(2),
        paged_kv[1].flatten(2),
        block_table=metadata.block_table,
        block_size=paged_kv[0].shape[1],
        actual_seq_qlen=[(i + 1) * width for i in range(batch)],
        actual_seq_kvlen=list(prefix_lens),
        **kwargs,
    )
    length = step + 1
    rows = batch * width
    suffix, suffix_lse = torch_npu.npu_fused_infer_attention_score_v2(
        query,
        suffix_k[:, :, :, :length].transpose(2, 3).reshape(-1, heads, dim),
        suffix_v[:, :, :, :length].transpose(2, 3).reshape(-1, heads, dim),
        actual_seq_qlen=list(range(1, rows + 1)),
        actual_seq_kvlen=[(i + 1) * length for i in range(rows)],
        **kwargs,
    )
    merged, _ = merge_tnd_attention_outputs(prefix, prefix_lse, suffix, suffix_lse)
    output.copy_(merged)
    return output
