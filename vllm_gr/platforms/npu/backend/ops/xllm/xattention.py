# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Eager xLLM Beam decode using the fused XAttention operator."""

from __future__ import annotations

from types import ModuleType
from typing import TYPE_CHECKING

import torch

from .loader import require_ops

if TYPE_CHECKING:
    from ...attention.metadata import BeamDecodeMetadata


def _custom_ops() -> ModuleType:
    return require_ops("cache_unshared_kv", "x_attention")


def is_available() -> bool:
    """Whether the Python binding exposes both required Beam operators."""
    try:
        _custom_ops()
    except RuntimeError:
        return False
    return True


def xattention_decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    paged_kv: torch.Tensor,
    metadata: BeamDecodeMetadata,
    layer_name: str,
    scale: float,
) -> torch.Tensor:
    """Append the current Beam KV and run fused shared/unshared attention.

    Query/key/value rows use request-major order: [B*W, heads, D]. The
    native paged cache has separate contiguous K/V planes [2, pages, N,
    Hkv, D]. The active suffix banks have shape [B, W, Hkv, max_steps, D].
    The block table and prefix lengths are int32 NPU tensors with one row
    per request. ``decode_step`` is zero-based; xLLM consumes a one-based
    int32 device tensor for both the write and the attention valid length.

    Only suffix KV is updated. Shared prefix pages remain unchanged.
    The returned tensor has the same shape as ``query``.
    """
    ops = _custom_ops()
    suffix_k, suffix_v = metadata.suffix_caches[layer_name]
    block_table, prefix_lens = metadata.block_table, metadata.prefix_lens
    decode_step = metadata.decode_step
    batch, width, kv_heads, max_steps, head_dim = suffix_k.shape
    if not 0 <= decode_step < max_steps:
        raise ValueError("Beam decode step exceeds the suffix KV capacity")
    kv_shape = (batch * width, kv_heads, head_dim)
    if (
        suffix_v.shape != suffix_k.shape
        or key.shape != kv_shape
        or value.shape != kv_shape
        or query.shape[0] != batch * width
        or query.shape[-1] != head_dim
        or block_table.shape[0] != batch
        or prefix_lens.shape != (batch,)
    ):
        raise ValueError("XAttention inputs do not match the active Beam geometry")

    # Eager and PIECEWISE share one metadata object across the layers of a
    # Decode step. FULL capture already supplies both fixed-address tensors.
    if metadata.step_tensor is None:
        metadata.step_tensor = torch.full(
            (1,), decode_step + 1, dtype=torch.int32, device=query.device
        )
    if metadata.beam_slots is None:
        metadata.beam_slots = torch.arange(batch, dtype=torch.int32, device=query.device)
    ops.cache_unshared_kv(
        suffix_k,
        suffix_v,
        key.contiguous(),
        value.contiguous(),
        metadata.beam_slots,
        metadata.step_tensor,
    )

    return ops.x_attention(
        query.contiguous(),
        paged_kv[0],
        paged_kv[1],
        suffix_k.view(batch * width, kv_heads, max_steps, head_dim),
        suffix_v.view(batch * width, kv_heads, max_steps, head_dim),
        block_table.contiguous(),
        None,  # The unshared suffix banks use implicit contiguous row mapping.
        prefix_lens.contiguous(),
        metadata.step_tensor,
        float(scale),
    )


__all__ = ["is_available", "xattention_decode"]
