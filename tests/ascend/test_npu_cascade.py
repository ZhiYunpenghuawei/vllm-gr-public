# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compare native Cascade Beam Decode with an independent CPU attention oracle."""

from types import SimpleNamespace

import pytest
import torch

from vllm_gr.platforms.npu.ops.cascade import decode

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])  # type: ignore[misc]
def test_real_cascade_matches_full_context(dtype: torch.dtype) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("No usable Ascend NPU")
    generator = torch.Generator().manual_seed(187)
    batch, width, heads, query_heads, steps, dim = 2, 3, 2, 4, 3, 128
    block_size, step = 128, 1
    lengths = (130, 137)
    scale = dim**-0.5

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator).to(dtype)

    table = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    paged = rand(2, 4, block_size, heads, dim)
    suffix_k = rand(batch, width, heads, steps, dim)
    suffix_v = rand(batch, width, heads, steps, dim)
    query = rand(batch * width, query_heads, dim)
    key = rand(batch * width, heads, dim)
    value = rand(batch * width, heads, dim)
    paged_npu = paged.npu()
    suffix_k_npu = suffix_k.npu()
    suffix_v_npu = suffix_v.npu()
    query_npu = query.npu()
    metadata = SimpleNamespace(
        decode_step=step,
        prefix_lens_cpu=lengths,
        block_table=table.npu(),
        step_tensor=None,
    )
    result = decode(
        query_npu,
        key.npu(),
        value.npu(),
        paged_npu,
        suffix_k_npu,
        suffix_v_npu,
        metadata,
        scale,
        torch.empty_like(query_npu),
    ).cpu()
    torch.testing.assert_close(paged_npu.cpu(), paged, atol=0, rtol=0)
    suffix_k[:, :, :, step].copy_(key.reshape(batch, width, heads, dim))
    suffix_v[:, :, :, step].copy_(value.reshape(batch, width, heads, dim))
    torch.testing.assert_close(suffix_k_npu.cpu(), suffix_k, atol=0, rtol=0)
    torch.testing.assert_close(suffix_v_npu.cpu(), suffix_v, atol=0, rtol=0)
    for row, q in enumerate(query):
        b, w = divmod(row, width)
        prefix = paged[:, table[b]].reshape(2, -1, heads, dim)[:, : lengths[b]]
        full_k = torch.cat((prefix[0], suffix_k[b, w, :, : step + 1].transpose(0, 1)))
        full_v = torch.cat((prefix[1], suffix_v[b, w, :, : step + 1].transpose(0, 1)))
        k = full_k.float().repeat_interleave(query_heads // heads, dim=1)
        v = full_v.float().repeat_interleave(query_heads // heads, dim=1)
        weights = torch.einsum("hd,thd->ht", q.float(), k).mul(scale).softmax(dim=-1)
        expected = torch.einsum("ht,thd->hd", weights, v)
        torch.testing.assert_close(result[row].float(), expected, atol=0.012, rtol=0.025)
