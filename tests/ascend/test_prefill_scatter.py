# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import pytest
import torch

pytestmark = [pytest.mark.npu_test, pytest.mark.l2]


@pytest.mark.parametrize("heads,packed", [(1, True), (2, True), (4, True), (8, True), (8, False)])
def test_context_scatter_preserves_slot_order_and_protected_page(heads, packed):
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    from vllm_ascend_native.ops.triton.scatter_runs import scatter_bf16_rows

    device = torch.device("npu:0")
    data = torch.randn(32, 2, heads, 128, dtype=torch.bfloat16)
    key, value = data.to(device).unbind(1)
    if not packed:
        key, value = key.contiguous(), value.contiguous()
    # Cover contiguous tiles, a discontinuity within a tile, padding, and
    # a contiguous run targeting the protected last page.
    slots = [*range(128, 136), *range(4), -1, 96, 64, 67, *range(32, 40), *range(256, 264)]
    expected = torch.zeros((2, 3, 128, heads, 128), dtype=data.dtype)
    for row, slot in enumerate(slots):
        if 0 <= slot < 256:
            expected[:, slot // 128, slot % 128] = data[row]
    cache = torch.zeros_like(expected, device=device)
    scatter_bf16_rows(
        key,
        value,
        cache[0],
        cache[1],
        torch.tensor(slots, device=device, dtype=torch.int32),
        writable_slots=256,
    )
    assert torch.equal(cache.cpu(), expected)
