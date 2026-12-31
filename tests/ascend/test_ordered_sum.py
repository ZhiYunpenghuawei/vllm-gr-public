# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import pytest
import torch

pytestmark = [pytest.mark.l2, pytest.mark.npu_test]


@pytest.mark.parametrize("ranks", [4, 8])  # type: ignore[misc]
def test_ordered_sum_keeps_fp32_rank_order_across_replays(ranks: int) -> None:
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    from vllm_ascend_native.ops.triton.ordered_sum import ordered_sum

    # A reassociated sum can lose the last unit here. Include a partial tile.
    x = torch.zeros((ranks, 4099), dtype=torch.bfloat16)
    x[:4] = torch.tensor([2**25, 1, -(2**25), 1]).view(4, 1)
    stream = torch.npu.Stream()
    with torch.npu.stream(stream):
        data = x.to("npu:0")
        ordered_sum(data, ranks)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            result = ordered_sum(data, ranks)
        for values in (
            x,
            torch.randn(x.shape, generator=torch.Generator().manual_seed(1363)).bfloat16(),
        ):
            data.copy_(values)
            graph.replay()
            expected = values[0].float()
            for shard in values[1:]:
                expected.add_(shard)
            assert torch.equal(result.cpu(), expected.bfloat16())
