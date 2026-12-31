# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Sum contiguous BF16 TP shards with one FP32 accumulator per element."""

import torch
from vllm.triton_utils import tl, triton

from ...runtime.soc import get_vector_core_count


@triton.jit
def _ordered_sum(X, OUT, N, RANKS: tl.constexpr, BLOCK: tl.constexpr):
    for start in tl.range(tl.program_id(0) * BLOCK, N, tl.num_programs(0) * BLOCK):
        offsets = start + tl.arange(0, BLOCK)
        active = offsets < N
        acc = tl.load(X + offsets, mask=active, other=0).to(tl.float32)
        for rank in tl.static_range(1, RANKS):
            part = tl.load(X + rank * N + offsets, mask=active, other=0)
            acc = acc + part.to(tl.float32)
        tl.store(OUT + offsets, acc.to(tl.bfloat16), mask=active)


def ordered_sum(gathered: torch.Tensor, ranks: int) -> torch.Tensor:
    """Keep the rank order independent of token count and collective tiling."""
    output = torch.empty_like(gathered.view(ranks, -1)[0])
    n = output.numel()
    if n:
        block = 4096
        cores = min(triton.cdiv(n, block), get_vector_core_count(output.get_device()))
        _ordered_sum[(cores, 1, 1)](gathered, output, n, ranks, block)
    return output
