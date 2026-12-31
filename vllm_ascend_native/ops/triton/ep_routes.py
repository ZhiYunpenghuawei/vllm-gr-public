# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Prepare the inverse routing map for local BF16 expert outputs."""

import torch
from vllm.triton_utils import tl, triton

from ...runtime.soc import get_vector_core_count


@triton.jit
def _prepare(
    INVERSE,
    WEIGHTS,
    PROBS,
    COUNTS,
    DOWN,
    N,
    E: tl.constexpr,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    EXPERTS: tl.constexpr,
):
    pid = tl.program_id(0)
    # Remote slots have weight zero. On an entirely idle rank no GMM row
    # was written, so even row 0 must be initialized before unpermuting.
    if pid == 0:
        expert = tl.arange(0, EXPERTS)
        counts = tl.load(COUNTS + expert, mask=expert < E, other=0)
        if tl.sum(counts.to(tl.int32), 0) == 0:
            for start in tl.range(0, H, BLOCK):
                col = start + tl.arange(0, BLOCK)
                tl.store(DOWN + col, tl.full((BLOCK,), 0, tl.bfloat16), mask=col < H)
    for start in tl.range(pid * BLOCK, N, tl.num_programs(0) * BLOCK):
        i = start + tl.arange(0, BLOCK)
        valid = i < N
        index = tl.load(INVERSE + i, mask=valid, other=-1)
        p = tl.load(WEIGHTS + i, mask=valid, other=0.0)
        tl.store(INVERSE + i, tl.maximum(index, 0), mask=valid)
        tl.store(PROBS + i, tl.where(index < 0, 0.0, p).to(tl.bfloat16), mask=valid)


def prepare_routes(inverse, weights, counts, down):
    probs = torch.empty_like(weights, dtype=down.dtype)
    n, e = weights.numel(), counts.numel()
    cores = min(triton.cdiv(n, 1024), get_vector_core_count(down.get_device()))
    _prepare[(cores, 1, 1)](
        inverse, weights, probs, counts, down, n, e, down.shape[-1], 1024, triton.next_power_of_2(e)
    )
    return probs


@triton.jit
def _local_swiglu(
    X, OUT, COUNTS, E: tl.constexpr, H: tl.constexpr, ROWS: tl.constexpr, EXPERTS: tl.constexpr
):
    expert = tl.arange(0, EXPERTS)
    live = tl.sum(tl.load(COUNTS + expert, mask=expert < E, other=0).to(tl.int32), 0)
    for start in tl.range(tl.program_id(0) * ROWS, live, tl.num_programs(0) * ROWS):
        row = start + tl.arange(0, ROWS)[:, None]
        col = tl.arange(0, H)[None, :]
        pos = row * (2 * H) + col
        gate = tl.load(X + pos).to(tl.float32)
        up = tl.load(X + pos + H).to(tl.float32)
        value = (gate / (1 + tl.exp(-gate))) * up
        tl.store(OUT + row * H + col, value.to(tl.bfloat16))


def local_swiglu(x, counts):
    # Only complete tiles can be read without a mask. The final live tile
    # may include unused rows, which the following GMM excludes by count.
    width = x.shape[1] // 2
    out = x.new_empty((x.shape[0], width))
    cores = get_vector_core_count(x.get_device())
    _local_swiglu[(cores, 1, 1)](
        x, out, counts, counts.numel(), width, 8, triton.next_power_of_2(counts.numel())
    )
    return out
