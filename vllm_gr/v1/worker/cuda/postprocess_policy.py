# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Startup planning for the CUDA Beam Decode projection and selection kernels."""

from typing import Any

import torch

from vllm_gr.config.models import DeploymentOptions


def projection_budget(runner: Any, device: torch.device, settings: DeploymentOptions) -> int:
    """Honor the engine limit and already committed KV before native KV profiling."""
    free, total = torch.accelerator.get_memory_info(device)
    cache = getattr(runner.vllm_config, "cache_config", None)
    utilization = getattr(cache, "gpu_memory_utilization", 1.0)
    kv_bytes = getattr(cache, "kv_cache_memory_bytes", None) or 0
    available = free - (total - int(total * utilization)) - kv_bytes
    budget = max(0, available)
    limit = settings.projection_limit_bytes
    if limit is None or settings.decode_projection_budget_mb == 0:
        return budget
    return min(budget, limit)


def check_projection_budget(required: int, budget: int) -> None:
    """Changing a GEMM dimension to fit memory can change BF16 rounding."""
    if required > budget:
        minimum_mib = (required + 2**20 - 1) // 2**20
        raise ValueError(
            f"Bitwise-compatible CUDA Decode projection requires at least {required} bytes "
            f"({minimum_mib} whole MiB), but the budget is {budget} bytes. "
            "Check available GPU memory and gr.decode_projection_budget_mb. "
            "The legacy gr.head_slice_max_mb key now caps the entire projection workspace. "
            "For the former per-tile setting, migrate to gr.decode_projection_budget_mb: auto "
            "or raise the cap to cover every reachable shape."
        )


def calibration_shapes(
    weight: torch.Tensor,
    batches: tuple[int, ...],
    width: int,
    settings: DeploymentOptions,
) -> dict[int, int]:
    """Only fixed, streamed Decode shapes have a common four-warp denominator."""
    from vllm_gr.v1.worker.cuda.head_projection import SLICE_AUTO, head_slice_plan

    if settings.topk_keep != "auto" or settings.head_slice_min_rows is not None:
        return {}
    result = {}
    for batch in batches:
        rows = batch * width
        sliced, cols = head_slice_plan(
            rows,
            weight.shape[0],
            weight.element_size(),
            SLICE_AUTO,
            settings.legacy_slice_min_rows,
            settings.legacy_slice_bytes,
        )
        if sliced:
            result[rows] = cols
    return result


def reserve_decode_logits(
    weight: torch.Tensor,
    batches: tuple[int, ...],
    width: int,
    settings: DeploymentOptions,
    budget: int,
    *,
    calibration: dict[int, int] | None = None,
) -> tuple[torch.Tensor, int]:
    """Return the probe buffer and the minimum element count for all reachable widths."""
    from vllm_gr.v1.worker.cuda.head_projection import SLICE_AUTO, head_slice_plan

    vocab = weight.shape[0]
    max_rows = max(batches) * width
    itemsize = weight.element_size()
    min_rows = settings.legacy_slice_min_rows
    if max_rows < min_rows:
        shape: tuple[int, ...] = (max_rows, vocab)
        elements = max_rows * vocab
    else:
        # A request can override the width at every step. The largest allocation
        # can occur just below the slicing threshold, even at a smaller batch.
        elements = 0
        tile_budget = settings.legacy_slice_bytes
        for batch in batches:
            for input_width in range(1, width + 1):
                rows = batch * input_width
                sliced, cols = head_slice_plan(
                    rows, vocab, itemsize, SLICE_AUTO, min_rows, tile_budget
                )
                elements = max(elements, rows * (cols if sliced else vocab))
        shape = (elements,)
    check_projection_budget(elements * itemsize, budget)
    if elements > 1 << 31:
        raise ValueError("CUDA Decode logits exceed the signed 32-bit kernel offset range")
    if calibration is not None:
        calibration.update(calibration_shapes(weight, batches, width, settings))
        # Keep the compact GEMM destination disjoint from the assembled logits.
        optional = max(
            (
                rows * (vocab + cols)
                for rows, cols in calibration.items()
                if rows * vocab <= 1 << 31 and rows * (vocab + cols) * itemsize <= budget
            ),
            default=0,
        )
        if optional > elements:
            try:
                return weight.new_empty((optional,)), elements
            except torch.OutOfMemoryError:
                # The compact reference still fits the configured budget.
                pass
    return weight.new_empty(shape), elements
