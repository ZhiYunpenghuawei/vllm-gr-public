# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Shard the residual between consecutive Qwen3 TP reductions."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack
from typing import Any

import torch
import torch.nn.functional as F

_Norm = Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


class _SequenceNorm:
    def __init__(self, norm: _Norm, group: Any) -> None:
        self.norm = norm
        self.group = group

    def __call__(
        self, hidden: torch.Tensor, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hidden.ndim != 2 or residual.ndim != 2 or hidden.shape[1] != residual.shape[1]:
            raise ValueError("Sequence parallelism requires [tokens, hidden] inputs")
        rows = hidden.shape[0]
        if not rows:
            return hidden, residual
        group = self.group
        # Tiny collective launches and a change in RMSNorm tiling would
        # dominate short Decode steps. Keep their original TP path.
        if rows < 1024:
            return self.norm(group.all_reduce(hidden), residual)
        chunk = (rows + group.world_size - 1) // group.world_size
        padding = chunk * group.world_size - rows
        if padding:
            hidden = F.pad(hidden, (0, 0, 0, padding))
        partial = group.reduce_scatter(hidden.contiguous(), dim=0)

        # The first residual comes from replicated embeddings. All later
        # layers already own their local rows. Only the normalized hidden
        # states are required in full by the next projection or router.
        if residual.shape[0] == rows:
            start = group.rank_in_group * chunk
            residual = residual[start : start + chunk]
            residual = (
                F.pad(residual, (0, 0, 0, chunk - residual.shape[0]))
                if padding
                else residual.clone()
            )
        elif residual.shape[0] != chunk:
            raise ValueError("Unexpected sequence-parallel residual shape")
        normalized, updated = self.norm(partial, residual)
        return group.all_gather(normalized, dim=0)[:rows], updated


def install_sequence_parallel(model: Any, group: Any) -> ExitStack:
    """Transfer each row projection's reduction to the following norm.

    The runner owns the returned stack for this model's lifetime. Wrapping only
    the bound forward keeps the module tree and checkpoint names unchanged.
    """
    if group.world_size < 2 or not 0 <= group.rank_in_group < group.world_size:
        raise ValueError("Sequence parallelism requires a valid multi-rank TP group")
    layers = model.model.layers
    if not layers:
        raise ValueError("Sequence parallelism requires decoder layers")
    with ExitStack() as cleanup:

        def bind(norm: Any, proj: Any) -> None:
            moe = getattr(proj, "moe_config", None)
            if (
                isinstance(norm.forward, _SequenceNorm)
                or (
                    moe is None
                    and (
                        proj.tp_size != group.world_size
                        or proj.bias is not None
                        or not proj.reduce_results
                    )
                )
                or (
                    moe is not None
                    and (
                        moe.skip_final_all_reduce
                        or moe.is_sequence_parallel
                        or proj._fused_output_is_reduced
                    )
                )
            ):
                raise ValueError(
                    "Sequence parallelism requires a bias-free TP projection owning its reduction"
                )
            wrapper = _SequenceNorm(norm.forward, group)
            if "forward" in vars(norm):
                cleanup.callback(setattr, norm, "forward", norm.forward)
            else:
                cleanup.callback(delattr, norm, "forward")
            norm.forward = wrapper
            if moe is None:
                cleanup.callback(setattr, proj, "reduce_results", True)
                proj.reduce_results = False
            else:
                cleanup.callback(setattr, moe, "skip_final_all_reduce", False)
                moe.skip_final_all_reduce = True

        for i, layer in enumerate(layers):
            bind(layer.post_attention_layernorm, layer.self_attn.o_proj)
            following = layers[i + 1].input_layernorm if i + 1 < len(layers) else model.model.norm
            mlp = layer.mlp
            bind(following, mlp.experts if hasattr(mlp, "experts") else mlp.down_proj)
        return cleanup.pop_all()
