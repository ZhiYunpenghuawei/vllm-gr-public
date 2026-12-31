# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""BF16 projections with a common reduction order across context shards."""

from __future__ import annotations

import torch
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod


class StableLinear(UnquantizedLinearMethod):
    """Use a single GMM group to avoid row-count-dependent split-K rounding."""

    def apply(self, layer, x, bias=None):
        return self.project(x, layer.weight, bias)

    @staticmethod
    def project(x, weight, bias=None):
        import torch_npu

        rows = x.reshape(-1, x.shape[-1])
        if not rows.shape[0]:
            return x.new_empty((*x.shape[:-1], weight.shape[0]))
        result = torch_npu.npu_grouped_matmul(
            x=[rows],
            weight=[weight.T.unsqueeze(0)],
            group_list=torch.full((1,), rows.shape[0], dtype=torch.long, device=x.device),
            split_item=2,
            group_list_type=1,
            group_type=0,
        )[0]
        if bias is not None:
            result = result + bias
        return result.view(*x.shape[:-1], weight.shape[0])


def install_stable_projections(model):
    """Leave the vocabulary projection and TP reduction under vLLM ownership."""
    projections = [m for m in model.model.layers.modules() if isinstance(m, LinearBase)]
    if not projections or any(
        not isinstance(m.quant_method, UnquantizedLinearMethod) or m.weight.dtype != torch.bfloat16
        for m in projections
    ):
        raise ValueError("gr.npu_stable_projections requires unquantized BF16 Qwen3 linears")
    for layer in projections:
        layer.quant_method = StableLinear()
