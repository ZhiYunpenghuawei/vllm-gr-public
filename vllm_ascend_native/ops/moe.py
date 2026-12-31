# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Qwen3 MoE execution with tensor- or expert-sharded weights on Ascend."""

from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from functools import partial

import torch
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
    UnquantizedFusedMoEMethod,
)


@contextmanager
def replicated_context_experts():
    """Build Qwen3 experts once per TP group on this dedicated MP worker."""
    from vllm.distributed import get_tp_group
    from vllm.model_executor.models import qwen3_moe

    # vLLM otherwise flattens PCP into expert TP, gathering every token and
    # reducing every layer across contexts. Bind the factory's explicit PCP
    # argument before weight allocation and restore it even on load failure.
    factory = qwen3_moe.FusedMoEFactory
    ep_group = qwen3_moe.get_ep_group
    qwen3_moe.FusedMoEFactory = partial(factory, pcp_size=1)
    qwen3_moe.get_ep_group = get_tp_group
    try:
        yield
    finally:
        qwen3_moe.get_ep_group = ep_group
        qwen3_moe.FusedMoEFactory = factory


@contextmanager
def expert_weight_context(config):
    """Match vLLM's checkpoint filter to the replicated expert placement."""
    from vllm.config import set_current_vllm_config

    # DefaultModelLoader derives the filter from the current config, not
    # the layer's expert map. Flattening PCP here silently omits weights.
    local = copy(config)
    local.parallel_config = copy(config.parallel_config)
    local.parallel_config.prefill_context_parallel_size = 1
    with set_current_vllm_config(local):
        yield


@UnquantizedFusedMoEMethod.register_oot
class AscendUnquantizedFusedMoEMethod(UnquantizedFusedMoEMethod):
    """Keep the native expert weights and use the Ascend local expert ABI."""

    _static_ep = False

    @property
    def is_monolithic(self) -> bool:
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if (
            layer.activation is not MoEActivation.SILU
            or layer.scoring_func != "softmax"
            or layer.use_grouped_topk
            or layer.e_score_correction_bias is not None
            or layer.custom_routing_function is not None
            or layer.apply_router_weight_on_input
            or self.moe.has_bias
        ):
            raise NotImplementedError(
                "Ascend unquantized MoE supports bias-free Qwen3-style "
                "softmax routing and SiLU gated experts"
            )
        super().process_weights_after_loading(layer)
        if getattr(layer, "expert_map", None) is not None:
            from vllm.config import get_current_vllm_config

            # Warmup, memory profiling and capture must use the same routing
            # capacity. Do not switch based on whether a stream is capturing.
            self._static_ep = not get_current_vllm_config().model_config.enforce_eager
        # The vLLM checkpoint loader writes [E, 2I, H] and [E, H, I].
        # Ascend grouped matmul consumes [E, H, 2I] and [E, I, H].
        layer.w13_weight.data = layer.w13_weight.data.transpose(1, 2).contiguous()
        layer.w2_weight.data = layer.w2_weight.data.transpose(1, 2).contiguous()

    def apply_monolithic(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        router_logits: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        import torch_npu

        hidden = x.reshape(-1, x.shape[-1])
        logits = router_logits.reshape(-1, router_logits.shape[-1])
        expert_map = getattr(layer, "expert_map", None)
        # Use the same global expert-ID tie break for TP and EP. Every
        # replicated router must agree on the tasks at the cutoff.
        scores, indices = logits.float().softmax(dim=-1).sort(dim=-1, descending=True, stable=True)
        topk_ids = indices[:, : layer.top_k].contiguous()
        topk_weights = scores[:, : layer.top_k].contiguous()
        if layer.renormalize:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        if layer.routed_scaling_factor != 1.0:
            topk_weights = topk_weights * layer.routed_scaling_factor
        if expert_map is not None and not self._static_ep:
            from .expert_routing import apply_local_experts

            # vLLM owns expert placement, weight loading and the final TP
            # reduction. This rank contributes only its assigned routes.
            return apply_local_experts(
                hidden,
                topk_ids,
                topk_weights,
                expert_map,
                layer.w13_weight.shape[0],
                lambda rows, counts: self._run_experts(layer, rows, counts),
            ).reshape(x.shape)

        start, stop = 0, layer.global_num_experts
        if expert_map is not None:
            # Static linear placement gives the first remainder ranks one
            # additional expert. Route by global ID directly, without an
            # intermediate lookup or remapping remote slots onto expert 0.
            rank = self.moe.ep_rank
            size, extra = divmod(layer.global_num_experts, self.moe.ep_size)
            start = rank * size + min(rank, extra)
            stop = start + layer.w13_weight.shape[0]
            if start == stop:
                return torch.zeros_like(x)
        routed, expanded_row_idx, expert_tokens, _ = torch_npu.npu_moe_init_routing_v2(
            hidden,
            topk_ids.to(torch.int32),
            scale=None,
            active_num=hidden.shape[0] * layer.top_k,
            expert_num=layer.global_num_experts,
            expert_tokens_num_type=1,
            expert_tokens_num_flag=True,
            active_expert_range=[start, stop],
            quant_mode=-1,
        )
        down = self._run_experts(layer, routed, expert_tokens.to(torch.int64))
        if expert_map is not None and down.device.type == "npu" and down.dtype == torch.bfloat16:
            from .triton.ep_routes import prepare_routes

            topk_weights = prepare_routes(expanded_row_idx, topk_weights, expert_tokens, down)
        elif expert_map is not None:
            # Remote routes have inverse index -1 and zero probability.
            # Redirect them to a defined row, even on a completely idle rank
            # where the GMM output is uninitialized (0 * NaN is still NaN).
            down[:1].masked_fill_(expert_tokens.sum() == 0, 0)
            topk_weights = topk_weights.masked_fill(expanded_row_idx.view_as(topk_weights) < 0, 0)
            expanded_row_idx = expanded_row_idx.clamp_min(0)
        else:
            expanded_row_idx = expanded_row_idx.abs()
        combined = torch_npu.npu_moe_token_unpermute(
            permuted_tokens=down,
            sorted_indices=expanded_row_idx,
            probs=topk_weights.to(down.dtype),
        )
        return combined.reshape(x.shape)

    @staticmethod
    def _run_experts(
        layer: torch.nn.Module, routed: torch.Tensor, counts: torch.Tensor
    ) -> torch.Tensor:
        import torch_npu

        # Count-mode group lists include experts with zero routed tokens.
        gate_up = torch_npu.npu_grouped_matmul(
            x=[routed],
            weight=[layer.w13_weight],
            bias=None,
            split_item=2,
            group_list_type=1,
            group_type=0,
            group_list=counts,
        )[0]
        if (
            getattr(layer, "expert_map", None) is not None
            and gate_up.device.type == "npu"
            and gate_up.dtype == torch.bfloat16
            and gate_up.shape[0] % 8 == 0
            # Bound the vector tile to 8 x 768 elements per gate. Wider
            # intermediate layers keep the native activation.
            and gate_up.shape[1] <= 1536
            and gate_up.shape[1] % 128 == 0
        ):
            from .triton.ep_routes import local_swiglu

            activated = local_swiglu(gate_up, counts)
        else:
            activated = torch_npu.npu_swiglu(gate_up)
        return torch_npu.npu_grouped_matmul(
            x=[activated],
            weight=[layer.w2_weight],
            bias=None,
            split_item=2,
            group_list_type=1,
            group_type=0,
            group_list=counts,
        )[0]
