# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""GR platform integration for the independently owned Ascend V2 runner."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

import torch

from vllm_gr.config import GRConfig, resolve_candidate_width
from vllm_gr.config.beam_widths import stage_candidate_width
from vllm_gr.config.models import ConstraintBackendKind, runtime_constraint_table
from vllm_gr.platforms.errors import GRDeviceRequestError
from vllm_gr.platforms.interface import GRPlatform

from .admission import candidate_capacity, validate_unconstrained_steps
from .platform import AscendPlatform, require_v2_model_runner
from .runtime import check_runtime

OPTIONS_KEY = "ascend_gr"


def resolve_options(config, *, model=None):
    """Resolve Ascend-only options from native additional_config."""
    gr = GRConfig.from_vllm_config(config)
    if gr.npu_decode_execution == "cascade":
        raise ValueError("Native Ascend V2 supports only XAttention (xllm)")
    options = (config.additional_config or {}).get(OPTIONS_KEY, {})
    if not isinstance(options, Mapping) or options.keys() - {
        "stage_lm_head",
        "decode_graph_widths",
        "bsnd_capture_specs",
    }:
        raise ValueError("Unknown Ascend GR backend option")
    if type(options.get("stage_lm_head", False)) is not bool:
        raise ValueError("Ascend stage_lm_head must be a boolean")
    widths = options.get("decode_graph_widths", ())
    if not isinstance(widths, (list, tuple)) or any(
        type(width) is not int
        or width < 1
        or gr.beam_max_width is None
        or width > gr.beam_max_width
        for width in widths
    ):
        raise ValueError("decode_graph_widths must be positive and within Beam capacity")
    if len(set(widths) | {gr.beam_max_width}) > 8:
        raise ValueError("At most eight Beam graph widths may be captured")
    if not isinstance(options.get("bsnd_capture_specs", ""), str):
        raise ValueError("bsnd_capture_specs must use T,B;T,B format")
    # Schedules already validate W[0] == K[0]. Their maxima can differ.
    if (
        gr.deployment.beam_width is None
        and gr.beam_max_width is not None
        and gr.beam_candidate_width not in (None, gr.beam_max_width)
    ):
        raise ValueError("For fixed-width Prefill, beam_candidate_width must equal beam_max_width")
    table = runtime_constraint_table(gr)
    canonical = table is not None and table.enabled
    if not canonical:
        validate_unconstrained_steps(gr)
    else:
        assert table is not None
        if table.backend not in (ConstraintBackendKind.AUTO, ConstraintBackendKind.PLATFORM):
            raise ValueError("Native Ascend constraints require backend: auto or platform")
        assert table.max_top_k is not None
        candidate_width = resolve_candidate_width(gr)
        if candidate_width > table.max_top_k:
            raise ValueError(
                f"candidate_width={candidate_width} exceeds constraint_table.max_top_k={table.max_top_k}"
            )
    if options.get("stage_lm_head") and not (canonical or gr.beam_sid_stage_vocab):
        raise ValueError("Stage LM Head needs a constraint or SID vocabulary")
    resolved = dict(options)
    if canonical or gr.beam_sid_stage_vocab:
        enabled = gr.deployment.npu_stage_lm_head and options.get("stage_lm_head", True)
        if model is not None and enabled:
            from .candidates import StageProjection

            enabled = StageProjection.supports(model)
        resolved["stage_lm_head"] = enabled
    return resolved


class AscendGRPlatform(GRPlatform, AscendPlatform):
    native_platform_type = AscendPlatform
    backend_id = "ascend"
    canonical_constraint_backend = "platform"
    beam_attention_backend_cls = "vllm_gr.platforms.npu.attention.AscendAttentionBackend"
    default_use_v2_model_runner = True
    default_worker_decision = True
    supports_unconstrained = True
    supports_dynamic_width = True
    supports_sid_stage_vocab = True
    supports_online_trie_reload = True

    def get_gr_worker_cls(self) -> str:
        return "vllm_gr.platforms.npu.worker.AscendWorker"

    def check_and_update_gr_config(self, config) -> None:
        require_v2_model_runner(config)
        resolve_options(config)
        gr = GRConfig.from_vllm_config(config)
        if gr.beam_graph_active or gr.user_kv.enabled:
            raise ValueError("Native Ascend currently supports eager Beam execution only")

    def validate_gr_request(self, config, request) -> None:
        if request is None:
            return  # Deployment capacity is validated by resolve_options.
        params = request.beam_params
        widths = params.per_parent_beam_widths
        if (
            widths is None
            and params.dynamic_beam_widths is None
            and params.candidate_width not in (None, params.beam_width)
        ):
            raise GRDeviceRequestError(
                "For fixed-width Prefill, candidate_width must equal beam_width"
            )
        gr = GRConfig.from_vllm_config(config)
        table = runtime_constraint_table(gr)
        constrained = table is not None and table.enabled
        if not constrained:
            validate_unconstrained_steps(gr, params.max_tokens)
        capacity = candidate_capacity(gr)
        retained = params.dynamic_beam_widths or (params.beam_width,) * (
            len(widths) if widths else 1
        )
        for stage, width in enumerate(retained):
            k = stage_candidate_width(width, params.candidate_width, widths, stage)
            if k > capacity:
                raise GRDeviceRequestError(
                    f"Stage {stage} candidate_width={k} exceeds Beam workspace capacity {capacity}"
                )
        if not constrained:
            return
        assert table is not None
        if widths is None:
            widths = (
                (params.candidate_width,)
                if params.candidate_width is not None
                else params.dynamic_beam_widths or (params.beam_width,)
            )
        assert table.max_top_k is not None
        if max(widths) > table.max_top_k:
            raise GRDeviceRequestError(
                f"candidate_width={max(widths)} exceeds constraint_table.max_top_k={table.max_top_k}"
            )

    def get_beam_limits(self, config):
        heads, size = self.beam_kv_geometry(config)
        return replace(
            super().get_beam_limits(config),
            runner_generation="v2",
            max_decode_rows=config.scheduler_config.max_num_batched_tokens,
            local_kv_heads=heads,
            head_size=size,
        )

    def check_environment(self):
        from .ops.xllm import REQUIRED_OPS, require_ops

        report = check_runtime()
        require_ops(*REQUIRED_OPS)
        return report

    def prepare_gr_engine(self) -> int:
        from .runtime import install_npu_allocator_compat

        return int(install_npu_allocator_compat())

    def get_attention_execution(self):
        from .ops import xattention

        return xattention

    def beam_kv_geometry(self, config):
        hf = config.model_config.hf_config
        return hf.num_key_value_heads, hf.head_dim

    def validate_constraint_backend(self, *, device, dtype, max_rows, max_top_k):
        if device.type != "npu" or dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("Ascend constraints require NPU FP16/BF16")
        if not 1 <= max_top_k <= 256:
            raise ValueError("Ascend Constraint Top-K supports at most 256 candidates")

    def create_constraint_backend(self, table, *, device, dtype, max_rows, max_top_k):
        from .candidates import AscendConstraintBackend

        self.validate_constraint_backend(
            device=device, dtype=dtype, max_rows=max_rows, max_top_k=max_top_k
        )
        return AscendConstraintBackend(
            table,
            device=device,
            dtype=dtype,
            max_rows=max_rows,
            max_top_k=max_top_k,
        )

    def release_accelerator_memory(self):
        if torch.npu.is_initialized():
            torch.npu.synchronize()
            torch.npu.empty_cache()
