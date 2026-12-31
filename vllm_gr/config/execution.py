# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Beam startup requirements shared by frontends and workers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm_gr.config.models import GRConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig

    from vllm_gr.platforms.interface import GRPlatform


def require_beam_config(config: object) -> GRConfig:
    gr_config = GRConfig.from_vllm_config(config)
    if gr_config.beam_max_width is None:
        raise ValueError("Beam search requires gr.beam_width configured at engine startup")
    return gr_config


def validate_gr_execution_config(config: Any) -> None:
    """Reject unsupported Asynchronous scheduling runtimes before native/Worker request allocation."""
    gr = require_beam_config(config)
    validate_gr_execution_runtime(config)
    bp = gr.deployment.beam_parallel_size
    if bp is not None:
        if getattr(getattr(config, "device_config", None), "device_type", None) != "npu":
            raise ValueError("gr.beam_parallel_size requires Ascend")
        if bp > 1 and config.parallel_config.prefill_context_parallel_size != bp:
            raise ValueError("gr.beam_parallel_size does not match the worker group")
    if gr.deployment.sequence_parallel:
        parallel = config.parallel_config
        passes = getattr(getattr(config, "compilation_config", None), "pass_config", None)
        if (
            parallel.tensor_parallel_size <= 1
            or getattr(parallel, "prefill_context_parallel_size", 1) != 1
            or (not config.model_config.enforce_eager and config.device_config.device_type != "npu")
            or config.model_config.hf_config.model_type not in ("qwen3", "qwen3_moe")
            or getattr(passes, "enable_sp", False)
            or getattr(parallel, "use_sequence_parallel_moe", False)
        ):
            raise ValueError(
                "gr.sequence_parallel requires Qwen3 TP without PCP or native SP (eager on CUDA)"
            )


def validate_user_kv_startup(config: VllmConfig, platform: GRPlatform) -> None:
    """Check static User KV requirements before native Worker startup."""
    platform.validate_user_kv_startup(config)
    validate_gr_execution_config(config)


def validate_gr_core_backend(config: Any) -> None:
    """GR startup and session controls require the local Core dispatcher."""
    # Even at DP=1, Ray creates a native EngineCoreActor directly.
    if getattr(getattr(config, "parallel_config", None), "data_parallel_backend", None) == "ray":
        raise ValueError(
            "GR Beam and CUSTOM attention do not support data_parallel_backend='ray'. "
            "Use data_parallel_backend='mp' (--data-parallel-backend mp)."
        )


def validate_gr_execution_runtime(config: Any) -> None:
    """Validate runtime capabilities after the persistent protocol is admitted."""
    if not config.scheduler_config.async_scheduling:
        raise ValueError("Asynchronous scheduling requires async_scheduling=True")
    if getattr(config.scheduler_config, "enable_chunked_prefill", False):
        raise ValueError("beam_search requires enable_chunked_prefill=False")
    if getattr(config.scheduler_config, "long_prefill_token_threshold", 0):
        raise ValueError("beam_search does not support partial Prefill scheduling")
    parallel = getattr(config, "parallel_config", None)
    tp = getattr(parallel, "tensor_parallel_size", 1)
    pcp = getattr(parallel, "prefill_context_parallel_size", 1)
    ep = getattr(parallel, "enable_expert_parallel", False)
    model = getattr(config, "model_config", None)
    model_type = getattr(getattr(model, "hf_config", None), "model_type", None)
    if tp != 1 or pcp != 1 or ep:
        device = getattr(getattr(config, "device_config", None), "device_type", None)
        if (
            tp not in (1, 2, 4, 8)
            or pcp not in ((1, 2, 4) if device == "npu" else (1, 2))
            or tp * pcp > 8
            or device not in ("cuda", "npu")
            or getattr(parallel, "distributed_executor_backend", None) != "mp"
            or getattr(parallel, "nnodes", 1) != 1
            or getattr(parallel, "world_size", tp * pcp) != tp * pcp
        ):
            raise ValueError(
                "Beam TP requires single-node CUDA or NPU, mp, TP=1/2/4/8 and PCP=1/2 (also 4 on NPU), up to 8 devices"
            )
        if (
            pcp > 1
            and model_type != "qwen3"
            and not (device == "npu" and model_type == "qwen3_moe")
        ):
            raise ValueError("Beam PCP requires Qwen3 or Ascend Qwen3 MoE")
        eager = getattr(model, "enforce_eager", False)
        if pcp > 1 and device == "cuda" and not eager:
            raise ValueError("CUDA Beam PCP requires eager execution")
        if ep and (
            tp == 1
            or (pcp != 1 and device != "npu")
            or model_type != "qwen3_moe"
            or (device == "cuda" and not eager)
            or getattr(parallel, "enable_eplb", False)
            or getattr(parallel, "expert_placement_strategy", "linear") != "linear"
        ):
            raise ValueError(
                "Beam TP with EP requires Qwen3 MoE, TP>1 and static linear placement (eager with PCP=1 on CUDA)"
            )
    for name in (
        "pipeline_parallel_size",
        "data_parallel_size",
        "decode_context_parallel_size",
    ):
        if getattr(parallel, name, 1) != 1:
            raise ValueError("Asynchronous scheduling requires PP/DP/DCP=1")
    validate_gr_core_backend(config)
    if getattr(parallel, "use_ubatching", False):
        raise ValueError("Asynchronous scheduling does not support microbatching")
    for name in ("speculative_config", "lora_config", "kv_transfer_config", "ec_transfer_config"):
        if getattr(config, name, None) is not None:
            raise ValueError(f"Asynchronous scheduling does not support {name}")
    if any(
        getattr(model, name, False)
        for name in ("is_encoder_decoder", "is_hybrid", "is_multimodal_model")
    ):
        raise ValueError("Asynchronous scheduling requires a uniform text decoder model")
    dtype = getattr(model, "dtype", None)
    if dtype is not None and str(dtype) not in ("torch.float16", "torch.bfloat16"):
        raise ValueError("Asynchronous scheduling requires FP16 or BF16")
    if getattr(model, "quantization", None) is not None:
        raise ValueError("Asynchronous scheduling does not support quantization")
