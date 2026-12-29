# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Compatibility checks for the first independent Ascend runtime stack."""

import os
from functools import wraps

from vllm_ascend_native.runtime.soc import is_supported_soc


def check_runtime() -> None:
    import torch

    if not torch.npu.is_available():
        raise RuntimeError("No Ascend NPU is available")
    if not torch.distributed.is_backend_available("hccl"):
        raise RuntimeError("The Ascend runtime does not provide the HCCL backend")


def check_device() -> None:
    """Validate that the bound device is supported by the native Ascend backend."""
    import torch

    soc = torch.npu.get_soc_version()
    if not is_supported_soc(soc):
        raise RuntimeError(f"The native Ascend backend does not support SoC {soc}")


def install_npu_allocator_compat() -> bool:
    """Route accelerator cleanup on NPU devices through TorchNPU during shutdown."""
    import torch

    original = torch.accelerator.empty_cache
    if getattr(original, "_gr_ascend_allocator_compat", False) is True:
        return False

    @wraps(original)
    def empty_cache() -> None:
        accelerator = torch.accelerator.current_accelerator()
        if accelerator is not None and accelerator.type == "npu":
            torch.npu.empty_cache()
        else:
            original()

    setattr(empty_cache, "_gr_ascend_allocator_compat", True)
    torch.accelerator.empty_cache = empty_cache
    return True


def prepare_runtime() -> tuple[int, int]:
    """Return the number of applied patches and the worker cleanup timeout in seconds."""
    from .spawn_patch import apply_npu_spawn_patch

    # A zero request drain timeout still needs a process cleanup window.
    # The API server reads this override before joining EngineCore.
    key = "VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS"
    value = os.environ.get(key, "").strip() or "15"
    if not value.isdecimal():
        raise ValueError(f"{key} must be a non-negative integer")
    os.environ[key] = value
    timeout = int(value)
    return int(apply_npu_spawn_patch()) + int(install_npu_allocator_compat()), timeout
