# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Native Ascend backend owned by vLLM-GR, independent of vllm-ascend."""

from __future__ import annotations

import os

from vllm_ascend_native import require_v2_model_runner as require_v2_model_runner


def register() -> str | None:
    """Discover an explicitly selected NPU without binding a device."""
    if "vllm_gr_ascend" not in os.environ.get("VLLM_PLUGINS", "").split(","):
        return None
    try:
        import torch_npu  # noqa: F401 - registers torch.npu
    except ModuleNotFoundError as exc:
        if exc.name == "torch_npu":
            return None
        raise

    import torch

    if torch.npu.device_count() > 0:
        return "vllm_ascend_native.platform.AscendPlatform"
    return None
