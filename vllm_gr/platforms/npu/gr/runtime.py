# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Version policy for the GR Ascend distribution."""

from vllm_ascend_native.runtime import runtime
from vllm_gr.platforms import compat


def check_runtime() -> dict[str, str]:
    import torch
    import torch_npu
    import vllm
    from torch_npu.utils import get_cann_version

    versions = (
        ("vLLM", vllm.__version__, compat.SUPPORTED_VLLM_VERSION),
        ("Torch", torch.__version__, compat.SUPPORTED_NPU_TORCH_VERSION),
        ("torch-npu", torch_npu.__version__, compat.SUPPORTED_TORCH_NPU_VERSION),
    )
    for name, actual, expected in versions:
        if not compat.matches_public_version(actual, expected):
            raise RuntimeError(f"Ascend requires {name} {expected}, found {actual}")

    cann = get_cann_version("CANN")
    if not cann or cann.split("_", 1)[0] != compat.SUPPORTED_CANN_VERSION:
        raise RuntimeError(
            f"Ascend requires CANN {compat.SUPPORTED_CANN_VERSION}, found {cann or 'unknown'}"
        )
    runtime.check_runtime()
    return {"platform": "ascend", "cann": cann, **{name: actual for name, actual, _ in versions}}


def check_triton_environment(report):
    from vllm_gr.platforms.compat import (
        SUPPORTED_TRITON_ASCEND_VERSION,
        require_runtime_version,
    )

    try:
        from vllm.triton_utils.importing import HAS_TRITON, backends
    except ImportError as error:
        raise RuntimeError("Install the native Triton-Ascend overlay after Triton") from error
    report["triton-ascend"] = require_runtime_version(
        "triton-ascend", SUPPORTED_TRITON_ASCEND_VERSION
    )
    backend = backends.get("ascend")
    if backend is None:
        raise RuntimeError("The active Triton installation lacks the Ascend backend")
    if not HAS_TRITON or backend.driver is None or not backend.driver.is_active():
        raise RuntimeError("Triton requires an active Ascend driver")
    report["triton-torch-launcher"] = (
        "Manual installs require docker/ascend/triton-torch-cxx20.patch "
        "for Torch 2.14 headers (not checked)"
    )
    return report
