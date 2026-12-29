# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""SoC capabilities for the native Ascend backend."""

from functools import lru_cache

from ..device.hardware import AscendDeviceType, device_type_from_runtime_soc

ASCEND_950_SOC = 260


def _family(soc: int) -> AscendDeviceType | None:
    try:
        return device_type_from_runtime_soc(soc)
    except RuntimeError:
        return None


def is_a2_soc(soc: int) -> bool:
    return _family(soc) is AscendDeviceType.A2


def is_supported_soc(soc: int) -> bool:
    return _family(soc) in (AscendDeviceType.A2, AscendDeviceType.A5)


def supports_qkv_fusion(soc: int) -> bool:
    return _family(soc) in (AscendDeviceType.A2, AscendDeviceType.A5)


def needs_qkv_rsqrt_refinement(soc: int) -> bool:
    return _family(soc) is AscendDeviceType.A5


@lru_cache(maxsize=None)
def get_vector_core_count(device_index: int) -> int:
    """Query Triton only after a worker has bound its NPU."""
    from vllm.triton_utils import triton

    properties = triton.runtime.driver.active.utils.get_device_properties(device_index)
    return int(properties["num_vectorcore"])
