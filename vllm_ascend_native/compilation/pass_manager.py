# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Run Ascend graph passes in the compiler post-grad hook."""

from __future__ import annotations

import torch
from vllm.compilation.passes.inductor_pass import get_pass_context


class AscendPassManager:
    """Bridge vLLM's optional graph passes to npugraph_ex's post-grad hook."""

    def __init__(self):
        self.passes = []

    def configure(self, config):
        from ..runtime.soc import supports_qkv_fusion

        npu = getattr(torch, "npu", None)
        if npu is None or not npu.is_initialized():
            return
        if not supports_qkv_fusion(npu.get_soc_version()):
            return
        from .qkv_fusion import QkNormRopeFusionPass

        fusion = QkNormRopeFusionPass(config)
        if fusion.geometries:
            self.add(fusion)

    def add(self, pass_):
        self.passes.append(pass_)

    def __call__(self, gm, _example_inputs, _compiler_config):
        compile_range = get_pass_context().compile_range
        for pass_ in self.passes:
            if pass_.is_applicable_for_range(compile_range):
                pass_(gm.graph)
        gm.recompile()
        return gm
