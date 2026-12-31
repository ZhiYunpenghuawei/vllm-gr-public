# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

from copy import copy
from operator import itemgetter
from typing import TYPE_CHECKING

from vllm import envs
from vllm.v1.executor.multiproc_executor import FutureWrapper, MultiprocExecutor

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.outputs import ModelRunnerOutput


class BeamMultiprocExecutor(MultiprocExecutor):
    """Drain every TP worker's asynchronous Beam output before returning one reply."""

    vllm_config: VllmConfig

    def _init_executor(self) -> None:
        from vllm_gr.platforms import get_current_gr_platform

        platform = get_current_gr_platform(required=False)
        if platform is None or not platform.inline_beam_mp_replies:
            super()._init_executor()
            return

        # WorkerProc uses this flag to enqueue replies on a second Python
        # thread. Workers that already fence their MP result inline have no
        # pending copy to overlap. Publish directly before polling the next
        # RPC, leaving EngineCore scheduling and nonblocking futures intact.
        engine = self.vllm_config
        launch = copy(engine)
        launch.scheduler_config = copy(engine.scheduler_config)
        launch.scheduler_config.async_scheduling = False
        self.vllm_config = launch
        try:
            super()._init_executor()
        finally:
            self.vllm_config = engine

    def execute_model(
        self, scheduler_output: SchedulerOutput, non_block: bool = False
    ) -> ModelRunnerOutput | None | FutureWrapper:
        return self._beam_rpc("execute_model", scheduler_output, non_block)

    def sample_tokens(
        self, grammar_output: GrammarOutput | None, non_block: bool = False
    ) -> ModelRunnerOutput | None | FutureWrapper:
        return self._beam_rpc("sample_tokens", grammar_output, non_block)

    def _beam_rpc(
        self, method: str, argument: SchedulerOutput | GrammarOutput | None, non_block: bool
    ) -> ModelRunnerOutput | None | FutureWrapper:
        # A unique reply rank would skip get_output() and its session cleanup
        # on the other workers. Select the reply only after all ranks drain.
        future = self.collective_rpc(
            method,
            args=(argument,),
            non_block=True,
            timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
        )
        future.aggregate = itemgetter(self.output_rank)
        return future if non_block else future.result()
