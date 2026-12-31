# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from __future__ import annotations

from operator import itemgetter
from typing import TYPE_CHECKING

from vllm import envs
from vllm.v1.executor.multiproc_executor import FutureWrapper, MultiprocExecutor

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
    from vllm.v1.outputs import ModelRunnerOutput


class BeamMultiprocExecutor(MultiprocExecutor):
    """Drain every TP worker's asynchronous Beam output before returning one reply."""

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
