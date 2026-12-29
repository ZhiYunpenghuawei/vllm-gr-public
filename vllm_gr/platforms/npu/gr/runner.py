# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Adapt GR scheduler frames and keep sampling paired with the owning stage."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from . import output
from .config import resolve_options
from .sid_vocab import parse_sid_vocab

if TYPE_CHECKING:
    from .beam.runner import AscendBeamExecution


class GRRunner(Protocol):
    """State used by the GR adapter on the worker's single native runner."""

    vllm_config: Any
    beam_execution: AscendBeamExecution | None
    _gr_pending_stage_sample: bool | Exception

    @property
    def model_config(self) -> Any: ...
    def get_model(self) -> Any: ...
    def initialize_beam(self, settings, options, *, output_handler, sid_token_ids): ...
    def empty_output(self): ...
    def graph_status(self): ...


def initialize(runner: GRRunner) -> None:
    """Resolve model-dependent options before allocating Beam resources."""
    from vllm_gr.config import GRConfig
    from vllm_gr.v1.worker.runner import initialize_gr_attention

    gr = GRConfig.from_vllm_config(runner.vllm_config)
    if gr.beam_max_width is not None:
        options = resolve_options(runner.vllm_config, model=runner.get_model())
        sid_token_ids = None
        if gr.beam_sid_stage_vocab:
            from vllm.tokenizers import get_tokenizer

            model = runner.model_config
            tokenizer = get_tokenizer(
                model.tokenizer,
                tokenizer_mode=model.tokenizer_mode,
                trust_remote_code=model.trust_remote_code,
                revision=model.tokenizer_revision,
            )
            sid_token_ids = parse_sid_vocab(tokenizer.get_vocab(), model.get_vocab_size())
        runner.initialize_beam(gr, options, output_handler=output, sid_token_ids=sid_token_ids)
    initialize_gr_attention(runner)


def execute_model(runner: GRRunner, scheduler_output):
    from vllm_gr.v1.beam.dispatch import GR_RETIRE_OUTPUT_ATTR, GR_STAGE_OUTPUT_ATTR
    from vllm_gr.v1.worker.runner import require_gr_runner

    execution = runner.beam_execution
    if execution is None:
        raise NotImplementedError("Ascend GR does not implement ordinary LLM sampling")
    require_gr_runner(runner)
    retire = getattr(scheduler_output, GR_RETIRE_OUTPUT_ATTR, None)
    if retire is not None:
        owns_active = (
            execution.session is not None
            and execution.session.session_id == retire.session_id
            and execution.owner_generation == retire.owner_generation
        )
        result = execution.retire(scheduler_output)
        # Retirement consumes a failed dispatch when no sample follows.
        if owns_active and isinstance(runner._gr_pending_stage_sample, Exception):
            runner._gr_pending_stage_sample = False
        return result
    if getattr(scheduler_output, GR_STAGE_OUTPUT_ATTR, None):
        if runner._gr_pending_stage_sample is not False:
            raise RuntimeError("GR sampling must consume the preceding stage")
        try:
            result = execution.execute(scheduler_output)
        except Exception as error:
            runner._gr_pending_stage_sample = error
            raise
        if result is None:
            runner._gr_pending_stage_sample = True
        return result
    if scheduler_output.total_num_scheduled_tokens:
        raise NotImplementedError("Ascend GR does not execute ordinary LLM requests")
    execution.cancel_finished(scheduler_output.finished_req_ids)
    return runner.empty_output()


def sample_tokens(runner: GRRunner, grammar_output):
    pending = runner._gr_pending_stage_sample
    if pending is False:
        raise RuntimeError("No pending GR sampling stage")
    runner._gr_pending_stage_sample = False
    if isinstance(pending, Exception):
        raise pending
    if grammar_output is not None:
        raise NotImplementedError("Ascend GR does not support structured outputs")
    assert runner.beam_execution is not None
    return runner.beam_execution.sample()


def graph_status(runner: GRRunner):
    status = runner.graph_status()
    shapes = status.get("decode_shapes", [])
    return {
        "full_dispatches": 0,
        "fallbacks": 0,
        **status,
        "captured": shapes,
        "captured_shapes": shapes,
        "fallback": {},
    }
