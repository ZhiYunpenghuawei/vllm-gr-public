# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from vllm import envs
from vllm.v1.executor.multiproc_executor import FutureWrapper, MultiprocExecutor

from vllm_gr.v1.engine.beam_executor import BeamMultiprocExecutor

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]


class _Executor(BeamMultiprocExecutor):  # type: ignore[misc]
    def __init__(self) -> None:
        self.output_rank = 1

    def shutdown(self) -> None:
        pass


def _worker_future(get_response: Mock) -> FutureWrapper:
    pending: deque[FutureWrapper] = deque()
    return FutureWrapper(pending, get_response=get_response)


@pytest.mark.parametrize("method", ["execute_model", "sample_tokens"])  # type: ignore[misc]
@pytest.mark.parametrize("non_block", [False, True])  # type: ignore[misc]
def test_beam_drains_all_ranks_and_returns_one_reply(
    method: str, non_block: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    executor = _Executor()
    argument = object() if method == "execute_model" else None
    replies = [object(), object()]
    get_response = Mock(return_value=replies)
    future = _worker_future(get_response)
    rpc = Mock(return_value=future)
    monkeypatch.setattr(executor, "collective_rpc", rpc)

    result = getattr(executor, method)(argument, non_block=non_block)
    rpc.assert_called_once_with(
        method,
        args=(argument,),
        non_block=True,
        timeout=envs.VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS,
    )
    if non_block:
        assert result is future
        get_response.assert_not_called()
        result = result.result()
    assert result is replies[executor.output_rank]
    get_response.assert_called_once()


def test_beam_propagates_worker_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    executor = _Executor()
    future = _worker_future(Mock(side_effect=RuntimeError("rank 0 failed")))
    monkeypatch.setattr(executor, "collective_rpc", Mock(return_value=future))

    with pytest.raises(RuntimeError, match="rank 0 failed"):
        executor.sample_tokens(None)


@pytest.mark.parametrize("inline", [True, False])  # type: ignore[misc]
def test_beam_reply_transport_does_not_change_engine_scheduling(
    monkeypatch: pytest.MonkeyPatch, inline: bool
) -> None:
    executor = _Executor()
    scheduler = SimpleNamespace(async_scheduling=True)
    engine = SimpleNamespace(scheduler_config=scheduler)
    monkeypatch.setattr(executor, "vllm_config", engine, raising=False)
    monkeypatch.setattr(executor, "scheduler_config", scheduler, raising=False)
    platform = SimpleNamespace(inline_beam_mp_replies=inline)
    monkeypatch.setattr("vllm_gr.platforms.get_current_gr_platform", lambda **kw: platform)

    def launch(instance):
        assert instance.scheduler_config is scheduler and scheduler.async_scheduling
        assert instance.vllm_config.scheduler_config.async_scheduling is not inline
        assert (instance.vllm_config is engine) is not inline
        raise RuntimeError("launch failed")

    monkeypatch.setattr(MultiprocExecutor, "_init_executor", launch)
    with pytest.raises(RuntimeError, match="launch failed"):
        executor._init_executor()
    assert executor.vllm_config is engine and engine.scheduler_config is scheduler
    assert scheduler.async_scheduling
