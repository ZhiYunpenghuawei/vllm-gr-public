# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

from collections import deque
from unittest.mock import Mock

import pytest
from vllm import envs
from vllm.v1.executor.multiproc_executor import FutureWrapper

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
