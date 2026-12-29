# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

import asyncio

import pytest

from examples.online_serving.beam_search.replica_routing import ReplicaRouter

pytestmark = [pytest.mark.cpu_test, pytest.mark.l2]


async def _echo(url: str) -> str:
    return url


@pytest.mark.parametrize("disconnect", [False, True])  # type: ignore[misc]
def test_prefix_breaks_queue_ties_and_cancel_closes_original_stream(disconnect: bool) -> None:
    async def run() -> None:
        router = ReplicaRouter()
        healthy = ["a", "b"]
        hits = {"b": 128}
        opened = asyncio.Event()
        closed: list[str] = []

        async def stream(url: str) -> None:
            opened.set()
            try:
                await asyncio.Event().wait()
            finally:
                closed.append(url)

        assert await router.forward("queue", healthy, _echo) == "a"
        first = asyncio.create_task(router.forward("one", healthy, stream, cached_tokens=hits))
        await asyncio.wait_for(opened.wait(), timeout=2)
        assert await router.forward("two", healthy, _echo, cached_tokens=hits) == "a"
        healthy.remove("b")
        if disconnect:
            first.cancel()
        else:
            assert router.cancel("one")
            assert not router.cancel("one")
        with pytest.raises(ValueError, match="already in flight"):
            await router.forward("one", healthy, _echo)
        with pytest.raises(asyncio.CancelledError):
            await first
        assert closed == ["b"]
        assert not router.cancel("one")
        assert await router.forward("one", ["a", "b"], _echo, cached_tokens=hits) == "b"

    asyncio.run(run())


def test_upstream_failure_releases_load_without_replaying_request() -> None:
    async def run() -> None:
        router = ReplicaRouter()
        attempts: list[str] = []

        async def fail(url: str) -> None:
            attempts.append(url)
            raise ConnectionError

        with pytest.raises(RuntimeError, match="No healthy replicas"):
            await router.forward("one", [], fail)
        with pytest.raises(ConnectionError):
            await router.forward("one", ["a", "b"], fail)
        assert attempts == ["a"]
        assert await router.forward("one", ["a", "b"], _echo) == "a"

    asyncio.run(run())
