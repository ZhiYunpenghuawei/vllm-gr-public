# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Route Beam requests from a single asyncio proxy to independent HTTP replicas."""

import asyncio
from collections import Counter
from collections.abc import Callable, Coroutine, Mapping, Sequence
from typing import Any, TypeVar

T = TypeVar("T")


class ReplicaRouter:
    """Keep one upstream task per request until the HTTP exchange closes."""

    def __init__(self) -> None:
        self._pending: Counter[str] = Counter()
        self._requests: dict[str, asyncio.Task[Any] | None] = {}

    async def forward(
        self,
        request_id: str,
        healthy: Sequence[str],
        send: Callable[[str], Coroutine[Any, Any, T]],
        *,
        cached_tokens: Mapping[str, int] | None = None,
    ) -> T:
        """Call send once. It must own and close the upstream response stream."""
        if request_id in self._requests:
            raise ValueError("Request already in flight")
        if not healthy:
            raise RuntimeError("No healthy replicas")

        # Break queue-length ties by the reusable prefix for this prompt.
        hits = cached_tokens or {}
        replica = min(healthy, key=lambda url: (self._pending[url], -hits.get(url, 0)))
        task = asyncio.create_task(send(replica))
        self._requests[request_id] = task
        self._pending[replica] += 1
        try:
            return await task
        finally:
            del self._requests[request_id]
            self._pending[replica] -= 1
            if not self._pending[replica]:
                del self._pending[replica]

    def cancel(self, request_id: str) -> bool:
        """Cancel the original upstream exchange once, even during a health change."""
        task = self._requests.get(request_id)
        if task is None or task.done():
            return False
        # Keep the ID reserved while the HTTP client closes its stream.
        self._requests[request_id] = None
        return task.cancel()
