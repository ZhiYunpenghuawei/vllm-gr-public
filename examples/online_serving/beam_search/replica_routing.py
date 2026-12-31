# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Share one router and HTTP client across concurrent Beam requests."""

from collections.abc import Sequence
from typing import Any

import httpx

from vllm_gr.entrypoints.serve.replica_routing import ReplicaRouter


async def forward_completion(
    router: ReplicaRouter,
    client: httpx.AsyncClient,
    healthy: Sequence[str],
    request_id: str,
    body: dict[str, Any],
) -> dict[str, Any]:
    """Route a non-streaming completion and close its connection on cancellation."""

    async def send(endpoint: str) -> dict[str, Any]:
        async with client.stream(
            "POST", endpoint + "/v1/completions", json=body, headers={"X-Request-Id": request_id}
        ) as response:
            response.raise_for_status()
            await response.aread()
            return response.json()

    return await router.forward(request_id, healthy, send)
