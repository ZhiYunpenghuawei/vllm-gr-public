# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Run both sides of the vocabulary exchange against a gathered reference."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch

from vllm_gr.constraints.backend import ConstraintOutput
from vllm_gr.v1.beam.distributed_topk import distributed_topk

pytestmark = [pytest.mark.cpu_test, pytest.mark.l2]


def _compare(
    logits: torch.Tensor,
    split: int,
    k: int,
    temperatures: torch.Tensor,
    eligible: torch.Tensor | None = None,
) -> None:
    rows, width = logits.shape
    # Sparse IDs above the exact integer range of FP32 catch lossy packing.
    ids = torch.arange(width) * 3 + 16_777_217
    barrier = Barrier(2, timeout=10)
    slots = [torch.empty(0), torch.empty(0)]

    def select(rank: int) -> ConstraintOutput:
        class Group:
            def all_gather(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
                assert tensor.is_contiguous() and tensor.numel() <= rows * (k + 1)
                slots[rank] = tensor
                barrier.wait()
                result = torch.cat(slots, dim=dim)
                barrier.wait()
                return result

        part = slice(0, split) if rank == 0 else slice(split, width)
        return distributed_topk(
            logits[:, part],
            ids[part],
            temperatures,
            k,
            group=Group(),
            eligible=None if eligible is None else eligible[:, part],
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(select, (0, 1)))

    values = logits.double().masked_fill(~torch.isfinite(logits), -torch.inf)
    temp = temperatures.double().reshape(-1, 1) if temperatures.numel() else torch.ones(1)
    logprobs = (values / torch.where(temp == 0, 1.0, temp)).log_softmax(dim=1)
    if eligible is not None:
        values.masked_fill_(~eligible, -torch.inf)
    selected, order = torch.sort(values, descending=True, stable=True)
    size = min(width, k)
    expected_ids = torch.zeros((rows, k), dtype=torch.int32)
    expected_scores = torch.full((rows, k), -torch.inf)
    valid = torch.zeros((rows, k), dtype=torch.bool)
    valid[:, :size] = torch.isfinite(selected[:, :size])
    expected_ids[:, :size] = ids[order[:, :size]].int()
    expected_scores[:, :size] = logprobs.gather(1, order[:, :size]).float()
    for output in outputs:
        torch.testing.assert_close(output.valid_mask, valid)
        torch.testing.assert_close(output.token_ids, expected_ids.masked_fill(~valid, 0))
        torch.testing.assert_close(
            output.logprobs, expected_scores.masked_fill(~valid, -torch.inf), atol=2e-6, rtol=1e-6
        )


def test_mixed_tries_share_the_scoring_window() -> None:
    logits = torch.tensor(
        [
            [6, 6, 6, 6, 6, 6, 6],
            [9, 8, 2, 1, 3, 4, 5],
            [1, 3, 5, 8, 2, 9, 4],
            [7, 2, 5, 6, 8, 6, 8],
        ],
        dtype=torch.bfloat16,
    )
    eligible = torch.tensor(
        [
            [1, 0, 1, 0, 1, 1, 1],
            [0, 0, 0, 1, 1, 1, 1],
            [1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=torch.bool,
    )
    _compare(logits, 3, 3, torch.tensor([0.0, 0.5, 2.0, 1.0]), eligible)


def test_empty_shard_and_nonfinite_rows() -> None:
    logits = torch.tensor([[torch.inf, -2, torch.nan], [-torch.inf, torch.nan, torch.inf]])
    _compare(logits, 0, 5, torch.empty(0))


def test_cutoff_ties_across_tiles_and_ranks() -> None:
    logits = torch.zeros((1, 4120))
    logits[0, 4094:] = 1
    logits[0, -1] = 2
    _compare(logits, 4099, 7, torch.tensor([1.5]))


def test_table_eligibility_is_independent_of_nonfinite_scores() -> None:
    class Group:
        def all_gather(self, tensor: torch.Tensor, dim: int = -1) -> torch.Tensor:
            return tensor

    values = torch.tensor([[-torch.inf, -torch.inf], [torch.inf, 1.0], [torch.nan, 1.0]])
    result = distributed_topk(
        values,
        torch.tensor([0, 2]),
        torch.ones(1),
        2,
        group=Group(),
        eligible=torch.tensor([[False, True]] * 3),
    )
    assert result.token_ids.tolist() == [[2, 0]] * 3
    assert result.valid_mask.tolist() == [[True, False]] * 3
    assert result.logprobs[0, 0] == -torch.inf
    assert result.logprobs[1:, 0].isnan().all()
