# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""RFC #1274. Run with Python 3.10+ to trace Beam and dense ranking on CPU.

This example uses Python tuples for device rows. It exercises the proposed
interfaces without importing vLLM, compiling kernels or updating a KV cache.
"""

from dataclasses import dataclass
from enum import Enum, auto
from types import SimpleNamespace
from typing import Callable, NamedTuple


class Action(Enum):
    INITIALIZE = auto()
    ADVANCE = auto()


class BeamDecision(NamedTuple):
    action: Action
    candidates: object
    rerank: Callable | None = None


class RankingOutput(NamedTuple):
    keys: tuple
    candidate_ids: tuple
    scores: tuple
    finished: bool = True


@dataclass(frozen=True)
class Stage:
    kind: str
    stage_index: int
    decode_step: int | None
    is_last_stage: bool


class GRModelState:
    def __init__(self):
        self.requests = {}

    def add_request(self, key, options):
        if key in self.requests:
            raise ValueError("request already active")
        self.requests[key] = options

    def remove_request(self, key):
        self.requests.pop(key, None)

    def prepare_inputs(self, ctx):
        return {}

    def custom_sampler(self, default):
        return default

    def process_output(self, ctx, model_output):
        raise NotImplementedError("ranking requires a result handler")


def constrained_topk(ctx, *, before_top_k=None):
    """Illustrate a public function backed by a bound device implementation."""
    return ctx.selector(ctx.source, ctx.top_k, before_top_k=before_top_k)


def beam_decision(ctx, candidates, *, rerank=None):
    m = ctx.metadata
    action = Action.INITIALIZE if m.kind == "prefill" else Action.ADVANCE
    return BeamDecision(action, candidates, rerank if m.is_last_stage else None)


class BeamSampler:
    requirements = frozenset()

    def __call__(self, ctx):
        return beam_decision(ctx, constrained_topk(ctx))


def rank_paths(completed, options, *, out):
    """The CPU fixture stores one prompt's completed paths in reference order."""
    for i, (path, score) in enumerate(completed):
        out[i] = score + options.prior.get(path, 0)


class CatalogSampler(BeamSampler):
    requirements = frozenset({"terminal_pre_top_k", "terminal_rerank"})

    def __call__(self, ctx):
        predicate = ctx.options.filter_spec if ctx.metadata.is_last_stage else None
        rows = constrained_topk(ctx, before_top_k=predicate)
        return beam_decision(ctx, rows, rerank=rank_paths)


class CatalogState(GRModelState):
    def custom_sampler(self, default):
        return CatalogSampler()


class StageAwareState(GRModelState):
    def prepare_inputs(self, ctx):
        return {"stage_index": ctx.metadata.stage_index}


class RankingBatch(NamedTuple):
    uids: tuple
    candidate_num: tuple
    candidate_ranges: tuple


def build_ranking_batch(ctx, requests):
    """Use original packed prompt offsets, never folded attention offsets."""
    if not ctx.keys or len(set(ctx.keys)) != len(ctx.keys):
        raise ValueError("expected distinct request identities")
    if len(ctx.offsets) != len(ctx.keys) + 1 or ctx.offsets[0] != 0:
        raise ValueError("bad request offsets")
    if ctx.offsets[-1] != len(ctx.input_ids):
        raise ValueError("incomplete prompt batch")
    users, counts, ranges = [], [], []
    for i, key in enumerate(ctx.keys):
        start, end = ctx.offsets[i : i + 2]
        uid, count = requests[key]
        if not 0 < count <= end - start or (end - start - count) % 2:
            raise ValueError("invalid candidate count or unpaired history")
        users.append(uid)
        counts.append(count)
        ranges.append((end - count, end))
    return RankingBatch(tuple(users), tuple(counts), tuple(ranges))


def collect_scores(ctx, model_output):
    """One scalar per raw row in this fixture, with padding already removed."""
    if len(model_output) != len(ctx.input_ids):
        raise ValueError("one score row per input position required")
    ranges = ctx.inputs["ranking_batch"].candidate_ranges
    ids = tuple(ctx.input_ids[s:e] for s, e in ranges)
    scores = tuple(model_output[s:e] for s, e in ranges)
    return RankingOutput(ctx.keys, ids, scores)


class HSTUState(GRModelState):
    def prepare_inputs(self, ctx):
        return {"ranking_batch": build_ranking_batch(ctx, self.requests)}

    def process_output(self, ctx, model_output):
        return collect_scores(ctx, model_output)


def check_beam():
    # A CPU selector over one pre-scored, descending row with global token IDs.
    def select(row, k, *, before_top_k):
        blocked = before_top_k or ()
        return tuple(token for token in row if token not in blocked)[:k]

    state = CatalogState()
    sampler = state.custom_sampler(BeamSampler())
    options = SimpleNamespace(filter_spec={8}, prior={(5, 11, 12): 20})
    stages = (
        Stage("prefill", 0, None, False),
        Stage("decode", 1, 0, False),
        Stage("decode", 2, 1, True),
        Stage("prefill", 0, None, True),
    )
    stage_state = StageAwareState()
    for m in stages:
        ctx = SimpleNamespace(
            metadata=m, selector=select, source=(7, 8, 9, 10), top_k=3, options=options
        )
        assert stage_state.prepare_inputs(ctx)["stage_index"] == m.stage_index
        decision = sampler(ctx)
        assert decision.action == (Action.INITIALIZE if m.stage_index == 0 else Action.ADVANCE)
        assert decision.candidates == ((7, 9, 10) if m.is_last_stage else (7, 8, 9))
        assert (decision.rerank is not None) == m.is_last_stage
        print(m, decision.action.name, decision.candidates)

    paths = (((5, 10, 12), -100), ((5, 11, 12), -110))
    keys = [0, 0]
    rank_paths(paths, options, out=keys)
    assert keys == [-100, -90] and paths[1][1] == -110


def check_ranking():
    state = HSTUState()
    a, b = ("A", 1), ("B", 1)
    state.add_request(a, (42, 3))
    state.add_request(b, (73, 1))
    # B runs first. Its single candidate is 90. A contains a repeated ID.
    ctx = SimpleNamespace(
        keys=(b, a), offsets=(0, 3, 10),
        input_ids=(3, 101, 90, 1, 101, 2, 102, 70, 80, 70),
    )
    ctx.inputs = state.prepare_inputs(ctx)
    assert ctx.inputs["ranking_batch"].candidate_ranges == ((2, 3), (7, 10))
    result = state.process_output(ctx, (0, 0, 0.5, 0, 0, 0, 0, 0.2, 0.9, 0.2))
    assert result.keys == (b, a) and result.finished
    assert result.candidate_ids == ((90,), (70, 80, 70))
    assert result.scores == ((0.5,), (0.2, 0.9, 0.2))
    print(result)
    state.remove_request(a)
    state.add_request(("A", 2), (42, 2))
    state.remove_request(a)
    assert ("A", 2) in state.requests
    state.remove_request(("A", 2))
    state.remove_request(b)
    assert not state.requests


if __name__ == "__main__":
    check_beam()
    check_ranking()
