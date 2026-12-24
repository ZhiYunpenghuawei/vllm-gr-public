# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""RFC #1274. Run with Python 3.10+ to trace Beam and dense ranking on CPU.

This scalar reference uses tuples and Python floats for one parent row at a
time. It assumes finite real logits and a pre-resolved list of successors.
It does not import vLLM, run device kernels or write KV storage.
"""

from dataclasses import dataclass
from enum import Enum, auto
from math import exp, inf, isclose, isfinite, log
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


class Window(NamedTuple):
    ids: tuple
    values: tuple
    real: tuple


class Eligible(NamedTuple):
    window: Window
    columns: tuple  # Ordered by table offset, restricted to real columns.


class SelectionResult(NamedTuple):
    token_ids: tuple
    logprobs: tuple
    valid_mask: tuple
    valid_counts: int


def project_once(ctx):
    """One row. Either reuse its window or call the bound projection."""
    if isinstance(ctx.source, Window):
        return ctx.source
    return ctx.head(ctx.source)


def apply_temperature(window, temperatures):
    # The one-row fixture uses a single temperature.
    t, = temperatures
    if not isfinite(t) or t < 0:
        raise ValueError("expected a finite, nonnegative temperature")
    return window._replace(values=tuple(
        x / (t or 1.0) if real else -inf
        for x, real in zip(window.values, window.real, strict=True)
    ))


def window_log_softmax(scaled):
    peak = max(x for x, real in zip(scaled.values, scaled.real) if real)
    total = sum(exp(x - peak) for x, real in zip(scaled.values, scaled.real) if real)
    return scaled._replace(values=tuple(
        (x - peak) - log(total) if real else -inf
        for x, real in zip(scaled.values, scaled.real)
    ))


def apply_constraint(ctx, scores):
    # For this fixture the table lookup for (root, step, prefix) is supplied.
    columns = {token: i for i, token in enumerate(scores.ids) if scores.real[i]}
    return Eligible(scores, tuple(columns[t] for t in ctx.request.successors))


def filter_candidates(eligible, spec):
    blocked = spec or ()
    return Eligible(eligible.window, tuple(
        i for i in eligible.columns if eligible.window.ids[i] not in blocked
    ))


def topk_candidates(eligible, k):
    if k < 1:
        raise ValueError("expected positive K")
    w = eligible.window
    order = sorted(eligible.columns, key=lambda i: -w.values[i])[:k]
    count = len(order)
    return SelectionResult(
        tuple(w.ids[i] for i in order) + (0,) * (k - count),
        tuple(w.values[i] for i in order) + (-inf,) * (k - count),
        (True,) * count + (False,) * (k - count),
        count,
    )


def constrained_topk(ctx, *, before_top_k=None):
    window = project_once(ctx)
    scaled = apply_temperature(window, ctx.request.temperatures)
    scores = window_log_softmax(scaled)
    legal = apply_constraint(ctx, scores)
    if before_top_k is not None:
        legal = filter_candidates(legal, before_top_k)
    return topk_candidates(legal, ctx.request.top_k)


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


def example_context(stage):
    # The large padding value would dominate a softmax over physical columns.
    return SimpleNamespace(
        metadata=stage,
        source=Window(
            (7, 8, 9, 10, 11, 0),
            tuple(map(log, (0.40, 0.25, 0.15, 0.12, 0.08))) + (1000.0,),
            (True,) * 5 + (False,),
        ),
        request=SimpleNamespace(temperatures=(1.0,), successors=(7, 8, 9, 10), top_k=3),
        options=SimpleNamespace(filter_spec={8}, prior={(5, 11, 12): 20}),
    )


def check_selection():
    ctx = example_context(Stage("decode", 2, 1, True))
    projected = ctx.source
    calls = []

    def head(hidden):
        calls.append(hidden)
        return projected

    ctx.head = head
    default = BeamSampler()(ctx).candidates
    assert calls == [] and default.valid_counts == 3
    assert default.token_ids == (7, 8, 9) and all(default.valid_mask)
    ctx.source = (0.0, 1.0)
    result = constrained_topk(ctx, before_top_k={8})
    assert calls == [ctx.source]
    assert result.token_ids == (7, 9, 10) and result.valid_counts == 3
    for x, p in zip(result.logprobs, (0.40, 0.15, 0.12), strict=True):
        assert isclose(x, log(p), abs_tol=1e-12)
    assert default.logprobs[0] == result.logprobs[0]
    ctx.source = projected
    ctx.request.temperatures = (0.0,)
    assert constrained_topk(ctx) == default
    ctx.request.temperatures = (2.0,)
    total = sum(p ** 0.5 for p in (0.40, 0.25, 0.15, 0.12, 0.08))
    assert isclose(constrained_topk(ctx).logprobs[0], log(0.40 ** 0.5 / total))
    ctx.request.successors = (10,)
    sparse = constrained_topk(ctx)
    assert sparse.valid_mask == (True, False, False) and sparse.valid_counts == 1
    empty = constrained_topk(ctx, before_top_k={10})
    assert not any(empty.valid_mask) and empty.valid_counts == 0
    ctx.source = projected._replace(values=(1.0,) * 6)
    ctx.request.successors = (10, 7, 9, 8)
    assert constrained_topk(ctx).token_ids == (10, 7, 9)
    print("Selection", result)


def check_beam():
    state = CatalogState()
    sampler = state.custom_sampler(BeamSampler())
    stages = (
        Stage("prefill", 0, None, False),
        Stage("decode", 1, 0, False),
        Stage("decode", 2, 1, True),
        Stage("prefill", 0, None, True),
    )
    stage_state = StageAwareState()
    for m in stages:
        ctx = example_context(m)
        assert stage_state.prepare_inputs(ctx)["stage_index"] == m.stage_index
        decision = sampler(ctx)
        assert decision.action == (Action.INITIALIZE if m.stage_index == 0 else Action.ADVANCE)
        assert decision.candidates.token_ids == ((7, 9, 10) if m.is_last_stage else (7, 8, 9))
        assert (decision.rerank is not None) == m.is_last_stage
        print(m, decision.action.name, decision.candidates.token_ids)

    paths = (((5, 10, 12), -100), ((5, 11, 12), -110))
    keys = [0, 0]
    decision.rerank(paths, ctx.options, out=keys)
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
    check_selection()
    check_beam()
    check_ranking()
