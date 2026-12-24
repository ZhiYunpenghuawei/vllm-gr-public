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


class SelectionResult(NamedTuple):
    token_ids: tuple
    logprobs: tuple
    valid_mask: tuple
    valid_counts: int


class BoundOps(NamedTuple):
    """Expose the bound selection call, never a mutable Beam session."""

    rec_constrained_topk: Callable


def _reference_select(window, request, *, filter_spec=None):
    """One complete selection over a projected row, using Python floats."""
    (t,) = request.temperatures
    k = request.top_k
    if not isfinite(t) or t < 0 or k < 1:
        raise ValueError("invalid temperature or candidate width")
    # Use every real ID in the window for the denominator.
    scaled = {
        token: value / (t or 1.0)
        for token, value, real in zip(window.ids, window.values, window.real, strict=True)
        if real
    }
    peak = max(scaled.values())
    log_sum = log(sum(exp(x - peak) for x in scaled.values()))

    # The fixture supplies the successors for the current root, prefix and step.
    # Stable sorting preserves table order on a tie. Never truncate before filtering.
    blocked = filter_spec if filter_spec is not None else ()
    eligible = [token for token in request.successors if token not in blocked]
    winners = sorted(eligible, key=lambda token: -scaled[token])[:k]
    count = len(winners)
    return SelectionResult(
        tuple(winners) + (0,) * (k - count),
        tuple((scaled[token] - peak) - log_sum for token in winners) + (-inf,) * (k - count),
        (True,) * count + (False,) * (k - count),
        count,
    )


def bind_ops(*, head=None, needs_filter=False, supports_filter=True):
    """A worker binds a compatible CPU test double before sampling."""
    if needs_filter and not supports_filter:
        raise ValueError("missing pre_top_k_filter")

    def rec_constrained_topk(source, request, *, filter_spec=None):
        if filter_spec is not None and not supports_filter:
            raise ValueError("missing pre_top_k_filter")
        if not isinstance(source, Window):
            if head is None:
                raise ValueError("projected rows required")
            source = head(source)
        return _reference_select(source, request, filter_spec=filter_spec)

    return BoundOps(rec_constrained_topk)


def sample_table(ctx):
    rows = ctx.ops.rec_constrained_topk(ctx.source, ctx.request)
    return beam_decision(ctx, rows)


def beam_decision(ctx, candidates, *, rerank=None):
    m = ctx.metadata
    action = Action.INITIALIZE if m.kind == "prefill" else Action.ADVANCE
    return BeamDecision(action, candidates, rerank if m.is_last_stage else None)


class BeamSampler:
    requirements = frozenset()

    def __call__(self, ctx):
        rows = ctx.ops.rec_constrained_topk(ctx.source, ctx.request)
        return beam_decision(ctx, rows)


class CatalogSampler(BeamSampler):
    requirements = frozenset({"terminal_pre_top_k", "terminal_rerank"})

    def __call__(self, ctx):
        spec = ctx.options.filter_spec if ctx.metadata.is_last_stage else None
        rows = ctx.ops.rec_constrained_topk(ctx.source, ctx.request, filter_spec=spec)
        return beam_decision(ctx, rows, rerank=rank_paths)


def rank_paths(completed, options, *, out):
    """The CPU fixture stores one prompt's completed paths in reference order."""
    for i, (path, score) in enumerate(completed):
        out[i] = score + options.prior.get(path, 0)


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
        ops=bind_ops(needs_filter=True),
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

    sampler = CatalogSampler()
    default = sample_table(ctx).candidates
    expected = sampler(ctx).candidates
    assert default.valid_counts == 3 and all(default.valid_mask)
    assert default.token_ids == (7, 8, 9)

    # The same sampler runs on both an already projected and a hidden-row path.
    ctx.ops = bind_ops(head=head, needs_filter=True)
    assert sampler(ctx).candidates == expected and not calls
    ctx.source = (0.0, 1.0)
    result = sampler(ctx).candidates
    assert calls == [ctx.source] and result == expected
    assert result.token_ids == (7, 9, 10) and result.valid_counts == 3
    for x, p in zip(result.logprobs, (0.40, 0.15, 0.12), strict=True):
        assert isclose(x, log(p), abs_tol=1e-12)
    assert default.logprobs[0] == result.logprobs[0]

    try:
        bind_ops(needs_filter=True, supports_filter=False)
    except ValueError as exc:
        assert str(exc) == "missing pre_top_k_filter"
    else:
        raise AssertionError("unsupported filter was accepted")

    ctx.source = projected
    ctx.ops = bind_ops(supports_filter=False)
    ctx.request.temperatures = (0.0,)
    assert BeamSampler()(ctx).candidates == default
    ctx.request.temperatures = (2.0,)
    total = sum(p ** 0.5 for p in (0.40, 0.25, 0.15, 0.12, 0.08))
    assert isclose(sample_table(ctx).candidates.logprobs[0], log(0.40 ** 0.5 / total))
    ctx.request.successors = (10,)
    sparse = sample_table(ctx).candidates
    assert sparse.valid_mask == (True, False, False) and sparse.valid_counts == 1
    ctx.ops = bind_ops(needs_filter=True)
    ctx.options.filter_spec = {10}
    empty = sampler(ctx).candidates
    assert not any(empty.valid_mask) and empty.valid_counts == 0
    ctx.source = projected._replace(values=(1.0,) * 6)
    ctx.request.successors = (10, 7, 9, 8)
    assert sample_table(ctx).candidates.token_ids == (10, 7, 9)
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
