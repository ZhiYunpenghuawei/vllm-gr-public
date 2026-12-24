# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""RFC #1274 的独立示例。先读 GRModelState.sample_step，再看 CatalogState 覆盖的两个方法。"""

from enum import Enum, auto
from typing import Callable, NamedTuple


class Requirements(NamedTuple):
    """按需声明末步过滤、完整投影、历史读取和捕图能力。"""

    terminal_pre_top_k: bool = False
    needs_full_window: bool = False
    needs_history: bool = False
    graph_candidate: bool = False


class Action(Enum):
    INITIALIZE = auto()
    ADVANCE = auto()


class BeamDecision(NamedTuple):
    """一次选择的结果。rerank 是可选的末步排序函数。"""

    action: Action
    candidates: object
    rerank: Callable | None = None


class GRModelState:
    # 能力声明。默认使用普通候选选择，不要求额外能力。
    requirements = Requirements()
    score_candidates = None  # 默认按模型原始累计分数排序。

    def sample_step(self, ctx) -> BeamDecision:
        """每步的入口。选一次候选，返回本步要做的动作。"""
        candidates = self.select_candidates(ctx)

        # 第一个 token 用于初始化，后续 token 用于推进已有路径。
        if ctx.metadata.kind == "prefill":
            action = Action.INITIALIZE
        else:
            action = Action.ADVANCE

        # 只有末步才交出重排函数。此时还没有完整路径，不能提前调用。
        # 只生成一个 token 时，初始化和末步可以是同一步。
        rerank = self.score_candidates if ctx.metadata.is_last_stage else None
        return BeamDecision(action, candidates, rerank)

    def select_candidates(self, ctx):
        """为每个父节点选择候选，返回 token ID、原始对数概率和有效标记。"""
        return ctx.select()


class CatalogState(GRModelState):
    # 示例要求在末步取 Top-K 之前过滤。这里只声明需求。
    requirements = Requirements(terminal_pre_top_k=True)

    def select_candidates(self, ctx):
        """前几步沿用默认选择，末步先过滤再取 Top-K。"""
        if not ctx.metadata.is_last_stage:
            return super().select_candidates(ctx)

        # 例如从 [7, 8, 9, 10] 取前三个，排除 8 后应得到 [7, 9, 10]。
        return ctx.select(before_top_k=ctx.options.filter_spec)

    def score_candidates(self, completed, options, *, out) -> None:
        """只对末步保留的完整路径重排，把排序键写入 out。"""
        # 示例按完整路径查加分。同一个末尾 token 可以属于不同路径。
        bonus = options.prior_for(completed.token_ids, completed.valid_mask)

        # 先复制再加分。原分 -1.10 加 0.20 后用 -0.90 排序，仍返回 -1.10。
        out.copy_(completed.cumulative_logprob)
        out.add_(bonus)
