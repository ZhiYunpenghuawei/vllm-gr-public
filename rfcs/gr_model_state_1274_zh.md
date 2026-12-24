# vLLM-GR 跨硬件解码中的 GRModelState 接口与 Beam 单步执行

本文是 [RFC #1274](https://github.com/vllm-project/vllm-gr/issues/1274#4-proposed-grmodelstate-architecture) 和[详细实施方案](https://github.com/vllm-project/vllm-gr/issues/1274#issuecomment-8018212654)的中文版本，结合了[架构评审](https://github.com/vllm-project/vllm-gr/issues/1274#issuecomment-7987972463)和[补充讨论](https://github.com/vllm-project/vllm-gr/issues/1274#issuecomment-7988121447)。文中的源码链接固定在 [vLLM-GR `aaadfe6c`](https://github.com/vllm-project/vllm-gr/commit/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a)，便于逐段核对。

> **设计状态**
>
> `GRModelState`、`SamplingContext`、公共 `BeamDecision` 和 `BeamBatchItemV3` 等名称均为提案。第 2.1 节使用已有的离线 API，需要已配置的模型和约束表。第六节的 CPU 算例可以单独运行。其他代码展示拟议的接口及调用关系。

**每次 Beam 调度需要选取候选时，Runner 都通过 `sample_step(ctx)` 调用模型的推荐规则。** 模型在这里选择候选，决定初始化还是推进 Beam，并在需要时提供最终排序函数。后端负责把决策写入设备状态。使用默认约束表搜索的模型不需要额外定义类。

| 我想了解 | 阅读顺序 |
| --- | --- |
| 我要接入新模型，应该调用哪个接口 | [第二节 · 新模型接入指南](#二新模型接入指南) |
| 一个模型怎样在两种硬件上共用推荐规则 | 第一节、第二节的调用时序图 |
| 怎样声明能力、选择投影路径、传递请求参数 | 第三、四节 |
| 谁更新 Beam 和 KV，失败后怎样清理 | 第五节 |
| 如何验证父节点、请求隔离和排序结果 | 第六节 |
| 两个后端具体改哪里，怎样验收 | 第七至九节 |

## 一、公共层和硬件后端怎样分工

vLLM 的原生 `ModelState` 会参与输入准备、注意力元数据、位置编码和模型状态更新。这些工作依赖 Runner 的输入布局和执行方式。GR 把共享范围缩小到前向之后的 Beam 决策。只要两个后端支持同一组操作，模型就可以复用同一份 Python 逻辑。

每个 Worker 在加载模型时各自构造一个实例。两个实例共用类定义，各自持有本地配置。请求数据、工作区、执行流和 KV 缓存仍由所在 Worker 管理。

```mermaid
flowchart TB
    Rule["模型包 · 默认规则或自定义 GRModelState"]
    Rule -.->|同一份类定义| A
    Rule -.->|同一份类定义| B
    subgraph GPU["CUDA V2 Worker"]
        G["GPU Runner 与原生 ModelState"] --> GF["前向、恢复行顺序、统计 token"]
        GF -->|约束表 Beam| A["实例 A · sample_step"]
        A -->|ctx.select| GS["CUDA 选择器 · 流式投影或已有 logits"]
        GS -->|SelectionResult| A
        A -->|BeamDecision| GA["固定或动态宽度更新"]
        GA --> GK["更新历史、处理 KV、打包输出"]
    end
    subgraph NPU["原生 Ascend Worker"]
        N["Ascend Runner 与本地模型状态"] --> NF["前向、完整或紧凑投影"]
        NF -->|约束表 Beam| B["实例 B · sample_step"]
        B -->|ctx.select| NS["Ascend 选择器 · 映射候选 ID"]
        NS -->|SelectionResult| B
        B -->|BeamDecision| NA["标准或 xLLM 更新"]
        NA --> NK["更新历史、管理后缀 KV、打包输出"]
    end
```

[CUDA V2 对待采样的 GR 调度有独立路由](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/runner.py#L119-L132)。只给 vLLM 安装 `custom_sampler()` 无法覆盖这条路径。原生 Ascend 也有独立的执行和采样入口。因此，由两个 Runner 分别提供当前步骤可用的选择器，再调用相同的 `sample_step`。公共类无需继承 GPU 的 `ModelState`。

### 代码放在哪里

下表中的路径均相对于 `vllm_gr/`。

| 位置 | 当前职责或拟新增内容 | 改造边界 |
| --- | --- | --- |
| `models/gr_model_state.py`，拟新增 | 模型可直接使用的默认算法、扩展方法、静态能力要求 | 只表达推荐规则，不持有当前会话 |
| `v1/beam/sampling.py`，拟新增 | 选择器协议、单步只读视图、推荐决策 | 复用现有 Beam 和约束类型，避免导入硬件 SDK |
| [`models/__init__.py`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/models/__init__.py#L10-L50) 和 [`platforms/interface.py`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/interface.py#L43-L46) | 模型特性和硬件实现选择 | 保留 `ModelFeatures`、投影检查和已有算子工厂 |
| [`v1/worker/runner.py`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/runner.py#L119-L132) | 执行和采样路由 | 保留原生路径，增加一个处理约束表 Beam 的公共函数 |
| [CUDA V2](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/v2/model_runner.py#L29-L77) 和 [原生 Ascend](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/npu/model_runner.py#L383-L399) | 本地模型加载、设备执行、资源释放 | 加载时绑定规则，在原有采样位置调用公共函数，分别管理工作区、KV 和异步输出 |

导入方向为 `models/gr_model_state.py → v1/beam/sampling.py → 现有 Beam 和约束类型`。硬件适配器依赖公共类型，公共模块不导入 GPU Runner、torch-npu 或具体图执行实现。

### 支持范围

本规划覆盖 CUDA V2 和原生 Ascend。假设某条模型规则需要在 Top-K 前执行一个新谓词，目前只有 CUDA 实现了该能力，那么该规则可以先在 CUDA 运行。原生 Ascend 在执行前明确报告缺失的能力，其他使用默认规则的请求仍可正常运行。

模型专属的设备算子可由接入方提供，也可以由相应后端的维护者协助实现。框架只验证各后端已声明支持的组合。其他硬件的迁移、具体模型接入和业务精度评测都不属于这五项任务。

## 二、新模型接入指南

假设你要接入一个推荐模型 `CatalogModel`。输入是一条用户历史，输出是按相关性排列的商品 SID。一个 SID 由三个 token 组成。先用默认规则跑通推理，再按需要选择扩展点。

**应用调用 `llm.beam_search()`，模型作者按需覆盖方法，Worker 在合适的时机调用这些方法。** 即使同一模型要跑在 CUDA 和原生 Ascend 上，应用也只提交一次请求，无需手动构造 `SamplingContext` 或操作 KV。

| 我想做什么 | 需要写什么 | 什么时候生效 |
| --- | --- | --- |
| 新检查点沿用现有搜索规则 | 调用 `GRLLM.beam_search(prompts, params, trie_ids=...)` | 提交请求时。见 2.1 |
| 给模型指定自己的推荐规则 | 在模型上实现 `get_gr_model_state_cls()`，返回一个 `GRModelState` 子类 | Worker 加载模型时。见 2.2 |
| 两个请求用同一规则，但加分对象不同 | 调用时传 `prompt_options`，规则从 `options` 读取 | 请求进入引擎时绑定。见 2.3 |
| 只改变完整结果的顺序 | 覆盖 `score_candidates(completed, options, *, out)` | 末步保留完整路径后、截取返回条数前。见 2.3 |
| 改变哪些 token 有资格进入候选集 | 声明 `requirements`，覆盖 `select_candidates(ctx)`，调用 `ctx.select(...)` | 相应阶段的 Top-K 之前。见 2.4 |
| 根据阶段决定是否启用某条规则 | 覆盖 `sample_step(ctx)`，返回一次 `BeamDecision` | 每个需要选候选的阶段。见 2.5 |

### 2.1 先用现有接口跑通默认搜索

**这一步使用已有 API。** 先确认 vLLM 能加载主干模型，目标后端支持它的注意力、缓存布局和精度。新主干若还不能加载，需要先完成 vLLM 的模型注册。GR 的采样接口从前向之后开始工作。

下面沿用[仓库的双 Trie 示例](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/docs/configuration/constraint_tables.md#L102-L127)。假设 `model_path` 指向已支持的检查点，`table.yaml` 已配置用该模型分词器编译的两棵约束树，搜索宽度为 128。这里的边界标记只适用于使用这套格式的模型。

```python
from vllm_gr import GRLLM
from vllm_gr.sampling_params import BeamSearchParams

prompts = [{"prompt": "推荐一段视频"}, {"prompt": "推荐一段视频"}]
params = BeamSearchParams(
    beam_width=128,
    max_tokens=5,  # 起始标记 + 3 个 SID token + 结束标记
    begin_token="<|sid_begin|>",
    end_token="<|sid_end|>",
    ignore_eos=True,
)

with GRLLM(model=model_path, config="table.yaml") as llm:
    outputs = llm.beam_search(prompts, params, trie_ids=[0, 1])
    for i, output in enumerate(outputs):
        if output.sequences:
            best = output.sequences[0]
            print(i, best.text, best.cum_logprob)
```

- `GRLLM(...)` 加载模型和引擎配置。`BeamSearchParams(...)` 指定本次搜索的宽度、长度和边界。
- [`beam_search(...)`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/entrypoints/llm.py#L144-L215) 提交整个批次。`trie_ids=[0, 1]` 让第一条输入用树 0、第二条用树 1。只换约束树时，这个参数就够了。
- [默认输出](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/entrypoints/beam_search/output_processor.py#L230-L263)按输入顺序返回。`outputs[0].sequences[0]` 是第一条请求的首个结果，`text` 是文本，`cum_logprob` 是模型给这条路径的累计对数概率。

**如果默认顺序已经符合要求，模型侧的接入到这里就结束了。** 后面的 `GRModelState` 和 `prompt_options` 是 RFC 拟新增的接口，不能直接传给上述基线版本。示例省略提案类型的导入。

### 2.2 让 Worker 找到模型的自定义规则

假设默认搜索已经能找出正确的商品，但你希望某个请求优先返回其中一件商品。应用仍调用 `beam_search`。在模型包里增加下面两个定义。

```python
class CatalogModelState(GRModelState):
    pass  # 先继承默认搜索，下一节只替换这个类的实现。

class CatalogModel(ExistingBackbone):
    def get_gr_model_state_cls(self) -> type[GRModelState]:
        return CatalogModelState
```

把 `get_gr_model_state_cls` 写在 **vLLM 实际加载的模型类** 上。这里的 `ExistingBackbone` 代表该模型原有的主干实现。单独在调用脚本里定义一个同名类不会改变已加载的模型。

Worker 加载模型时调用这个方法，得到的是**类** `CatalogModelState`。每个 Worker 各自创建实例，并把它接到本地采样入口。这里不写 `CatalogModelState()`，也无需在模型中手动创建 GPU 或 NPU Runner。如果无法修改主干类，也可以按第三节通过受信任的部署配置选择已有规则。

下图以三层约束表为例。应用只调用一次 `beam_search`，框架在每个阶段自动调用相应方法。

```mermaid
sequenceDiagram
    participant App as 应用
    participant W as Worker
    participant M as 模型类
    participant R as 推荐规则实例
    participant A as 设备适配器
    W->>M: 加载时调用 get_gr_model_state_cls()
    M-->>W: 返回 CatalogModelState 类
    W->>R: 创建本地实例
    App->>W: 通过引擎提交一次 beam_search
    loop Prefill、第一次 Decode、末次 Decode
        W->>R: sample_step(ctx)
        R->>R: select_candidates(ctx)
        R->>A: ctx.select(...) 选择候选
        A-->>R: SelectionResult
        R-->>W: BeamDecision
        W->>A: 初始化或推进 Beam 一次
    end
    opt 模型提供了末步重排函数
        A->>R: score_candidates(completed, options, out=keys)
        R-->>A: 将排序键写入 keys
    end
    A-->>W: 按最终顺序截取并打包
    W-->>App: 通过引擎返回有序结果
```

### 2.3 已经选出了想要的商品，怎样把它排到前面

假设 A、B 两个请求都保留了路径 X 和 Y。模型给 X 的分数是 −1.00，给 Y 的分数是 −1.10。现在只给请求 A 的 Y 加 0.20。我们希望 A 的第一名变成 Y，B 仍然返回 X。

**第一步，在调用侧传数据。** 下面用 `RankHint` 表示这个示例模型约定的参数格式。`prompt_options` 和 `prompts` 一一对应。这里两条输入用同一棵约束树，排除换树带来的影响。

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class RankHint:
    path: tuple[int, int, int]
    bonus: float

# 在 2.1 的 with 代码块内，用这次调用替换默认调用。
outputs = llm.beam_search(
    prompts,
    params,
    trie_ids=[0, 0],
    prompt_options=[RankHint(path=(5, 11, 12), bonus=0.20), None],
)
```

**第二步，在模型侧写排序方法。** 用下面的实现替换 2.2 中空的 `CatalogModelState`。模型上的 `get_gr_model_state_cls` 保持原样。

为便于看清计算过程，这里把第四节的参数映射具体化。示例假设已为 `RankHint` 定义校验和设备转换。Worker 按请求顺序准备 `options.path`，形状为 `[B, 3]`，以及 `options.bonus`，形状为 `[B]`。未提供参数的行使用零加分和占位路径。`RankHint` 和这两个字段只属于示例，框架不会自动把任意 Python 对象转换成设备张量。

```python
import torch

class CatalogModelState(GRModelState):
    def score_candidates(self, completed, options, *, out) -> None:
        # 每条完整路径与同一请求指定的三个 token 逐一比较。
        matches = (completed.token_ids == options.path[:, None, :]).all(dim=-1)
        matches = matches & completed.valid_mask
        bonus = matches * options.bonus[:, None]
        torch.add(completed.cumulative_logprob, bonus, out=out)
```

`completed.token_ids` 的形状为 `[B, W, 3]`，每个请求最多有 `W` 条完整路径。后端提供 `[B, W]` 的 `out` 缓冲区。你只需写入排序键，函数返回 `None`。后端负责排除无效路径、稳定排序和截取前 N 条。

| 请求 | 传入的加分规则 | 排序结果 | 第一名的 `cum_logprob` |
| --- | --- | --- | --- |
| A | 路径 Y 加 0.20 | Y 的排序键变为 −0.90，排在 X 前面 | −1.10 |
| B | 无 | X 仍在 Y 前面 | −1.00 |

只要 Y 已在保留集合中，这个方法就足够了。若 Y 在更早的阶段已经被淘汰，末步排序无法把它找回来。第六节有一段独立的 Python 算例，可以直接检查这两个结果。

### 2.4 不允许某个 token 入选，应该在哪里过滤

假设某个父节点的候选顺序是 `[7, 8, 9, 10]`，只取前三个，但本次请求禁止 token 8。正确结果是 `[7, 9, 10]`。如果先取前三再删除 8，就只剩 `[7, 9]`，此时 `score_candidates` 已经无法补回 10。

这个需求只要覆盖 `select_candidates`。在 2.2 的模型类中把 `get_gr_model_state_cls` 的返回值改为 `FilteredModelState`。假设后端已支持按请求过滤，`ctx.options.filter_spec` 是将请求参数转换为设备可读形式后的过滤条件。

```python
class FilteredModelState(GRModelState):
    requirements = Requirements(terminal_pre_top_k=True)

    def select_candidates(self, ctx):
        if ctx.metadata.is_last_stage:
            return ctx.select(before_top_k=ctx.options.filter_spec)
        return super().select_candidates(ctx)
```

- `requirements` 是类属性。`terminal_pre_top_k=True` 告诉框架在加载和准入时检查末步是否支持先过滤再截断。没有兼容路径时提前报错。
- `select_candidates(ctx)` 是你提供的候选规则。默认 `sample_step` 每步调用它。非末步沿用父类的默认选择。
- `ctx.select(...)` 是框架交给你调用的设备操作。它返回 [`SelectionResult`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/constraints/backend.py#L77-L95)，包含全局 token ID、模型对数概率、有效掩码和可选的有效数量。模型返回这份结果即可。

若一个模型既要过滤又要重排，把 2.3 和 2.4 的两个方法放进同一个子类，并保留过滤所需的声明。请求参数也要同时提供两类操作所需的数据。**这两步的先后顺序已由默认算法保证，无需再写 `sample_step`。**

### 2.5 什么情况下才要覆盖整个 `sample_step`

如果模型要决定某一步究竟启用哪些操作，可以覆盖 `sample_step(ctx) -> BeamDecision`。例如，同一个模型服务三层和单层目录，只希望为经过 Decode 的完整路径重排。单层目录在 Prefill 就完成，直接使用原顺序。

```python
from dataclasses import replace

class DecodeRankingState(CatalogModelState):
    def sample_step(self, ctx):
        decision = super().sample_step(ctx)
        if ctx.metadata.kind is GRStageKind.PREFILL and ctx.metadata.is_last_stage:
            return replace(decision, rerank=None)
        return decision
```

让 `get_gr_model_state_cls` 返回 `DecodeRankingState` 即可启用这个变体。这里用到的 `GRStageKind` 是框架现有的阶段枚举。

`super().sample_step(ctx)` 已经选择过一次候选，并根据阶段设置了动作。`replace` 只在单层目录的末步去掉重排函数。多层目录仍按 2.3 重排。这个方法用主机已有的阶段元数据判断，无需读取设备张量。

| `BeamDecision` 字段 | 模型交给后端的内容 |
| --- | --- |
| `action` | Prefill 使用 `INITIALIZE`，Decode 使用 `ADVANCE` |
| `candidates` | 本步选出的候选及有效性信息 |
| `rerank` | 末步可选的排序函数。传函数本身，由后端在完整路径准备好后调用 |

返回决策后，后端负责更新历史、必要的 KV 重排和结果发布。此处再调用一次 `ctx.select()` 会重复选择，直接调用 `advance()` 则可能重复推进状态。

### 2.6 写代码时怎样快速检查

| 你改了什么 | 用什么输入检查 | 应当看到什么 |
| --- | --- | --- |
| 只换模型或约束树 | 先按 2.1 提交两条请求 | 输出与输入一一对应，各自满足所选约束树 |
| 增加末步重排 | 按 2.3 只给 A 加分，然后交换 A、B 的位置，参数也跟着交换 | 只有 A 的顺序改变，Y 的累计对数概率仍为 −1.10 |
| 增加候选过滤 | K 为 3，屏蔽原第二名 | 原第四名补入，其他有效候选的相对顺序保持不变 |
| 条件启用重排 | 分别使用单层和三层目录 | 单层不调用重排，三层只在最后一步调用一次，所有阶段各选择一次候选 |

<details>
<summary>展开查看框架默认实现、上下文字段和完整类型定义</summary>

以下是公共层为以上用法提供的默认实现。接入模型时直接继承即可。

```python
class GRModelState:
    requirements = Requirements()
    score_candidates = None

    def select_candidates(self, ctx: SamplingContext) -> SelectionResult:
        return ctx.select()

    def sample_step(self, ctx: SamplingContext) -> BeamDecision:
        m = ctx.metadata
        rows = self.select_candidates(ctx)
        action = (Action.INITIALIZE if m.kind is GRStageKind.PREFILL
                  else Action.ADVANCE)
        return BeamDecision(action, rows,
                            self.score_candidates if m.is_last_stage else None)
```

[`SelectionRequest`、`SelectionResult`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/constraints/backend.py#L77-L95)、`GRStageMetadata` 和 `BeamBatchExecutionView` 已经存在。下面的类型草图省略项目导入和硬件实现。`Tensor` 表示当前 Worker 设备上的张量。

```python
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum, auto
from typing import Protocol

class Action(Enum):
    INITIALIZE = auto()
    ADVANCE = auto()

@dataclass(frozen=True, slots=True)
class Requirements:
    terminal_pre_top_k: bool = False
    needs_full_window: bool = False
    needs_history: bool = False
    graph_candidate: bool = False  # 需由后端验证能否捕图。

class Selector(Protocol):
    def __call__(
        self, *, before_top_k: FilterSpec | None = None
    ) -> SelectionResult: ...

@dataclass(frozen=True, slots=True)
class SamplingContext:
    metadata: GRStageMetadata
    view: BeamBatchExecutionView
    history: BeamHistoryView | None  # Prefill 或未申请历史时为 None
    options: PromptOptionsView
    select: Selector                # 绑定到本次调度及其输出缓冲区

@dataclass(frozen=True, slots=True)
class CompletedPaths:
    token_ids: Tensor               # [B, W, D], 固定深度 D 的完整路径
    cumulative_logprob: Tensor      # [B, W], FP32
    valid_mask: Tensor              # [B, W], bool

class TerminalScorer(Protocol):
    def __call__(self, completed: CompletedPaths, options: PromptOptionsView,
                 *, out: Tensor) -> None: ...

@dataclass(frozen=True, slots=True)
class BeamDecision:
    action: Action
    candidates: SelectionResult
    rerank: TerminalScorer | None = None
```

| 对象 | 可以读取什么 | 生命周期和限制 |
| --- | --- | --- |
| `ctx.metadata` | 调度标识、阶段、输入输出状态引用、输出选项 | 沿用调度器传来的元数据 |
| `ctx.view` | 请求顺序、输入宽度、输出宽度、候选数、行归属 | 描述本次调度的逻辑布局 |
| `ctx.history` | 活跃前缀、原始累计对数概率和有效行 | 按请求和局部父节点访问。后端可以提供索引视图，只有明确申请且后端支持时才展开历史 |
| `ctx.options` | 与逻辑请求绑定的参数 | 数据保留到会话结束，当前视图只在这次调用中借用 |
| `ctx.select` | 当前阶段已绑定的候选选择能力 | 已确定投影输入和输出缓冲区。模型无需查找 Runner 或工作区 |
| `BeamDecision` | 动作、候选、可选末步重排函数 | 返回给 Runner，由后端检查并执行一次 |

`Requirements` 的四个标志分别说明额外需求。只在模型实际需要时声明。

| 标志 | 哪种情况下使用 |
| --- | --- |
| `terminal_pre_top_k` | 末步必须在截断候选前执行过滤，如 2.4 |
| `needs_full_window` | 规则需要同时读取整个投影窗口，不能仅靠逐块投影完成 |
| `needs_history` | 选择时需要查看活跃父路径，例如根据前两个 SID token 判断第三个候选。只在末步读取 `completed` 时无需申请 |
| `graph_candidate` | 规则可以尝试整步捕图。是否启用仍由后端验证 |

`frozen=True` 只能防止字段重新绑定，无法阻止张量原地修改。模型不能修改借用的输入，把输入当作可写输出，也不能将请求指针或张量存入共享的模型实例。Runner 只接收约定的输出缓冲区，并保证设备工作结束前不会复用这些存储。

</details>

## 三、加载时怎样绑定模型和投影

```mermaid
flowchart TD
    L["加载主干模型及可用的原生状态"] --> R["每个 Worker 选择一次推荐规则"]
    R --> V["校验规则来源、投影与原生采样器的组合"]
    V --> A["准入检查 · 表版本、阶段、精度、宽度、附加参数"]
    A --> X{"是否有兼容的选择路径？"}
    X -->|隐藏状态| H["选择器负责一次投影"]
    X -->|已有 logits| P["复用窗口和 token 映射"]
    X -->|无可用路径| E["拒绝执行，指出后端、阶段和缺失能力"]
    H --> T{"是否要求在 Top-K 前过滤？"}
    P --> T
    T -->|否| K["每个父节点选出至多 K 个有效候选"]
    T -->|是| F["在丢弃候选之前应用谓词"]
    F --> K
    K --> O["全局 token ID、模型对数概率、掩码和有效数"]
```

### 3.1 加载时决定使用哪份规则

拟在 Worker 中提供 `bind_gr_model_state(model, *, native_state, adapter, deployment_key=None) -> GRModelState`。没有原生 vLLM GPU 状态的后端允许传入 `native_state=None`。

解析顺序如下。

1. 部署配置显式指定了受信任的实现时，在允许列表中解析并检查兼容性。未知名称或不兼容组合直接报错。
2. 没有显式配置时，使用模型包可选的 `get_gr_model_state_cls()`。
3. 两者都没有时，兼容的约束表请求使用默认 `GRModelState`。

这样，使用同一个 Qwen 主干的不同检查点可以选择不同规则。`get_model_state_cls()` 仍由 vLLM 自己解析，普通生成保留原生采样器。配置和请求不得传入任意 Python 导入路径。

加载时还要把 `compute_sample_logits` 和 `custom_sampler` 配对检查。有的原生采样器接收隐藏状态并自行投影。如果把隐藏状态交给期望 logits 的选择器，就会误解输入。只有已有的投影检查证明快速路径等价时，才允许绕过模型自定义的 `compute_logits`。

### 3.2 请求准入时检查具体能力

绑定时缓存静态检查结果。准入时逐阶段确认约束表版本、ID 映射、精度、输入和输出宽度、候选数、返回数、请求参数及重排能力。通过模型是否覆盖 `score_candidates` 判断是否需要末步重排，并预先校验依赖的设备函数和参数类型。

模型始终需要的能力缺失时，在绑定阶段拒绝。仅特定请求启用的能力缺失时，拒绝受影响的请求。错误至少要说明后端、阶段和缺失的操作，例如 `backend=ascend stage=terminal missing=pre_top_k_filter`。自定义 `sample_step` 不能在执行中临时引入未声明的重排函数。

### 3.3 选择器只接受一种已确认的输入

以下两个输入类型由适配器使用。模型在两条路径上都调用 `ctx.select()`。

```python
@dataclass(frozen=True, slots=True)
class HiddenStates:
    rows: Tensor                  # [R, H], 已恢复为执行行顺序
    head: BoundProjection         # 校验过的流式投影或完整投影

@dataclass(frozen=True, slots=True)
class ProjectedLogits:
    rows: Tensor                  # [R, V_storage]
    window: TokenWindow           # 有效列与全局 token ID 的映射

def bind_selector(source: HiddenStates | ProjectedLogits,
                  request: SelectionRequest, *, outputs: SelectionResult,
                  options: PromptOptionsView) -> Selector: ...
```

`TokenWindow` 描述连续窗口的起始 ID 或索引投影的全局 ID 表，并标明哪些列有效。已投影的 logits 直接消费，对齐填充列不参与归一化。

- **分块投影。** 如果能按块过滤，在每个块的局部 Top-K 之前执行谓词，再合并各块候选，避免分配完整 logits。
- **完整窗口。** 某些规则必须同时读取全窗口。只有配置允许、内存预算足够且语义一致时，才选择完整投影路径。
- **能力缺失。** 两条路径都无法满足时，执行前报错。不能先截断候选再用过滤近似代替。

复用 [`GRPlatform.create_constraint_backend`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/interface.py#L190-L192) 和已有算子分发机制。`SelectionRequest` 表达前缀、温度、当前步骤、Top-K 与路由。后端可以转换成 `ConstraintMetadata`、设备步号或融合调用，无需复制整份张量。

### 3.4 张量形状与行归属

| 符号或字段 | 来源 | 含义 |
| --- | --- | --- |
| `B`、`I`、`W` | `view.batch_size`、`view.input_width`、`view.output_width` | 请求数、每个请求的输入父节点数、更新后保留的路径数。Prefill 的 `I = 1` |
| `R`、`K` | `view.num_execution_rows`、`view.candidate_top_k` | 有效执行行数 `R = B × I`。每个父节点选至多 `K` 个候选。图执行的填充行留在适配器内部 |
| `token_ids`、`logprobs`、`valid_mask` | `SelectionResult` | 三个张量形状均为 `[R, K]`，依次为 int32 全局 token ID、FP32 模型对数概率和布尔有效掩码 |
| `valid_counts` | `SelectionResult`，可选 | 每个执行行的有效候选数。无效填充不能参与竞争 |
| 候选 `[r, j]` 的父节点 | `view.row_owner(r)` | 返回请求索引和请求内的局部父索引。`j` 是该父节点下的候选列 |
| `D`、`N` | 约束表深度和 `output_options.num_return_sequences` | 固定路径长度和请求返回数。重排先看至多 `W` 条完整路径，再截取 `N` 条 |

[现有执行视图](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/beam/execution_batch.py#L247-L313)负责解析每一步的宽度。即使默认配置下 `K == W`，也要分别读取。目标评分契约按共享投影窗口归一化，用合法后继限制哪些 token 可以入选。[问题 #1252](https://github.com/vllm-project/vllm-gr/issues/1252) 和 [PR #1253](https://github.com/vllm-project/vllm-gr/pull/1253) 单独处理评分偏差。框架测试可以先用固定的输入对数概率，独立验证 Beam 决策。

## 四、请求附加参数如何只传一次

```mermaid
sequenceDiagram
    participant F as 离线入口 / HTTP / gRPC
    participant E as 引擎准入
    participant S as 调度器
    participant W as Worker
    participant D as 设备存储
    F->>E: 有序请求与每条请求可选的参数
    E->>E: 校验版本、类型、大小、数量和规则兼容性
    E->>S: BeamBatchRequest，每个输入对应一个 item
    S->>W: Prefill 携带 session_init 和有序请求 ID
    W->>D: 按当前会话及其代次准备一次参数
    W->>W: 原生 Prefill 结束后恢复逻辑请求顺序
    loop 后续每个 Decode
        S->>W: 阶段元数据和前序设备状态引用
        W->>D: 通过执行视图定位各请求的参数
    end
    W->>D: 最后一个消费者结束且在途操作排空后释放
```

### 4.1 统一入口和拆批顺序

每个逻辑输入可以附带一条有版本、类型明确、大小受限的参数记录。下例只展示携带扩展参数的分支。`BeamBatchItemV3` 用于说明拟议的新传输协议，具体字段需要在 T1 中落定。

```python
# 在现有 beam_search 调用上增加可选参数。
llm.beam_search(prompts, params, trie_ids=trie_ids,
                prompt_options=[options_for_a, None])

def normalize_prompt_options(
    records, *, prompt_count: int, schema
) -> tuple[PromptOptions | None, ...]: ...

# 只规范化一次，然后将同一输入的数据一起拆批。
opts = normalize_prompt_options(prompt_options, prompt_count=len(prompts),
                                schema=schema)
aligned = list(zip(requests, trie_ids, opts, strict=True))
for chunk in split_batch(aligned):
    items = tuple(
        BeamBatchItemV3(item_index=i, request=req, trie_id=trie_id,
                        prompt_options=opt)
        for i, (req, trie_id, opt) in enumerate(chunk)
    )
    submit_extended_batch(items)
```

离线与 HTTP 复用[批次成员构造逻辑](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/entrypoints/beam_search/input_processor.py#L300-L319)。需要同步调整 [HTTP 批处理适配器](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/entrypoints/openai/completion_batch_patch.py#L172-L186)和 [gRPC 批次成员构造逻辑](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/entrypoints/grpc/serving.py#L178-L204)。gRPC 在 [`GenerateRequest`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/entrypoints/grpc/proto/vllm_engine.proto#L174-L185) 上使用新的字段编号，为每个输入增加一个可选字段。

拆批前检查参数数量、类型、版本、大小及其与已绑定规则的兼容性。拆批后每个小批次的 `item_index` 从零开始，原始请求 ID、Trie ID 和参数仍跟随同一个输入。

### 4.2 传输协议的兼容方向

[`BeamBatchItem`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/beam/batch_contracts.py#L100-L110) 使用 msgspec 的位置数组编码。给结构末尾增加默认字段后，新编码器即使写入 `None`，旧的严格解码器也可能因为数组变长而拒绝。仓库已有[同类字段的兼容性说明](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/beam/batch_contracts.py#L142-L157)。

| 场景 | 处理方式 |
| --- | --- |
| 调用方没有传扩展参数 | 保留原 v2 数组形状和默认行为 |
| 携带参数，所有参与进程都支持新版本 | 在解码批次成员之前，选择带版本的入口或已协商的外层格式，再按相同版本传递和消费 |
| 旧端不支持，或无法确认版本 | 拒绝该扩展调用并报告版本不兼容，避免字段被静默丢弃 |

### 4.3 Worker 保存，调度器按身份路由

参数只在 Prefill 的 `session_init.items` 中发送一次。保持 [`SESSION_FIELDS` 和 `STAGE_FIELDS` 的划分](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/beam/dispatch.py#L214-L243)，后续 Decode 只传阶段元数据和状态引用。

Worker 用会话 ID 和 `owner_generation` 区分同名会话的不同代次，再按逻辑请求定位参数。Decode 使用 `row_owner` 或 `expand_per_request` 将请求映射到当前物理行。改变宽度不会改变参数归属。调度器无需解释模型自己的字段，用户 KV 引用也保留原有生命周期。

## 五、一次调度只更新一次状态

### 5.1 正常执行顺序

下图描述前向和采样分开执行、且当前阶段需要产生候选的情况。原生普通生成、已拒绝的请求、不产生输出的阶段和资源回收仍走原来的路由。

```mermaid
sequenceDiagram
    participant S as 调度器
    participant R as 设备 Runner
    participant M as GRModelState
    participant A as 本次调度的适配器
    participant O as 异步输出
    S->>R: GRStageMetadata、代次、前序状态引用
    R->>R: 校验所有者、阶段和待执行记录
    R->>R: 执行原生前向，准备有序输入行
    R->>M: sample_step(ctx)
    M->>A: ctx.select(before_top_k=...)
    A-->>M: 设备缓冲区上的 SelectionResult
    M-->>R: BeamDecision，含动作、候选和可选的重排函数
    R->>R: 校验决策并取得唯一执行权
    alt Prefill
        R->>A: initialize(candidates)
    else Decode
        R->>A: advance(candidates)
    end
    alt 末步
        opt 要求自定义最终顺序
            A->>M: score_candidates(completed, options, out=keys)
            M-->>A: 排序键写入执行流对应的缓冲区
            A->>A: 对有效路径排序，再截取 N 条
        end
        A->>O: 打包最终结果与完成记录
    else 中间 Decode
        A->>A: 在本次更新内完成所需的后缀 KV 重排
        A->>O: 记录阶段完成
    else 非末步 Prefill
        A->>O: 记录初始化完成
    end
    O-->>S: 本次调度返回一份 GRWorkerResult
```

### 5.2 Runner 侧的公共函数

下面的函数放在现有的待采样输出处理路径内。`adapter` 只服务这次调度，`pending` 是 Runner 已有的执行记录，`local` 是后端更新后的私有结果。模型拿不到这三个对象。

```python
def sample_table_stage(state: GRModelState, adapter, pending):
    # 仅用于仍有效、需要产出结果且前向与采样分开执行的调度。
    ctx = adapter.make_context(pending)
    m = ctx.metadata
    decision = state.sample_step(ctx)
    validate_decision(ctx, decision, pending.binding)
    pending.claim_once()  # 再次核对所有者、前序状态和取消标记。

    if decision.action is Action.INITIALIZE:
        local = adapter.initialize(decision.candidates)
    else:
        local = adapter.advance(decision.candidates)

    if m.is_last_stage and decision.rerank is not None:
        paths, keys = adapter.completed_for_ranking(local)
        decision.rerank(paths, ctx.options, out=keys)
        adapter.apply_terminal_order(local, paths.valid_mask, keys)

    return adapter.enqueue_result(local, pending)
```

| 拟议操作 | 实现必须保证的行为 |
| --- | --- |
| `make_context(pending) -> SamplingContext` | 核对[调度元数据](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/beam/dispatch.py#L143-L185)及当前表版本，确保生产者写入先于消费者读取。CUDA 的无检查内核启动前仍需验证缓冲区形状和布局 |
| `validate_decision(ctx, decision, binding) -> None` | 校验阶段与动作、末步排序能力、行数、K、类型、设备、布局和可写存储范围。张量值通过设备掩码或已有错误通道检查，避免新增主机同步 |
| `claim_once() -> None` | 依据会话 ID、所有者代次、调度 ID、阶段索引和前序状态取得一次执行权，阻止重复消费和同一逻辑阶段的二次推进 |
| `initialize(rows)` / `advance(rows)` | 由后端独占写入 Beam 历史、计数和后继 KV。若融合内核已完成重排，不得再做一次。Prefill 和末步 Decode 都跳过后继 KV 重排 |
| `completed_for_ranking(local)` | 按默认参考顺序提供完整路径、原始累计对数概率、有效掩码和 `[B, W]` 的 FP32 排序工作区。仅在启用重排时展开路径 |
| `apply_terminal_order(local, valid_mask, keys)` | 排除无效行，对有效路径中的非有限排序键按错误处理。每个请求内稳定降序排序，以同一置换重排 token、父历史、原始分数和有效位 |
| `enqueue_result(local, pending)` | 保留存储直到设备操作完成，沿用原异步包装并发布身份匹配的 [`GRWorkerResult`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/beam/dispatch.py#L188-L211)。中间 token 和父索引留在设备，最后一个消费者结束后释放资源 |

### 5.3 如何防止重入、重复推进和错误重试

进入公共函数前，Runner 先占用待执行记录，防止另一个回调同时使用选择器的临时缓冲区。模型返回决策后再次核对所有权和取消状态，`claim_once` 成功后才允许后端修改 Beam。

对于第 `s` 阶段的 Decode，输入指向 `GRDeviceStateRef(session_id, s - 1)`，输出指向第 `s` 阶段。`owner_generation` 在外层元数据中校验。即使前一阶段的主机回执尚未返回，后继仍可通过同一设备流或事件等待前序写入，无需强制主机同步。

```mermaid
stateDiagram-v2
    state "等待处理" as Pending
    state "选择候选" as Selecting
    state "应用决策" as Applying
    state "已提交到设备" as Submitted
    state "已发布成功回执" as Published
    state "会话失效" as Invalidated
    state "排空在途操作" as Draining
    [*] --> Pending
    Pending --> Selecting : 有效且需要产出候选
    Pending --> Draining : 取消或拒绝
    Selecting --> Draining : 校验失败或取消
    Selecting --> Applying : 取得唯一执行权
    Applying --> Submitted : 内核和事件已入队
    Submitted --> Published : 完成检查通过
    Applying --> Invalidated : 可能已写入或末步重排失败
    Submitted --> Invalidated : 异步错误或取消
    Invalidated --> Draining : 阻止成功发布并回收
    Draining --> [*] : 清理完成
    Published --> [*] : 一份回执
```

主机取得执行权后，设备仍可能执行失败。公共函数外层保留现有的异常和取消处理逻辑。

- **取得执行权前失败。** 丢弃本次临时结果，等待已经提交的设备操作结束，再复用工作区。Beam 历史和后缀 KV 保持原样。
- **可能已经写入后失败。** 将受影响的会话标为失效，排空依赖它的操作，走已有的失败或拒绝路径。即使错误出在末步重排，也不能对同一份状态重试或返回部分结果。
- **旧回调迟到。** 检查代次和调度身份。旧回调不得释放新会话已复用的槽位。

## 六、用两个请求验证重复父节点和末步重排

假设 A、B 两个请求各生成三个 token，`D = 3`。每个父节点取 `K = 3` 个候选，每个请求保留 `W = 2` 条路径，最终只返回 `N = 1` 条。

| 阶段 | 输入 | 结果 | KV 处理 |
| --- | --- | --- | --- |
| Prefill，`s = 0` | A、B 各一行 | 都保留 token 5 和 8，累计对数概率分别为 −0.20 和 −2.00 | 初始化历史 |
| 第一次 Decode，`s = 1` | 4 行，每行 3 个候选 | 两个请求都从自己的父节点 0 选出两条路径。`[5, 10]` 得 −0.95，`[5, 11]` 得 −1.05 | 从物理行 `[0, 0, 2, 2]` 继承 KV，子路径后续独立写入 |
| 第二次 Decode，`s = 2` | 两条路径都追加 token 12，增量为 −0.05 | X 和 Y 得 −1.00、−1.10。仅请求 A 给 Y 的排序键加 0.20 | 末步没有后继，无需重排 KV |

两个请求选中的局部父索引都是 `[0, 0]`。物理行按请求排列时，B 的父节点 0 在第 2 行。若把局部索引直接当作整批行号，B 就会错误读取 A 的 KV。

```text
输入行      请求 / 父节点       输出行与继承的路径
  0            A / 0          ┬─ 0  A / X   [5, 10]
                              └─ 1  A / Y   [5, 11]
  1            A / 1             淘汰
  2            B / 0          ┬─ 2  B / X   [5, 10]
                              └─ 3  B / Y   [5, 11]
  3            B / 1             淘汰
```

### 6.1 用标准 Python 检查决策

下面的代码可独立运行，无需安装 vLLM 或设备 SDK。把所有分数放大 100 倍并用整数计算，避免示例中的浮点舍入误差。它检查父行映射、请求隔离和输出顺序。实际算子仍需对照[仓库中的 CPU 参考实现](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/beam/cpu_reference.py#L310-L389)。

```python
def check_batch(requests):
    # (父路径 token, 累计对数概率, 三个候选 token 及各自的增量)
    parents = [(5, -20, [(10, -75), (11, -85), (13, -300)]),
               (8, -200, [(14, -50), (15, -150), (16, -250)])]
    sources, result = [], {}
    for b, request_id in enumerate(requests):
        choices = [(base + inc, p, (prefix, token))
                   for p, (prefix, base, row) in enumerate(parents)
                   for token, inc in row]
        # 同分时稳定排序，先按局部父索引，再按候选列。
        kept = sorted(choices, key=lambda c: -c[0])[:2]
        sources.extend(b * len(parents) + p for _, p, _ in kept)
        # 本例末步每条父路径只有一个有效后继。
        paths = [(path + (12,), score - 5) for score, _, path in kept]
        assert [score for _, score in paths] == [-100, -110]

        def rank(item):
            path, model_score = item
            bonus = 20 if request_id == "A" and path == (5, 11, 12) else 0
            return model_score + bonus

        result[request_id] = sorted(paths, key=rank, reverse=True)
    assert sources == [0, 0, 2, 2]
    assert result["A"] == [((5, 11, 12), -110), ((5, 10, 12), -100)]
    assert result["B"] == [((5, 10, 12), -100), ((5, 11, 12), -110)]
    return result

assert check_batch(["A", "B"]) == check_batch(["B", "A"])
```

### 6.2 怎样判断结果正确

| 请求 | X 的排序键 | Y 的排序键 | 返回的完整路径 | 应返回的累计 logprob |
| --- | --- | --- | --- | --- |
| A | −1.00 | −0.90 | Y，`[5, 11, 12]` | **−1.10** |
| B | −1.00 | −1.10 | X，`[5, 10, 12]` | **−1.00** |

A 的 −0.90 只用来排序。若返回 −0.90，说明业务加分污染了模型概率。若两个请求都返回 X，优先检查是否在重排之前已经截断到一条，或者输出端又按原始概率排了一次。

把 `N` 改成 2 时，A 应返回 Y、X，B 应返回 X、Y。还要核对两条路径的父节点历史、有效位和累计分数是否与路径一起移动。交换 A、B 的输入顺序后，结果仍应跟随请求 ID。

## 七、CUDA 和原生 Ascend 的具体改造位置

| 改造位置 | T2 · CUDA V2 | T3 · 原生 Ascend |
| --- | --- | --- |
| 模型加载 | [V2 加载包装函数](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/v2/model_runner.py#L29-L48)准备好模型、投影头和算子后，再绑定推荐规则 | 在[创建 `AscendBeamExecution`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/npu/model_runner.py#L203-L219)时，结合本地投影和约束表后端绑定规则 |
| 调用公共采样入口 | 在 [`GPUBeamStageRunner.sample`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py#L937-L984) 中保留待执行记录、取消检查、槽位和形状检查。继续[恢复 Prefill 行顺序并更新已计算 token 数](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/v2/gpu_beam_stage_runner_v2.py#L230-L281) | 在 [`_sample_stage`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/npu/beam_runner.py#L403-L449) 中保留待执行记录的所有权和拒绝路径。兼容的约束表分支进入公共函数 |
| 绑定 `ctx.select` | 保留[流式投影和预分配输出](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py#L984-L1020)。隐藏状态只投影一次，已有 logits 直接消费 | 将前缀、温度和 `view.expand_per_request(trie_ids)` 传给绑定的选择器。紧凑投影的 ID 只映射一次。保留 SID 词表和无约束路径 |
| 应用决策 | 包装[固定和动态宽度更新](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py#L1069-L1075)。固定宽度已在[中间 Decode 重排 KV](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/beam_search_runner.py#L693-L718)。动态实现可将两个逻辑动作映射到现有 `advance` | 保留[标准或 xLLM 推进及后缀 KV 迁移](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/npu/beam_runner.py#L451-L494)。维护分组前缀和、请求内父索引及宽度变化时的缓冲区切换 |
| 截取前 N 条之前 | [固定宽度](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/beam_final_output.py#L287-L355)先从完成池中确定默认的 W 条路径，必要时还原完整历史。将重排后的索引映射回完成池，再打包 N 条。[动态宽度](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/gpu_dynamic_beam.py#L123-L148)在最终收集时保留自定义顺序 | 在 [`_pack_terminal` 调用 `results(min(N, width))`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/npu/beam_runner.py#L496-L515) 前完成重排。分数和父历史沿用同一置换，保留原有类型编码和异步复制 |

### 7.1 两个同名的 BeamDecision

公共层的 `BeamDecision` 是模型返回的**待执行决策**。建议在 Ascend 适配器中用 `GRBeamDecision` 作为导入别名。

原生 Ascend 已经有 [`ops.xllm_beam.BeamDecision`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/npu/ops/xllm_beam.py#L20-L23)。它保存**执行后的结果**，包括更新后的状态、父索引和可选的分组前缀和。保留这个后端私有类型，避免把执行结果当作待执行决策再次提交。

### 7.2 融合路径需要单独验证

第六节的 `K = 3、W = 2、N = 1` 不满足[当前 xLLM 融合条件](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/npu/ops/xllm_beam.py#L30-L64)。这个例子适合验证逻辑语义。设备端应在支持该组合的标准路径上验证，再为 xLLM 选择满足其宽度、候选数和返回数限制的形状。

如果某个融合实现已提前丢弃了重排所需的路径，只能选择语义等价且受支持的实现，或在执行前拒绝该组合。保留提前停止模式的默认行为。在相应路径能完整支持重排之前，不允许启用不兼容的末步排序函数。

## 八、为整步图和请求模式切换保留的边界

### 8.1 T4 · 整步 Decode Graph

同一个 Runner 连续处理相同形状的请求，本次可能只回放了前向，也可能整步都已执行。需要把**每次调度实际完成的工作**记录在待处理结果中。单靠模型支持图执行的标记无法判断本次是否还要采样。

| 本次实际执行内容 | 外层还需调用 `sample_step` 吗 | Beam 更新次数 | 成功回执数 |
| --- | --- | --- | --- |
| 仅前向，Eager 或图回放 | 需要 | 1 | 1 |
| 整步 Eager | 已在整步内部执行 | 1 | 1 |
| 整步图回放 | 采样和更新对应的设备操作已经回放 | 1 | 1 |

T1 先明确哪些操作能捕图，T4 再实现完整的 `decode_step`。模型声明 `graph_candidate` 后，后端还要验证是否具备静态形状、稳定缓冲区和兼容算子。回放过程中不能依赖 Python 读取设备值再决定下一步。

- **图内。** 捕获前向、投影、候选选择、状态推进、必要的后缀 KV 更新和后继输入准备。若启用了末步重排，也必须满足图执行条件。
- **图外。** 保留主机侧的执行权检查、完成事件管理、回执发布和资源释放。
- **回放前。** 检查绑定、表版本、末步标志、输入和输出宽度、候选数、投影布局和设备缓冲区。Ascend 还要核对后缀 KV 缓冲区身份。替换约束表时，先阻止旧绑定用于新请求，再等旧使用者排空后释放捕图资源。
- **回退。** 只有尚未进入可能修改状态的路径，且配置允许时，才能切回前向和采样分开执行的路径。强制整步图的请求应在能力检查阶段明确失败。

### 8.2 T5 · 同一请求内从普通生成切换到 Beam

T5 需要单独设计调度策略。普通生成继续走原生路径，只有模式切换完成后的首个 Beam 阶段才进入本文接口。

1. 在初始化阶段通过检查点的分词器把切换条件解析为明确的 token 规则。调度器只判断已经接受的 token，拒绝的草稿 token 不得触发切换。
2. 边界 token 被确认后，停止发出该请求的普通生成工作，排空或核对在途任务。保留同一个请求 ID、KV 块引用和已计算进度。
3. 记录 Beam 的有效前缀长度，按未计算的后缀启动阶段 0。不能回到前端拼接或重新提交提示词。
4. 分开管理普通生成和 Beam 的预算，明确不同请求到达边界的时间不一致时如何组批、最多等待多久，以及如何独立取消、返回和释放。

例如，一个 100 token 的提示已生成两个 token，第二个是边界标记。如果前 101 个位置已有 KV，Beam 初始化时只计算第 102 个 token，位置索引为 101。由它的 logits 选择第一个 SID token。首次 Beam Decode 从位置 102 开始。

原生 Ascend 的普通生成能力、跨请求组批和性能目标留给 T5 的独立设计。T1 至 T3 继续遵循现有约束表深度和单活跃会话限制，一个会话仍可包含多个请求。

## 九、五项任务与验收标准

T1 定义接口和公共测试。T2、T3 在接口确定后可以并行开发。T4、T5 各自推进，均不阻塞核心框架验收。

| 任务 | 交付内容 | 最小验收 |
| --- | --- | --- |
| T1 · 公共框架 | 默认 `GRModelState`、选择器、视图、决策、请求附加参数、文档和测试 | 不安装设备 SDK 也能导入。两个 CPU 测试替身绑定同一模型类。隐藏状态路径投影一次，已有 logits 的路径不再投影 |
| T2 · CUDA V2 | 让现有 Runner 调用公共采样函数 | 覆盖固定和动态宽度、流式投影、前缀缓存命中、多个 Trie、模型重载、表替换和最终打包 |
| T3 · 原生 Ascend | 同一模型类适配完整与紧凑投影、标准与 xLLM 更新 | 覆盖相同局部父索引、重复父节点、宽度变化、后缀 KV 缓冲区归属和异步输出释放 |
| T4 · 整步图 | CUDA Graph 和 ACL Graph 支持整步 Decode | 按“仅前向、整步、仅前向”连续运行三个同形状调度。应有三次更新、三份回执和两次外层 `sample_step` 调用 |
| T5 · 请求内切换 | 独立设计并实现普通生成到 Beam 的调度、批处理和 KV 交接 | 验证一次准入、同一请求 ID、一次 Beam 初始化、无前缀重算和前端重提。验证拒绝草稿、独立取消与槽位复用 |

### 9.1 公共接口的反例

- 组合不兼容的原生投影和采样器，或在不支持提前过滤的后端启用该规则，应在执行前得到明确错误。默认规则仍可用。
- 离线、HTTP、gRPC 输入各带两条不同的参数记录。覆盖缺省参数、未知版本、混合版本、拆批、换序和槽位复用。
- 分别在取得执行权前和设备可能已写入后注入异常。确认没有重复更新、成功回执误发或旧回调释放新槽位。

### 9.2 两个后端的共同验收

1. **行为保持。** 在相同提交基线、配置、形状和精度下，对照各后端改造前的默认行为。默认路径无需分配末步重排工作区。
2. **跨后端语义。** 对双方都支持的组合，使用同一份输入和期望结果。让第六节的算例通过真实输出打包路径，核对 ID、掩码、有效数、父历史、KV 继承、原始分数和返回顺序。精度容差单独记录。
3. **边界条件。** 补充同分、空候选、有效数不足、非有限排序键、动态宽度、支持的 FP16 和 BF16 组合、取消、重载和换表。分别列出未支持或未运行的情况。
4. **性能门槛。** 在相同设备和执行模式上重复测量基线，记录版本、命令、波动范围和峰值显存。确认没有新增主机等待、重复投影或在流式路径上分配完整 logits。超过约定时延或内存预算的可复现退化应阻止默认启用。

*本文由 OpenAI Codex 协助整理和核对。使用 Python 3.12 检查了 12 段代码的语法，运行了第六节的独立算例，并用测试替身检查了调用顺序和拆批后的参数归属。设备算子、图回放和跨进程协议仍需在实现后分别验证。*
