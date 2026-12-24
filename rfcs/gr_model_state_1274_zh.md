# vLLM-GR 跨硬件推荐推理设计 · GRModelState、Beam 生成与候选打分

本文是 [RFC #1274](https://github.com/vllm-project/vllm-gr/issues/1274#4-proposed-grmodelstate-architecture) 和[详细实施方案](https://github.com/vllm-project/vllm-gr/issues/1274#issuecomment-8018212654)的中文版本，结合了[架构评审](https://github.com/vllm-project/vllm-gr/issues/1274#issuecomment-7987972463)和[补充讨论](https://github.com/vllm-project/vllm-gr/issues/1274#issuecomment-7988121447)。原有 Beam 路径引用 `aaadfe6c`，阶段与算子引用 `4347073e`，在审接入代码标注各自 PR 的版本。

**先看调用方想拿到什么结果。** 引擎创建调度器之前定好任务。每个 Worker 都用同一份 GR 状态类的代码，各建一个实例。模型类负责 `forward`，前向结束后只走下面一条路。

| 想拿到的结果 | 模型开发者写什么 | Runner 接着做什么 |
| --- | --- | --- |
| 像 OneRec 一样生成路径 | 用默认搜索，或只写**一个** `BeamSampler.__call__`，为每个父节点选出最多 K 个 token | 每个请求保留最多 W 条路径，更新一次历史，按需准备下一步 KV。末步可重排完整路径，再返回 N 条 |
| 像 Dense HSTU 一样给商品打分 | `prepare_inputs` 补充输入，`process_output` 收齐每个候选的分数 | 按输入顺序返回全部分数，一次结束。不采样，也不更新 Beam |

**GPU 和原生 Ascend 今天对外行为完全一样吗？** 不完全一样。部分请求和返回格式已经共用，投影范围、约束表路由、同分顺序和支持的形状仍需逐路径核对。第三节列出本版拟开放的 **6 个候选计算函数、1 个组合入口、1 个决策函数、2 个打分辅助函数**。后端可以融合计算。

看模型怎么接入，读第一、二节。看每个函数的输入、输出、底层实现和两端差异，读第三节。请求传输与阶段判断在第四、五节，验证和改造分工在第六至九节。

## 一、公共层和硬件后端怎样分工

```mermaid
flowchart TD
    S["调度器 · 请求身份和进度"] --> R["Worker · 原生输入 + state.prepare_inputs"]
    R --> F["模型类的 forward"]
    F -->|Beam · 按父节点取行| X["一个 Sampler · 每个父节点选 K 个候选"]
    X --> D["BeamDecision · 动作和候选"]
    D --> U["Runner 提交一次 · 每个请求保留 W 条路径"]
    U -->|还要生成| S
    U -->|末步| T["按需重排，再返回 N 条路径"]
    F -->|Ranking · 保留全部候选行| Y["state.process_output"]
    Y --> Z["返回所有候选分数，新增 token 为零"]
```

**两个平台共享什么？** 模型包提供一份 Python 类定义，每个 Worker 各自创建实例。CUDA 保留原生 vLLM `ModelState`，Ascend 保留本地 Runner 状态。两边都可以绑定相同的模型接口，无需相互继承。任务类型在构造调度器前就确定，稍后加载模型时才绑定具体实现。

<details>
<summary>代码位置、平台支持范围和依赖方向</summary>

[CUDA V2 对待采样的 GR 调度有独立路由](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/runner.py#L119-L132)。只给 vLLM 安装 `custom_sampler()` 无法覆盖这条路径。原生 Ascend 也有独立的执行和采样入口。两个 Runner 通过适配器调用同一套 GR 扩展接口。

### 代码放在哪里

下表中的路径均相对于 `vllm_gr/`。

| 位置 | 当前职责或拟新增内容 | 改造边界 |
| --- | --- | --- |
| `models/gr_model_state.py`，拟新增 | 请求生命周期、额外输入和结果处理 | 只保存按身份隔离的请求数据，不持有当前会话指针 |
| `ops/` 和 `v1/beam/sampling.py`，拟扩展 | 公共函数、选择器、只读视图和单步决策 | 复用已有契约，候选打分类型独立于 Beam |
| [`models/__init__.py`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/models/__init__.py#L10-L50) 和 [`platforms/interface.py`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/interface.py#L43-L46) | 模型特性和硬件实现选择 | 保留 `ModelFeatures`、投影检查和已有算子工厂 |
| [`v1/worker/runner.py`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/runner.py#L119-L132) | 执行和采样路由 | 保留原生路径，分别处理 Beam 决策和 Ranking 结果 |
| [CUDA V2](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/v2/model_runner.py#L29-L77) 和 [原生 Ascend](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/npu/model_runner.py#L383-L399) | 本地模型加载、设备执行、资源释放 | 加载时绑定规则，在原有采样位置调用公共函数，分别管理工作区、KV 和异步输出 |

模型接口依赖公共类型与函数，硬件适配器依赖这些公共定义。公共模块不导入 GPU Runner、torch-npu 或具体图执行实现。

### 支持范围

本规划覆盖 CUDA V2 和原生 Ascend。假设某条模型规则需要在 Top-K 前执行一个新谓词，目前只有 CUDA 实现了该能力，那么该规则可以先在 CUDA 运行。原生 Ascend 在执行前明确报告缺失的能力，其他使用默认规则的请求仍可正常运行。

模型专属的设备算子可由接入方提供，也可以由相应后端的维护者协助实现。框架只验证各后端已声明支持的组合。其他硬件的迁移、具体模型接入和业务精度评测都不属于这五项任务。

</details>

### 以 MiniOneRec 为例，接入新模型要改哪些代码

MiniOneRec 基于 Qwen2。[#1266](https://github.com/vllm-project/vllm-gr/pull/1266) 复用了已有 Beam 搜索。下面是两个在审 PR 的简化代码。

**第一步，声明模型特性。** [#1267](https://github.com/vllm-project/vllm-gr/pull/1267/files)（`b8708b2a`）给 Qwen2 配置 `preserve_bf16_rounding`，让 `cuda_family.py` 为编译模式下的 BF16 约束表搜索应用精度默认值。新增的 `qk_norm` 开关用于无约束模式，防止 Qwen2 误用 Qwen3 的 Q/K 归一化编译设置。

**第二步，修改后端的模型检查。** [#1287](https://github.com/vllm-project/vllm-gr/pull/1287/files)（`6d9263ce`）在原生 Ascend Runner 中放行未量化的 `Qwen2ForCausalLM`。MiniOneRec 配置没有 `head_dim`，所以计算 KV 布局、后缀显存和预热形状时改用 `model.get_head_size()`。

```python
# vllm_gr/models/__init__.py · #1267
class ModelFeatures(NamedTuple):
    preserve_bf16_rounding: bool = False
    fused_qkv: bool = False
    unquantized_moe: bool = False
    qk_norm: bool = False

_FEATURES = {
    "qwen2": ModelFeatures(preserve_bf16_rounding=True),
    "qwen3": ModelFeatures(preserve_bf16_rounding=True, fused_qkv=True, qk_norm=True),
    "qwen3_moe": ModelFeatures(fused_qkv=True, unquantized_moe=True),
}

# vllm_gr/platforms/npu/model_runner.py · #1287
# AscendModelRunner._validate_model()
model_type = config.hf_config.model_type
qwen2 = model_type == "qwen2" and config.architecture == "Qwen2ForCausalLM"
if config.quantization is not None or (
    not qwen2 and model_type not in ("qwen3", "qwen3_moe")
):
    raise NotImplementedError(...)
```

**如果还要改推荐流程呢？** 假设某个模型要求只在末步先过滤再取 Top-K。沿用当前架构，[CUDA](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py#L984-L1020) 和[原生 Ascend](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/npu/beam_runner.py#L417-L432) 的采样入口各要判断一次。下面是示意代码，`final_filter` 和算子名仅作示例，两份 PR 都没有加入这条规则。

```python
# CUDA · GPUBeamStageRunner.sample()
if m.is_last_stage and self.final_filter is not None:
    candidates = cuda_filter_then_topk(..., self.final_filter)
else:
    candidates = cuda_topk(...)

# Ascend · AscendBeamExecution._sample_stage()
if metadata.is_last_stage and self.final_filter is not None:
    candidates = ascend_filter_then_topk(..., self.final_filter)
else:
    candidates = ascend_topk(...)
```

重复的是“哪一步启用过滤”。第二节把这个判断放进模型的 `BeamSampler.__call__()`，两个后端各自实现过滤和 Top-K。模型精度、准入和 KV 布局仍由原来的模块负责。

### 以 HSTU 为例，打分模型需要什么

**HSTU 接入时有什么不同？** [HSTU](https://arxiv.org/abs/2402.17152) 对用户交互序列建模。这组在审 PR 做的是 Dense Ranking，给定商品，一次完整 Prefill 就能给每个候选打分。OneRec 则需要生成一条路径。给定商品的分数与对 Beam 已完成路径做末步重排的排序键也有不同的含义。

以用户 42 为例，前面有两对商品和行为，后面有三个候选。行为 ID 加了词表偏移，PR 通过 `uid=[42]` 和 `candidate_num=[3]` 标明归属和候选数。

```text
原始输入         [1, a1, 2, a2, 70, 80, 70]     2H + C = 7
注意力位置       [用户, (1,a1), (2,a2), 70, 80, 70]   1 + H + C = 6
模型输出         [0, 0, 0, 0, .2, .9, .2]       示意，将 [7, 1] 展平
候选范围         原始输入的 [4, 7)
返回             ID [70, 80, 70]    分数 [.2, .9, .2]    新 token []
```

[特征编码与前向](https://github.com/vllm-project/vllm-gr/blob/f2dddd7bcc1ccca516591d6b87c5e8d91c471f9f/vllm_gr/models/model/hstu.py#L459-L526) 折叠历史、添加上下文、计算 HSTU 层，最后把每个候选的 [Sigmoid 分数](https://github.com/vllm-project/vllm-gr/blob/f2dddd7bcc1ccca516591d6b87c5e8d91c471f9f/vllm_gr/models/model/hstu.py#L263-L272) 写回原始位置。如果沿用普通生成只取最后一行的逻辑，就会丢掉三个分数中的两个。返回时保留原序和重复 ID，后续由[离线调用方](https://github.com/vllm-project/vllm-gr/blob/b155d3f116d57c4c7438619f36cb29de64b4340a/examples/offline_inference/ranking/offline_ranking.py#L476-L496)按需排序。

| 在审实现 | 代码中已经做了什么 |
| --- | --- |
| [#1143](https://github.com/vllm-project/vllm-gr/pull/1143) 和 [#1144](https://github.com/vllm-project/vllm-gr/pull/1144) | 共用折叠后的注意力元数据和候选数。CUDA 调用 FBGEMM。模型负责特征编码、UVQK、逐点聚合注意力和预测头。 |
| [#1146](https://github.com/vllm-project/vllm-gr/pull/1146) | [关闭分块 Prefill 和前缀缓存](https://github.com/vllm-project/vllm-gr/blob/4d5430754f32a691cd648253e732cacb01bdef92/vllm_gr/engine/arg_utils.py#L80-L98)。[CUDA 准备 RankingBatch](https://github.com/vllm-project/vllm-gr/blob/4d5430754f32a691cd648253e732cacb01bdef92/vllm_gr/v1/worker/ranking_v2.py#L50-L121)，[在 sample_tokens 直接返回](https://github.com/vllm-project/vllm-gr/blob/4d5430754f32a691cd648253e732cacb01bdef92/vllm_gr/v1/worker/cuda/v2/ranking.py#L81-L92)。 |
| [#1148](https://github.com/vllm-project/vllm-gr/pull/1148) | [原生 Ascend 保留所有候选行](https://github.com/vllm-project/vllm-gr/blob/a661bc14f2cce0c7ea593623f41be0d2b13dea8b/vllm_gr/platforms/npu/model_runner.py#L661-L674)，调用 [ops-rec HSTU v2](https://github.com/vllm-project/vllm-gr/blob/a661bc14f2cce0c7ea593623f41be0d2b13dea8b/vllm_gr/v1/attention/backends/ascend/hstu_attn.py#L56-L80)，[复用公共结果处理](https://github.com/vllm-project/vllm-gr/blob/a661bc14f2cce0c7ea593623f41be0d2b13dea8b/vllm_gr/platforms/npu/model_runner.py#L417-L450)。[当前配置](https://github.com/vllm-project/vllm-gr/blob/a661bc14f2cce0c7ea593623f41be0d2b13dea8b/vllm_gr/platforms/npu/gr_platform.py#L99-L111)要求 TP=1。 |
| [#1147](https://github.com/vllm-project/vllm-gr/pull/1147) 和 [#1152](https://github.com/vllm-project/vllm-gr/pull/1152) | [离线调用参数](https://github.com/vllm-project/vllm-gr/blob/b155d3f116d57c4c7438619f36cb29de64b4340a/examples/offline_inference/ranking/offline_ranking.py#L419-L435)、权重转换和[输入格式](https://github.com/vllm-project/vllm-gr/blob/8d75868d78b1baf2ed6e9f9faa801ab60fcfc474/examples/offline_inference/ranking/README.md#L39-L67)。做精度评估前要将转换脚本生成的查找表换成训练后的权重。 |

上表引用的是不同在审提交，用于说明框架需求。HSTU 模型、权重转换、专用算子和精度评估仍由各自的接入方负责。两端初版 HSTU Attention 均未声明支持捕图。

## 二、一个 State 文件，两种接入方式

可以先看[单文件 CPU 示例](gr_model_state.py)，从 `GRModelState` 往下读。使用默认 Beam 的兼容模型无须新建类。自定义时，模型类可以提供 `get_gr_model_state_cls()` 返回 GR 状态类。vLLM 自己的 `get_model_state_cls()` 仍然独立解析。每个 Worker 在本地实例上调用以下方法。

```python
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
```

| 方法 | 谁在什么时候调用，做什么 |
| --- | --- |
| `add_request(key, options)` | 请求进入 Worker 时调用一次。key 区分请求和代次，只保存已经校验的模型数据。 |
| `remove_request(key)` | 完成、取消、准入失败或关闭时，等消费者结束后清理对应代次。允许重复清理。 |
| `prepare_inputs(ctx)` | 每次真实前向前调用，补充模型需要的关键字参数，默认返回空字典。 |
| `custom_sampler(default)` | Beam 加载时调用一次，返回默认或自定义的 GR 采样器。与 vLLM 原生采样器及拒绝采样器的绑定独立。 |
| `process_output(ctx, model_output)` | 仅用于候选打分。消费完整输出，返回有明确结构的终态结果。缺少实现时在加载阶段拒绝。 |

**想改 Beam 流程，只写一个采样函数。** 模型在 `__call__` 中组织计算顺序。`rank_paths` 是一个可选的普通函数，用来给已完成的路径打排序分。公共辅助函数 `beam_decision` 根据 Prefill 或 Decode 选择初始化或推进，并且只在末步附上这个函数。

```python
class BeamSampler:
    requirements = frozenset()

    def __call__(self, ctx):
        return beam_decision(ctx, constrained_topk(ctx))

class CatalogSampler(BeamSampler):
    requirements = frozenset({"terminal_pre_top_k", "terminal_rerank"})

    def __call__(self, ctx):
        predicate = ctx.options.filter_spec if ctx.metadata.is_last_stage else None
        rows = constrained_topk(ctx, before_top_k=predicate)
        return beam_decision(ctx, rows, rerank=rank_paths)

class CatalogState(GRModelState):
    def custom_sampler(self, default):
        return CatalogSampler()
```

`CatalogState` 在加载时返回采样器。执行时，`constrained_topk` 在截断候选之前执行可选的过滤。从 [7, 8, 9, 10] 排除 8 再取前三个，得到 [7, 9, 10]。第六节的模拟先验只改变最终顺序。CPU 示例用元组和 Python 数值演示，设备实现将排序键写进预分配的工作区。

**想增加前向参数并返回分数，只重写这两个方法。** 选择 Ranking 任务后，无需构造采样器。

```python
class HSTUState(GRModelState):
    def prepare_inputs(self, ctx):
        return {"ranking_batch": build_ranking_batch(ctx, self.requests)}

    def process_output(self, ctx, model_output):
        return collect_scores(ctx, model_output)
```

`ctx.inputs` 在本次调度中保留准备好的批次，直至消费输出。`collect_scores` 按请求和候选位置配对原始 ID 与分数，保留重复项。Worker 返回一份按请求分段的 `RankingOutput`，调度器对每个仍然有效的请求完成一次，新增 token 数为零。

**怎样把模型和 State 接起来？** 下面的模型类沿用 vLLM 注册机制。原生模型加载后，Worker 解析 GR 类并保存一个任务处理函数。Beam 传入 `ctx`，Ranking 传入 `ctx, model_output`。普通生成跳过此函数。

```python
class MyRanker(ExistingRankingModel):
    @staticmethod
    def get_gr_model_state_cls():
        return HSTUState

def bind_task(task, state):
    if task == "beam":
        return state.custom_sampler(BeamSampler())
    if task == "ranking" and type(state).process_output is not GRModelState.process_output:
        return state.process_output
    raise ValueError("incompatible task and GR state")
```

## 三、模型可以调用的十个函数

**一个采样函数，两种写法。** 顺序不变时直接用 `constrained_topk(ctx, before_top_k=spec)`。想在中间插入自己的逻辑时，再把它展开成第 1～6 个函数。两种写法最后都把候选交给第 8 个函数，不能再跑一遍选择。下面的写法要求后端支持完整投影窗口和末步过滤。

```python
def __call__(self, ctx):
    window = project_once(ctx)
    scaled = apply_temperature(window, ctx.request.temperatures)
    scores = window_log_softmax(scaled)
    legal = apply_constraint(ctx, scores)
    if ctx.metadata.is_last_stage:
        legal = filter_candidates(legal, ctx.options.filter_spec)
    return beam_decision(ctx, topk_candidates(legal, ctx.request.top_k))
```

**先跟一行数据走一遍。** 全局 ID 是 `[7, 8, 9, 10, 11, pad]`。假设温度处理后五个真实 token 的概率是 `[.40, .25, .15, .12, .08]`。为了方便看，表里用概率表示，接口传递的是对数概率。

| 做完哪一步 | 还可以选哪些 ID | 发生了什么 |
| --- | --- | --- |
| 1～3 投影、温度、对数归一化 | 7、8、9、10、11 | 填充列不参与，五个真实 token 的概率和为 1 |
| 4 查约束表 | 7、8、9、10 | 当前前缀后面不能接 11。7 的概率仍是 .40 |
| 5 加模型自己的过滤条件 | 7、9、10 | 在截断前去掉 8 |
| 6 取 K = 3 | 7、9、10 | 返回 `log([.40, .15, .12])` 和三个有效位。如果先取前三名再过滤，就丢了 10 |
| 8 交回决策 | 同样三个候选 | 到这里还没有改父节点和 KV |

每个父节点都这样选。假设一个请求有两个父节点，K = 3，就有最多六个子节点。Runner 给每个子节点加上父路径的累计对数概率，**在一个请求内部**选出 W = 2 条路径。若已到末步且 N = 1，可先看完这两条再重排，最后返回一条。候选打分模型跳过整段搜索。

### 3.1 每个函数收什么、返回什么

B 个请求，每个请求有 I 个输入父节点，有效执行行数 `R = B × I`，Prefill 时 I = 1。V 是窗口存储宽度，H 是隐藏维度。拟将公共函数从 `vllm_gr.ops` 导出，使用上下文绑定的实现或按张量设备分发。窗口随数值一起保存全局 ID 映射和真实列掩码。合法集合还保留候选资格和表内次序。这些是逻辑上的中间结果，融合实现无须每步分配一份张量。

| 编号 | 拟开放的 Python 函数 | 输入和处理逻辑 | 输出 |
| --- | --- | --- | --- |
| 1 | `project_once(ctx)` | 按执行顺序传入隐藏状态 `[R,H]` 和已验证的输出头，或已投影的 logits 及映射。保留模型头的缩放和软截断 | 输出头支持精度的 logits 窗口 `[R,V]`。前者投影一次，后者直接复用 |
| 2 | `apply_temperature(window, temperatures)` | 有限非负 FP32 温度，`[1]` 全局共用或 `[R]` 逐行提供。真实列除以温度一次，0 表示不缩放 | FP32 缩放窗口 `[R,V]` |
| 3 | `window_log_softmax(scaled)` | 每行减去**约定投影窗口中所有真实列**的 logsumexp。当前不能选的 token 也参与 | FP32 模型对数概率 `[R,V]`。下面两次过滤都不重新归一化 |
| 4 | `apply_constraint(ctx, scores)` | 根据 int32 前缀 `[R,3]`、选择步号 0～2、每行的根节点和绑定的约束表，用全局 ID 查合法后继 | 分数、逻辑形状为 `[R,V]` 的资格掩码和表内次序，可稀疏表示 |
| 5 | `filter_candidates(eligible, spec)` | 把当前合法集合与按请求提供的过滤条件取交集。条件作用于全局 ID，未提供时原样返回 | 同一表示，可选项只会减少或不变，分数不变 |
| 6 | `topk_candidates(eligible, k)` | 每个父节点按对数概率降序取最多 K 个。参考实现同分按约束表顺序 | `SelectionResult` 含 int32 全局 ID、FP32 对数概率、布尔有效位，均为 `[R,K]` |
| 7 | `constrained_topk(ctx, *, before_top_k=None)` | 从 `ctx.request` 取参数，组合 1～6。可选条件放在第 5 步，在任何不可逆截断之前执行 | 与 6 相同。语义等价时可流式计算或融合 |
| 8 | `beam_decision(ctx, candidates, *, rerank=None)` | 读取阶段，仅在末步附上模型可选的重排函数 | `BeamDecision(action, candidates, rerank)`。Prefill 请求初始化，Decode 请求推进。自身不写状态 |
| 9 | `build_ranking_batch(ctx, requests)` | 按本批顺序查请求身份，读取原始输入偏移 q、用户 ID 和各请求候选数 C | `RankingBatch` 含 B 个用户 ID、候选数和原始行范围 `[q[i+1]-C_i, q[i+1])` |
| 10 | `collect_scores(ctx, model_output)` | 按 9 的范围从逐位置输出取分数。Dense HSTU 对 L 个原始输入位置给出逻辑形状 `[L,1]` 的结果 | `RankingOutput` 含请求身份、原始候选 ID、FP32 分数，每段长度 `C_i`，保留重复项，新增 token 为零并结束 |

### 3.2 这十个函数今天分别由什么代码实现

下表逐项对应 `4347073e` 中**实际承担这部分工作的代码**。有的步骤在一个大算子内部。第 9、10 项对应单独标出的在审 PR。最后一列按源码判断调用方能看到的行为。

| 函数 | GPU · CUDA V2 现状 | NPU · 原生 Ascend 现状 | 今天对外完全一样吗 |
| --- | --- | --- | --- |
| 1 · `project_once` | [Prefill 恢复行顺序并调用模型头](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/v1/worker/cuda/v2/gpu_beam_stage_runner_v2.py#L260-L274)。[满足条件的输出头](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/v1/worker/cuda/head_projection.py#L37-L74)可[分块做矩阵乘](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/v1/worker/cuda/streaming_constrained_head.py#L48-L130) | [完整输出头](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/model_runner.py#L557-L562)，或[按阶段抽取权重](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/candidates.py#L172-L248)做线性投影、可选软截断、缩放和填充 | 有条件。真实 ID 集合和输出头运算必须一致。若索引窗口只含子集，分母会变。流式路径可能没有完整张量 |
| 2 · `apply_temperature` | [Triton 内部](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/cuda/rec_constrained_topk.py#L322-L342)转 FP32 并除以温度 | [封装层](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/candidates.py#L504-L528)把 BF16 logits 提升到 FP32，温度传给 xLLM | [输入约定相同](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/constraints/backend.py#L110-L130)。两端目前都不单独返回缩放张量。0、逐行温度和舍入需真机核对 |
| 3 · `window_log_softmax` | 在投影窗口上[在线归约或读取分块统计量](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/cuda/rec_constrained_topk.py#L346-L389) | [就绪检查](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/candidates.py#L463-L472)使用[按合法集合计算的参考值](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/constraints/readiness.py#L272-L281) | [#1253](https://github.com/vllm-project/vllm-gr/pull/1253) 正在修复这个 bug。以 3.1 的统一规则为准 |
| 4 · `apply_constraint` | [按根节点和前缀查表](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/cuda/rec_constrained_topk.py#L299-L321)，抽取合法列 | [按根节点分组](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/candidates.py#L589-L613)，转换紧凑前缀，按[原始 CSR 表重建有效位](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/candidates.py#L529-L559) | 合法后继定义一致。需核对根路由、全局 ID 和空前缀。最终 K 列的有效位无法替代第 5 步前的完整资格集合 |
| 5 · `filter_candidates` | [候选选择入口](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py#L984-L1020)没有通用模型谓词 | [表约束算子](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/candidates.py#L517-L528)同样没有这个参数 | 两端都缺通用入口。只有存在等价实现时才可启用，否则提前拒绝 |
| 6 · `topk_candidates` | [最后一次 Top-K](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/cuda/rec_constrained_topk.py#L390-L458)同分按表内偏移排序，返回全局 ID | xLLM 返回 ID 和分数，适配层补有效位，[局部 ID 映回全局一次](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/candidates.py#L543-L559) | 适配后字段能对齐。截断边界同分、无效槽行为还需验证 |
| 7 · `constrained_topk` | 有 [`select_request`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/constraints/cuda_backend.py#L119-L120)。高频路径可流式投影或写入预分配输出 | [`select_request`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/candidates.py#L643-L651)适配主机根 ID。[Runner](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/beam_runner.py#L417-L449)另有 SID 词表和无约束分支 | 表约束已有共用的[请求和结果类型](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/constraints/backend.py#L77-L96)。当前接收已投影 logits，没有通用 `before_top_k` |
| 8 · `beam_decision` | Runner 内选择[固定宽度](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/v1/worker/cuda/beam_search_runner.py#L693-L760)或[动态宽度](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/v1/beam/dynamic_width.py#L347-L396)更新 | [标准路径](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/beam_state.py#L53-L100)或 [xLLM](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/ops/xllm_beam.py#L26-L129)返回已更新状态和父索引 | 暂无共同的更新前返回值。同一动作对应的分组、工作区和 KV 写入可不同 |
| 9 · `build_ranking_batch` | [#1146](https://github.com/vllm-project/vllm-gr/blob/4d5430754f32a691cd648253e732cacb01bdef92/vllm_gr/v1/worker/ranking_v2.py#L50-L121)按合批后的输入计算候选数和原始行范围 | [#1148](https://github.com/vllm-project/vllm-gr/blob/a661bc14f2cce0c7ea593623f41be0d2b13dea8b/vllm_gr/platforms/npu/model_runner.py#L417-L450)在本地 Runner 传递打分参数 | PR 中逻辑字段一致，输入适配和支持配置不同 |
| 10 · `collect_scores` | [#1146](https://github.com/vllm-project/vllm-gr/blob/4d5430754f32a691cd648253e732cacb01bdef92/vllm_gr/v1/worker/cuda/v2/ranking.py#L81-L92)在采样入口交付分数 | [#1148](https://github.com/vllm-project/vllm-gr/blob/a661bc14f2cce0c7ea593623f41be0d2b13dea8b/vllm_gr/platforms/npu/model_runner.py#L661-L674)保留所有行，复用[公共打包逻辑](https://github.com/vllm-project/vllm-gr/blob/4d5430754f32a691cd648253e732cacb01bdef92/vllm_gr/v1/worker/ranking_common.py#L77-L118) | 目标顺序和传输的 FP32 分数格式一致。两端还需适配结构化结果，不能据此认定注意力计算数值一致 |

### 3.3 什么情况下才算两端一致

- **选择范围。** 先比真实全局 ID 集合和输出头计算。紧凑投影若只保留合法列，必须另有正确分母或改走已验证的等价路径。需要完整窗口时须声明内存需求。CUDA 流式实现可以分块累计统计量、收集候选，最后统一选一次。将来若提前分块截断，过滤也必须提前。
- **有效数。** 以 `valid_mask` 为准。[返回值](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/constraints/backend.py#L206-L214)可以省略 `valid_counts`，提供时要求 `valid_counts[r] = sum(valid_mask[r]) ≤ K`。[CUDA 内部计数](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/cuda/rec_constrained_topk.py#L450-L458)可能是截断前的合法后继数。四个合法项取前三，返回有效数是三。只有一个合法项，就只有一个有效位。空行不能凭填充值产生子节点。
- **顺序。** 有效全局 ID、父节点、掩码和顺序要逐项相同，对数概率按记录的精度容差比较。候选同分按表序，累计分同分先按请求内父节点和候选次序选出赢家，再按执行需要分组。[动态 Top-K](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/v1/beam/dynamic_width.py#L347-L396)和[按父节点顺序稳定选择](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/ops/beam_kernel.py#L180-L256)不能直接证明同分截断一致。必须验证、改用等价实现或拒绝该组合。对截断后的结果再排序，找不回被丢掉的同分项。
- **算分验收。** 端到端对齐以包含第 3 项修复的版本为准。T1～T3 可以先用固定对数概率验证下游行为，五项任务都不承担该修复，也不保留第二种算分模式。

### 3.4 现有五个导出函数如何处理

<details>
<summary>展开查看五个已有导出函数的输入、输出和注册情况</summary>

[现有五个 Python 导出](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/__init__.py#L6-L31)继续保留。其中三个在解码实现中显式声明了 [torch.library 接口](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/onerec_decode.py#L580-L617)。公共函数内部可以用普通 PyTorch、已注册算子或后端专用实现。注册本身不能保证调用原生 xLLM 或支持捕图。

| 已有 Python 函数 | 输入 → 输出及底层实现 | 在新架构中的位置 |
| --- | --- | --- |
| [`rec_constrained_topk`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/rec_constrained_topk.py#L248-L319) | logits、前缀、表数组、温度、步号和 K → 仅 ID 和对数概率。分发给 CUDA、可用的 NPU 实现或 Torch 回退 | 两个张量缺少第 6 项要求的有效位。优先使用绑定的选择接口 |
| [`beam_search_group`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/onerec_decode.py#L417-L457) | 父分数、候选 ID 与分数、序列、步号、存活条数 → token、父索引、分数、分组前缀和、序列。CUDA 要求存活条数等于宽度，Torch 可缩窄 | 已注册。由 Runner 更新。这里的存活条数与每个父节点的 K 含义不同 |
| [`beam_search_rec_final_select`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/onerec_decode.py#L265-L284) | 类似的竞争输入加返回宽度 → token、父索引、分数、序列。分发给 CUDA 或 Torch | 已注册。重排需要 W 条时不能提前丢到只剩 N 条 |
| [`select_unshared_kv`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/onerec_decode.py#L153-L174) | 父映射、KV 列表、块表、分组大小、步号和维度 → Torch 原地更新列表，返回 `None` | 已注册。写入由后端独占 |
| [`cache_unshared_kv`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/cache_unshared_kv.py#L122-L140) | KV 块、当前 K/V、块表、步号 → Torch 返回更新后的两个块 | 存储和同步由后端负责 |

实际 Runner 可以绕过这些封装。[CUDA 无约束选择](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/cuda/unconstrained_topk_mcap.py#L1203-L1308)、[Ascend 分块选择](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/ops/candidate_topk.py#L190-L267)和 [SID 词表映射](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/candidates.py#L146-L169)保留原路径。第 1～7 项只定义**表约束 Beam**。`adjust_logits` 和 `rank_paths` 是模型代码。`initialize`、`advance` 和 KV 写入是后端私有操作。

</details>

### 3.5 Runner 怎样绑定这套函数

加载后调用 `bind_gr_model_state(model, *, native_state, adapter, deployment_key=None)`。先查部署侧受信任的白名单配置，再查模型的 `get_gr_model_state_cls()`，最后才选兼容的默认实现。显式配置有误直接拒绝。单条请求只传数据。vLLM 的[原生采样器组合](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/v1/worker/gpu/model_states/interface.py#L263-L275)独立绑定。配对检查 `compute_sample_logits` 和原生采样器，确保自行投影的采样器收到正确输入。只有验证输出头等价后才能绕过模型的 `compute_logits`。

复用 [`GRPlatform.create_constraint_backend`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/interface.py#L190-L193)。适配器只选一种输入，按执行顺序排列的隐藏状态加已验证输出头，或已有 logits 加真实列掩码和 ID 映射。`ctx.request` 提供前缀、温度、选择步号、K 和路由。K 和 W 分别从[执行视图](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/beam/execution_batch.py#L247-L313)读取。`view.row_owner(r)` 给出该行所属请求和请求内父索引，图执行的填充行留在后端。

固定能力在加载时检查。请求准入时，逐阶段检查表版本、精度、宽度、输入布局、过滤、可选重排和返回数。缺失能力时，在任何更新前拒绝受影响的请求，例如 `backend=ascend stage=terminal missing=pre_top_k_filter`。采样器不能在执行时临时引入未声明的依赖。

## 四、请求附加参数如何只传一次

**Ranking 的传输路径。** 将现有 PR 的 `extra_args["gr_params"]` 转成同一套有类型的请求数据。校验一个合法 UID、`0 < C <= 原始长度`、完整历史对以及后端上限。旧入口若在 `additional_information` 也提供一份，规范化时核对一致性，冲突就拒绝。内部只保留一份规范记录。Ranking 不创建 Beam 会话，也不发 `session_init`。

本次调度按当前请求顺序构造一次 `RankingBatch`。原始偏移记为 `q`，请求 `i` 的候选行是 `[q[i+1]-C_i, q[i+1])`。把这个批次保留在 `ctx.inputs` 里直到结果消费结束。模型独立计算折叠后的注意力偏移。两种偏移不能混用。合并前向参数时只允许声明过的键，与原生参数冲突、代次过期、缺失记录或形状不合法都应在启动相关计算前拒绝。性能探测和预热显式使用模拟输入，不发布用户结果。

<details>
<summary>展开查看 Beam 请求字段、版本兼容和生命周期</summary>

**下面的流程图展示 Beam 请求如何传输。**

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

</details>

## 五、阶段判断与结果交付

**谁告诉模型当前是第几步？** [EngineCore 里的 GR 调度器](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/v1/core/sched/gr_scheduler.py#L406-L424)根据[原生进度与前序设备状态](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/v1/core/sched/beam_async_scheduler.py#L802-L840)[生成阶段元数据](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/v1/core/sched/beam_async_scheduler.py#L886-L905)。Worker 从 `SchedulerOutput.gr_stage_metadata[session_id]` 取得只读视图，前向输入准备和 Sampler 使用同一份信息。下面四个字段已经在 [GRStageMetadata](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/v1/beam/dispatch.py#L142-L173) 中。

| 生成三个 SID token | kind | stage_index | decode_step | is_last_stage | 本步输出 |
| --- | --- | --- | --- | --- | --- |
| Prefill | prefill | 0 | None | False | SID 1 |
| 第一次 Decode | decode | 1 | 0 | False | SID 2 |
| 第二次 Decode | decode | 2 | 1 | True | SID 3 |

只在第二次 Decode 执行，就看 `decode_step == 1`。只在末步执行，就看 `is_last_stage`。预算为一时，Prefill 也可以是末步。`dispatch_id` 表示物理调用。自行维护 Python 计数器，在重试、图回放或多个会话切换时容易错位。Ranking 没有 Beam 阶段。

```python
class StageAwareState(GRModelState):
    def prepare_inputs(self, ctx):
        return {"stage_index": ctx.metadata.stage_index}

class TwoStepSampler(BeamSampler):
    requirements = frozenset({"full_window", "pre_top_k_filter"})

    def __call__(self, ctx):
        m = ctx.metadata
        logits = project_once(ctx)  # Reuse logits or project hidden states once.
        if m.kind == "decode" and m.decode_step == 0:
            logits = adjust_logits(logits, ctx.options)
        scaled = apply_temperature(logits, ctx.request.temperatures)
        scores = window_log_softmax(scaled)
        legal = apply_constraint(ctx, scores)
        if m.decode_step == 1:
            legal = filter_candidates(legal, ctx.options.filter_spec)
        rows = topk_candidates(legal, ctx.request.top_k)
        return beam_decision(ctx, rows)
```

下面以 Qwen3 的 [forward](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/model_executor/models/qwen3.py#L481-L491) 为例，假设单卡返回隐藏状态张量，模型在初始化时已创建额外层。适配器在预热和捕图时也要提供合法的阶段。想同时修改前向和采样，可以在 `StageAwareState` 上再覆盖 `custom_sampler`。

```python
class StageAwareModel(Qwen3ForCausalLM):
    @staticmethod
    def get_gr_model_state_cls():
        return StageAwareState

    def forward(self, input_ids, positions, intermediate_tensors=None,
                inputs_embeds=None, *, stage_index):
        h = super().forward(input_ids, positions, intermediate_tensors, inputs_embeds)
        return self.extra_layer(h) if stage_index == 2 else h
```

两种改动可独立使用。要多跑一层，`prepare_inputs` 传 `stage_index`，模型在 `forward` 内判断。要改选择规则，`custom_sampler` 返回 `TwoStepSampler()`。第一次 Decode 用模型自己的 `adjust_logits` 改 logits，保留 ID 映射和真实列，再做温度处理与归一化。第二次 Decode 只改候选资格。该采样器需要完整窗口，其他模型的前向参数不变。

Eager 或仅前向图之外的后处理可以直接判断主机元数据。捕图时 Python 分支已经确定。若相同形状下执行的算子不同，需要分图。若只有参数值变化，可以在回放前更新地址稳定的设备张量。保留兼容的分步执行路径，强制要求图执行时不支持就提前拒绝。[Ascend 当前的步号张量](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/acl_graph.py#L645-L669)展示了只更新数据的做法。

### Ranking 如何结束请求

**候选打分单独完成请求。** 一端可能在 `sample_tokens` 交付结果，另一端可能在 `execute_model` 已经拿到分数。模型侧共用同一个处理函数。

```mermaid
sequenceDiagram
    participant S as Ranking 调度器
    participant R as Worker
    participant G as GRModelState
    participant M as 模型
    S->>R: 每个请求的完整输入和已校验参数
    R->>G: 准入时 add_request，随后 prepare_inputs
    G-->>R: RankingBatch 及原始候选行范围
    R->>M: 原生输入加 ranking_batch
    M-->>R: 保留所有候选的逐位置输出
    R->>G: process_output(ctx, model_output)
    G-->>R: 含候选 ID、分数和请求身份的 RankingOutput
    R->>S: 校验并按请求发布一次
    S->>S: 结束有效请求，新增 token 为零
    R->>G: 最后一个消费者完成后 remove_request
```

按请求校验候选数、ID 顺序、分数形状和归属。异步复制完成前保留分数缓冲区。丢弃已取消代次的结果，拒绝有效请求的缺失结果，释放预留资源，不允许退回 token 采样器重试。[PR 将 FP32 分数](https://github.com/vllm-project/vllm-gr/blob/4d5430754f32a691cd648253e732cacb01bdef92/vllm_gr/v1/worker/ranking_common.py#L77-L117)装进 `prompt_logprobs` 并[以 STOP 结束请求](https://github.com/vllm-project/vllm-gr/blob/4d5430754f32a691cd648253e732cacb01bdef92/vllm_gr/v1/core/sched/ranking_scheduler.py#L38-L74)。`max_tokens=1` 和 `prompt_logprobs=1` 是兼容参数。旧格式只在交付边界转换，内部使用按请求分段的候选分数，不赋予 token 对数概率语义。

T1 先评估 [vLLM Pooling](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/v1/worker/gpu/pool/pooling_runner.py#L142-L169) 能否同时满足变长候选、ID 顺序、额外输入、异步交付和原生 Ascend 支持。等价时优先复用。当前 PR 用的是 generate runner，内部结果契约独立于这项选择。

### 5.1 Beam 正常执行顺序

下图描述前向和采样分开执行、且当前阶段需要产生候选的情况。原生普通生成、已拒绝的请求、不产生输出的阶段和资源回收仍走原来的路由。

```mermaid
sequenceDiagram
    participant S as 调度器
    participant R as 设备 Runner
    participant M as BeamSampler
    participant A as 本次调度的适配器
    participant O as 异步输出
    S->>R: GRStageMetadata、代次、前序状态引用
    R->>R: 校验所有者、阶段和待执行记录
    R->>R: 合并原生输入与声明过的 GR 前向参数
    R->>R: 执行原生前向，准备有序输入行
    R->>M: sampler(ctx)
    M->>A: constrained_topk(ctx, before_top_k=...)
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
            A->>M: rank_paths(completed, options, out=keys)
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

<details>
<summary>展开查看 Runner 如何提交、去重和处理失败</summary>

### 5.2 Runner 内部如何消费决策

下面的函数放在现有的待采样输出处理路径内。`adapter` 只服务这次调度，`pending` 是 Runner 已有的执行记录，`local` 是后端更新后的私有结果。模型拿不到这三个对象。

```python
def sample_table_stage(sampler, adapter, pending):
    # 仅用于仍有效、需要产出结果且前向与采样分开执行的调度。
    ctx = adapter.make_context(pending)
    m = ctx.metadata
    decision = sampler(ctx)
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

</details>

## 六、验证候选打分、重复父节点和末步重排

**两类任务共用一个 CPU 示例。** 用 Python 3.10 及以上运行 `python gr_model_state.py`，文件见[配套示例](gr_model_state.py)。示例先检查第三节的投影次数、掩码、温度、同分、填充和空行，再覆盖末步和非末步 Prefill、两次 Decode、先过滤再 Top-K 和末步原始分数保留。Ranking 先接收 A 再接收 B，执行时先 B 后 A。B 有一个候选，A 有三个且 ID 重复。原始偏移为 `[0, 3, 10]`，检查区间 `[2, 3)` 和 `[7, 10)`，B 返回 `[.5]`，A 返回 `[.2, .9, .2]`。迟到的 A 第一代清理不能删除第二代。下面的独立算例继续检查 Beam 父节点。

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

<details>
<summary>展开运行两个请求的 Beam 父节点检查</summary>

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

</details>

### 6.2 怎样判断结果正确

| 请求 | X 的排序键 | Y 的排序键 | 返回的完整路径 | 应返回的累计 logprob |
| --- | --- | --- | --- | --- |
| A | −1.00 | −0.90 | Y，`[5, 11, 12]` | **−1.10** |
| B | −1.00 | −1.10 | X，`[5, 10, 12]` | **−1.00** |

A 的 −0.90 只用来排序。若返回 −0.90，说明业务加分污染了模型概率。若两个请求都返回 X，优先检查是否在重排之前已经截断到一条，或者输出端又按原始概率排了一次。

把 `N` 改成 2 时，A 应返回 Y、X，B 应返回 X、Y。还要核对两条路径的父节点历史、有效位和累计分数是否与路径一起移动。交换 A、B 的输入顺序后，结果仍应跟随请求 ID。

## 七、CUDA 和原生 Ascend 的具体改造位置

对于 Ranking，复用前文 CUDA 输入桥接和原生 Ascend 传参的位置，两个适配器各调用一次公共接口，避免按模型层层包装。下表列出 Beam 改造点。

| 改造位置 | T2 · CUDA V2 | T3 · 原生 Ascend |
| --- | --- | --- |
| 模型加载 | [V2 加载包装函数](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/v2/model_runner.py#L29-L48)准备好模型、投影头和算子后，再绑定推荐规则 | 在[创建 `AscendBeamExecution`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/npu/model_runner.py#L203-L219)时，结合本地投影和约束表后端绑定规则 |
| 调用公共采样入口 | 在 [`GPUBeamStageRunner.sample`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py#L937-L984) 中保留待执行记录、取消检查、槽位和形状检查。继续[恢复 Prefill 行顺序并更新已计算 token 数](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/v2/gpu_beam_stage_runner_v2.py#L230-L281) | 在 [`_sample_stage`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/npu/beam_runner.py#L403-L449) 中保留待执行记录的所有权和拒绝路径。兼容的约束表分支进入公共函数 |
| 绑定 `constrained_topk` | 保留[流式投影和预分配输出](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py#L984-L1020)。隐藏状态只投影一次，已有 logits 直接消费 | 将前缀、温度和 `view.expand_per_request(trie_ids)` 传给绑定的选择器。紧凑投影的 ID 只映射一次。保留 SID 词表和无约束路径 |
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

| 本次实际执行内容 | 外层还需调用 `sampler(ctx)` 吗 | Beam 更新次数 | 成功回执数 |
| --- | --- | --- | --- |
| 仅前向，Eager 或图回放 | 需要 | 1 | 1 |
| 整步 Eager | 已在整步内部执行 | 1 | 1 |
| 整步图回放 | 采样和更新对应的设备操作已经回放 | 1 | 1 |

T1 先明确哪些操作能捕图，T4 再实现整步 Decode 图。模型声明可捕图后，后端还要验证是否具备静态形状、稳定缓冲区和兼容算子。回放过程中不能依赖 Python 读取设备值再决定下一步。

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

**任务边界。** T1 完成任务契约、请求生命周期、公共函数、采样器和候选分数输出。T2 和 T3 分别改造 CUDA V2 与原生 Ascend，可并行实施。两端均可用测试替身验收，无需 HSTU 权重。T4 负责 Beam 整步图，T5 负责同请求内普通生成切换到 Beam。具体模型接入和模型专用算子都在五项框架任务之外。

**T1～T3 补充验收。** 两套独立适配器运行同一份模拟 Ranking 状态类和采样器代码。每个候选恰好一个分数，每个有效请求只完成一次，Ranking 新增 token 和 Beam 写入都为零。覆盖不同候选数、重复 ID、历史不成对、候选数量非法、分数缺失、复制中取消、迟到回调、预热和代次复用。核对前向拿到 0/1/2，采样器看到的两次 Decode 是 0/1，再把预算改为一。T4 还要确保形状相同但计算不同的两个阶段在回放时各自走正确分支。

| 任务 | 交付内容 | 最小验收 |
| --- | --- | --- |
| T1 · 公共框架 | 默认 `GRModelState`、第三节的十个函数和算例、采样器、打分输出、视图和决策、请求附加参数、文档和测试 | 不安装设备 SDK 也能导入。两个 CPU 测试替身绑定同一模型类。隐藏状态路径投影一次，已有 logits 的路径不再投影 |
| T2 · CUDA V2 | 让现有 Runner 使用公共采样与打分路径 | 覆盖固定和动态宽度、流式投影、前缀缓存命中、多个 Trie、模型重载、表替换和最终打包 |
| T3 · 原生 Ascend | 同一模型类适配完整与紧凑投影、标准与 xLLM 更新、打分路径 | 覆盖相同局部父索引、重复父节点、宽度变化、后缀 KV 缓冲区归属和异步输出释放 |
| T4 · 整步图 | CUDA Graph 和 ACL Graph 支持整步 Decode | 按“仅前向、整步、仅前向”连续运行三个同形状调度。应有三次更新、三份回执和两次外层 `sampler(ctx)` 调用 |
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

*本文由 OpenAI Codex 协助整理和核对。CPU 示例演示提议中的接口。设备执行、图回放、传输兼容性和模型精度需要单独验证。*
