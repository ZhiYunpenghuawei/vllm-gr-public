# vLLM-GR 跨硬件推荐推理设计 · GRModelState、Beam 生成与候选打分

**首期让 OneRec 和 MiniOneRec 在 CUDA V2 与原生 Ascend 上共用同一份表约束 Beam 采样规则。** 比如要根据用户偏好调整最终顺序，模型开发者只改一个采样器。两个 Runner 继续各自管理设备缓冲区、Beam 历史和 KV。

本文对应上游 [RFC #1274](https://github.com/vllm-project/vllm-gr/issues/1274)。2026-12-26 根据[最新实施计划](https://github.com/vllm-project/vllm-gr/issues/1274#8-implementation-plan)和[会话归属及 Pooling 讨论](https://github.com/vllm-project/vllm-gr/issues/1274#issuecomment-8058572852)更新。早期[详细实施方案](https://github.com/vllm-project/vllm-gr/issues/1274#issuecomment-8018212654)和[单文件 CPU 示例](gr_model_state.py)仍可用于理解两类任务。首期分工和验收以本文第九节为准。

| 任务 | 模型侧 | Runner 和交付 | 进度安排 |
| --- | --- | --- | --- |
| 表约束 Beam | 每个父节点选出最多 K 个候选，返回一次决策 | 每个请求保留最多 W 条路径，更新历史。末步可先重排这 W 条路径，再截取 N 条 | T1～T3 首期交付 |
| Dense HSTU 候选打分 | 给调用方提供的每个商品打分 | 按输入顺序返回全部分数，保留重复 ID，生成零个 token | 独立验证原生 Pooling |

**首期的调用边界。** 模型只调用一次 `ctx.ops.rec_constrained_topk(ctx.source, ctx.request)`。平台负责查表、温度处理、归一化和 Top-K。Runner 校验并提交决策，每次成功产出候选的调度只更新一次、发布一份回执。现有 Beam 会话持有每个输入的参数和准备好的缓冲区，采样器通过 `ctx` 只读访问。

接入模型看第一、二节。查函数和平台实现可直接读 [3.1 调用接口](#31-模型实际调用哪些函数)、[3.2 平台绑定](#32-平台在哪里选择vllm-ir-用在哪里)、[3.4 两端实现与融合范围](#34-cuda-与原生-ascend-分别运行哪些内核) 和 [3.6 旧接口](#36-直接调用现有五个函数会走哪条路径)。第四、五节说明请求与阶段，第六至八节给出用例和改造位置。任务安排见 [9.1 分工和启动顺序](#91-分工和启动顺序) 与 [9.4 本轮完成条件](#94-本轮完成条件)。

### 关联 PR 速查

| 任务与分工 | 相关 PR |
| --- | --- |
| [T1a 共享 Beam 接口](#t1a-共享-beam-接口) | [#1149](https://github.com/vllm-project/vllm-gr/pull/1149) |
| [T1b-1 表选择接口](#t1b-1-表选择接口) | [#955](https://github.com/vllm-project/vllm-gr/pull/955) |
| [T1b-2 加载与换表](#t1b-2-加载与换表) | [#1014](https://github.com/vllm-project/vllm-gr/pull/1014)、[#1086](https://github.com/vllm-project/vllm-gr/pull/1086) |
| [T1b-3 候选计分与词表边界](#t1b-3-候选计分与词表边界) | [#1253](https://github.com/vllm-project/vllm-gr/pull/1253)、[#1153](https://github.com/vllm-project/vllm-gr/pull/1153) |
| [T1c 请求参数与结果交付](#t1c-请求参数与结果交付) | [#1231](https://github.com/vllm-project/vllm-gr/pull/1231)、[#1126](https://github.com/vllm-project/vllm-gr/pull/1126)、[#1238](https://github.com/vllm-project/vllm-gr/pull/1238)、[#1025](https://github.com/vllm-project/vllm-gr/pull/1025)、[#987](https://github.com/vllm-project/vllm-gr/pull/987)、[#1178](https://github.com/vllm-project/vllm-gr/pull/1178)、[#1194](https://github.com/vllm-project/vllm-gr/pull/1194) |
| [T2-1 CUDA 采样接入](#t2-1-cuda-采样接入) | [#955](https://github.com/vllm-project/vllm-gr/pull/955)、[#1149](https://github.com/vllm-project/vllm-gr/pull/1149) |
| [T2-2 CUDA 状态推进与末步重排](#t2-2-cuda-状态推进与末步重排) | [#1019](https://github.com/vllm-project/vllm-gr/pull/1019)、[#960](https://github.com/vllm-project/vllm-gr/pull/960) |
| [T2-3 CUDA 兼容性验证](#t2-3-cuda-兼容性验证) | [#901](https://github.com/vllm-project/vllm-gr/pull/901)、[#692](https://github.com/vllm-project/vllm-gr/pull/692)、[#1020](https://github.com/vllm-project/vllm-gr/pull/1020)、[#1263](https://github.com/vllm-project/vllm-gr/pull/1263)、[#1276](https://github.com/vllm-project/vllm-gr/pull/1276)、[#1317](https://github.com/vllm-project/vllm-gr/pull/1317) |
| [T3-1 原生 Ascend 采样接入](#t3-1-原生-ascend-采样接入) | [#1086](https://github.com/vllm-project/vllm-gr/pull/1086)、[#1202](https://github.com/vllm-project/vllm-gr/pull/1202) |
| [T3-2 Ascend 根表路由与计分](#t3-2-ascend-根表路由与计分) | [#1203](https://github.com/vllm-project/vllm-gr/pull/1203)、[#1253](https://github.com/vllm-project/vllm-gr/pull/1253)、[#1153](https://github.com/vllm-project/vllm-gr/pull/1153) |
| [T3-3 Ascend 状态推进与算子切换](#t3-3-ascend-状态推进与算子切换) | [#1288](https://github.com/vllm-project/vllm-gr/pull/1288) |

本文的接入位置以 [GR `e4ac472`](https://github.com/vllm-project/vllm-gr/commit/e4ac47261690a775144b6757352ad3a3ceab9816) 为基准，已包含 [#1086](https://github.com/vllm-project/vllm-gr/pull/1086)、[#1231](https://github.com/vllm-project/vllm-gr/pull/1231) 和 vLLM 0.36.0 升级 [#1318](https://github.com/vllm-project/vllm-gr/pull/1318)。下文保留[架构评审](https://github.com/vllm-project/vllm-gr/issues/1274#issuecomment-7987972463)、[补充讨论](https://github.com/vllm-project/vllm-gr/issues/1274#issuecomment-7988121447)及 `aaadfe6c`、`4347073e` 对应的源码示例，方便对照历史实现。

## 一、公共层和硬件后端怎样分工

### 设计原则

1. **模型规则只写一份。** 模型类管 `forward`，`GRModelState` 按需准备额外输入并提供采样器。会话负责保存请求数据。保留 `ModelFeatures` 处理加载前配置。公共采样代码不按模型名或硬件名写分支。
2. **按现有算子的实际用途划分接口。** 保留已融合的计算。模型确实需要独立调用或复用中间结果时，再增加公共函数。算子内部的数学步骤可以留在内核里，一个公共调用也可以启动多个内核。
3. **默认实现尽量共用。** 优先用 Python、PyTorch 或已有 vLLM 能力，能写参考实现就提供可运行的参考实现。新平台复用可用能力，只补缺失或值得优化的实现，设备验证由相应后端负责。
4. **平台选择集中到 Worker。** 输入、输出、写入范围和报错行为统一定义。复用 `GRPlatform` 和工厂选后端，后端根据形状、精度和布局选内核。模型和公共函数不逐个判断硬件。vLLM IR 只用于适合的张量计算。表、工作区、图、Beam 历史和 KV 归后端。
5. **融合要保持模型可观察的行为。** 模型需要读取的中间结果必须可见。核对精度、布局、内存预算、写入和图模式。执行前选择已验证的等价路径，或拒绝不支持的组合，不能悄悄改变模型规则。

这对应软件工程里的开闭原则、依赖倒置和接口隔离。模型依赖计算契约，平台工厂选择具体策略，采样器只拿到需要的操作。平台插件可以只优化一个算子，无须取得 Beam 状态的写权限。

```mermaid
flowchart TD
    S["调度器 · 请求身份和进度"] --> R["Worker · 原生输入 + state.prepare_inputs"]
    R --> F["模型类的 forward"]
    F -->|Beam · 按父节点取行| X["一个 Sampler · 每个父节点选 K 个候选"]
    X --> D["BeamDecision · 动作和候选"]
    D --> U["Runner 提交一次 · 每个请求保留 W 条路径"]
    U -->|还要生成| S
    U -->|末步| T["按需重排，再返回 N 条路径"]
```

**两个平台共享什么？** 模型包提供一份 Python 类定义，每个 Worker 各自创建实例。CUDA 保留原生 vLLM `ModelState`，Ascend 保留本地 Runner 状态。两边都可以绑定相同的模型接口，无需相互继承。任务类型在构造调度器前就确定，稍后加载模型时才绑定具体实现。

<details>
<summary>代码位置、平台支持范围和依赖方向</summary>

[CUDA V2 对待采样的 GR 调度有独立路由](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/runner.py#L119-L132)。只给 vLLM 安装 `custom_sampler()` 无法覆盖这条路径。原生 Ascend 也有独立的执行和采样入口。两个 Runner 通过适配器调用同一套 GR 扩展接口。

### 代码放在哪里

下表中的路径均相对于 `vllm_gr/`。

| 位置 | 当前职责或拟新增内容 | 改造边界 |
| --- | --- | --- |
| `models/gr_model_state.py`，拟新增 | 额外输入与采样器绑定 | 按请求身份和代次借用会话数据，不持有会话指针或第二份请求表 |
| `ops/` 和 `v1/beam/sampling.py`，拟扩展 | 公共函数、选择器、只读视图和单步决策 | 复用已有契约，候选打分类型独立于 Beam |
| [`models/__init__.py`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/models/__init__.py#L10-L50) 和 [`platforms/interface.py`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/interface.py#L43-L46) | 模型特性和硬件实现选择 | 保留 `ModelFeatures`、投影检查和已有算子工厂 |
| [`v1/worker/runner.py`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/runner.py#L119-L132) | 执行和采样路由 | 普通生成仍走原生路径，表约束 Beam 进入共享采样器。打分另行验证 |
| [CUDA V2](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/v2/model_runner.py#L29-L77) 和 [原生 Ascend](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/npu/model_runner.py#L383-L399) | 本地模型加载、设备执行、资源释放 | 加载时绑定规则，在原有采样位置调用公共函数，分别管理工作区、KV 和异步输出 |

模型接口依赖公共类型与函数，硬件适配器依赖这些公共定义。公共模块不导入 GPU Runner、torch-npu 或具体图执行实现。

### 支持范围

本规划覆盖 CUDA V2 和原生 Ascend。假设某条模型规则需要在 Top-K 前执行一个新谓词，目前只有 CUDA 实现了该能力，那么该规则可以先在 CUDA 运行。原生 Ascend 在执行前明确报告缺失的能力，其他使用默认规则的请求仍可正常运行。

模型专属的设备算子可由接入方提供，也可以由相应后端的维护者协助实现。框架只验证各后端已声明支持的组合。其他硬件的迁移、具体模型接入和业务精度评测都不属于首期验收。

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

重复的是“哪一步启用过滤”。第五节的 `TwoStepSampler` 演示如何把这类判断放进模型的 `__call__()`，两个后端各自实现过滤和 Top-K。模型精度、准入和 KV 布局仍由原来的模块负责。

### 以 HSTU 为例，打分模型需要什么

**以下是独立打分实验的背景。** [HSTU](https://arxiv.org/abs/2402.17152) 对用户交互序列建模。这组在审 PR 做的是 Dense Ranking，给定商品，一次完整 Prefill 就能给每个候选打分。OneRec 则需要生成一条路径。给定商品的分数与对 Beam 已完成路径做末步重排的排序键也有不同的含义。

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

兼容默认搜索的模型可直接复用 `GRModelState`。模型如需自定义规则，可通过 `get_gr_model_state_cls()` 返回 GR 状态类。vLLM 仍按原有的 `get_model_state_cls()` 解析原生状态。每个 Worker 加载模型后绑定一次采样器。

```python
class GRModelState:
    def prepare_inputs(self, ctx):
        return {}

    def custom_sampler(self, default):
        return default
```

| 方法 | 谁在什么时候调用，做什么 |
| --- | --- |
| `prepare_inputs(ctx)` | 每次真实前向前调用，补充模型需要的关键字参数，默认返回空字典。 |
| `custom_sampler(default)` | Beam 加载时调用一次，返回默认或自定义的 GR 采样器。与 vLLM 原生采样器及拒绝采样器的绑定独立。 |

[配套 CPU 示例](gr_model_state.py) 中的 `add_request`、`remove_request` 和 `self.requests` 演示了按代次隔离请求的方式。首期实现复用已有 Beam 会话。只有模型确实需要独立于会话的存活时间，才考虑增加这两个钩子。`process_output` 留给独立打分实验。

**想改 Beam 流程，只写一个采样函数。** 模型在 `__call__` 中组织计算顺序。`rank_paths` 是一个可选的普通函数，用来给已完成的路径打排序分。公共辅助函数 `beam_decision` 根据 Prefill 或 Decode 选择初始化或推进，并且只在末步附上这个函数。

`ctx.ops` 是拟议的只读接口，提供已绑定的算子。[原有 `vllm_gr.ops.rec_constrained_topk`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/rec_constrained_topk.py#L248-L319) 保持原来的参数和两个返回值。下面模型侧的调用使用已绑定的表，返回带有效位的 `SelectionResult`。过滤条件只演示扩展方式，具体模型和过滤内核由接入方负责。

```python
class BeamSampler:
    requirements = frozenset()

    def __call__(self, ctx):
        rows = ctx.ops.rec_constrained_topk(ctx.source, ctx.request)
        return beam_decision(ctx, rows)

class CatalogSampler(BeamSampler):
    requirements = frozenset({"terminal_rerank"})

    def __call__(self, ctx):
        rows = ctx.ops.rec_constrained_topk(ctx.source, ctx.request)
        rerank = rank_paths if ctx.metadata.is_last_stage else None
        return beam_decision(ctx, rows, rerank=rerank)

class CatalogState(GRModelState):
    def custom_sampler(self, default):
        return CatalogSampler()
```

这个示例只改变末步顺序，两个平台都可以用它验证自定义规则，无需新增过滤内核。`rank_paths` 将业务排序键写入独立缓冲区。原始累计对数概率仍随所属路径返回。

```python
def rank_paths(completed, options, *, out):
    bonus = options.prior_for(completed.token_ids, completed.valid_mask)
    torch.add(completed.cumulative_logprob, bonus, out=out)

def bind_table_sampler(state):
    return state.custom_sampler(BeamSampler())
```

**独立打分实验。** HSTU 先试用原生 Pooling。若验证发现现有机制无法传递额外输入或收齐分数，再考虑下面的候选接口。`ctx.requests` 在本例中借用当前打分批次，普通生成与表约束 Beam 均无需调用它。

```python
class HSTUState(GRModelState):
    def prepare_inputs(self, ctx):
        return {"ranking_batch": build_ranking_batch(ctx, ctx.requests)}

    def process_output(self, ctx, model_output):
        return collect_scores(ctx, model_output)
```

`ctx.inputs` 在本次调度中保留准备好的批次，直至消费输出。`collect_scores` 按请求和候选位置配对原始 ID 与分数，保留重复项。Worker 返回一份按请求分段的 `RankingOutput`，调度器对每个仍然有效的请求完成一次，新增 token 数为零。

## 三、模型调用、平台分发与算子融合

### 3.1 模型实际调用哪些函数

**表约束 Beam 的模型代码只调用一次候选选择。** 下例的 `sample_table` 表示采样器内部逻辑。候选选择由 `ctx.ops` 提供，`beam_decision` 是组装返回值的 Python 函数。Runner 独占 Beam 历史和 KV 的写权限。

```python
def sample_table(ctx):
    rows = ctx.ops.rec_constrained_topk(ctx.source, ctx.request)
    return beam_decision(ctx, rows)
```

| 拟议调用或已有接口 | 输入 → 输出 | 做什么 |
| --- | --- | --- |
| `model.compute_logits(hidden)` | 按执行顺序排列的隐藏状态 `[R,H]` → logits `[R,V]` | 保留模型输出头。适配器维护真实列和全局 ID 映射。已有 logits 直接复用。通过验证的流式投影可直接消费隐藏状态 |
| `ctx.ops.rec_constrained_topk(source, request, *, filter_spec=None)` | 带输入类型的投影数据和 [`SelectionRequest`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/constraints/backend.py#L77-L96) → `SelectionResult` | 每个父节点选最多 K 个候选。可选过滤数据必须由实现明确支持 |
| `beam_decision(ctx, rows, *, rerank=None)` | 阶段和候选 → 动作、候选行和可选的末步回调 | 公共 Python 辅助函数。由 Runner 在 Prefill 初始化，在 Decode 推进 |
| 独立实验 `build_ranking_batch(ctx, requests)` | 有效请求身份、用户 ID、候选数和原始偏移 → `RankingBatch` | 前向前计算每个请求的候选行范围 |
| 独立实验 `collect_scores(ctx, model_output)` | 准备好的行范围和逐位置完整输出 → `RankingOutput` | 按输入顺序返回 ID 和 FP32 分数，保留重复项，不进入 Beam |

**表约束选择收什么数据？** B 个请求，每个有 I 个父节点，有效行数 `R = B × I`。Prefill 时 I = 1。`source` 有两种形式，已投影的行及列映射，或有序隐藏状态及验证过的输出头。只有后者需要做一次投影。`request` 包含 int32 前缀 `[R,3]`、根路由、选择步号 0～2、K 和有限非负的 FP32 温度 `[1]` 或 `[R]`。温度 0 表示不缩放。

在约定投影窗口的所有真实列上计算 FP32 对数概率，排除填充。查表和支持的过滤条件在截断前决定哪些项有资格入选，不改变归一化分母。返回 int32 全局 token ID、FP32 模型对数概率和布尔有效位，形状均为 `[R,K]`。可选有效数按每行实际返回的有效位统计。

**跟一行数据走一遍。** 真实 ID `[7, 8, 9, 10, 11]` 的概率是 `[.40, .25, .15, .12, .08]`。约束表不允许 11，模型额外排除 8。K = 3 时应返回 `[7, 9, 10]` 和 `log([.40, .15, .12])`。取前三后再过滤会丢掉 10。提前把 8 的 logits 改为负无穷又会改变分数。可选的过滤条件是实现能识别的数据，无法把任意 Python 回调插进已编译内核。

**模型的选择到哪里结束？** 两个父节点各选 K = 3 个，共最多六个子节点。Runner 加上各自父节点的分数，在一个请求内保留 W = 2 条路径。若末步只返回 N = 1 条，重排函数可以先看到两条。模型交回候选后，Runner 只提交一次状态更新。

### 3.2 平台在哪里选择，vLLM IR 用在哪里

**平台在哪儿判断？** Worker 加载约束表时确定后端。模型只写一份 `sampler(ctx)`。两个 Worker 各自把本地实现交给这份采样器代码。

```mermaid
flowchart TD
    P["Worker 加载约束表 · AUTO"] --> R["GRPlatform 给出后端类型"]
    R -->|cuda| C["CUDAConstraintBackend"]
    R -->|platform| A["AscendGRPlatform.create_constraint_backend"]
    A --> N["AscendConstraintBackend"]
    C --> B["本 Worker 按阶段绑定兼容实现"]
    N --> B
    B --> O["本次调度的 ctx.ops"]
    M["同一份 BeamSampler"] -->|"rec_constrained_topk(source, request)"| O
    O --> S["SelectionResult · 全局 ID、对数概率、有效位"]
    S --> D["采样器返回 BeamDecision"]
    D --> U["Runner 提交一次并按需重排 KV"]
```

1. **已有机制。** [平台插件](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/__init__.py#L47-L86)识别 vLLM 当前平台。[加载器](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/constraints/loader.py#L431-L477)在 AUTO 下读取 `canonical_constraint_backend`，用 `_FACTORIES` 查工厂。CUDA 走 [cuda 工厂](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/constraints/loader.py#L299-L341)。原生 Ascend 走 [platform 工厂](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/constraints/loader.py#L390-L426)，调用 [Ascend 的创建方法](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/gr_platform.py#L223-L235)。这里的 `platform` 与旧的 `npu` 路径不同。
2. **拟议绑定。** 适配器把已验证的完整选择函数放入只读 `BoundOps`。下方伪代码只展示已有投影、列映射与表一致、无需额外过滤的情况。[CUDA](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/constraints/cuda_backend.py#L119-L120) 和 [Ascend](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/candidates.py#L643-L651) 都有 `select_request`。Python 调用传入实例的方法，模型无需检查 `device.type`。

```python
class TableSelector(Protocol):
    def __call__(
        self, source: ProjectionSource, request: SelectionRequest,
        *, filter_spec: FilterSpec | None = None,
    ) -> SelectionResult: ...

class BoundOps(NamedTuple):
    rec_constrained_topk: TableSelector

def bind_projected_ops(backend):
    def select(source, request, *, filter_spec=None):
        if filter_spec is not None:
            raise ValueError("missing pre_top_k_filter")
        return backend.select_request(source.logits, request)
    return BoundOps(rec_constrained_topk=select)
```

3. **加载时绑定，调度时选用。** Worker 在加载或替换约束表时调用 `bind_projected_ops(backend)`，将返回值与对应的表版本一起保存。流式投影和预分配输出可以各自绑定专用实现，保留同一签名和结果。每次调度时，`adapter.make_context(pending)` 根据会话持有的表版本和当前阶段选择已绑定的实现，放入 `ctx.ops`。预先声明的过滤条件要在准入时检查，示例中的异常只防误用。模型需要修改 logits 时，须绑定能提供完整窗口的路径。
4. **同一平台内的选择。** 例如 NPU 可以用 xLLM 选候选，同时用普通实现更新 Beam。后端检查形状、精度和工作区。新增平台由维护者提供工厂和缺失实现，共享函数无需逐个增加平台分支。

**和 [#955](https://github.com/vllm-project/vllm-gr/pull/955) 的分工。** `GROpsBundle` 可供平台内部组织算子。模型只看见一个绑定到当前模型和约束表的强类型选择器。`check-env` 能说明本机可用哪些依赖，Worker 仍要根据表版本、投影头、阶段、宽度、精度和过滤要求判断这次调用是否可执行。Beam 更新、KV 写入和 Attention 沿用各自的执行入口。

**何时需要 vLLM IR？** 下面对照 vLLM `v0.36.0rc0`。IR（中间表示）可用于一个张量算子有多种实现的情况。上面的设备绑定可以独立工作。

| 场景 | vLLM 已有机制 | GR 采用方式 |
| --- | --- | --- |
| 共用 Python 或 PyTorch | [RMSNorm 的 native 实现](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/ir/ops/layernorm.py#L9-L22)用一份代码定义计算 | 请求组装、构造决策、参考计算共用。普通函数无须额外注册 |
| 替换模型层 | [CustomOp](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/model_executor/custom_op.py#L102-L205)在构造时绑定前向方法，[外部插件](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/model_executor/custom_op.py#L328-L356)可以注册替代类 | 沿用模型层的原生扩展方式，保留输出头逻辑和编译配置 |
| 同一张量签名存在多种内核 | [vLLM IR](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/ir/op.py#L240-L277)为同一份定义注册多个有名称的实现 | 对签名稳定、有复用价值的完整张量算子评估 IR，例如已有的全词表候选选择。工作区管理和路由留在外层 |
| 涉及设备状态和资源生命周期 | [Attention 选择器](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/v1/attention/selector.py#L201-L235)向平台查询兼容后端 | 约束表、投影布局、缓冲区、Beam 更新、KV 和释放继续由 GR 加载器及 `GRPlatform` 管理 |

**IR 如何选择实现？** vLLM 用 `@register_op` 定义参考计算，`register_impl` 注册签名和语义一致的实现。`supported` 检查平台和依赖库，`supports_args` 检查本次输入的形状、精度和布局等元数据。平台给出优先级。[分发逻辑](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/ir/op.py#L334-L419)跳过不兼容实现，必要时保留通用实现。

以 RMSNorm 为例，[CUDA](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/platforms/cuda.py#L773-L800) 未启用 Inductor 时可按 `vllm_c → native` 选择，启用时默认可用 `native`。[ROCm](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/platforms/rocm.py#L1463-L1505) 在满足条件时把 [AITER](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/kernels/aiter_ops.py#L77-L100) 放到前面。多种硬件可以共用同一个实现，同一种硬件也可以根据输入选择不同实现。

下面用现有 [`vllm_c` 注册](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/kernels/vllm_c.py#L17-L44)举例。检查条件和内核函数名经过简化，由实现模块注册一次。

```python
@ir.ops.rms_norm.register_impl(
    "vllm_c", supported=platform_available, supports_args=compatible_inputs
)
def rms_norm(x, weight, epsilon, variance_size=None):
    return run_kernel(x, weight, epsilon)
```

这里的输入检查要先排除该内核不支持的 `variance_size`。实现优先级放在平台配置里，模型和能力检查都不需要决定优先级。按这个思路，新平台可以只优化一部分输入，无须为每个公共函数重写一遍。

**GR 怎样使用 IR？** `ctx`、请求对象、表句柄和关键字专用参数 `filter_spec` 留在 IR 外面。该版本 [IR 会推导算子签名，且拒绝关键字专用参数](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/ir/op.py#L160-L212)。先在实际支持的 vLLM 版本上验证实现注册、优先级配置、Fake Tensor、Eager 和编译执行。不适合就沿用已有后端调用。无需另建 GR 注册中心、为每种设备派生采样器，或把所有函数都注册到 `torch.ops`。增加实现时保持模型代码不变。

### 3.3 显式融合、编译期融合与流式计算

| 优化方式 | 实际执行 | GR 的选择原则 |
| --- | --- | --- |
| 显式融合 | vLLM [RMSNorm 层](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/model_executor/layers/layernorm.py#L79-L100)在没有残差时调用 `rms_norm`，有残差且路径兼容时用 [`fused_add_rms_norm`](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/kernels/vllm_c.py#L54-L88) | 模型需要组合结果时保留融合入口，保证张量别名和残差写入语义 |
| 编译期融合 | 符合条件的 [Ascend A2 配置](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/compilation.py#L96-L111)下，[QkNormRopeFusionPass](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/qkv_fusion.py#L85-L161) 识别**已投影 QKV 的拆分、Q/K RMSNorm 和 RoPE**，替换为[一个 Triton 内核](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/ops/qkv_kernel.py#L178-L238) | 布局、精度、头维度或旋转设置不匹配时保留原计算。这个模式不包含 QKV 投影矩阵乘 |
| 一次调用协同多个内核 | CUDA [分块投影](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/v1/worker/cuda/streaming_constrained_head.py#L104-L132)，[收集候选并累计归一化统计量](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/cuda/rec_constrained_topk.py#L939-L1016)，最后统一选择一次 | 模型只需要候选时保留流式实现。模型要修改 logits 时，该阶段必须有显式预算允许的完整窗口 |

**将来还可以融合什么？** 投影加约束选择可以探索专用融合内核。约束选择加 Beam 推进会跨越状态提交边界。只有中间结果没有模型消费者、Runner 在写入前取得唯一执行权、完成记录能阻止重复推进和 KV 重排时，才考虑这类融合。两项都属于可选优化。一次图回放可以执行多个内核，不能单凭回放就认定算子已融合。

### 3.4 CUDA 与原生 Ascend 分别运行哪些内核

**这两张表怎样读？** 第一列列出计算功能，后两列按平台列出 Runner 的实际执行路径。模型只需要看 3.1 的接口。Runner 可能绕过 3.6 的同名 Python 导出。一个函数可以启动多个内核。下文按 `4347073e` 的源码辨认融合范围，实际启动次数需在目标配置上测量。

**模型拿到候选之前**

| 计算与结果 | GPU · CUDA V2 | NPU · 原生 Ascend |
| --- | --- | --- |
| `model.compute_logits` 把隐藏状态变成词表分数 | [恢复 Prefill 行序](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/v1/worker/cuda/v2/gpu_beam_stage_runner_v2.py#L260-L274)，调用模型头。符合条件时按 3.3 分块投影 | [完整模型头或按列投影](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/candidates.py#L172-L248)，保留缩放、软截断、填充和 ID 映射 |
| `rec_constrained_topk` 为每个父节点选合法候选 | 已有 logits 时，[一个 Triton 内核](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/cuda/rec_constrained_topk.py#L251-L458)查表、取值、处理温度、计算窗口归一化分母、选 Top-K，写 ID、分数和有效位 | [Torch 适配输入](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/candidates.py#L504-L559)，按需转换前缀并将 BF16 提升到 FP32。xLLM 合并查表、打分和选择，返回 ID 和分数。[Triton 另算有效位](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/ops/catalog_mask.py#L77-L126)，必要时映回全局 ID |
| 全词表 `unconstrained_topk` 返回逐行 ID、分数和有效位 | [MCAP](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/cuda/unconstrained_topk_mcap.py#L1203-L1308) 用多个 Triton 内核分块选取、合并、归一化，必要时修正。部分配置用 FlashInfer `top_k` 配合 Triton 统计及整理输出 | [`select_npu_candidates`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/ops/candidate_topk.py#L190-L267) 用 Triton 处理无效值，PyTorch 两次稳定排序完成分块选择与合并，再用 Triton 归一化和写出 |
| `select_sid_stage_candidates` 在当前 SID 层的词表内归一化 | 暂未认定有等价的公共实现 | [切片或 `index_select`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/candidates.py#L146-L169) → 复用无约束选择 → 恢复全局 ID。多个操作组合 |

T1～T3 先把表约束选择绑定到 Beam 的 `ctx.ops`。全词表和 SID 阶段选择保留原有能力。`filter_spec` 是拟议扩展，当前 [CUDA 入口](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py#L984-L1020)和上述 xLLM 调用都没有通用的截断前过滤参数。表约束算分差异由 [#1253](https://github.com/vllm-project/vllm-gr/pull/1253) 单独处理。

**Runner 如何更新 Beam 和 KV**

| 计算与发生时机 | GPU · CUDA | NPU · 原生 Ascend |
| --- | --- | --- |
| `beam_search_group` 在中间步选 W 条路径，按父节点分组 | [定宽](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/v1/worker/cuda/beam_search_runner.py#L596-L727)用 Triton 分层或基数 Top-K，再分组并提交历史。[动态宽度](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/v1/beam/dynamic_width.py#L347-L396)用 PyTorch `topk`、`gather` | [普通路径](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/ops/beam_kernel.py#L180-L256)用 Triton 累加分数，`torch.sort` 稳定排序，Triton 写回路径。满足条件可用 xLLM `BeamSearchGroup` 融合选优、分组和序列处理 |
| `beam_search_rec_final_select` 确定末步路径，无后继 KV | [通用实现](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/cuda/beam_selection.py#L1044-L1090)分开执行分层 Top-K、结果整理和序列写入。末步重排需要 W 条时保留到重排后再截取 N | 复用普通推进，或调用 xLLM `OnerecFinalBeamSelect` 合并选择和序列处理，外层仍适配状态 |
| `cache_unshared_kv` 在前向中写本步 K、V | [图路径](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/cuda/beam_kv_cache.py#L310-L392)在布局匹配时用一个 Triton 内核写 K 和 V，否则各写一次 | [xLLM `CacheUnsharedKv`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/ops/xattention.py#L71-L101) 写入，`x_attention` 单独调用 |
| `select_unshared_kv` 在非末步 Decode 选择后迁移历史 | 定宽 [`select_unshared_kv_fused`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/cuda/beam_kv_reorder.py#L405-L421) 仍分两次启动 Triton，先收集再写回。动态宽度用 PyTorch 重排 | [`index_select` 和复制](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/beam_state.py#L197-L214)，或 xLLM `SelectUnsharedKV`。与 Beam 选择分开 |

**跟踪一次执行。** 父节点是 `[B, B, A]` 时，非末步 Decode 要把 `[KV_B, KV_B, KV_A]` 交给下一步，两个 B 的后续写入互不影响。末步直接交付路径。前向写入的是本步的新 K、V。选择后重排的是下一步要继承的历史。

**怎样判断当前走哪条实现？** [xLLM Beam 条件](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/ops/xllm_beam.py#L30-L151)要求显式启用定宽优化，且候选宽度、Beam 宽度与结果宽度相等。例如 `W = 64, K = 32` 时，即使表选择用了 xLLM，Beam 仍走普通路径。三者相等时还要检查批量、对齐和非末步 KV 布局。

**xLLM 的实现在哪里？** [GR 构建固定版本](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/docker/Dockerfile.npu.ci#L47-L55) `6bda7623`。`custom_ops_lib` 通过 [C++ 绑定](https://github.com/xLLM-AI/xllm-ops/blob/6bda7623e4b07374e936d91a5b2dde9242c656f8/test/python_test/RegisterOps.cpp#L133-L175)调用 CANN 接口。以表选择为例，[`aclnnRecConstrainedTopK`](https://github.com/xLLM-AI/xllm-ops/blob/6bda7623e4b07374e936d91a5b2dde9242c656f8/test/python_test/RegisterOps.cpp#L601-L630) 对应 [Ascend C 逐行实现](https://github.com/xLLM-AI/xllm-ops/blob/6bda7623e4b07374e936d91a5b2dde9242c656f8/xllm_ops/rec_constrained_top_k/op_kernel/rec_constrained_top_k.h#L415-L528)。[中间步](https://github.com/xLLM-AI/xllm-ops/blob/6bda7623e4b07374e936d91a5b2dde9242c656f8/xllm_ops/beam_search_group/op_kernel/beam_search_group.cpp#L617-L640)和[末步](https://github.com/xLLM-AI/xllm-ops/blob/6bda7623e4b07374e936d91a5b2dde9242c656f8/xllm_ops/onerec_final_beam_select/op_kernel/onerec_final_beam_select.cpp#L439-L474)有各自的设备入口。GR 侧的映射、掩码和状态处理仍需单独核对。

**打分模型跳过 Beam。** CUDA 由 [#1146 组装输入](https://github.com/vllm-project/vllm-gr/blob/4d5430754f32a691cd648253e732cacb01bdef92/vllm_gr/v1/worker/ranking_v2.py#L50-L121)和[交付结果](https://github.com/vllm-project/vllm-gr/blob/4d5430754f32a691cd648253e732cacb01bdef92/vllm_gr/v1/worker/cuda/v2/ranking.py#L81-L92)。原生 Ascend 由 [#1148 传参](https://github.com/vllm-project/vllm-gr/blob/a661bc14f2cce0c7ea593623f41be0d2b13dea8b/vllm_gr/platforms/npu/model_runner.py#L417-L450)并[保留原始行](https://github.com/vllm-project/vllm-gr/blob/a661bc14f2cce0c7ea593623f41be0d2b13dea8b/vllm_gr/platforms/npu/model_runner.py#L661-L674)。PR 示例对顺序和 [FP32 打包](https://github.com/vllm-project/vllm-gr/blob/4d5430754f32a691cd648253e732cacb01bdef92/vllm_gr/v1/worker/ranking_common.py#L77-L118)有相同目标。结构化完成和设备数值仍待验证。

### 3.5 什么情况下才算两端一致

- **选择范围。** 先比真实全局 ID 集合和输出头计算。紧凑投影若只保留合法列，必须另有正确分母或改走已验证的等价路径。需要完整窗口时须声明内存需求。CUDA 流式实现可以分块累计统计量、收集候选，最后统一选一次。将来若提前分块截断，过滤也必须提前。
- **有效数。** 以 `valid_mask` 为准。[返回值](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/constraints/backend.py#L206-L214)可以省略 `valid_counts`，提供时要求 `valid_counts[r] = sum(valid_mask[r]) ≤ K`。[CUDA 内部计数](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/cuda/rec_constrained_topk.py#L450-L458)可能是截断前的合法后继数。四个合法项取前三，返回有效数是三。只有一个合法项，就只有一个有效位。空行不能凭填充值产生子节点。
- **顺序。** 有效全局 ID、父节点、掩码和顺序要逐项相同，对数概率按记录的精度容差比较。候选同分按表序，累计分同分先按请求内父节点和候选次序选出赢家，再按执行需要分组。[动态 Top-K](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/v1/beam/dynamic_width.py#L347-L396)和[按父节点顺序稳定选择](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/ops/beam_kernel.py#L180-L256)不能直接证明同分截断一致。必须验证、改用等价实现或拒绝该组合。对截断后的结果再排序，找不回被丢掉的同分项。
- **算分验收。** 端到端对齐以包含算分修复的版本为准。T1～T3 可以先用固定对数概率验证下游行为。原生 Ascend 表约束计分由 [#1253](https://github.com/vllm-project/vllm-gr/pull/1253) 修复，新 Trie 的对照由后续集成 PR 补齐。

### 3.6 直接调用现有五个函数会走哪条路径

[五个 Python 导出](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/__init__.py#L6-L31)保留原签名。直接调用时按下表执行。3.4 展示的是 Runner 为具体硬件选择的路径，两者可以不同。

| 现有导出 | 输入 → 输出 | 直接调用时怎么分发 |
| --- | --- | --- |
| [`rec_constrained_topk`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/rec_constrained_topk.py#L248-L319) | logits、前缀、表数组、温度、步号和 K → 仅 ID 和对数概率 | 看 `device.type`，选 CUDA、可用的 NPU 实现或 Torch 回退。新绑定另外返回有效位 |
| [`beam_search_group`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/onerec_decode.py#L417-L457) | 父分数、候选、历史、步号和存活数 → token、父索引、分数、分组前缀和、历史 | CUDA 要求存活数等于 W，Torch 可缩窄。存活数与每个父节点的 K 含义不同 |
| [`beam_search_rec_final_select`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/onerec_decode.py#L265-L284) | 同类竞争输入加结果宽度 → token、父索引、分数、历史 | CUDA 或 Torch |
| [`select_unshared_kv`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/onerec_decode.py#L153-L174) | 父映射、KV 列表、块表、分组大小、步号和维度 → 原地更新列表，返回 `None` | Torch |
| [`cache_unshared_kv`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/cache_unshared_kv.py#L122-L140) | KV 块、当前 K/V、块表、步号 → 更新后的两个块 | Torch |

[`torch.library`](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/ops/onerec_decode.py#L580-L617) 为两个 Beam 选择函数注册 CUDA、Composite 和 Meta 实现，为 KV 重排注册 Composite 实现。直接调用 Python 函数不会因此自动选中 xLLM。注册和能否捕图也要分开验证。

### 3.7 采样器和后端各自保留多久

加载后调用 `bind_gr_model_state(model, *, native_state, adapter, deployment_key=None)`。先查部署侧受信任的白名单配置，再查模型的 `get_gr_model_state_cls()`，最后才选兼容的默认实现。显式配置有误直接拒绝。单条请求只传数据。vLLM 的[原生采样器组合](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/v1/worker/gpu/model_states/interface.py#L263-L275)独立绑定。配对检查 `compute_sample_logits` 和原生采样器，确保自行投影的采样器收到正确输入。只有验证输出头等价后才能绕过模型的 `compute_logits`。

**对象的生命周期。** 加载时的适配器持有 Worker 级后端和已验证的能力。第二节的 `bind_table_sampler` 决定使用哪个 Beam 采样器，3.2 的绑定决定它能调用哪些算子。第五节的 `adapter` 是本次调度的视图。跨步保留的函数只能引用仍然有效的资源，不能捕获某一步的 `ctx`、`pending` 或临时缓冲区。换表或重载时先让旧调用完成，再释放旧资源。

K 和 W 分别从[执行视图](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/beam/execution_batch.py#L247-L313)读取。`view.row_owner(r)` 给出该行所属请求和请求内父索引，图执行的填充行留在后端。

固定能力在加载时检查。请求准入时，逐阶段检查表版本、精度、宽度、输入布局、过滤、可选重排和返回数。缺失能力时，在任何更新前拒绝受影响的请求，例如 `backend=ascend stage=terminal missing=pre_top_k_filter`。采样器不能在执行时临时引入未声明的依赖。

## 四、请求附加参数如何只传一次

**首期只传一次。** `BeamBatchItem` 按逻辑输入携带规范化参数。调度器按身份路由。Worker 从 Prefill 的 `session_init.items` 取得参数，交给现有会话持有，Decode 只读取映射。最后一个设备消费者完成后再释放对应代次。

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

每个逻辑输入可以附带一条有版本、类型明确、大小受限的参数记录。下例只展示携带扩展参数的分支。`BeamBatchItemV3` 用于说明拟议的新传输协议，T1c 负责确定字段和兼容版本。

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

<details>
<summary>独立实验 · HSTU 的输入如何对齐候选行</summary>

**Ranking 的传输路径。** 将现有 PR 的 `extra_args["gr_params"]` 转成同一套有类型的请求数据。校验一个合法 UID、`0 < C <= 原始长度`、完整历史对以及后端上限。旧入口若在 `additional_information` 也提供一份，规范化时核对一致性，冲突就拒绝。内部只保留一份规范记录。Ranking 不创建 Beam 会话，也不发 `session_init`。

本次调度按当前请求顺序构造一次 `RankingBatch`。原始偏移记为 `q`，请求 `i` 的候选行是 `[q[i+1]-C_i, q[i+1])`。把这个批次保留在 `ctx.inputs` 里直到结果消费结束。模型独立计算折叠后的注意力偏移。两种偏移不能混用。合并前向参数时只允许声明过的键，与原生参数冲突、代次过期、缺失记录或形状不合法都应在启动相关计算前拒绝。性能探测和预热显式使用模拟输入，不发布用户结果。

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
    requirements = frozenset({"full_window_decode_1", "pre_top_k_filter_decode_2"})

    def __call__(self, ctx):
        source = ctx.source
        step = ctx.metadata.decode_step
        if step == 0:
            source = adjust_logits(source, ctx.options)
        spec = ctx.options.filter_spec if step == 1 else None
        rows = ctx.ops.rec_constrained_topk(source, ctx.request, filter_spec=spec)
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

前向多跑一层时，由 `prepare_inputs` 传 `stage_index` 给模型。修改选择规则时，`custom_sampler` 返回 `TwoStepSampler()`。第一次 Decode 申请完整窗口，模型在归一化前改 logits，保留 ID 映射和真实列。第二次 Decode 只改候选资格。两次都只调用一次完整表约束算子。提前声明需求，适配器就能在调度前拒绝不兼容路径。

Eager 或仅前向图之外的后处理可以直接判断主机元数据。捕图时 Python 分支已经确定。若相同形状下执行的算子不同，需要分图。若只有参数值变化，可以在回放前更新地址稳定的设备张量。保留兼容的分步执行路径，强制要求图执行时不支持就提前拒绝。[Ascend 当前的步号张量](https://github.com/vllm-project/vllm-gr/blob/4347073e5e079c746a2e5fa72b033c4edef35497/vllm_gr/platforms/npu/acl_graph.py#L645-L669)展示了只更新数据的做法。

### Ranking 如何结束请求

这是独立实验的交付要求。先用原生 Pooling 从完整输出中收集候选行，比较 CUDA V2 和原生 Ascend 能否保留相同的请求身份、顺序与异步语义。只有确认存在缺口后，才考虑第二节的 `process_output`。

```mermaid
sequenceDiagram
    participant S as Ranking 调度器
    participant R as Worker
    participant G as 输入准备与候选分数收集
    participant M as 模型
    S->>R: 每个请求的完整输入和已校验参数
    R->>G: 按当次请求顺序准备候选行范围
    G-->>R: RankingBatch 及原始候选行范围
    R->>M: 原生输入加 ranking_batch
    M-->>R: 保留所有候选的逐位置输出
    R->>G: 传入完整的候选输出和行范围
    G-->>R: 返回候选 ID、分数和请求身份
    R->>S: 校验并按请求发布一次
    S->>S: 结束有效请求，新增 token 为零
    R->>R: 最后一个消费者完成后释放这一代资源
```

按请求校验候选数、ID 顺序、分数形状和归属。异步复制完成前保留分数缓冲区。丢弃已取消代次的结果，拒绝有效请求的缺失结果，释放预留资源，不允许退回 token 采样器重试。[PR 将 FP32 分数](https://github.com/vllm-project/vllm-gr/blob/4d5430754f32a691cd648253e732cacb01bdef92/vllm_gr/v1/worker/ranking_common.py#L77-L117)装进 `prompt_logprobs` 并[以 STOP 结束请求](https://github.com/vllm-project/vllm-gr/blob/4d5430754f32a691cd648253e732cacb01bdef92/vllm_gr/v1/core/sched/ranking_scheduler.py#L38-L74)。`max_tokens=1` 和 `prompt_logprobs=1` 是兼容参数。旧格式只在交付边界转换，内部使用按请求分段的候选分数，不赋予 token 对数概率语义。

独立打分实验先评估 [vLLM Pooling](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/v1/worker/gpu/pool/pooling_runner.py#L142-L169) 能否同时满足变长候选、ID 顺序、额外输入、异步交付和原生 Ascend 支持。等价时优先复用。当前 PR 用的是 generate runner，内部结果契约独立于这项选择。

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
    R->>R: 校验所有者和阶段，占用待执行记录
    R->>R: 合并原生输入与声明过的 GR 前向参数
    R->>R: 执行原生前向，准备有序输入行
    R->>M: sampler(ctx)
    M->>A: rec_constrained_topk(source, request, filter_spec=...)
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

**配套脚本同时演示首期 Beam 和扩展方案。** 用 Python 3.10 及以上运行 `python gr_model_state.py`，文件见[配套示例](gr_model_state.py)。示例先检查第三节的投影次数、掩码、温度、同分、填充和空行，再覆盖末步和非末步 Prefill、两次 Decode、先过滤再 Top-K 和末步原始分数保留。其中末步过滤用于演示扩展，首期验收只要求默认 Beam 和末步重排。独立的 Ranking 实验先接收 A 再接收 B，执行时先 B 后 A。B 有一个候选，A 有三个且 ID 重复。原始偏移为 `[0, 3, 10]`，检查区间 `[2, 3)` 和 `[7, 10)`，B 返回 `[.5]`，A 返回 `[.2, .9, .2]`。迟到的 A 第一代清理不能删除第二代。下面的独立算例继续检查 Beam 父节点。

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

下表列出 T2 和 T3 的 Beam 改造点。HSTU 的输入与输出实验沿用前文列出的 [#1146](https://github.com/vllm-project/vllm-gr/pull/1146)、[#1148](https://github.com/vllm-project/vllm-gr/pull/1148) 接入位置，独立于两个 Beam 适配器的交付。

| 改造位置 | T2 · CUDA V2 | T3 · 原生 Ascend |
| --- | --- | --- |
| 模型加载 | [V2 加载包装函数](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/v2/model_runner.py#L29-L48)准备好模型、投影头和算子后，再绑定推荐规则 | 在[创建 `AscendBeamExecution`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/npu/model_runner.py#L203-L219)时，结合本地投影和约束表后端绑定规则 |
| 调用公共采样入口 | 在 [`GPUBeamStageRunner.sample`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py#L937-L984) 中保留待执行记录、取消检查、槽位和形状检查。继续[恢复 Prefill 行顺序并更新已计算 token 数](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/v2/gpu_beam_stage_runner_v2.py#L230-L281) | 在 [`_sample_stage`](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/platforms/npu/beam_runner.py#L403-L449) 中保留待执行记录的所有权和拒绝路径。兼容的约束表分支进入公共函数 |
| 绑定 `ctx.ops.rec_constrained_topk` | 保留[流式投影和预分配输出](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py#L984-L1020)。隐藏状态只投影一次，已有 logits 直接消费 | 将前缀、温度和 `view.expand_per_request(trie_ids)` 传给绑定的选择器。紧凑投影的 ID 只映射一次。保留 SID 词表和无约束路径 |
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

T1a 约定整步执行的边界，T1b 描述算子能力，T4 按设备验证并捕图。模型声明可捕图后，后端还要验证是否具备静态形状、稳定缓冲区和兼容算子。回放过程中不能依赖 Python 读取设备值再决定下一步。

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

## 九、任务拆分与验收

### 9.1 分工和启动顺序

- **首期目标** OneRec 和 MiniOneRec 在 CUDA V2 和原生 Ascend 共用一份表约束采样与末步重排规则。
- **启动顺序** T1a 提供 CPU 用例后，T1b、T1c、T2、T3 并行。两端分别接入 T1b 和 T1c 后做真机验收。
- **分工约定** 下列作者改动均为建议。原 PR 已合入或不便调整时，由我们在对应任务中补齐。勾选框只跟踪本次重构。

<details>
<summary>查看任务依赖图</summary>

```mermaid
flowchart TD
    A["T1a · Beam 契约和 CPU 用例"] --> B1["T1b-1 · 选择接口"]
    A --> B2["T1b-2 · 加载与换表"]
    A --> B3["T1b-3 · 得分与全局 ID"]
    A --> C["T1c · 会话参数传输"]
    A --> G["T2 · CUDA 适配"]
    A --> N["T3 · 原生 Ascend 适配"]
    B1 --> S["将选择器绑定到已准备好的约束表"]
    B2 --> S
    B3 --> S
    S --> GV["CUDA 真机验收"]
    S --> NV["Ascend 真机验收"]
    C --> GV
    C --> NV
    G --> GV
    N --> NV
    GV --> P["共同配置对照与默认启用评估"]
    NV --> P
    F["#1253 · 共享窗口计分"] --> P
```

</details>

### 9.2 T1 公共框架

#### T1a 共享 Beam 接口

- **目标** 两个后端使用同一份采样器，只有 Runner 能提交决策。
- **相关 PR** [#1149](https://github.com/vllm-project/vllm-gr/pull/1149) 按需计算物理行归属和请求内父索引。
- **作者配合** 无需改动，可先用现有执行视图。
- **我们负责**
  - 复用 `GRStageMetadata` 和 `BeamBatchExecutionView`，按请求和代次提供只读上下文。
  - 定义投影输入、默认采样器、`BeamDecision` 和可选末步重排。每次加载只绑定一次 `custom_sampler(default)`。
  - 校验父索引和采样器兼容性，每次调度只允许一个消费者取得执行权。
- [ ] **验收** 两个 CPU 适配器替身运行默认采样及第六节重排，对照[参考实现](https://github.com/vllm-project/vllm-gr/blob/aaadfe6c1b9d5ddb3469c2c20e0a9e4c415ffb8a/vllm_gr/v1/beam/cpu_reference.py#L310-L389)。覆盖末步 Prefill、重复父节点、重复调用和过期回调。

#### T1b-1 表选择接口

- **目标** 两个平台用同一个接口返回全局 ID、模型对数概率和有效位。
- **相关 PR** [#955](https://github.com/vllm-project/vllm-gr/pull/955) 按平台延迟加载算子，供 `check-env` 探测环境。[CUDA](https://github.com/vllm-project/vllm-gr/blob/b8421abba154e6a4c72e0b8e0f0703c1a416e64a/vllm_gr/ops/cuda/bundle.py#L706-L717) 返回有效位和计数，[Ascend](https://github.com/vllm-project/vllm-gr/blob/b8421abba154e6a4c72e0b8e0f0703c1a416e64a/vllm_gr/platforms/npu/ops/bundle.py#L376-L422) 返回两个张量。
- **作者配合** 无需改动。[统一环境探测](https://github.com/vllm-project/vllm-gr/pull/955#pullrequestreview-6506275625)可独立推进。
- **我们负责**
  - 基于 [#953](https://github.com/vllm-project/vllm-gr/issues/953) 的平台分工，复用 `GRPlatform`、现有工厂和 `ConstraintBackend.select_request`，实现第 3.2 节的 `BoundOps.rec_constrained_topk`。
  - 后端按根表和词表映射转换 `SelectionResult`。执行前检查投影、精度、布局、过滤和图能力。
- [ ] **验收** 首个真实调用方与接口一起交付，任选 T2-1 或 T3-1 加 T3-2。保留五个旧导出和融合路径。

#### T1b-2 加载与换表

- **目标** 会话始终使用同一代约束表和投影资源。
- **相关 PR**
  - [#1014](https://github.com/vllm-project/vllm-gr/pull/1014) 草稿把资源管理移入具体 Runner，首次加载与换表共用[加载入口](https://github.com/vllm-project/vllm-gr/blob/9580c05d0ce237aca0c099e0146229ee2d86de34/vllm_gr/v1/worker/model_runner_patch.py#L84-L113)。
  - [#1086](https://github.com/vllm-project/vllm-gr/pull/1086) 提供当前原生 Ascend Runner。
- **作者配合** 无需改动。旧目录到当前后端的适配由我们负责。
- **我们负责**
  - 适配 CUDA V2 和原生 Ascend，加载与换表沿用相同的词表策略。
  - 投影、表、工作区和选择器就绪后一起发布。失败时保留旧版本，最后一个消费者退出后释放旧资源。
- [ ] **验收** 覆盖换表成功、预热失败回滚、换表后旧回调迟到。

#### T1b-3 候选计分与词表边界

- **目标** 相同输入在两端选出相同候选，模型分数可直接比较。
- **相关 PR**
  - [#1253](https://github.com/vllm-project/vllm-gr/pull/1253) 在共享窗口内排除填充后归一化，再给合法候选计分。
  - [#1153](https://github.com/vllm-project/vllm-gr/pull/1153) 用运行时词表大小限定合法 ID，区分逻辑词表和投影宽度。
- **作者配合** 无需改动。新 Trie 格式的适配单列在 9.5。
- **我们负责**
  - 统一全量、紧凑和流式输入的 ID、有效位、有效数和同分规则，复用 `SelectionRequest` 和 `SelectionResult`。
  - 每次只选一次，隐藏状态只投影一次，已有 logits 直接复用。不支持的过滤在写状态前拒绝。
- [ ] **验收** [单个合法子节点用例](https://github.com/vllm-project/vllm-gr/pull/1253#issuecomment-8016920827)排除填充后由 token `101` 胜出，两个平台的分数在约定容差内。

#### T1c 请求参数与结果交付

- **目标** 每个输入只传一次参数，离线、HTTP 和 gRPC 返回相同的路径顺序和原始分数。
- **相关 PR**
  - [#1231](https://github.com/vllm-project/vllm-gr/pull/1231) 提供 GR EngineCore 生命周期，覆盖 [#1126](https://github.com/vllm-project/vllm-gr/pull/1126) 草稿中重叠的部分。
  - [#1238](https://github.com/vllm-project/vllm-gr/pull/1238) 由 [GR 客户端](https://github.com/vllm-project/vllm-gr/blob/e10ce9bd0ef0e57e01d8400b98e2e9ddd703b9d5/vllm_gr/entrypoints/beam_search/client.py#L300-L455)提交、中止和清理会话，保留原结果格式。
  - [#1025](https://github.com/vllm-project/vllm-gr/pull/1025) 传递 gRPC 候选宽度。[#987](https://github.com/vllm-project/vllm-gr/pull/987) 处理宽度继承。
  - [#1178](https://github.com/vllm-project/vllm-gr/pull/1178) 回放 v2 请求与结果。[#1194](https://github.com/vllm-project/vllm-gr/pull/1194) 管理用户 KV。
- **作者配合** [#1238](https://github.com/vllm-project/vllm-gr/pull/1238) 若注册或清理时会丢失输入记录，请保留规范化后的记录。
- **我们负责**
  - 按第四节增加带版本的逐输入参数和代次检查。由现有会话持有缓冲区，Decode 只读映射。
  - 无参数时保留 v2 编码，旧端不支持扩展时明确拒绝，用户 KV 独立释放。
- [ ] **验收** 三个入口均用两份不同参数验证拆批、Prefill 换序、变宽、复制中取消和槽位复用。

### 9.3 T2 与 T3 后端接入

#### T2-1 CUDA 采样接入

- **目标** 让 CUDA V2 的表约束分支调用 `sampler(ctx)`。
- **相关 PR**
  - [#955](https://github.com/vllm-project/vllm-gr/pull/955) 提供 CUDA 算子封装。
  - [#1149](https://github.com/vllm-project/vllm-gr/pull/1149) 提供物理行归属。
- **作者配合** 无需改动。
- **我们负责**
  - 加载时绑定 T1b 选择器，在 [`GPUBeamStageRunner.sample`](https://github.com/vllm-project/vllm-gr/blob/e4ac47261690a775144b6757352ad3a3ceab9816/vllm_gr/v1/worker/cuda/gpu_beam_stage_runner.py#L937-L1075) 构造上下文。
  - 流式隐藏状态接 `head.select`，已有投影接 `select_out_unchecked`。保留预分配输出检查和表版本。
- [ ] **验收** 两条路径都保留 Prefill 行序、前缀命中、已计算 token 数和多 Trie 路由。

#### T2-2 CUDA 状态推进与末步重排

- **目标** 每次调度只推进一次 Beam，末步跳过后继 KV 重排。
- **相关 PR**
  - [#1019](https://github.com/vllm-project/vllm-gr/pull/1019) 合批更新多个请求的 Beam 状态，使用请求内父索引。
  - [#960](https://github.com/vllm-project/vllm-gr/pull/960) 对固定宽度末步和父索引未变化的步骤跳过多余 KV 重排。
- **作者配合**
  - [#1019](https://github.com/vllm-project/vllm-gr/pull/1019) 将 `is_last_stage` 传入 `_advance_batched`，补批处理末步用例。
  - [#960](https://github.com/vllm-project/vllm-gr/pull/960) 在 `BeamBatchSearchRunner.advance` 将 `is_last_stage` 传给单请求更新，覆盖单请求末步。
- **我们负责**
  - 校验并取得决策执行权，适配定宽和变宽的初始化与推进。保留后端已完成的 KV 重排。
  - 末步对 W 条路径、分数和历史做同一置换，再截取 N 条。
- [ ] **验收** 单请求和合批末步均无后继 KV 重排，输出保持自定义顺序。

#### T2-3 CUDA 兼容性验证

- **目标** 现有 CUDA 优化和其他生成路径保持原行为。
- **相关 PR**
  - [#901](https://github.com/vllm-project/vllm-gr/pull/901)、[#692](https://github.com/vllm-project/vllm-gr/pull/692) 都把 KV 直接写入下一块 Decode 缓冲区。
  - [#1020](https://github.com/vllm-project/vllm-gr/pull/1020) 用双缓冲异步暂存输入，融合阶段切换算子。
  - [#1263](https://github.com/vllm-project/vllm-gr/pull/1263) 按 SID 阶段限制投影范围。
  - [#1276](https://github.com/vllm-project/vllm-gr/pull/1276) 校准精确选择算法。[#1317](https://github.com/vllm-project/vllm-gr/pull/1317) 校准词表投影预算。
- **作者配合** 无需改动。各优化独立推进。
- **我们负责** 验证 K/V 合写与分写，直接写入下一缓冲区只计一次重排。核对前向与完成事件顺序。
- [ ] **验收** 重复父节点的子路径能独立写入。普通生成、无约束选择和 SID 分阶段投影通过回归。

#### T3-1 原生 Ascend 采样接入

- **目标** 在原生 Ascend 的表约束分支调用与 CUDA 相同的采样器。
- **相关 PR**
  - [#1086](https://github.com/vllm-project/vllm-gr/pull/1086) 提供原生 Runner。
  - [#1202](https://github.com/vllm-project/vllm-gr/pull/1202) 分离 GR 平台入口与 Beam 执行、约束和投影实现。
- **作者配合** [#1202](https://github.com/vllm-project/vllm-gr/pull/1202) 若移动采样入口，请标明迁移后的对应位置。
- **我们负责**
  - 在 `gr/platform.py` 侧完成平台发现和绑定。张量布局和执行留在设备后端。
  - 在目标分支的 [`AscendBeamExecution._sample_stage`](https://github.com/vllm-project/vllm-gr/blob/e4ac47261690a775144b6757352ad3a3ceab9816/vllm_gr/platforms/npu/beam_runner.py#L406-L485) 接入 `sampler(ctx)`。
- [ ] **验收** 仅表约束分支进入共享采样器，保留取消、拒绝和待执行记录的归属。

#### T3-2 Ascend 根表路由与计分

- **目标** 把请求的根表映射到父节点行，并返回符合 T1b-3 的候选。
- **相关 PR**
  - [#1203](https://github.com/vllm-project/vllm-gr/pull/1203) 用带 `HostRoots` 的 [`SelectionRequest`](https://github.com/vllm-project/vllm-gr/blob/92038c893c0e05ac07d14e99a01cde8a39211e11/vllm_gr/platforms/npu/beam_runner.py#L440-L462) 复用原生选择器。
  - [#1253](https://github.com/vllm-project/vllm-gr/pull/1253) 统一计分窗口。[#1153](https://github.com/vllm-project/vllm-gr/pull/1153) 限定有效词表。
- **作者配合** [#1203](https://github.com/vllm-project/vllm-gr/pull/1203) 保留该请求形式，覆盖交错根表用例。
- **我们负责** 接入 T1b 选择器。根表只展开一次，全量和索引投影都只恢复一次全局 ID。
- [ ] **验收** 验证交错 Trie、填充、温度、前缀命中和用户 KV。SID 分阶段与无约束路径保持原行为。

#### T3-3 Ascend 状态推进与算子切换

- **目标** 普通路径和加速路径执行同一个决策，保持末步输出一致。
- **相关 PR** [#1288](https://github.com/vllm-project/vllm-gr/pull/1288) 在加载层把六个算子调用映射到 ops-rec，处理名称和参数顺序。
- **作者配合** 无需改动。算子库切换留在加载层。
- **我们负责**
  - 适配普通与加速推进，保留后端私有结果、局部父索引、分组前缀和及后缀 KV 缓冲区切换。
  - 在 `_pack_terminal` 截取 N 条前重排 W 条，异步复制完成后再释放。
- [ ] **验收** 用一个支持加速的形状对照普通路径，再测一个不支持的形状。记录实际算子库，切换时无需改模型规则。

### 9.4 本轮完成条件

- **结果** 两端使用同一采样器和真实打包路径。固定分数可先验证状态推进，最终对照需包含 [#1253](https://github.com/vllm-project/vllm-gr/pull/1253) 的计分修复。
  - 第六节取 `K = 3`、`W = 2`，核对父行 `[0, 0, 2, 2]` 和子路径独立写入。
  - `N = 1` 时 A 返回 Y（−1.10），B 返回 X（−1.00）。`N = 2` 时 A 返回 Y、X，B 返回 X、Y。交换输入顺序复测。
  - xLLM 另选满足融合条件的形状对照普通路径。
- **状态** 每次成功调度只提交一次，发布一份回执。
  - 注入重复消费、取消、换表和重载。写入前失败要保留原历史，可能写入后失败要终止并排空会话。
  - 检查重复 KV 重排、跨代次释放和部分成功。
- **回归** 覆盖同分、空行、有效数不足、非有限排序键和支持的 FP16、BF16 组合。
  - 核对 ID、掩码、计数、父历史、顺序与分数容差。按相同设备、形状、精度和模式对照基线。
  - 附提交、命令、算子库、回退或跳过原因、时延分布、峰值显存和内核轨迹。新增同步、重复投影和工作区单独记录。稳定超预算时暂缓默认启用。

### 9.5 独立后续工作

#### Trie 新格式计分

- **目标** 在 T1b-3 之后验证新格式，首期保留现有表深度。
- **相关 PR** [#1203](https://github.com/vllm-project/vllm-gr/pull/1203) 支持 3～6 个 token 的定长 Trie。[#1204](https://github.com/vllm-project/vllm-gr/pull/1204) 按 SID 深度回放图。
- **作者配合** 无新增要求。
- **我们负责** 另开 PR 让 Eager 和回放都按 [#1253](https://github.com/vllm-project/vllm-gr/pull/1253) 的共享窗口计分，避免单个合法子节点被归一化为对数概率 0。
- **验收** 两种格式在含填充的单子节点用例中都选出 `101`。

#### HSTU 候选打分实验

- **目标** 验证[原生 Pooling](https://github.com/vllm-project/vllm/blob/86057816a993ee69884bd171e6dc5def9497b5ac/vllm/v1/worker/gpu/pool/pooling_runner.py#L142-L169) 能否按输入顺序返回所有候选分数。
- **相关 PR**
  - [#1143](https://github.com/vllm-project/vllm-gr/pull/1143)、[#1144](https://github.com/vllm-project/vllm-gr/pull/1144) 提供注意力后端与模型。[#1146](https://github.com/vllm-project/vllm-gr/pull/1146)、[#1148](https://github.com/vllm-project/vllm-gr/pull/1148) 分别接入 CUDA 和原生 Ascend。
  - [#1147](https://github.com/vllm-project/vllm-gr/pull/1147) 提供权重转换和离线示例。[#1152](https://github.com/vllm-project/vllm-gr/pull/1152) 提供指南。
- **作者配合** 无需改动。
- **我们负责** 传递 `uid` 和 `candidate_num`，验证能否替代[现有方案](https://github.com/vllm-project/vllm-gr/blob/4d5430754f32a691cd648253e732cacb01bdef92/vllm_gr/v1/core/sched/ranking_scheduler.py#L23-L74)的 `prompt_logprobs` 和占位 token 清理。有缺口再评估 `process_output`。
- **验收** 按第六节先接收 A、B，再执行 B、A。保留重复 ID 和全部 FP32 分数，只完成一次，零新增 token。覆盖非法历史、缺失分数和复制中取消。

#### T4 整步 Decode 图

- **目标** 各端完成 T2 或 T3 后，捕获从前向到状态提交的完整一步。
- **相关 PR** [#1204](https://github.com/vllm-project/vllm-gr/pull/1204) 提供定长 Trie 图回放示例。
- **作者配合** 无需改动。
- **我们负责** 按 8.1 接入 CUDA Graph 或 ACL Graph，验证布局变化、换表、取消、捕图失败与回退。
- **验收** 仅前向 → 整步 → 仅前向，共三次更新、三份回执、两次外层采样。记录覆盖率、启动开销、时延和显存。

#### T5 普通生成转 Beam

- **目标** T1a 后开始设计，同一请求只准入一次，切换时保留 ID 和 KV。
- **相关 PR**
  - [#612](https://github.com/vllm-project/vllm-gr/pull/612) 将 CUDA 词表投影限定在 Beam 阶段。
  - [#1291](https://github.com/vllm-project/vllm-gr/pull/1291) 在 Ascend 思考结束后重新 Prefill。
- **作者配合** 无需改动。
- **我们负责** 按 8.2 单独实现调度切换、分批、等待上限和 KV 交接，只计算未缓存后缀。
- **验收** 无需前端重提，Beam 只初始化一次。验证草稿被拒、独立取消、槽位复用、切换时延和吞吐。

#### 独立推进的工作

- **MiniOneRec** [#1266](https://github.com/vllm-project/vllm-gr/pull/1266) 提供精度评测，[#1267](https://github.com/vllm-project/vllm-gr/pull/1267) 设置 CUDA 精度默认值，[#1287](https://github.com/vllm-project/vllm-gr/pull/1287) 接入原生 Ascend。
- **其他功能** [#934](https://github.com/vllm-project/vllm-gr/pull/934) 负责 IID 采样，[#1188](https://github.com/vllm-project/vllm-gr/pull/1188) 和 [#1277](https://github.com/vllm-project/vllm-gr/pull/1277) 负责混合模型支持。GPU 目录调整 [#1230](https://github.com/vllm-project/vllm-gr/issues/1230)、SID 排除、新内核与其他硬件迁移单独推进。

*本文由 OpenAI Codex 协助整理。任务和验收项均为计划，设备结果另行验证。*
