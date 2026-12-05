# TRACE-VL 核心模型主线

更新：2026-12-05。用户本轮纠偏优先于归档计划。

## 目标与当前状态

交付一个经过真实视频 QA 联合训练、具有可验证核心结构收益的视频理解模型，完成公开 benchmark 对比和论文。Mage-VL、MOSS-VL 是外部比较对象；架构收益通过同起点、同数据的模型对照建立。

已有 Qwen3.5-4B 原生 full/grid 的 LM-LoRA-only 基线。新的 P0 实现已落在 `research_proposals/protected_state_core_20261205`：包含原生核心算子、模型 factory、QA 联合训练、生成、checkpoint 保存/加载，以及识别新模块的 OVO 评测入口。**核心结构已实现；当前缺口是完成真实 QA 准入、配对训练并证明模型收益。**

当前执行的不可变源码为 `c862edc5438513b39eadf8ff1a60e1518e160162`，位于 A100 的 `/data/yyy/tracevl-protected-state-core-20261205-003`。截至12月5日18:10（北京时间）：单卡双臂各两次真实 QA 更新和四卡双臂 CP2 均已通过，两个工程 checkpoint 已保存。新增门和 LoRA 的梯度、实际参数更新、缓存生成及保存恢复已验证。**正式四卡 Capacity 已完成2/256步，Protected 的256步在同一队列随后执行；最终 checkpoint 与公开模型效果仍未产生。** stage002 的首次 CUDA GEMM 环境错误已在 stage003 修复，模型代码和训练配方未改变。

已完成的三路读取对照在执行上关闭。其结果和限制保留为设计约束，不再把旧证据定位、逐题回查或重新复算设成新模型实现和训练的前置条件。旧局部细节恢复机制仍未证明，不提前写成方法贡献。

## 已实现的候选和匹配基线

在原生 Gated DeltaNet 的第24–26层接入 QA 阶段的读取干预，保留原生视觉前缀路径。层位置是事先固定的工程选择，尚无因果定位结论。

- **Protected 候选：** 在最后一个视觉结束 token 处保留前缀矩阵 E；随后从零初始化问题暂存矩阵 Q，问题处理时 E 不被写入覆盖，但仍保持 QA 梯度连接。复用原生投影和因果卷积，以 Q 的读取和 qE 构成候选读出。
- **Capacity 基线：** 对原生读出进行匹配的动态逐头缩放。两臂均使用零初始化的 `Linear(hidden→value_heads)` 门，在原生逐头 RMSNormGated 之后、out_proj 之前生效；门依赖当前 token 的隐藏状态。
- **公平性边界：** 两臂的门参数量、共同父 checkpoint、数据顺序和训练配方匹配；Protected 额外的 E/Q 状态及计算量没有匹配，必须单列。E/Q 仅属于每个新问题的缓存，不宣称已经实现持续流式记忆。

已有相关工作覆盖视觉递归记忆和问题分叉，因此当前定位是一个待检验的原生核心读出原型，新颖性和有效性均未确立。

## 当前执行顺序

| 优先级 | 工作 | 当前交付与下一证据 |
|---|---|---|
| P0 | 新算子与完整模型路径 | 已实现并冻结；执行源码 `c862edc`，A100 stage003 |
| P0 | 真实 QA 工程准入 | 已通过单卡双臂真实 QA 两步、零门原生一致性、缓存生成与 checkpoint 往返 |
| P0 | 四卡工程及正式配对训练 | 四卡双臂 CP2 已通过；正式 Capacity 2/256，Protected 排队；目标仍为双臂256步和两个最终 checkpoint |
| P1，并行 | 完整公开 QA 与论文 | 新模块感知的 OVO 入口已实现；最终 checkpoint 通过 TRAIN 公共提示 smoke 后，再运行双臂各3035题；独立 StreamingBench 接入并行推进 |
| P1 | 依据新模型结果扩大或更换方法 | 用配对 QA、当前感知表现及成本决定，不继续扩大未证明有效的结构 |

冻结配方为同一 grid256 父模型、合格的平衡4096条 TRAIN、seed17、最多128帧的原生实际采样、grid4历史压缩及最后两个 dense block；实际帧数逐条记录，双臂相同。四卡每卡 microbatch1、累积4次，全局 batch16，两臂各256次更新；LM LoRA 学习率2e-5，新增门2e-4，使用新的优化器和梯度 checkpointing。当前与已有任务共享 A100，每进程 PyTorch 内存上限13GiB；不等待空卡，也不停止其他任务。以上是执行配方，不能代替已完成训练的证据。

## 实现接口与可复用资产

- 新算子：`model/src/trace_vl/core_vlm/protected_state.py`、`protected_state_torchops.py`。
- 新模型 factory 和加载：`protected_state_native.py::make_protected_state_qa()`、`protected_state_training.py::load_trained_model()`。
- 新训练和真实 QA 探针：`protected_state_train.py`、`protected_state_probe.py`；编排入口为新 proposal 的 `orchestration/controller.py`。
- 新 checkpoint 感知的公开评测：`evaluation/evaluate_official.py`、`evaluation/score_official.py`。不能用旧 LoRA-only loader 冒充新模块加载。
- 冻结视觉特征及已合格 TRAIN 清单、缓存、编码视频和公开提示协议直接复用。新增模块、问题暂存状态和 LM 输出保持训练图连接；不重新扫描 NAS 或重做旧数据准备。
- 新 proposal 使用明确的新 release 和训练合同，旧 full-history 的 LoRA-only 合同不替代新模型准入。

## 执行纪律与汇报

1. 只推进一个候选和必要的 Capacity 匹配基线。新增诊断必须解决新实现中的具体阻塞，并有明确结束条件。
2. 工程验证聚焦真实 QA 梯度、参数实际更新、保存/恢复和推理正确性；通过后进入配对模型训练。
3. 历史结果默认复用。仅在发现具体错误、协议变化或不可复现时重查对应部分，不重复全套复核。
4. 进展首先报告结构代码、实际训练步数、checkpoint、公开 QA 成绩与成本；检查项数量不是模型进展。
5. A100 承担测试、媒体处理和模型运行；作者机不运行项目测试、lint 或模型。已有非本任务 GPU 进程不得停止。
6. 论文只使用已实现、已训练、已评测的贡献；已用于设计的 OVO 不再冒充未触碰的确认集。HLD 的正确弃答不能直接解释为恢复旧帧局部细节。

## 参考记录

- [实际实现的 Methods 原型](../../paper/protected_state_method_prototype_20261205.md)
- [新核心模型执行协议](../../research_proposals/protected_state_core_20261205/orchestration/README.md)
- [同权重三路读取结果](../../reports/official-history-triad-20261204/COMPLETED_20261205.md)
- [既有训练与 checkpoint](../../reports/full-history-training-20261202/COMPLETED_20261203.md)
- [架构设计约束](../../reports/next-core-architecture-20261204.md)
- [论文执行计划](../../paper/execution.md)
- [截至本次纠偏的完整历史](mainline_history_through_20261205.md)，只作归档，不是当前任务队列。
