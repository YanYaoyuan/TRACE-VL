# TRACE-VL 核心模型主线

更新：2026-12-07。旧13GiB/rank8实验已停止；用户已授权新r32配方短验证通过后自动长训练。

## 当前P0：新r32配方，短验证后自动长训练

用户在停止旧13GiB/rank8运行后，已明确授权快速准备下一轮，并在短验证无问题后直接进入长训练。执行[新r32计划](r32_20261207.md)：约6,119万可训练参数、39GiB上限、真实microbatch2/4、复用相同16K数据与缓存，两组同步升级。目前新源码正在实现；旧运行继续保持停止，不恢复其自动队列。

## 旧运行停止记录

13GiB上限是沿用早期共享GPU配方的设置，未按本次四卡可用资源调整。用户明确要求停止后，控制器、四卡训练组及SwanLab旁路进程均已正常结束，无强制kill。Capacity日志保留至278步，最近完整可恢复checkpoint为256步，4个文件的SHA均核验通过；Protected正式训练和最终评测尚未开始。没有新训练或自动重启授权。停止凭证：`/data/yyy/tracevl-runs/protected-state-scale20k-20261207-001/user-stop-20261207.json`。用户建议后续按39GB上限重新考虑资源配方，当前未启动新实验。

## 目标与此前状态

交付一个经过真实视频 QA 联合训练、具有可验证核心结构收益的视频理解模型，完成公开 benchmark 对比和论文。Mage-VL、MOSS-VL 是外部比较对象；架构收益通过同起点、同数据的模型对照建立。

已有 Qwen3.5-4B 原生 full/grid 的 LM-LoRA-only 基线。新的 P0 实现已落在 `research_proposals/protected_state_core_20261205`：包含原生核心算子、模型 factory、QA 联合训练、生成、checkpoint 保存/加载，以及识别新模块的 OVO 评测入口。**核心结构、真实 QA 联合训练和配对公开评测均已完成；当前缺口是稳定且有实际意义的结构收益。**

本轮已经完成，执行源码为 `c862edc5438513b39eadf8ff1a60e1518e160162`，A100 stage003 于12月5日21:00:48（北京时间）结束。Capacity 与 Protected 均完成256步真实 QA 训练和3035条 OVO 评测，两个最终 checkpoint 已保存。**Protected 52.59%，Capacity 52.17%，差值+0.42个百分点，视频源配对95%区间[-0.16,+1.00]；目前是小幅正向估计，尚未确立稳定结构收益。** [完整结果](../../reports/protected-state-core-20261205/RESULTS_20261205.md)。该轮结果已归档；12月7日用户已授权新的16K配对QA扩训，旧的暂停训练约束在此范围内解除。告警head仍不实施、不训练。

已完成的三路读取对照在执行上关闭。其结果和限制保留为设计约束，不再把旧证据定位、逐题回查或重新复算设成新模型实现和训练的前置条件。旧局部细节恢复机制仍未证明，不提前写成方法贡献。

## 已实现的候选和匹配基线

在原生 Gated DeltaNet 的第24–26层接入 QA 阶段的读取干预，保留原生视觉前缀路径。层位置是事先固定的工程选择，尚无因果定位结论。

- **Protected 候选：** 在最后一个视觉结束 token 处保留前缀矩阵 E；随后从零初始化问题暂存矩阵 Q，问题处理时 E 不被写入覆盖，但仍保持 QA 梯度连接。复用原生投影和因果卷积，以 Q 的读取和 qE 构成候选读出。
- **Capacity 基线：** 对原生读出进行匹配的动态逐头缩放。两臂均使用零初始化的 `Linear(hidden→value_heads)` 门，在原生逐头 RMSNormGated 之后、out_proj 之前生效；门依赖当前 token 的隐藏状态。
- **公平性边界：** 两臂的门参数量、共同父 checkpoint、数据顺序和训练配方匹配；Protected 额外的 E/Q 状态及计算量没有匹配，必须单列。E/Q 仅属于每个新问题的缓存，不宣称已经实现持续流式记忆。

已有相关工作覆盖视觉递归记忆和问题分叉，因此当前定位是一个待检验的原生核心读出原型，新颖性和有效性均未确立。

## 原执行顺序（现已停止）

以下为已停止的原计划，不能据此自动启动训练、候选组或评测。

本轮P0为[16K有效QA配对扩训计划](scale20k_20261207.md)。扩大数据与训练预算，架构和输入预算保持固定；同时衡量模型整体能力和Protected相对Capacity的差值。

| 优先级 | 当前工作 | 交付 |
|---|---|---|
| P0 | 现有数据池扩容与冻结 | 16,384条唯一合格QA（通用/时序各8,192）、512条来源隔离开发QA、媒体索引和实际数据证明 |
| P0 | 新训练合同与四卡接线 | 独立proposal/release，复用算子证明，对新数据/调度做必要四卡短流程 |
| P0 | Capacity / Protected 正式训练 | 共同grid256起点、零门、新优化器；相同顺序、global16，每组1,024步 |
| P1 | 完整配对评测 | 固定最终checkpoint、OVO两组各3,035条、全部任务和来源配对区间 |
| P1 | 论文与迁移评测 | 如实报告扩大配方和结构差值，后续推进StreamingBench |

已实查混合池39,997条，其中时序9,997条；因此冻结16,384条/1,024步，不重复样本凑数。沿用最多128实际帧、旧历史4×4、最近两块dense；LoRA2e-5、门2e-4、seed17、4卡micro1累积4。复用能精确匹配的旧视觉缓存。开发数据按来源与旧训练/公开评测隔离，不用OVO中间挑选训练长度。正常/异常/危险head本轮不混入。

新代码与输出使用 `research_proposals/protected_state_scale20k_20261207` 和独立A100运行目录，不覆盖12月5日实验。源码c4f987c已在A100进入正式四卡训练：媒体全部通过，新入口与缓存6项CPU检查、两组各2步四卡短流程及配对检查通过；Capacity正式更新已达到3/1,024步，Protected正式训练随后自动衔接，再进行最终评测。详见本轮计划的实际启动记录。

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
