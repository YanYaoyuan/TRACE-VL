# TRACE-VL 核心模型主线

更新：2026-12-05。用户本轮纠偏优先于归档计划。

## 目标与当前缺口

交付一个经过真实视频 QA 联合训练、具有可验证核心结构收益的视频理解模型，完成公开 benchmark 对比和论文。Mage-VL、MOSS-VL 是外部比较对象；架构收益通过同起点、同数据的模型对照建立。

当前已有 Qwen3.5-4B 原生 full/grid 基线、合格训练数据、视觉特征缓存、可恢复四卡训练和完整本地 OVO 协议。**当前 full/grid 路径只训练 LM LoRA，没有启用新的核心模块。最大的缺口是一套实际实现、可联合训练的新结构，以及它相对匹配基线的模型收益。**

已完成的三路读取对照在执行上关闭。其结果和限制保留为设计约束，不再把旧证据定位、逐题回查或重新复算设成新模型实现和训练的前置条件。旧局部细节恢复机制仍未证明，不提前写成方法贡献。

## 当前执行顺序

| 优先级 | 工作 | 必须交付 |
|---|---|---|
| P0 | 收敛一个候选结构并实现 | 明确的前向计算、模型 factory、训练参数、checkpoint 保存/加载与生成路径；新颖性比较同步进行 |
| P0 | 接入真实 QA 联合训练 | 答案损失同时更新 LM LoRA 和新增模块；一次必要的真实 TRAIN 短流程通过后，进入匹配训练 |
| P0 | 完成候选与基线的配对训练 | 共同父 checkpoint、合格 TRAIN 数据、样本顺序、训练预算和选模规则；两个真实最终 checkpoint |
| P1，并行 | 接好公开评测与论文 | 复用现有 OVO 接口，推进独立 StreamingBench 接入；Methods 跟随实际代码，Results 跟随配对 checkpoint |
| P1 | 依据新模型结果扩大或更换方法 | 用 QA 成绩、当前感知代价和计算成本作决定；无收益则更换结构，不继续扩同一失败配方 |

下一交付是**可训练核心模块及其配对训练入口**。结构尚未冻结，训练尚未启动；不能把执行计划写成已完成模型。

## 实现接口与可复用资产

- 当前训练入口：`research_proposals/full_history_training_20261202/model/src/trace_vl/core_vlm/train.py::run()`。
- 当前四卡启动入口：同 proposal 的 `orchestration/controller.py::train_command()`。
- 原生输入路径：`native_recent.py::make_native_qa()`、`native.py::NativeVideoQALoss.prefix()`；答案 CE 由 `qa.py::VideoQALoss` 提供。
- 新模块接收现有视觉 token/grid/frame_times，接入 QA 网络前向和生成路径。冻结视觉特征可复用；可训练模块输出不得作为脱离计算图的缓存。
- 现有 full-history 合同明确限定 LoRA only。新增模块必须使用明确的新 factory/release/训练合同，不能直接冒用该合同，也不能把归档 CCM/T2 改名当作新方法。
- 直接复用已合格 TRAIN 清单、缓存和评测适配器，不重新扫描 NAS 或重做已完成数据准备。

## 执行纪律与汇报

1. 只推进一个候选和必要的匹配基线。新增诊断必须解决新实现中的具体阻塞，并有明确结束条件。
2. 工程验证聚焦真实 QA 梯度、参数实际更新、保存/恢复和推理正确性；完成后进入模型训练。
3. 历史结果默认复用。仅在发现具体错误、协议变化或不可复现时重查对应部分，不重复全套复核。
4. 进展首先报告结构代码、实际训练步数、checkpoint、公开 QA 成绩与成本；检查项数量不是模型进展。
5. A100 承担测试、媒体处理和模型运行；作者机不运行项目测试、lint 或模型。已有非本任务 GPU 进程不得停止。
6. 论文只使用已实现、已训练、已评测的贡献；已用于设计的 OVO 不再冒充未触碰的确认集。

## 参考记录

- [同权重三路读取结果](../../reports/official-history-triad-20261204/COMPLETED_20261205.md)
- [既有训练与 checkpoint](../../reports/full-history-training-20261202/COMPLETED_20261203.md)
- [当前模型实现合同](../../reports/next-core-architecture-20261204.md)
- [论文执行计划](../../paper/execution.md)
- [截至本次纠偏的完整历史](mainline_history_through_20261205.md)，只作归档，不是当前任务队列。
