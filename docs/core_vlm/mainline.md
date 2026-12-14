# TRACE-VL 核心模型主线

更新：2026-12-14。主线是核心结构与视频 QA 联合训练、公开评测和论文。

## 当前已核实状态：12月14日

[英文评审汇总：近期实验、完整结果与待讨论思路](research_review_20261214.md)。A100于12月14日13:59复核：两组学成writer的512题QA评测已于12月9日21:46正常完成，不再处于等待GPU状态。固定512题、404来源等权：grid4 89.480%、mean writer 88.366%、upper-tail writer 87.376%；两者相对grid4分别−1.114pp[−3.218,+1.114]和−2.104pp[−4.084,−0.248]。主选项NLL收益均未建立正向优势；tail的准确率下降是未多重校正的次指标回退信号。

本轮真实writer预训练和冻结reader评测均已完成；尚未运行新压缩器的QA联合训练或全局尾部QA目标，也未形成公开榜单/独立StreamingBench/三档告警结果。本次只汇总、核对和提交评审材料，没有启动新模型作业。完成证据见[完整报告](../../reports/research-review-20261214/learned-qa-report.json)和[新状态快照](../../reports/research-review-20261214/a100-status-snapshot.json)。

## 最新完成结果：12月9日01:59

受限历史通道的两臂均完成1,024步、各16,384条唯一QA；固定128-dev里程碑、最终512-dev四格和每组3,035条OVO均已完整计分，控制器正常结束。不是中断或提前停止。

最终512-dev按404个来源等权：FullFA两组均90.47%；DropOldVisualFA下Capacity87.50%、Protected87.62%，P−C+0.124pp，95%区间[−1.485,+1.733]。主NLL收益(C−P)为−0.001462，区间[−0.013087,+0.010272]。两臂从FullFA切到受限FA均下降约3pp，当前E/Q未显示补偿优势。

OVO完整宏平均：Capacity51.17%、Protected50.74%，P−C−0.436pp，来源字节簇配对95%区间[−1.161,+0.302]；Backward+0.070pp、Realtime−0.787pp、Forward−0.589pp，类别区间均跨零。单训练种子、OVO已开发暴露，不能视为独立确认或宣布两模型等价。

决定：保留本轮权重、完整输出和强FullFA参照，不继续原样扩大这套E/Q训练。下一方法需针对信息读取提出具体变化与配对验证；此次状态核对未启动新训练。告警JEV head仍仅为汇报提案。详见[完成结果](../../reports/history-channel-training-20261209/summary.json)、[完整OVO聚合](../../reports/history-channel-training-20261209/official-report.json)、[512-dev四格](../../reports/history-channel-training-20261209/final-dev-report.json)。

## 12月9日最新执行：空间压缩对照与writer预训练已完成

11:34完整512题×5个policy/seed单元计分结束。404来源等权原始贪心QA：grid4 89.48%、随机细节88.57%、残差细节88.00%；相对grid4差值−0.91pp与−1.49pp，配对95%区间分别[−2.68,+0.91]与[−3.71,+0.87]。主选项NLL也未显示正向收益。这是冻结reader下的机械对照，不是两个学成writer的QA结果，也不能据此断言学习型压缩无效。

自动队列已于12:30正常完成：32个TRAIN来源、32组完全相同观察、83条原始QA，两个固定旧step×16空间区域，生成2,656个区域删除NLL及83个full-native参考。mean与upper-tail writer各完成256步，参数333,313，同初始化、优化器配方和实际组顺序一致。原语言模型权重冻结，尚未进行新压缩器的QA联合训练；训练loss下降不作为QA提升。

两份真实writer checkpoint通过参数哈希、训练收据和实际装载检查，历史112项A100针对性检查通过。首次资源预检记录与GPU排队快照保持归档；后续两组完整512题QA现已完成，复用原grid4逐题结果，父权重、观察帧、token预算和FullFA保持一致。该时间线的最终结果以本页12月14日复核及[完整学成writer报告](../../reports/research-review-20261214/learned-qa-report.json)为准。[完整QA配置](../../configs/core_vlm/learned_detail_eval_20261209.json)与[历史启动快照](../../reports/detail-budget-20261209/learned-eval-start.json)保留不变。[完整对照与训练收据](../../reports/detail-budget-20261209/complete-screen-and-writer.json)。

## 下一候选：任务风险约束的历史空间压缩

12月9日按用户“能否创新”的要求提出新研究候选，停止沿用E/Q。目标是在未知实际未来问题时，以相同旧块16token和同样采样画面，保住多个潜在问题的可回答性。研究差异拟落在同一视觉压缩的跨问题尾部答案损失约束，尚未证明新颖性或效果。重建误差分配、反事实选择监督、预期未来问题均已有直接近邻，不能单独包装成原创。

机械对照、真实TRAIN教师标签生成、mean/tail writer监督训练及原生模型接线均已实现。原始reader保持冻结，同一父权重、同样128采样帧、旧块16token、近期2块原生细节和FullFA保持一致。第一轮完整512题对照和两个writer各256步已完成，最新结果与收据见上节；不把机械选点、标签拟合loss下降当作视频QA收益。

两个学成writer的完整512题QA比较现已完成，原grid4逐题结果直接复用；未建立正向收益。冻结reader结果不能替代匹配QA训练的结论，但也不支持把同一writer配方直接原样放大。当前进入方法与监督/读取对齐的同行评审，后续匹配QA适配/联合训练仍待明确与执行。正常／异常／危险告警head保持仅为提案，不混入本轮。

标签pilot使用32个实际源隔离的TRAIN观察组、83题，每组仅2–3个自然问题，两个固定旧step有区域监督。实际源字节、cutoff、帧序列与特征哈希已核对一致，不按source_group直接合并。现有完整TRAIN的重复观察潜力为2,904个metadata组、7,605条QA；本轮未宣称全部用来训练writer。研究差异仍需在同初始化/数据曝光的mean-risk与tail-risk模型之间、完成QA适配和独立评测后验证；当前没有新颖性或公开QA增益结论。执行边界及直接近邻见[候选协议](../../configs/core_vlm/detail_budget_research_20261209.json)。

## 已完成：r32 配对公开评测

Capacity 与 Protected 已各完成 1,024 步、16,384 条唯一 QA，最终 checkpoint、相同实际样本顺序及配对审计均通过。约 6,119 万可训练参数，四卡 A100、global batch16、每卡39GiB上限。两组 SwanLab 已同步至1,024步。训练 loss 首末64步均值分别为0.1856→0.1327和0.1873→0.1325；这不代表公开 QA 增益。[运行与结果记录](r32_20261207.md)。

继续使用冻结的最终权重、采样帧、提示、原始贪心生成和两组各3,035题 OVO 协议。已通过的 smoke 结果目录不一致已通过逐字节相同的结果发布修复，原源码和训练产物不变。当前采用资源层优化：相同解码和特征生产器并行预热，再进行两组暖推理；外部预热成本独立记录。保留已有逐题输出。资源超时由独立监督进程处理，不改科学协议。

## r32 全量评测已完成

两组各3,035/3,035题、最终报告与完整性检查已通过，12月8日11:10结束。Capacity53.37%，Protected52.91%，差值−0.46pp，来源聚类95%区间[−1.09,+0.21]。Backward+0.76pp、Realtime+0.13pp区间也跨零；Forward−2.26pp，CRR−6.25pp。保留本轮Capacity作为参照，不据此继续原样扩大Protected训练。[完整结果与成本](../../reports/protected-state-r32-20261208/RESULTS_20261208.md)。

用户随后明确要求直接进行长训练，在训练中途查看效果。当时P0改为受限QA-FA的Capacity/Protected配对长训练，本轮现已完成；512-dev四格评测移到中途和最终，不再作为开训前筛选。OVO已开发暴露，不冒充独立确认集。

## 已完成运行的冻结方案：受限 QA-FA 配对长训练

执行用户最新授权：**短程训练正确性检查 → 直接长训练 → 中途查看效果 → 最终完整评测**。[训练配置](../../configs/core_vlm/history_channel_train_20261208.json)与[模型/评测协议](history_channel_plan_20261208.md)是执行依据。新源码使用主目录与 Git commit，不再整树复制模型代码。

### 固定结构与训练配方

- 两臂均在问题进入前，对全部8层 Full Attention 删除旧视觉 KV，只保留最近两块视觉 KV和原有非视觉KV；原生GDN/卷积/Protected E/Q状态保留，MRoPE与绝对token offset不重排，每个问题使用新缓存。
- Capacity 与 Protected 从同一原grid256父权重开始，同样r32/alpha64+MLP LoRA、零门与新优化器；约6,119万可训练参数。沿用当前已验证的兼容算术，避免把数值迁移混入架构对照。
- 直接复用16,384条合格TRAIN与512条来源隔离dev，不重新扫描NAS、不重复拼样本。两臂各1,024步、每步global16，完成一遍TRAIN。
- 四卡A100，每进程39GiB上限。缓存式可微QA使用B1×累积4×4卡；关闭与use_cache冲突的HF梯度检查点，使用functional native linear-cache更新保留前缀/E/Q梯度。
- LM LoRA学习率2e-5、门2e-4，固定seed17与cosine日程，保存间隔64。新目录`/data/yyy/tracevl-runs/history-channel-training-20261208-001/`，旧模型、缓存和结果不改。
- 仅做必要的2步真实TRAIN检查：有限loss/梯度、LoRA与门实际更新、缓存/坐标正确、checkpoint与优化器可恢复。**不读取dev精度、不等512-dev初筛。** 检查的2步计入正式1,024步并原样续训，不重复最初样本。

### 中途查看效果

| 配对里程碑 | 训练/评测动作 |
|---|---|
| 2步 | 两臂实际QA正确性检查通过后自动续长训 |
| 256步 | C256后P256；固定128-dev快照，两臂同一步数比较 |
| 512步 | C512后P512；同一128-dev快照复测 |
| 768步 | C768后P768；同一128-dev快照复测 |
| 1,024步 | 两个最终checkpoint；完整512-dev与冻结的OVO全量评测 |

128-dev子集按原清单ID哈希和通用/时序比例事先固定，不看标签选样。中途报告原始贪心QA准确率、选项归一化NLL、答案/EOS NLL、实际KV/token/显存与延迟。FullFA/DropOldVisualFA四格对照使用同一checkpoint和帧；重点比较训练所用受限策略下的绝对表现和P−C，避免把Capacity跌得更多解释为有效提升。按来源/视频做配对区间；缺乏可靠依赖标注时，历史/当前感知分层标为未知。

中途评测用于观察学习趋势和定位明确退化，不在OVO上挑层、窗口、阈值或checkpoint。最终1024步按预算执行；数值发散、OOM或文件完整性错误才触发工程修复/可恢复停止。下一次公开评测仍固定最终权重。旧历史、原生GDN和近期表示之间的间接信息通道都如实保留，不宣称E是唯一通道。

### 已有验证与资源

12项CPU测试及两组真实旧checkpoint的TRAIN机制验证已通过。128帧样本提问前FA KV条目1,640→648；这是缓存删除证明，不是精度收益或总峰值显存节省。新训练两臂各2步真实QA反向传播检查已通过，原生GDN前缀与E梯度有效。

新特征缓存上限12GiB、磁盘保留24GiB。保留CP2、256/512/768/1024里程碑及最新完整checkpoint；仅在后继完整性通过后清理本轮自身更旧的非里程碑checkpoint，并记下路径和哈希。旧实验不清理。

真正持续流式/常数峰值内存还需要在视觉写入期间滚动窗口、限制文本缓存、持续GDN状态和独立问题分支。本轮是提问阶段直接历史通道受限的联合训练，论文按实际实现命名。

## 对专家其他建议的取舍

变化驱动的 token 分配作为后续单独消融，需保留静态重要证据；多时间尺度头和语义记忆／告警 RL 暂不并入本轮。MaLoW 是“历史进动态权重”的直接相关工作与候选基线，不能仅当作原创灵感；其4B实验有235M新增参数、4.6%，训练使用4×H200和381K QA，不能直接推断4×A100复现成本。OneStreamer 的文本事件记录并非固定大小。REC 属于 Forward，Backward 为 EPM/ASI/HLD。[MaLoW](https://arxiv.org/html/2610.22070v1)、[OneStreamer](https://arxiv.org/html/2610.01762v1)、[MOSS-VL](https://arxiv.org/html/2608.15045v1)。

当前 checkpoint 的 split-GEMM 保留为兼容加载路径；移除会改变数值执行，不能冒充精确续训。本次直接长训继续采用相同兼容计算路径；原生PEFT算术迁移另列工程变更，双方同改并明确初始函数差异。原始快照保留作来源记录。

## 执行纪律

1. 受限QA-FA训练已完成，E/Q未取得增益，不再原样扩大。当前执行新空间压缩方法：真实模型等预算对照、TRAIN任务价值监督及QA联合训练；告警head不混入。
2. 历史数据、冻结清单与已有结论默认复用；只检查实际错误涉及的接口，不重做旧证据搜寻。
3. A100 执行项目测试、模型与媒体处理；作者机仅做源码编辑、AST/JSON/hash检查。
4. 不停止非本任务进程。直接 `ssh -n bgy2`，不用 omniTerm。
5. 论文依据已实现、已训练、已评测的模型收益；OVO 已用于开发，独立 StreamingBench 迁移评测仍需补齐。正常／异常／危险告警 head 本轮不实施。

旧 rank8／13GiB 运行继续保持停止，与当前已完成的 r32 运行分开。旧实验与架构记录见 [历史归档](mainline_history_through_20261205.md) 及 [r32执行记录](r32_20261207.md)。

## 实际启动记录：12月8日11:59

执行训练源码`e410408`，两臂CP2已通过并原样续训；已实查Capacity7/1,024步、Protected2/1,024步。实际最大reserved约38.3GiB，未超过39GiB。中途/最终dev工具源码`98808a0`，10项统计CPU测试已在A100通过，128/512评测入口已固定并注册。训练不会等待512-dev初筛。[Capacity SwanLab](https://swanlab.cn/@YanYaoYuan/trace-vl-core/runs/5b7a706db6092b9d392fb) / [Protected SwanLab](https://swanlab.cn/@YanYaoYuan/trace-vl-core/runs/056c964d1612b13963af7)。新训练目录为`/data/yyy/tracevl-runs/history-channel-training-20261208-001/`。
