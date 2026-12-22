# MDL：从可判分的经验环境到经验驱动的认知学习（Phase 0A / 0B / 0C / 0D / 0D-R1 / Q1-R2.1）

这是一个**全新项目**，与工作区里原有项目无关。它把两份 V0.1 文档落成可以实际运行、可复现、可被隐藏真值判分的实验系统，并按评审批准进入 Phase 0C 自主表征学习。

## 当前状态（2026-12-20）

- **Phase 0A/0B 工程底座 + 手工特征基线：已通过工程验收**（评审结论：工程环境与数据生成、隔离、复现、基础无标签视觉基线通过；**Phase 1 概念自主学习未通过/未实施**）。
- **Phase 0C 第一轮已实现并正式运行**：这是一个约 90 万参数的小型卷积世界模型，**直接读取原始 RGB + 动作 + 本体感受（effector、holding）**，不用任何人工颜色/形状特征；训练目标是下一帧预测 + 当前帧重建。
  - 按**训练前冻结**的判据：**P1 预测技能通过；P2 使用动作、P3 表示可读性未通过 → 第一轮 Phase 0C 未全部门槛通过。**
  - 正面但有限的信号：变化区 MSE 0.0702 vs 复制上一帧 0.1703（低 58.8%）；颜色探针 100%；相邻帧身份 top-1 99.86%；动作模型学到 holding 动力学（验证 BCE 1.5e-5 vs no_action 0.328），多步 rollout 比 no_action 好 16%–39%。
  - 关键失败：形状探针只有 **28.48%**（4 类），未见组合同时读对颜色+形状只有 **5.64%**；动作条件的 G3 单步只比 no_action 好 2.94%（门槛 10%），反事实方向余弦均值 0.0928（门槛 >0.10）。**不声称模型已形成可迁移的形状概念，更不声称“意义”。**
- 本轮未做：独立 latent 预测损失/对比学习、非线性或对象级探针、多训练种子、开放集未知检测校准、OS 级权限隔离、语言阶段。

### Phase 0D 第一轮（低资源在线/持续学习工程原型；2026-12-20）

- **已实现并跑完 3 个正式种子（CPU-only，numpy/Pillow，无 torch/GPU；逐条内存生成经验，不新增 PNG 语料）**：
  - **0D-1/2/3**：OPAL 局部原型 EMA 在 1200 条单遍 staged 流（stage1 600 → 新组合 150 → 新属性 300 → 轻微变化 150）所有检查点/阶段 both **100%**，原型 2/2→3/3、组合 9、蓝方留出组合 100%。学习更新均摊约 **0.045 ms/条**；局部更新总耗时 63.7 ms vs 同流 256 条有界缓存全量重拟合 9,367.8 ms（**约 147×**），scalar writes 23,118 vs 197,352。600 步断点恢复后最终 state hash **3 seeds 完全一致**，重复回放字节一致。
  - **0D-4**：混合“已知重复/轻微变化/一次性离群/新组合/新颜色/新形状”流上，多指标调度（惊奇度+组合新颖+重复确认）触发 16–17 次、保持 **3/3 原型、stage2/variation 100%、0 个噪声伪原型**；无差别 1200 次与固定阈值 56–81 次都产生 **27–29 个噪声伪颜色原型**（variation 仅 90–96.7%）。多指标仍只留下 8/9 个组合格子。
  - **0D-5（抽象原型）**：贝叶斯属性探测（动作=探查颜色/形状）3 seeds×300 试次：熵驱动主动策略 **1.83 动作/试次、成功率 100%** vs 固定顺序 2.69（100%）vs 随机 3.12（91%）；试次内学习更新=0。**不是具身主动探索，也未在新概念上验证**。
  - **0D-6**：4 色×4 形状分阶段持续学习：OPAL 最终 2/3 种子 **4/4 原型、16/16 组合、100%**；seed602 多出 1 个形状原型（4/5、96.25%，相似形状阈值边界过分割）。FullRefit 最终 100%，但中间阶段只保留 **5/9、7/16** 组合格子（关联遗忘，batch4 才恢复）。**未观察到错误合并；观察到过分割与关联遗忘两种真实缺陷。**
- **0D 共享 Phase 0B 手工无标签对象感知前端**（不是原始像素端到端学习，Phase 0C 才是原始像素基线）；**尚未完成**：Phase 0C CNN 在 0D 同流/同输入的重训三方对照、小型在线梯度神经网络候选、感知可靠性检测、置信度驱动的原型拆分/合并、按需回放纠错、世界动作空间中的主动探索。阈值仍手调（`shape_tol=2.7` 在 4 形状下不稳）。
- 完整文档：[Phase 0D 总索引](docs/phase0d/README.md) · [协议与冻结配置](docs/phase0d/EXPERIMENT-PROTOCOL.md)。结果 JSON 在 `runs/phase0d/`；已推送 GitHub 公开仓库：https://github.com/2806577488/MDL （精简快照：不提交状态 pickle、生成帧/数据与本地环境）。

### Phase 0D-R1（V2.0）第一轮（2026-12-20；原始像素可学习感知/交互环境/概念/惊奇/记忆）

- **保留全部 0A/0B/0C/0D 代码、结果、报告与失败案例**；新增 `mdl/r1/` 与 `docs/phase0d_r1/`。**本轮不是全部成功，核心目标 R2/R4 有明确失败：**
  - **R2 可学习感知（部分成功/核心失败）**：自监督原始像素编码器（686,557 参数；时间一致性 + 动作结果预测 + 空间重构辅助；RTX 5060 GPU 800 步/30 s）学到了可线性读出的**颜色**（base 93.75%，raw 16×16 为 73.75%；Phase 0C 全局特征同探针 100%），但**形状只有 18.12%（≈随机；Phase 0C 40.62%）**，OOD AUROC 0.477（失败）。用新背景经验继续自监督更新 160 步后新背景颜色 53.75→93.13%，旧 base 93.75→91.25%——经验适应部分有效、形状仍失败。**不自称已形成可复用形状概念。**
  - **R4 概念形成（在 R2 表示上失败）**：`ConceptLearner`（pending 确认/EMA/边界 shadow split/merge/provenance）3 正式 seeds 均触到 48/48 原型上限，只发生 create，base both 7.5/8.13/3.75%；调参最好 13.13%。诊断：颜色虽线性可读，但嵌入余弦几何被 nuisance 主导（同色/异色距离中位数 0.83/0.87），形状信息基本缺失——“线性探针可读 ≠ 可无监督形成概念”。
  - **R3 交互环境（已实现/测试）**：在现有 2D 世界上新增 push/rotate/背景/遮挡/出现消失/成对干预；100 集×8 步中 666 成功 / 134 真实失败（16.75%），16/16 组合覆盖，50 项测试通过，固定种子逐字节复现；当前经验生成/验证仅单对象，主动策略未在学习中实现。
  - **R5 惊奇-主动（机制级，未与 R2/R4 闭环）**：OPAL 流上分离记录 novelty/uncertainty/margin/composition/pending-history 与 A–E 决策：noise novelty≈1.7 vs known≈0.4，noise 进 D pending、0 个噪声伪原型，3 seeds 保持 3/3 原型；预测误差/信息价值未融合；主动探测沿用前轮 0D-5 证据（1.83 vs 固定 2.69 vs 随机 3.12 动作、成功率 100/100/91%，抽象属性探测）。
  - **R6 经验记忆（已实现/测试；单案例机制验证有效）**：1700 条经验 provenance + 48 anchor 原帧；**1700/1700** 原始帧经 anchor 或确定性再生成校验恢复；在旧 OPAL seed602 真实过分割上，召回 24+24 条经验证据，合并距离 1.43 的重复形状原型，vocab4 both **96.25%→100%**（形状 5→4、组合 20→16）。**未接入 R2/R4 概念链，阈值看过该案例。**
  - **R1 基线/资源（已实现/实测）**：统一经验接口、baseline registry A/B/C、配置哈希/实验记录、CPU+GPU 资源基准。RTX 5060：Phase 0C CNN 906,790 参数，CPU 单条 22.53 ms vs CUDA 单条 2.03 ms、CUDA batch16 每例 0.258 ms；峰值 VRAM allocated 154.4 MiB / reserved 274.0 MiB；OPAL CPU 更新 0.0371 ms/条、感知 0.576 ms/条；历史 0C 训练 GPU 156.44 s。统一评估入口目前只是计划解析器（未自动跨基线重跑）。
- **核心未完成**：形状/未知表示；属性因子化与组合概念；在可学习表示上的概念形成与记忆纠错闭环；预测误差/预期信息价值/真实世界动作主动探索；多训练种子与置信区间；多对象接触/遮挡经验学习。**不要把颜色成功、背景适应或旧 OPAL 记忆纠错当作 R2/R4 整体成功。**
- **测试**：新增 R1 单测 84 项（R3 环境 50、R1 核心 12、registry/资源 22）；全量 **151 项**在 bundled Python 下 OK（skipped=5，为旧 torch 测试），在 `.venv` 下 151 项全部 OK。R2 GPU 训练/R4 实验为实际运行，但不是单测。
- 完整文档：[Phase 0D-R1 总索引](docs/phase0d_r1/README.md)（六份任务报告链接、状态与失败分析）。结果在 `runs/r1/`；**本轮 R1 未修改旧 0A/0B/0C/0D 报告/结果**。

### Q1-R2.1（V1.0）第一轮（2026-12-20；有限交互预算下的在线自主表示学习）

- **预算严格固定**：train **300 episodes / 2400 真实动作 / 2700 观察**（`Observation_0→Action_0→…` 统一 episode 流；0 语义标签、无外部预训练、无生成帧 PNG）；val 100 集 / test 120 集独立；至少 5 个正式种子 `1101–1105`。所有真实交互、回放、模拟（=0）、人工标签、增强分别计数。
- **先冻结协议 + 审计可辨识性**：`docs/q1_r2_1/Q1-PROTOCOL.md` 写于训练前；审计显示形状视觉上可辨（监督 oracle-crop MLP/CNN **100%**，全帧 raw 16×16 线性 ~25%），但旧 R3 动作离散 outcome 对四形状全相同，仅 rotate 像素变化不同；Q1 新增 `roll` 交互原语，使四形状产生不同可见位移（circle 6 / diamond 4 / triangle 3 / square 2 px；train 出现 631 次）。
- **Q1 正式结果：失败（G1–G5 全部 false）**。三个自监督候选在独立验证集都≈随机：S1 TCR / S2 JEPA-roll / S3 SilhouetteRecon 的 base 形状 balanced accuracy 为 27.50 / 26.56 / 29.06%，背景 20.62 / 24.07 / 21.26%；按预注册规则冻结 S3_SIL（min shape 0.2126，微弱领先）。正式 5 种子 Test：**D 在线 base 形状 31.00% [95% CI 25.98–36.02]，background 23.75%、size 23.50%、position 29.00%**；D 颜色 base 33.25%；形状 pair AUROC 0.5017、k-means4 形状 ARI −0.0073；roll 功能未见环境 25.75% vs 置换消融 26.33%（≈随机）；跨条件检索 7.19% vs B raw 11.25%。C 离线同样失败（base 形状 30.62%、颜色 35.63%）；A 手特征+OPAL 100% 仅作人工先验参照。**不能声称 Q1 通过或形成概念。** 按执行书停止本轮架构扩展，失败分析/下一步见报告 §6/§8。
- **Q3（只在 OPAL 上，独立于 Q1）**：未知 AUROC 0.9948；FPR 4.17%/FNR 1.81%；噪声→新原型误转正 0/261（always 33.48%）；ECE 0.166→0.000055 但 T*=0.25 命中网格边界（退化，部分成功/失败）；EIG 主动 1.914 动作 vs random 2.512，成功率 0.773，与 marginal entropy 打平，未证明 EIG 更优。**未在 Q1/R2 表示上验证**。
- **Q2（只做多对象经验接口准备）**：24 个多对象 episodes×8 步 + 1 对干预；预算每分支单列；16/16 组合覆盖；**支撑/重力未实现—仅设计**；关系学习未训练、未验收；demo 记录 14/216 观察违反最小间距（已披露）。
- 完整文档：[Q1-R2.1 索引](docs/q1_r2_1/README.md) · [Q1-R2.1-REPORT](docs/q1_r2_1/Q1-R2.1-REPORT.md) · [Q3-CALIBRATION](docs/q1_r2_1/Q3-CALIBRATION.md) · [Q2-EXPERIENCE-PREP](docs/q1_r2_1/Q2-EXPERIENCE-PREP.md)。结果/checkpoint 在 `runs/q1/`、`runs/q2/`、`runs/q3/`。**本轮新增 Q1/Q2/Q3 测试 59 项（Q1 流 9、Q2 准备 40、Q3 校准 10）；全量测试 210 项在 bundled Python 下 OK（skipped=5），在 `.venv` 下 210 项全部 OK。**

### Q1-R2.2（V1.0）对象发现、经验分解与自主感知失败定位（2026-12-22）

- **合规最终状态：B 冻结阶段门失败 → C 未获授权 → 正式五种子 Test 未运行。** 旧 Q1-R2.1 报告、失败 checkpoint、JSON 与日志全部保留未改；历史结果仍完整可复算。
- **基线复现/数据审计（已实现、已运行）**：重新加载 5 个 `S3_SIL / D_online` checkpoint，重算 **620 个**指标字段最大绝对差 **0.0**；旧失败保持（base 形状 31.00%、AUROC 0.5017、ARI −0.0073、roll 未见环境 25.75%）。独立同配置重训 5 种子仍随机附近（base 形状均值 30.00%，0/5 ≥50%），但非逐数值复现（未固定 CUDA 确定性；每 seed 91–94 字段差异，最大 30pp，已披露）。数据审计：对象平均仅占画面 2.38%；单对象、每集 shape/color 恒定；roll 位移/可见 `roll.dx` 是强形状相关信号；无跨 split 种子/帧泄漏；训练 12 组合、val/test 16 组合。
- **A/B 同目标诊断（已运行）**：同一 S3_SIL/编码器/900 步在线预算/5 种子（1001–1005）。A 完整场景 base 形状 BA **26.88%**；B Oracle 裁剪 **89.25%**（bg/size/position 86.50/87.63/90.63%，5-NN 87.88%，形状聚类 ARI 0.3909）→ 现有目标在隔离对象上能学出强形状，对象/背景区域是形状失败的主要瓶颈；但 B rotation 47.25%、occlusion 49.13%，颜色/组合检索弱。B 冻结六项门 **4/6** 通过，`shape_pair_auroc=0.7423<0.75`、四套件检索均值 `0.3594<0.40` → `gate_b.json passed=false`。
- **C/Task 4**：按冻结协议 B 失败即停止。执行中曾错误提出事后偏离 D1 并跑 C_ctf1 dev（工程先验 CTF-1；base 形状 90.62%，区域 IoU 0.9806）；独立审查否决后 **D1 已撤销，C 仅保留为未授权探索性诊断，正式 Test 在第一个 seed 完成前中止**（残留隔离在 `aborted_formal_attempt/`，不可引用为结果）。**没有正式 Test 结果/正式 checkpoint；Task 4 未进入/尚未实现；不声称模型已自主发现对象。**
- 自动测试：新增 16 项（协议/阶段门/防泄漏/区域/裁剪），全量 **226 项 OK（bundled skipped=6；torch 环境 skipped=1）**；固定种子两次重生成一致；阶段门硬保护拒绝 C dev/正式 Test。完整文档：[Q1-R2.2 索引](docs/q1_r2_2/README.md) · [最终报告](docs/q1_r2_2/Q1-R2.2-REPORT.md) · [基线审计](docs/q1_r2_2/Q1-R2.2-BASELINE-AUDIT.md) · [协议](docs/q1_r2_2/Q1-R2.2-PROTOCOL.md) · [可辨识性报告](docs/q1_r2_2/OBJECT-IDENTIFIABILITY-REPORT.md) · [D1 撤销记录](docs/q1_r2_2/Q1-R2.2-PROTOCOL-AMENDMENT-02-D1-REVOKED.md)。结果/证据：`runs/q1_r2_2/`。

### Q1-R2.3（V1.0）主动感知与视点控制学习（2026-12-22）

- **最终判定：Task 1 环境验收通过；Task 2 部分成功但开发阶段门失败；Task 3 开发诊断失败；Task 4、Level 2、正式 Test 未进入/未运行。** 旧 R2.1/R2.2 产物全部保留。
- **Task 1（已实现/已验证）**：独立 160×160 场景、80×80 真实几何渲染的 pan/zoom/stop 摄像机；动作 [-1,1]、8 动作位/9 观察；pan/zoom 边界、设备状态反馈、逐动作可追溯、确定性回放。审计 1,560 episodes：对象不被相机改变 1560/1560、轨迹一致 1560/1560、重放完全一致 542/542、视野外 3210 帧均纯背景（无像素/Oracle 泄漏）。
- **Task 2（4 策略×5 种子，每 replicate 300 episodes/2400 动作位/2700 观察）**：A 固定视角、B 预设路径、C 随机、D uncertainty-footprint 主动控制器（人工 novelty/目标尺度工程先验，不是学得策略）。在主评估视图（固定 zoom=0.75、仅 Oracle 位置居中；训练无 Oracle）上 D base 形状 BA **77.88%** vs A 61.75%/B 63.37%/C 54.87%；D−A +16.13pp、D−B +14.51pp；训练对象可见像素 1158.1 vs A 154.4，in-view 97.12% vs B 57.15%/C 70.0%。**正面信号：主动经验覆盖与线性形状可读性提高。**
- **Task 2 阶段门失败**：D 形状 pair AUROC **0.5880<0.65**、形状 k-means ARI **0.0705<0.15**；默认全场景探针 24.13%≈随机；rotation 44.0%、occlusion 33.75%。**10/12 项通过但门 `passed=false`** → 正式 Test 未运行、Task 4/Level 2 未进入、未追加结构/损失挽救；无正式 Test checkpoint。观测控制显著改善经验，但未形成稳定几何/跨尺度不变量。
- **Task 3（已实现/已运行 dev/失败）**：`SensorimotorNet` 623,395 参数，用 C_random 训练可见经验+未见幅度验证；next-frame MSE 0.00740 比 copy-current 0.00247 差约 3×（改善 −1.9999），相机状态 MAE 0.06761，变化幅度相关 0.07918 → 0/3 门槛通过；正式 Test 未运行。EIG lookahead 尚未实现；Task 4 标“阶段门未过/尚未实现”。
- 固定种子重生成一致、阶段门工具拒绝 Test；自动测试（新增 18 项 torch-free + 2 项 torch sensorimotor）与 GitHub 干净克隆记录见 [Q1-R2.3 索引](docs/q1_r2_3/README.md)、[最终报告](docs/q1_r2_3/Q1-R2.3-REPORT.md)、[干净克隆验收](docs/q1_r2_3/CLEAN-CLONE-VERIFICATION.md)。结果/checkpoint/数据：`runs/q1_r2_3/`。

### Q1-R2.4（V1.0）主动观察贡献分解与感知信息效率（2026-12-22）

- **最终判定**：五策略 A/B/C/D/E、两验证种子 Stage1 与五个正式种子 Test 均已执行；控制器审查/拆分、预算/接口审计、全量测试与干净克隆验证通过。**按预注册规则：固定匹配缩放 E 未复现 D；动态仅缩放 B 在 Canonical 视图接近 D；Pan-only 与组合收益未达标准；Full Frame≈随机、几何/功能/连续性不支持 → 建议停止当前主动观察路线。** 旧 Q1-R2.3 及以前产物保持未改。
- **Task 1**：原 D 调用链只读当前可见帧、camera_state_sensor 与当前模型重建输出，不读 Oracle；ZoomController/PanController/组合仲裁拆分后与原 D 在 48 次决策上最大动作差 **1.085×10⁻⁸**、stop 不一致 0、像素差 0；B 无 pan、C 无 zoom。D 仍是人工工程先验控制器，不是学得策略。
- **五种等预算策略**（正式 Test 5 seeds 2501–2505；每 run train 300 episodes/2400 动作位/2700 观察，val 100/800/900，test 120/960/1080）：A 固定、B 仅缩放、C 仅移动、D 原组合、E 固定匹配缩放（Stage1 validation 选定 **z*=1.0**，达接口上限；D 可见帧像素中位 1113 vs E 591，E test 可见率仅 35.33%、裁切 87.47%，故 E 是受限的最近固定候选而非完美等尺度对照）。
- **结果（正式 Test 五种子均值；Canonical Object 形状 BA / Full Frame 形状 BA）**：A 72.87% / 28.87%；B 78.50% / 27.75%；C 81.13% / 27.75%；**D 82.75% / 28.37%**；E 73.12% / 29.00%。Canonical 下 D−E **+9.63pp CI [2.33,16.92]**、D−B +4.25pp CI [−3.46,11.96]、D−C +1.62pp CI [0.33,2.92]、B−E +5.38pp CI [0.36,10.39]、C−A +8.25pp CI [−1.45,17.95]。**按冻结规则动态仅缩放 B 接近 D（≤5pp）且显著优于 E；E 未解释 D；Pan-only 与 ≥5pp 组合收益未认定；D>E 的比较通过但 E 覆盖/尺度饱和混杂、D−最佳非主动 C 仅 +1.62pp，不能称动态时机有干净独立优势或学会主动观察。**
- **观察效率**：D train 可见像素均值 1325.5、test 1168.3（A 153.5/152.3）；D test 可见率 98.05%、裁切 2.84%；B 56.07%/67.73%；E 35.33%/87.47%。覆盖显著提高是正面结果，但未转化为稳定表示：D Canonical AUROC .5930<.65、ARI .1119<.15（5NN .8087/检索 .4853 过）；Full Frame 几何≈随机；functional roll BA 22.75% [19.34,26.16]≈chance；补充对象实例连续性 top1 1.77%≈chance。**命中停止条件“仅 Oracle 视图有效/几何未过/功能未过”，下一步先解决表示几何、跨视角/全帧泛化与功能重用，不继续投入学习如何观察。**
- 全量测试 **252 项 OK**（torch skipped=1；bundled skipped=10）；固定种子两代重生成/重放逐字节一致；预算/接口/隔离审计全部通过。详见 [Q1-R2.4 索引](docs/q1_r2_4/README.md)、[最终报告](docs/q1_r2_4/Q1-R2.4-REPORT.md)、[Q1-R2.4-FREEZE](docs/q1_r2_4/Q1-R2.4-FREEZE.md)、[D-CONTROLLER-AUDIT](docs/q1_r2_4/D-CONTROLLER-AUDIT.md)、[CAMERA-ABLATION](docs/q1_r2_4/CAMERA-ABLATION-REPORT.md)、[REPRESENTATION-COMPARISON](docs/q1_r2_4/REPRESENTATION-COMPARISON.md)、[OBSERVATION-EFFICIENCY](docs/q1_r2_4/OBSERVATION-EFFICIENCY.md)、[CLEAN-CLONE-VERIFICATION](docs/q1_r2_4/CLEAN-CLONE-VERIFICATION.md)。结果/checkpoint：`runs/q1_r2_4/`。

### Q1-R2.5（V1.0）对象表示形成与持续性学习（2026-12-22）

- **最终判定：Stage A 环境/可辨识性通过；Stage B（dev seeds 2601/2602）A/B/C/D 已运行但 G1–G6 全部失败 → Stage C 正式五种子 Test 未运行（无 FROZEN、无 Test checkpoint）。** 旧 R2.1–R2.4 产物保持未改。
- **Stage A（已实现/已运行/通过）**：固定 80×80 摄像机、2–3 对象、8 动作位/9 观察；9 个事件计划（移动/旋转缩放/部分与完全遮挡/离开重现/交叉/背景变化/多运动/不可辨识交换）全部出现；162 审计 episodes、9 计划各 18、2/3 对象 116/46、95/162 有完全同外观对；18/18 ambiguous swap 交换/不交换渲染逐像素相同且 candidate_ids 保留两身份；18/18 crossing 有实际 full-mask 重叠；Oracle 隔离/固定相机/预算/确定性/重现全通过。
- **Stage B 关键结果（dev 2 seeds 均值，validation 100 eps/seed）**：D 正式候选为 **D1 = D_motion（学习型时序变化对象性 + 共享 S3 编码器 + 公共 tracker）**；先前 D0 slot attention 槽塌缩（recall/IoU=0、无候选），仅作失败诊断。D1：区域 Recall@IoU≥.5 **25.03%**、Mean IoU **.2441**（门槛 .55/.45）；身份 Rank-1 **37.51%**、覆盖 **37.15%**（门槛 .65/.60）；硬同外观 Rank-1 **33.08%**、AUROC .736（门槛 .60/.75）；历史恢复 **35.43%**（appearance-only 27.66%，差 +7.77pp<.10）；清晰 stable 覆盖 **7.46%**、歧义候选保留 **46.97%**；state prediction RMSE .03549 vs persistence .03560（+0.33%）。**G1–G6 全部 false**（`runs/q1_r2_5/dev/gate_stage_b.json`）；不调整阈值、不进入正式 Test。
- **对照**：B_ctf1（手工前景先验，非自主发现）区域 recall/IoU **95.36%/.9356**，但身份 Rank-1 仅 37.90%；C_oracle（仅诊断上界）区域 1.0/1.0、身份 Rank-1 33.04%；A_global 固定 2×2 网格区域 recall 0/IoU .0555，但其网格位置读出身份 Rank-1 86.52%——是粗位置/布局线索，不是对象发现/身份不变性。Raw pixel Oracle 裁剪 Rank-1 53.98%、AUROC .9461。**D 的对象发现/身份/历史/功能均未达门槛；H1–H5 未获 D 支持。** 详见 [最终报告](docs/q1_r2_5/Q1-R2.5-REPORT.md)、[索引](docs/q1_r2_5/README.md)、[MULTI-OBJECT-EXPERIENCE](docs/q1_r2_5/MULTI-OBJECT-EXPERIENCE.md)、[OBJECT-REPRESENTATION-BASELINE](docs/q1_r2_5/OBJECT-REPRESENTATION-BASELINE.md)、[OBJECT-CENTRIC-REPRESENTATION](docs/q1_r2_5/OBJECT-CENTRIC-REPRESENTATION.md)、[OBJECT-CONTINUITY](docs/q1_r2_5/OBJECT-CONTINUITY.md)、[OBJECT-FUNCTIONAL-TEST](docs/q1_r2_5/OBJECT-FUNCTIONAL-TEST.md)、[CLEAN-CLONE-VERIFICATION](docs/q1_r2_5/CLEAN-CLONE-VERIFICATION.md)。结果/checkpoint：`runs/q1_r2_5/`。

### Q1-R2.6（V2.0）基于 Oracle 区域的对象时间连续性与身份认识诊断（2026-12-22）

- **范围**：只实现 A（单帧外观）、B（多帧外观 K=1/2/4/6）、C（外观+历史可见位置）；冻结 A_global S3 编码器；**无训练/无新数据/无新交互/无新标签、未读取或运行 2701–2705、无正式 Test**；旧 R2.5 及以前全部未改。
- **数据/隔离**：Stage A `stage_a_audit.json all_checks_ok=true`（1,907+1,989 检测、228+237 tracks、1,679+1,752 queries）；visible-mask 裁剪外中性灰；历史候选由**固定、非学习、仅可见位置**的 builder 建立（常速预测、门限8.0px、歧义 margin2.0px→不强制连接）；无真实 ID/plan/未来进入 Matcher/历史；Oracle 只进独立 evaluator；18 项 R2.6 测试通过。
- **主要结果（pooled 2601/2602 validation，primary 非歧义≥2候选 n=3255，K=6）**：A Rank-1 **74.04%**、B_max **73.55%**、B_mean 71.03%、C **91.31%**；hard 同外观 n=1698：A 61.43%、B_max 58.42%、C 86.98%；recovery endpoint（full/leave，n=45）：A 82.22%、B 77.78%、C 95.56%。**B−A −0.49pp CI [−1.78,+0.88]（无提升；hard/crossing/rotate 更差）**；**C−A +17.27pp CI [14.98,19.70]、C−B +17.76pp CI [15.52,20.05]**（两 seed 同向）。
- **关键限定**：**C_K1（速度=0，仅最后可见位置）已 91.67%，C_K2 .9183、C_K4 .9140、C_K6 .9131**——C 的收益来自**位置接近度/最后可见位置**，没有证据支持多帧速度/轨迹历史有额外贡献，也不能说多帧外观历史有效。**A/B 歧义交换 forced-unique 0%、retention 100% 但清晰 stable coverage 仅 41.32%/33.70%**；**C K6 forced-unique 64.39%、retention 35.61%、clear stable 83.78%**——对不可辨识 twins 过度确定。历史质量：非歧义 8 plans purity 1.0/mixed 0/breaks 0/tracker replay correct 100%；全部 mixed（44 tracks）仅来自 ambiguous_swap（隐藏交换，purity .6/break .25）；全局 purity .9774、mixed .0946（预注册 case-six 阈值未触发但接近）。
- 汇总/结论证据：`runs/q1_r2_6/summary/{summary.json,summary.csv,paired_bootstrap.json,event_breakdown.json,ambiguity_report.json}`、`runs/q1_r2_6/dev/seed-{2601,2602}/`、`logs/`。详见 [最终报告](docs/q1_r2_6/Q1-R2.6-REPORT.md)、[索引](docs/q1_r2_6/README.md)、[协议](docs/q1_r2_6/Q1-R2.6-PROTOCOL.md)、[DATA-ISOLATION](docs/q1_r2_6/Q1-R2.6-DATA-ISOLATION.md)、[IMPLEMENTATION-NOTES](docs/q1_r2_6/Q1-R2.6-IMPLEMENTATION-NOTES.md)、[CLEAN-CLONE-VERIFICATION](docs/q1_r2_6/CLEAN-CLONE-VERIFICATION.md)。**结论：多帧外观历史无提升；位置/最后可见位置提供强身份线索但 K≥2 无增量；强制唯一 vs 保留候选的权衡仍未解决；不宣称对象认知成功。**

完整细节见 [Phase 0C 任务书](docs/PHASE0C-TASKBOOK.md)（判据在正式训练前冻结）与 [Phase 0C 第一轮实验报告](docs/PHASE0C-REPORT.md)（含逐项通过/失败与失败分析）。

## 文档地图

- [Phase 0C 任务书](docs/PHASE0C-TASKBOOK.md)：唯一假设、保留边界、G0/G1/G2/G3 定义、模型/损失、三类对照、预注册判据。
- [Phase 0C 第一轮实验报告](docs/PHASE0C-REPORT.md)：实测数字、预注册判据核算、失败分析、状态分级。
- [Phase 0C 自动逐项报告](runs/phase0c/seed-20261220/reports/phase0c_report.md) · [JSON](runs/phase0c/seed-20261220/reports/phase0c_report.json) · [判据核算 JSON](runs/phase0c/seed-20261220/reports/phase0c_analysis.json)。
- **Phase 0D**：[总索引](docs/phase0d/README.md) · [实验协议与实际冻结配置](docs/phase0d/EXPERIMENT-PROTOCOL.md) · [资源基准 RESOURCE-BENCHMARK](docs/phase0d/RESOURCE-BENCHMARK.md) · [在线增量基线 INCREMENTAL-BASELINE](docs/phase0d/INCREMENTAL-BASELINE.md) · [局部更新 LOCAL-UPDATE-REPORT](docs/phase0d/LOCAL-UPDATE-REPORT.md) · [惊奇度调度 SURPRISE-SCHEDULER](docs/phase0d/SURPRISE-SCHEDULER.md) · [主动探索 ACTIVE-LEARNING-REPORT](docs/phase0d/ACTIVE-LEARNING-REPORT.md) · [持续学习 CONTINUAL-LEARNING-REPORT](docs/phase0d/CONTINUAL-LEARNING-REPORT.md)。
- **Phase 0D-R1（V2.0）**：[总索引与状态](docs/phase0d_r1/README.md) · [R1 基线/资源 BASELINE-REGISTRY](docs/phase0d_r1/BASELINE-REGISTRY.md) · [R2 可学习感知 LEARNABLE-PERCEPTION](docs/phase0d_r1/LEARNABLE-PERCEPTION.md) · [R3 交互环境 INTERACTIVE-ENVIRONMENT](docs/phase0d_r1/INTERACTIVE-ENVIRONMENT.md) · [R4 概念学习 CONCEPT-LEARNING](docs/phase0d_r1/CONCEPT-LEARNING.md) · [R5 惊奇/主动 SURPRISE-ACTIVE-LEARNING](docs/phase0d_r1/SURPRISE-ACTIVE-LEARNING.md) · [R6 经验记忆 EXPERIENCE-MEMORY](docs/phase0d_r1/EXPERIENCE-MEMORY.md)。
- **Q1-R2.1（V1.0）**：[总索引与失败状态](docs/q1_r2_1/README.md) · [Q1 实验协议](docs/q1_r2_1/Q1-PROTOCOL.md) · [可辨识性审计](docs/q1_r2_1/IDENTIFIABILITY-AUDIT.md) · [统一 episode 经验流](docs/q1_r2_1/EXPERIENCE-STREAM.md) · [Q1-R2.1-REPORT（失败）](docs/q1_r2_1/Q1-R2.1-REPORT.md) · [Q3-CALIBRATION（OPAL）](docs/q1_r2_1/Q3-CALIBRATION.md) · [Q2-EXPERIENCE-PREP（仅准备）](docs/q1_r2_1/Q2-EXPERIENCE-PREP.md)。
- **干净克隆验收**：[Q1-R2.1 CLEAN-CLONE-VERIFICATION](docs/q1_r2_1/CLEAN-CLONE-VERIFICATION.md)：全新克隆 Q1/Q2/Q3 测试 59 项 OK；全量 210 项 OK（skipped=6 = 5 旧 torch + 1 依赖未上传 Phase0C 生成数据的 R1 registry 测试）。
- **Q1-R2.2（2026-12-22）**：[总索引](docs/q1_r2_2/README.md) · [最终报告](docs/q1_r2_2/Q1-R2.2-REPORT.md) · [基线审计](docs/q1_r2_2/Q1-R2.2-BASELINE-AUDIT.md) · [冻结协议](docs/q1_r2_2/Q1-R2.2-PROTOCOL.md) · [可辨识性 A/B 报告](docs/q1_r2_2/OBJECT-IDENTIFIABILITY-REPORT.md) · [D1 撤销](docs/q1_r2_2/Q1-R2.2-PROTOCOL-AMENDMENT-02-D1-REVOKED.md) · [干净克隆验收](docs/q1_r2_2/CLEAN-CLONE-VERIFICATION.md)。**B 冻结门失败，C 未授权，正式 Test 未运行。**
- **Q1-R2.3（2026-12-22）**：[总索引](docs/q1_r2_3/README.md) · [最终报告](docs/q1_r2_3/Q1-R2.3-REPORT.md) · [冻结协议](docs/q1_r2_3/Q1-R2.3-PROTOCOL.md) · [CAMERA-CONTROL](docs/q1_r2_3/CAMERA-CONTROL.md) · [ACTIVE-OBSERVATION](docs/q1_r2_3/ACTIVE-OBSERVATION-REPORT.md) · [SENSORIMOTOR-CALIBRATION](docs/q1_r2_3/SENSORIMOTOR-CALIBRATION.md) · [CROSS-VIEW-OBJECT（未进入）](docs/q1_r2_3/CROSS-VIEW-OBJECT-REPORT.md) · [ACTIVE-PERCEPTION-POLICY](docs/q1_r2_3/ACTIVE-PERCEPTION-POLICY.md) · [干净克隆验收](docs/q1_r2_3/CLEAN-CLONE-VERIFICATION.md)。**Task 2 门失败（AUROC/ARI 未过），Task 3 失败，正式 Test 未运行。**
- **Q1-R2.4（2026-12-22）**：[总索引](docs/q1_r2_4/README.md) · [最终报告](docs/q1_r2_4/Q1-R2.4-REPORT.md) · [协议](docs/q1_r2_4/Q1-R2.4-PROTOCOL.md) · [冻结](docs/q1_r2_4/Q1-R2.4-FREEZE.md) · [D-CONTROLLER-AUDIT](docs/q1_r2_4/D-CONTROLLER-AUDIT.md) · [CAMERA-ABLATION](docs/q1_r2_4/CAMERA-ABLATION-REPORT.md) · [REPRESENTATION-COMPARISON](docs/q1_r2_4/REPRESENTATION-COMPARISON.md) · [OBSERVATION-EFFICIENCY](docs/q1_r2_4/OBSERVATION-EFFICIENCY.md) · [干净克隆验收](docs/q1_r2_4/CLEAN-CLONE-VERIFICATION.md)。**E 未复现 D；B 动态仅缩放接近 D；Pan/组合/几何/功能未达预注册标准，建议停止当前主动观察路线。**
- **Q1-R2.5（2026-12-22）**：[总索引](docs/q1_r2_5/README.md) · [最终报告](docs/q1_r2_5/Q1-R2.5-REPORT.md) · [协议](docs/q1_r2_5/Q1-R2.5-PROTOCOL.md) · [MULTI-OBJECT-EXPERIENCE](docs/q1_r2_5/MULTI-OBJECT-EXPERIENCE.md) · [OBJECT-REPRESENTATION-BASELINE](docs/q1_r2_5/OBJECT-REPRESENTATION-BASELINE.md) · [OBJECT-CENTRIC-REPRESENTATION](docs/q1_r2_5/OBJECT-CENTRIC-REPRESENTATION.md) · [OBJECT-CONTINUITY](docs/q1_r2_5/OBJECT-CONTINUITY.md) · [OBJECT-FUNCTIONAL-TEST](docs/q1_r2_5/OBJECT-FUNCTIONAL-TEST.md) · [干净克隆验收](docs/q1_r2_5/CLEAN-CLONE-VERIFICATION.md)。**Stage A 通过；Stage B G1–G6 全失败，正式 Test 未运行；D 未形成稳定对象身份/状态/历史/功能表示。**
- **Q1-R2.6（2026-12-22）**：[总索引](docs/q1_r2_6/README.md) · [最终报告](docs/q1_r2_6/Q1-R2.6-REPORT.md) · [协议](docs/q1_r2_6/Q1-R2.6-PROTOCOL.md) · [DATA-ISOLATION](docs/q1_r2_6/Q1-R2.6-DATA-ISOLATION.md) · [IMPLEMENTATION-NOTES](docs/q1_r2_6/Q1-R2.6-IMPLEMENTATION-NOTES.md) · [干净克隆验收](docs/q1_r2_6/CLEAN-CLONE-VERIFICATION.md)。**Oracle 可见区域诊断：B 多帧外观未优于 A；C 因最后可见位置/接近度而显著优于 A/B，但 K≥2 无额外增益；A/B 保留歧义但覆盖低、C 过度确定；无正式 Test。**
- [独立工程评审](docs/REVIEW-spec-v0.1.md)：两份初始文档的 P0/P1 缺口、可执行建议、需项目方拍板清单（Phase 0A/0B 阶段）。
- [工程契约与架构（v0.1）](docs/ARCHITECTURE.md)：Phase 0A/0B 的世界规则、动作语义、数据格式、切分、指标口径与隔离边界。
- [Phase 0A/0B 实验报告](docs/PHASE0-REPORT.md)：手工特征基线的两个种子结果与敏感性观察。
- [工程判断](docs/ENGINEERING-ANSWER.md)：两份文档能否直接写出工程实现、当时的取舍与仍需拍板事项。
- 原文落盘：[文档一](docs/source/SOURCE-01-数据与实验设想.md)、[文档二](docs/source/SOURCE-02-研发计划书-V0.1.md)。

## 这个仓库里有什么

| 组件 | 位置 | 状态 |
|---|---|---|
| Phase 0A 确定性二维世界模拟器（80×80 RGB，形状/颜色/大小，grasp/grow/shrink 等 8 动作）；可选角度/遮挡/新形状渲染 | `mdl/world.py` | 已实现；v0.1 输出保持向后兼容，单测覆盖 |
| Phase 0A/0B 经验生成器：500/100/120 场景，visible/oracle 双写，整场景切分，4 个形状×颜色组合留出 | `mdl/generate.py` | 已实现、逐字节可复现 |
| Phase 0B 手工特征基线：前景分割、中位 RGB、8×8 轮廓、原型聚类、在线跟踪 | `mdl/perception.py`, `mdl/learner/`，独立新模块 `mdl/phase0c/` | **永久保留为对照 E3**；静态聚类器，不是预测器 |
| Phase 0A/0B 独立评估器 | `mdl/evaluation/` | 已实现；v0.1 两个种子 100% 结果与敏感性见 0B 报告 |
| Phase 0C 数据：base v2（同 seed-20261220 场景 + 可见 `holding` 本体感受，帧/真值与 v0.1 字节一致）；成对干预；7 个 G2 迁移套件 | `mdl/phase0c/data.py` | 已实现、已生成正式数据、测试通过 |
| Phase 0C 像素世界模型：PyTorch 2.9.1+cu130，906,790 参数；输入 RGB + action + effector + holding；输出下一帧 + 下一本体感受 | `mdl/phase0c/model.py`, `train.py` | 已实现；action 与 no_action 同预算各训练 16 epochs |
| Phase 0C 评估：单步预测、开环 rollout、G3 反事实、对象级表示探针、E3 手工特征探针、预注册判据核算 | `mdl/phase0c/evaluate.py`, `probes.py`, `hand_baseline.py`, `tools/analyze_phase0c.py` | 已实现、已跑正式评估并写入报告 |
| Phase 0D 在线学习原型：OPAL 原型 EMA、FullRefit 对照、惊奇度调度、主动探测、持续学习、CPU 资源测量 | `mdl/phase0d/`，基准 `tools/benchmark_phase0c_cpu.py` | **已实现，17 项 0D 单测通过**；三正式种子结果见 0D 报告；未做同输入三方对照/在线梯度 NN 对照 |
| 测试：原 35 项 + Phase 0C 15 项（数据 7、探针 5、模型 3）+ Phase 0D 17 项 | `tests/`，`python -m unittest discover -s tests -v` | **67 项全部通过**（bundled Python 下 3 项 torch 模型测试自动 skip；`.venv` 下 67 项全通过） |
| Phase 0A/0B 验收脚本：按 manifest 重生成并逐文件哈希；v0.1 对 v0.2 场景一致性检查 | `tools/verify_regeneration.py`, `tools/check_phase0c_base_identity.py` | 已通过：v0.1 11,489 + 14 文件一致；v0.2 base 11,485 帧 + 5 oracle 文件与 v0.1 一致 |
| 关系/事件/因果学习、语言接地、意义组合、语言生成 | — | **未实现**（仅 0A/0B 侧有 relation/event oracle 数据接口） |

正式 Phase 0A/0B 产物在 [`runs/phase0/seed-20261220/`](runs/phase0/seed-20261220/)；正式 Phase 0C 产物在 [`runs/phase0c/seed-20261220/`](runs/phase0c/seed-20261220/)：
`data/`（base、interventions、g2_* 与 manifest）、`models/{action,no_action}/`（model.pt、history.json、train_summary.json、eval_metrics.json）、`reports/phase0c_report.{json,md}`。

## 快速开始

### Phase 0A/0B（只需 numpy + Pillow；本机用 DSH 自带 Python 3.12）

在 `MDL/` 目录下：

```bat
python -m pip install -r requirements.txt

python -m mdl.cli run --run runs\phase0\seed-20261220 --seed 20261220 --force
:: 测试（无 torch 时 Phase 0C 模型测试自动跳过）
python -m unittest discover -s tests -v
```

### Phase 0C（需要 PyTorch；本机为 RTX 5060 + CUDA 13.0 wheel）

`.venv/` 已创建为带 system-site-packages 的本地环境。若在一台新机器复现：

```bat
python -m venv --system-site-packages .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.org/simple --progress-bar off

:: 一键复现：数据 -> action/no_action 两模型训练 -> 评估 -> 报告（本机约 6 分钟）
.venv\Scripts\python.exe -m mdl.phase0c run --run runs\phase0c\seed-20261220 --seed 20261220 --force
:: 分步：data / train --name action|no_action / eval
.venv\Scripts\python.exe -m mdl.phase0c eval --run runs\phase0c\seed-20261220 --device cuda
.venv\Scripts\python.exe tools\analyze_phase0c.py

:: 全部测试（含 3 项 torch 模型测试）
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

说明：RTX 50 系列需要 CUDA 12.8+ 的 PyTorch wheel；没有 NVIDIA GPU 时用 CPU wheel（例如
`.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu`），代码会走 CPU，训练较慢但结果流程相同。`run --force` 只回收本命令拥有的 `data/ models/ reports/` 子目录。`tools/analyze_phase0c.py` 按任务书判据核算 P1/P2/P3。

### Phase 0D（只需 numpy + Pillow；CPU-only，无 torch/GPU）

在 `MDL/` 目录下（本机可用 bundled Python；`.venv` 也可）：

```bat
:: 0D-2/0D-3：OPAL 在线学习 + 局部 vs 全量重拟合（种子 101/202/303）
python -m mdl.phase0d run-all --out-root runs\phase0d --seeds 101 202 303
:: 0D-4：惊奇度调度三策略（种子 401/402/403）
python -m mdl.phase0d sched-all --out-root runs\phase0d --seeds 401 402 403
:: 0D-6：持续学习（种子 601/602/603）
python -m mdl.phase0d continual --out runs\phase0d --seeds 601 602 603
:: 0D-5：主动属性探测（种子 801/802/803）
python -m mdl.phase0d active --out runs\phase0d\active_exploration.json --seeds 801 802 803
:: 0D 单测
python -m unittest tests.test_phase0d -v

:: 0D-1 的 Phase 0C CPU-only 微基准（可选，需要 .venv 里的 torch）
set CUDA_VISIBLE_DEVICES=
.venv\Scripts\python.exe tools\benchmark_phase0c_cpu.py
```

Phase 0D 不生成/不存 PNG 训练语料，只写结果 JSON、日志、状态快照；输出在 `runs/phase0d/`。全部配置与种子划分见 [实验协议](docs/phase0d/EXPERIMENT-PROTOCOL.md)；结果与限制见 [详细报告](docs/phase0d/README.md)。

## 数据长什么样

### Phase 0A/0B（v0.1）

模型可见数据（`run/visible/`，学习器只拿到这个目录）：

```
visible/
  spec.json                 # 仅通道形状/编码：80×80 RGB、8 维 one-hot 动作、effector 传感器
  train/ val/ test/
    transitions.jsonl       # 每行：episode_id, step, observation, action[8], next_observation, sensors, next_sensors
    frames/<episode_id>/<step>.png
```

评估专用真值（`run/oracle/`，学习器不读取）：

```
oracle/
  legend.json               # 形状/颜色/大小/动作的名字与 RGB（仅评估侧）
  object_truth*.jsonl       # track_id、shape、color、radius、position、rgb、combo_unseen_in_train
  relation_truth*.jsonl     # 接触、抓取、相邻关系
  meaning_truth*.jsonl      # 动作名、位移、抓取/缩放结果、事件
  concept_truth.jsonl       # 切分规则与留出组合清单
```

可见数据中不含属性名、动作名、track_id、组合留出信息或种子；自动化测试检查。`run/run_manifest.json` 是编排侧配置/耗时清单，训练入口不会收到它。

### Phase 0C（`runs/phase0c/seed-20261220/data/`）

```
data/
  base/visible/{train,val,test}/{transitions.jsonl,frames/...}
       # 与 v0.1 正式场景同种子、同帧、同真值；spec format=mdl-phase0c-v0.1，sensors 加入 holding(0/1)
  base/oracle/...                       # 与 v0.1 字节一致
  interventions/visible/{train,val,test}/{transitions.jsonl,frames/groups.<split>.jsonl}
  interventions/oracle/{object,relation,meaning}_truth.<split>.jsonl
  interventions/oracle/intervention_truth.<split>.jsonl
       # 成对分支：同初态、仅第 0 步动作不同、后续动作相同；oracle 记录每步像素差异数/对象状态差异/夹持差异
  g2_bg/ g2_noise/ g2_size/ g2_rotation/ g2_occlusion/ g2_novel_shape/ g2_novel_color/
       # 各 24 个仅 test 场景（visible/test + oracle），从未进训练/选模
  manifest.json                         # 生成配置、计数、动作覆盖、家族分布
```

`visible/groups.<split>.jsonl` 只给 group_id/episode_ids/pivot_step（配对元数据，无标签）；隐藏差异只在 `intervention_truth`。G2 套件的具体变化与本体论说明见[任务书 §2.3](docs/PHASE0C-TASKBOOK.md)。

## 实验证明了什么、没证明什么

### Phase 0A/0B（详见 [0B 报告](docs/PHASE0-REPORT.md)）

**已验证（工程事实）**

- 同种子可逐字节重生成（v0.1：11,489 visible + 14 oracle 文件哈希一致；生成 2 个正式种子）；帧、动作、状态来自同一模拟状态。
- 可见/真值树、训练/验证/测试整场景隔离；4 个留出组合只在 test；逻辑隔离测试通过；学习器只读 visible。
- 手工特征基线在干净世界里按 4+4 原型达到对象级 100%，但这**不是**自主概念形成：感知轴是人预先设计的，世界无遮挡/旋转/噪声，因子独立且各属性值训练中都出现过。

### Phase 0C 第一轮（详见 [0C 报告](docs/PHASE0C-REPORT.md)）

**已验证 / 正面但有限**

- 像素模型（action）base test 变化区 MSE 0.0702，低于复制上一帧的 0.1703（P1 通过）；但全像素 MSE 反而差于 copy，变化区定位 IoU 仅约 0.025。
- 颜色可线性读出（100%）、相邻帧对象身份 top-1 99.86%、动作条件 holding 预测 100%（no_action 88.9%/94.6%）；多步 rollout 中 action 模型在变化区优于 no_action 16%–39%；G3 成对干预中模型确实产生了动作相关的预测差异（54%–60% 的 pair 在 h2–h5 有差异，方向余弦 h2=0.1225、h3=0.1132），但均值 0.0928 未过 0.10 门槛。
- G2 七个套件上变化区 MSE 都低于 copy，但 action 相对 no_action 绝大多数只有 0.5%–2.8% 改善；新背景/noise/size/rotation/occlusion 下的属性探针显示颜色较稳、形状弱；novel shape/color 探针无法识别新值（OOD），不构成未知拒绝能力。

**未通过预注册判据 / 不能声称**

- P2、P3 未通过 → 第一轮 Phase 0C 未通过；没有“可读、可迁移的形状概念”，没有证据说模型自主形成了概念，更不涉及意义、关系、因果或语言。
- 本轮只有单训练种子、单架构/预算和线性探针，没有显著性/置信区间；线性读不出形状不等于完全没有形状信息（非线性探针未做），但足以否定“本轮已形成可读形状表示”。
- 未知检测/开放集拒绝校准**未实现**；**不声称**模型“知道自己不知道”。
- oracle 仍是逻辑隔离，不是 OS 级权限隔离；形状未知阈值校准问题仍未解决（承接评审保留的工程问题）。

## 下一步（需先更新任务书/预注册，不回头修改本轮判据）

1. 对形状表示失败做诊断与新预注册实验：非线性/对象级多尺度探针、latent next-state prediction（EMA target / 抗塌缩正则）、形状/边界加权或结构化目标；与 E2/no_action 同预算比较。
2. 针对性改进动作条件预测与多步/反事实指标（把 rollout 收益写进新的预注册，而不是追认本轮 P2）；同时处理 change IoU 低与全像素 MSE 差于 copy 的问题（对象级/离散变化预测）。
3. 增加训练种子与架构稳健性；再扩 G2/G3 与未知检测校准；OS 级隔离若执行不可信代码再单独立项。
4. 继续遵守“先概念/表示、后语言”：在 Phase 1 概念自主形成验收前不进入中文/生成阶段。

### Phase 0D 下一步（基于本轮暴露的问题）

1. 补齐**同输入/同经验流**三方对照：小型在线梯度神经网络候选 + Phase 0C 模型在 0D 流上的同特征/原始像素评估；当前报告不声称已完成这个对照。
2. 形状阈值边界：置信度驱动的原型拆分/合并，用有界原始经验记忆按需回放修正（0D-6 seed602 的 4/5 过分割）；同时改进组合关联的有界记忆（FullRefit 的 5/9、7/16 遗忘）。
3. 把**感知可靠性/无效观测检测**与惊奇度调度分开：本轮发现重像素噪声会破坏前景分割，调度器不能替代感知置信度；补遮挡/旋转/强噪声压力测试。
4. 0D-5 从抽象属性探测扩展到世界动作与未知新概念学习；更多训练种子、置信区间与阈值敏感性曲线。
