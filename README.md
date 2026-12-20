# MDL：从可判分的经验环境到低资源持续学习（Phase 0A / 0B / 0C / 0D）

> **GitHub 精简仓库说明（2026-12-20 更新，含 Phase 0D 第一轮快照）**：本仓库提交代码、文档、六份 Phase 0D 报告、测试、结果 JSON、日志以及 Phase 0C 精简快照（两个模型 checkpoint 与 0A/0B 评估报告）；当前共 126 个文件、约 8.3 MB。**不提交生成的图像/帧数据集、状态 pickle（如 `runs/phase0d/seed-*/state_at_600.pkl`）、`.venv/` 或完整本地 release/zip**。Phase 0D 的每条经验由固定种子在内存中按需生成，不落盘图像；状态 pickle 可由 README 的命令重建。详见 `runs/phase0d/DATA-NOT-INCLUDED.md`、`runs/phase0c/seed-20261220/DATA-NOT-INCLUDED.md` 与 `runs/phase0/README.md`。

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

完整细节见 [Phase 0C 任务书](docs/PHASE0C-TASKBOOK.md)（判据在正式训练前冻结）与 [Phase 0C 第一轮实验报告](docs/PHASE0C-REPORT.md)（含逐项通过/失败与失败分析）。

## 文档地图

- [Phase 0C 任务书](docs/PHASE0C-TASKBOOK.md)：唯一假设、保留边界、G0/G1/G2/G3 定义、模型/损失、三类对照、预注册判据。
- [Phase 0C 第一轮实验报告](docs/PHASE0C-REPORT.md)：实测数字、预注册判据核算、失败分析、状态分级。
- [Phase 0C 自动逐项报告](runs/phase0c/seed-20261220/reports/phase0c_report.md) · [JSON](runs/phase0c/seed-20261220/reports/phase0c_report.json) · [判据核算 JSON](runs/phase0c/seed-20261220/reports/phase0c_analysis.json)。
- **Phase 0D**：[总索引](docs/phase0d/README.md) · [实验协议与实际冻结配置](docs/phase0d/EXPERIMENT-PROTOCOL.md) · [资源基准 RESOURCE-BENCHMARK](docs/phase0d/RESOURCE-BENCHMARK.md) · [在线增量基线 INCREMENTAL-BASELINE](docs/phase0d/INCREMENTAL-BASELINE.md) · [局部更新 LOCAL-UPDATE-REPORT](docs/phase0d/LOCAL-UPDATE-REPORT.md) · [惊奇度调度 SURPRISE-SCHEDULER](docs/phase0d/SURPRISE-SCHEDULER.md) · [主动探索 ACTIVE-LEARNING-REPORT](docs/phase0d/ACTIVE-LEARNING-REPORT.md) · [持续学习 CONTINUAL-LEARNING-REPORT](docs/phase0d/CONTINUAL-LEARNING-REPORT.md)。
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
