# MDL：从可判分的经验环境到像素表征学习（Phase 0A / 0B / 0C）

> **GitHub 精简仓库说明（2026-12-20）**：本仓库只提交**代码、文档、报告、日志、校验工具、两个模型 checkpoint 与 0A/0B 评估报告**（82 个文件，约 7.6 MB）；**没有提交生成的图像数据集**（约 92 MB 的 `runs/phase0c/seed-20261220/data/` 与 `runs/phase0/.../visible|oracle`）。这些数据全部可由本 README 的固定种子命令重建，生成代码、配置与报告都在仓库内；完整交付文件夹与 zip（含全部数据与完整 SHA-256 清单）保留在本地 `release/`，不在此仓库。详见 `runs/phase0c/seed-20261220/DATA-NOT-INCLUDED.md` 与 `runs/phase0/README.md`。

这是一个**全新项目**，与工作区里原有项目无关。它把两份 V0.1 文档落成可以实际运行、可复现、可被隐藏真值判分的实验系统，并按评审批准进入 Phase 0C 自主表征学习。

## 当前状态（2026-12-20）

- **Phase 0A/0B 工程底座 + 手工特征基线：已通过工程验收**（评审结论：工程环境与数据生成、隔离、复现、基础无标签视觉基线通过；**Phase 1 概念自主学习未通过/未实施**）。
- **Phase 0C 第一轮已实现并正式运行**：这是一个约 90 万参数的小型卷积世界模型，**直接读取原始 RGB + 动作 + 本体感受（effector、holding）**，不用任何人工颜色/形状特征；训练目标是下一帧预测 + 当前帧重建。
  - 按**训练前冻结**的判据：**P1 预测技能通过；P2 使用动作、P3 表示可读性未通过 → 第一轮 Phase 0C 未全部门槛通过。**
  - 正面但有限的信号：变化区 MSE 0.0702 vs 复制上一帧 0.1703（低 58.8%）；颜色探针 100%；相邻帧身份 top-1 99.86%；动作模型学到 holding 动力学（验证 BCE 1.5e-5 vs no_action 0.328），多步 rollout 比 no_action 好 16%–39%。
  - 关键失败：形状探针只有 **28.48%**（4 类），未见组合同时读对颜色+形状只有 **5.64%**；动作条件的 G3 单步只比 no_action 好 2.94%（门槛 10%），反事实方向余弦均值 0.0928（门槛 >0.10）。**不声称模型已形成可迁移的形状概念，更不声称“意义”。**
- 本轮未做：独立 latent 预测损失/对比学习、非线性或对象级探针、多训练种子、开放集未知检测校准、OS 级权限隔离、语言阶段。

完整细节见 [Phase 0C 任务书](docs/PHASE0C-TASKBOOK.md)（判据在正式训练前冻结）与 [Phase 0C 第一轮实验报告](docs/PHASE0C-REPORT.md)（含逐项通过/失败与失败分析）。

## 文档地图

- [Phase 0C 任务书](docs/PHASE0C-TASKBOOK.md)：唯一假设、保留边界、G0/G1/G2/G3 定义、模型/损失、三类对照、预注册判据。
- [Phase 0C 第一轮实验报告](docs/PHASE0C-REPORT.md)：实测数字、预注册判据核算、失败分析、状态分级。
- [Phase 0C 自动逐项报告](runs/phase0c/seed-20261220/reports/phase0c_report.md) · [JSON](runs/phase0c/seed-20261220/reports/phase0c_report.json) · [判据核算 JSON](runs/phase0c/seed-20261220/reports/phase0c_analysis.json)。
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
| 测试：原 35 项 + Phase 0C 15 项（数据 7、探针 5、模型 3） | `tests/`，`python -m unittest discover -s tests -v` | **50 项全部通过**（需用带 torch 的 `.venv` 才能跑模型 3 项；无 torch 时其自动 skip） |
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
