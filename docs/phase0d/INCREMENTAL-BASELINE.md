# INCREMENTAL-BASELINE.md — Phase 0D 任务 0D-2 在线增量学习基线

状态：**已实现 / 已通过测试 / 已有三正式种子实验**。本轮候选是 **OPAL（Online Prototype Attribute Learner）**：CPU-only、非全量梯度、逐条经验、局部原型更新与有界原始帧记忆。不把它写成“通用自主概念学习”；它工作在共享的无标签对象特征之上（前端为 Phase 0B 手工感知，见协议）。

## 1. 数据如何变成“连续经验流”

- `mdl.phase0d.streams.staged_stream(seed)` 按需在内存中生成单对象 80×80 RGB 观察；**不保存 PNG 语料、不预读完整训练集、不预生成全部帧**。第 i 条经验由 `(seed, stream, i)` 确定，可任意随机访问/重放。
- 学习接口：
  ```python
  frame, truth = stream.experience(i)     # truth 只留在实验器/评估器，不进学习器
  feats = single_object_features(frame)   # 无标签特征提取（感知）
  learner.learn(feats, frame)             # 一条经验 → 一次内部状态更新
  ```
  `OnlinePrototypeLearner` 不接收颜色/形状名字、track_id 或 oracle 字段。
- 流结构：stage1 600（red/blue × circle/square 的 3 个组合，blue-square 留出）→ novel_combo 150（blue-square）→ new_values 300（green/triangle 新属性）→ slight_variation 150（半径/颜色抖动变化）。合计 1200 条；每阶段末尾与固定检查点评测（**评估耗时单列，不混入学习耗时**）。
- 学习器状态可 `save()`/`load()`（pickle）：原型、计数、composition、replay、统计量全部保存。测试与正式实验覆盖 600 步断点恢复后继续到 1200 步。

## 2. OPAL 一条经验做什么

1. `single_object_features(frame)`：估计背景→前景连通域→对象中位 RGB + 8×8 合并轮廓（64 维）→ 最近颜色/形状原型距离。
2. 若最近颜色/形状距离 ≤ 容差（25 / 2.7）：仅 EMA 更新**匹配到的那一行**原型（`lr=0.05`），对应计数+1。
3. 若超过容差：新建该属性原型（上限 32 个；本轮正式阶段流只新建 3 个颜色 + 3 个形状）。
4. 若 (颜色原型 id, 形状原型 id) 组合首次出现：写入 composition 集合（仅 1 个 cell）。
5. 把当前帧拷贝进容量固定 256 的环形原始经验记忆（有界；不参与本轮更新计算，只是保留可用于后续召回的 raw 经验；不属于概念参数）。

每个普通已知样本只改 1 个颜色原型行、1 个形状原型行；composition 只在第一次出现新组合时改。结构修改计数见 `stats`。

## 3. 正式结果（3 个种子：101, 202, 303；每种子 1200 条单遍）

### 3.1 逐条学习曲线与原型发现

检查点（每点是固定 held-out 测试池：stage1 120 个对象实例，stage2 180 个实例）：

| 步数 | 阶段 | 原型数 (色/形) | composition cells | 颜色 / 形状 / both 准确率 |
|---:|---|---:|---:|---:|
| 30 | stage1 | 2 / 2 | 3 | 100% / 100% / 100% |
| 60 | stage1 | 2 / 2 | 3 | 100% / 100% / 100% |
| 120 | stage1 | 2 / 2 | 3 | 100% / 100% / 100% |
| 240 | stage1 | 2 / 2 | 3 | 100% / 100% / 100% |
| 450 | stage1 | 2 / 2 | 3 | 100% / 100% / 100% |
| 600 | stage1 结束 | 2 / 2 | 3 | 100% / 100% / 100% |
| 750 | novel_combo 结束 | 2 / 2 | 4 | 100% / 100% / 100% |
| 900 | new_values 中 | 3 / 3 | 9 | 100% / 100% / 100% |
| 1050 | new_values 结束 | 3 / 3 | 9 | 100% / 100% / 100% |
| 1200 | slight_variation 结束 | 3 / 3 | 9 | 100% / 100% / 100% |

三个种子的 10 个检查点全部一致达到上表（`runs/phase0d/seed-*/result.json → incremental.checkpoints`；聚合见 `runs/phase0d/summary.json`）。**注意**：第一次评测在 30 条后，因此只能声称“到 30 条时 stage1 测试 100%”，不能声称 30 条以内每条都正确。留出组合 blue-square 在 stage1 后已能通过组合已有颜色/形状原型得到 100%（step 30 的 `unseen_combo both_acc=1.0`），没有任何新原型为该组合创建；到 step 750 才把该组合写入 composition 集合（+1 cell）。

- 新属性：green 与 triangle 的原型在 stage2 出现时被创建（step 900 前已 3/3）；旧原型行没有重建。
- 轻微变化：slight_variation 150 条没有产生任何新原型（仍 3/3），variation 测试 120 实例 both=100%；说明 EMA 局部更新 + 容差吸收了此处的半径/颜色抖动变化。
- 无“经验回放/多次遍历”：正式运行中每条经验只被学习一次（单遍）。`replay_entries=256`（最新 256 条原始帧）。

### 3.2 逐条成本（CPU-only；3 种子，mean per experience）

| 阶段 | 计时口径 | 每 seed 均值（ms/条） |
|---|---|---:|
| 环境生成 | `stream.experience(i)`（内存渲染，非模型） | 0.0985（范围 0.0924–0.1041） |
| 数据加载/交接 | 流 → 循环的数组引用 | ~0.0003（无磁盘语料） |
| 感知+最近原型匹配 inference | `single_object_features` + assign | 0.5781（0.5352–0.6114） |
| 学习更新（OPAL 局部） | `learner.learn(feat, frame)` | 0.0454（0.0406–0.0492） |
| 评估（独立） | 每检查点 3.26–3.64 ms；total 32.6–36.4 ms | 不计入上述学习 |

1200 条学习循环墙钟（含 10 次检查点评估）：0.840–0.952 s（3 seeds）。每种子最终 state：**4,916,124 B**（其中 256×80×80×3 raw frames ≈ 4.92 MB；原型 201 floats ≈ 0.8 KB；composition 9 cells）。进程峰值 WS 在这次增量运行中约 42.8 MB（seed101记录，含 Python）；模型内部状态远小于 replay 帧存储。

**成本分离**：若只算学习更新，1200 条共 **54.52 ms**（均值）/seed；如果把感知推理算入“单条处理”，是 0.62 ms/条；生成 0.10 ms/条单独列。评估 33–36 ms/run 不计入学习。

### 3.3 持续状态、断点恢复与重复回放

| 检查 | 结果（3 seeds） |
|---|---|
| 600 步保存状态 → 新进程/新对象加载 → 继续到 1200 vs 不间断 1200 | 最终 `state_hash()` **全部逐位相同**（`hashes_equal=True`；状态文件 4,930,237 B/seed） |
| 相同经验重复生成 | `frames_byte_identical=True`、truth 相等（索引 120） |
| 训练后继续测试旧知识 | 每个阶段检查点都重新测试 stage1 旧池（100%），见上表 |
| 新经验改变内部表示 | 原型创建：色 3 / 形 3；原型更新：色 1197 / 形 1197；新组合 9；每次普通样本只修改匹配行（tests 断言其余行逐位不变） |
| 状态保存前后一致性 | `save/load` 后 `state_hash()` 相同（单测）；clone 独立 |

### 3.4 与 Phase 0C 批量 CNN 基线的参照

| | Phase 0C 批量 CNN（历史） | Phase 0D OPAL（本轮） |
|---|---|---|
| 输入 | 原始 RGB+动作+本体感受 | 共享无标签对象特征（手工感知前端） |
| 可学习参数 | 906,790 NN 参数（3.6 MB） | 201 个原型浮点数 + 9 个组合 cell；无梯度 |
| 训练预算 | 10,473 条 × 16 epochs = 167,568 示例呈现；2,624 步 AdamW；GPU；156.44 s | 1,200 条单遍；每种子的学习更新 54.5 ms（CPU） |
| 经验/时间 | 批量全量离线；必须一次预载 | 逐条在线；不预载/不全量重训 |
| 既有评估 | 颜色 100%、形状 28.48%、未见组合 both 5.64%（原始像素线性探针） | stage1/2/variation 测试均 100%（对象特征原型命名口径） |

**这不是同输入、同口径的优劣结论**：Phase 0C 的弱项是原始像素形状表征，OPAL 的 100% 是用手工形状特征后的聚类结果。它只说明 0D 的增量机制能在其输入上以极低成本建立和保持这些概念结构；不能写成“OPAL 比 CNN 更懂意义”。真正的同前端公平比较是 §4 的 local vs full refit 对照，详见 `LOCAL-UPDATE-REPORT.md`。

## 4. 验收对照

| 验收项 | 结果 |
|---|---|
| 逐条处理经验 | ✅ 每次调用只接收一条 `ObjectFeatures` + 当前帧；无 batch 采样 |
| 不依赖全数据集重新训练 | ✅ 单遍；更新只改匹配行/新行；无全局梯度/全量遍历 |
| CPU-only 完整运行 | ✅ 无 torch/GPU；3 seeds 各 ~0.9 s 完成 1200 条+评估 |
| 新经验改变相关内部表示 | ✅ 新组合只增 composition；新颜色/形状只加对应原型；普通样本只更新匹配原型行 |
| 旧知识可重新测试 | ✅ 每阶段/每检查点固定池重测；stage1 旧知识始终 100% |
| 每条经验学习成本可统计 | ✅ 见 §3.2；学习更新与生成/感知/评估分别记录 |
| 状态保存/恢复 | ✅ 600 步断点恢复后最终 state hash 三 seed 完全一致 |
| 重复播放相同经验对照 | ✅ `experience(i)` 两次字节一致；`replay_check` |

## 5. 未完成/限制/当前问题

- **尚未实现**：小型在线梯度神经网络基线（本轮只有非梯度 OPAL 与非梯度全量重拟合）；Phase 0C 同一流/同一输入的重新训练对照；主动采样/自选经验（本轮流是环境给定）。
- **已观察但未充分验证**：在更难的原始像素输入、遮挡/旋转/噪声背景下，OPAL 需要更换/学习感知前端；本轮的 100% 是天花板效应（对象特征非常干净），不能用来预测更复杂世界的经验效率。
- **当前问题**：初始形状阈值对数据分布敏感（见 0C 报告与 0D-6 的 seed602，4 形状 sometimes 多出一个形状原型）；固定容差不是“自主形成概念边界”的完整机制；replay 只是保存，未参与本轮纠错；测试池规模 120/180 个对象、单一对象感知前端；没有统计置信区间（三 seed 结果完全相同，不表示总体方差为 0）。

## 6. 复现与产物

```bat
python -m mdl.phase0d run --seed 101 --out runs\phase0d\seed-101
python -m mdl.phase0d run-all --out-root runs\phase0d --seeds 101 202 303
python tools\summarize_phase0d.py --root runs\phase0d --seeds 101 202 303
python -m unittest tests.test_phase0d -v
```

产物：`runs/phase0d/seed-{101,202,303}/result.json`（incremental + local_vs_full + resume + replay）、`runs/phase0d/seed-101/state_at_600.pkl` 等；日志 `runs/phase0d_formal_run.log`、`runs/phase0d_summary_console.txt`。
