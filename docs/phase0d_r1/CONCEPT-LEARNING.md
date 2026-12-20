# CONCEPT-LEARNING.md — Phase 0D-R1 Task R4 自主概念形成与局部修正

## 0. 结论（先说要紧的）

**状态：机制已实现并实际运行于 R2 学到的表示；核心结果是失败（负结果）。**

- 在 R2 **可学习感知嵌入**上，新的无标签概念管理器 `mdl/r1/concepts.py` 在 3 个正式种子（9411/9422/9433）全部达到 **48/48 原型上限**，只发生 `create` 事件（无 merge/split 成功），base 测试 both **7.5% / 8.13% / 3.75%**（16 类；chance 6.25%），background both 6.25% / 7.5% / 1.25%。颜色纯度 0.64–0.74、形状纯度 0.53–0.56，无法支持“形成了可复用属性概念”的声明。
- 调参种子（9400，独立探针）上试了 13 组阈值（raw 5 组 + PCA16 白化 5 组 + PCA32 白化 3 组）：最好只有 **base both 13.13%**（PCA32 白化，20 原型；颜色纯度 0.67、形状纯度 0.38），仍远远不够。默认探针没有用于阈值选择。
- 根因在感知表示（R2 报告）：颜色虽然线性可读 93.75%，但**同色内/异色间余弦距离中位数 0.83/0.87 几乎相同**——嵌入几何被位置/大小/背景等 nuisance 主导，不按颜色成簇；形状线性探针只有 18–31%，相当于没有学到形状。**“线性探针可读出”不等于“可用于无监督概念形成”。** 本轮不能把旧的手工特征 OPAL 结果混入，冒充“新感知上的概念形成”。
- 已完成并可复用的是**机制与过程记录**：新概念确认（pending）、边界警告的 shadow split、近重复原型 merge、provenance evidence、事件日志与状态保存/恢复；这些机制在合成单位向量测试中有效，但在当前 R2 表示上无法产生稳定概念。分析表明需要先解决表示/目标或做表示对齐（如更好的自监督目标/对比负例设计），再重测本概念学习者。

## 1. 概念管理器（`mdl/r1/concepts.py`）

`ConceptLearner` 只接收无标签嵌入 `e`（L2 归一化）与 provenance key，不使用颜色/形状标签。默认配置（`ConceptConfig`）：

- `accept_threshold=0.30`（余弦距离），familiar 观测 → 匹配原型 EMA（`ema_alpha=0.05`）+ 计数；
- 新/高新奇观测 → 进入 **pending candidate**；30→40 步窗口内需 **confirm_new=2** 次相似（`candidate_tol=0.20`）才创建新原型（避免单次噪声成为概念）；
- 对 accepted 但距离处于边界带（>warn_fraction 0.72 × accept）的观测，同时更新到 **split shadow** pending；`confirm_split=3` 次同类边界观测 → 从父原型分裂出子原型；
- **merge**：两个原型 centroid 余弦距离 ≤ `merge_threshold=0.06`、且计数均 ≥ `merge_min_count=3` → 合并（加权均值、证据合并、移走重复 id）；这是为过度分割提供修正机制；
- `max_prototypes=48`；每个原型保留最近 `evidence_per_concept=32` 个 provenance key；`events` 记录 create/merge/assign/pending（最多 2000 条）；
- 状态可 `save/load`（pickle）；`assign_batch` 只读；评估用 Hungarian 命名在独立参考池上拟合。

**这些机制回答了任务问题“如何避免一次异常变成概念 / 如何合并/分裂 / 如何保留 provenance”的代码实现层面；不代表它们在当前表示上已经有效。**

## 2. 实验协议

- 固定 R2 最终编码器（`perception_encoder.pt`）作为**真实的可学习感知表示**；没有替换回手工颜色/形状特征。
- 概念流（`tools/r4_concept_experiment.py::sample_concept_observation`）按需渲染 80×80 单对象原始帧，不带语义标签：
  - p1 240 条：red/blue × circle/square（4 对象概念）；
  - p2 360 条：+green、+triangle（3×3=9）；
  - p3 480 条：+yellow、+diamond（4×4=16）；
  - p4 240 条：再次全部 16 组合；合计 **1320** 条观测；
  - 每条包含 nuisance：半径 5/7/9、角度 −20°/0/20°、三标准背景，位置随机。
- 编码器（冻结）把每帧变为 64 维嵌入；概念管理器逐条 `observe(e, provenance)`，不更新编码器；每个阶段末用独立探针池评估。
- 正式流种子：**9411, 9422, 9433**；调参流种子 9400 + 调参探针 offset +50000。正式最终探针与 `probe_fit` 用默认 seeds；oracle 颜色/形状只用于评估（Hungarian 原型→组合命名在 probe_fit 上拟合）。
- 对照/消融：`immediate_no_merge`（confirm_new=1、无 split、无 merge，相当于立即 leader 创建）与 `adaptive`。两套都在同一嵌入/流上。

## 3. 正式结果（默认探针；每 seed 独立运行）

| seed | 策略 | 最终原型数 | 事件 | base both | base 颜色/形状 | background both | 颜色纯度 / 形状纯度（base） |
|---:|---|---:|---|---:|---|---:|---|
| 9411 | adaptive | 48（上限） | create 48 only | 7.50% | 28.75% / 13.13% | 6.25% | 0.7375 / 0.5563 |
| 9422 | adaptive | 48 | create 48 only | 8.13% | 33.13% / 10.63% | 7.50% | 0.7000 / 0.5250 |
| 9433 | adaptive | 48 | create 48 only | 3.75% | 18.13% / 11.25% | 1.25% | 0.6438 / 0.5312 |
| 9411 | immediate_no_merge | 48 | create 48 | 9.38% | 25.63% / 19.38% | 4.38% | 0.6250 / 0.5250 |
| 9422 | immediate_no_merge | 48 | create 48 | 4.38% | 18.75% / 11.25% | 4.38% | 0.6250 / 0.4875 |
| 9433 | immediate_no_merge | 48 | create 48 | 1.88% | 23.13% / 12.50% | 6.25% | 0.5875 / 0.5500 |

（颜色/形状纯度是簇的 majority-label 纯度，并非实例级解码准确率；`base both`/颜色/形状 是经 probe_fit Hungarian 映射后的实例级准确率。数字来源为 `runs/r1/r4_concept_results.json`。16 类 chance=6.25%。）

**过程记录**：所有正式运行均只有 create 事件达到上限 48；没有 merge、没有 split、没有成功把新知识组合进已有概念。即算法没有修正其早期的过度分割，也没有形成 16 个对象概念。原型创建 48 个后到达 `max_prototypes` 上限，新候选不能继续创建。

## 4. 调参诊断（seed 9400 + 独立调参探针 offset 50000；不覆盖正式结果）

运行记录：`runs/r1/r4_geometry_probe.log`（原 `_r4_probe.py` 临时脚本输出）；无标签使用默认正式探针。

| 预处理 / 接受阈值 | 最终原型 | base both | 颜色纯度 | 形状纯度 | 备注 |
|---|---:|---:|---:|---:|---|
| raw accept 0.60 | 6 | 7.50% | 0.356 | 0.325 | 14 pending；仅 create 6 |
| raw accept 0.80 | 3 | 6.88% | 0.319 | 0.325 | 4 pending |
| raw accept 0.95 | 2 | 7.50% | 0.331 | 0.294 | 1 pending |
| PCA16 白化 accept 0.10 | 7 | 7.50% | 0.438 | 0.369 | 40 pending |
| PCA16 白化 accept 0.20 | 20 | 8.13% | 0.631 | 0.431 | 39 pending |
| PCA16 白化 accept 0.45 | 27 | 10.62% | 0.725 | 0.444 | 17 pending；base 颜色/形状 44.37%/18.12% |
| PCA32 白化 accept 0.20 | 14 | 11.88% | 0.544 | 0.388 | 35 pending |
| PCA32 白化 accept 0.35 | 20 | **13.13%** | 0.669 | 0.381 | 28 pending |

PCA 白化只用无标签嵌入拟合（无标签），但即使如此仍远低于 16 概念目标。**未发现任何阈值使本表示产生稳定的 16 对象概念。**

**几何诊断**（用 R2 `r2_probe_embeddings.npz` 的 probe_fit 嵌入，仅评估无需标签）：同色（含不同形状）余弦距离中位数 0.83，异色 0.87；同组合内 0.83；分布高度重叠。kNN（原始嵌入）颜色 79.4%、形状 20.6%；PCA16 白化 kNN 颜色 84.4%、形状 23.7%。表示保留了可线性读出的颜色方向，但不是按对象/颜色聚类的度量几何；形状信息基本不存在。

## 5. 与任务书问题的逐项回应

| 问题 | 本轮实际结论 |
|---|---|
| 如何发现重复出现的相似对象？ | 机制：pending 确认 + cosine 原型。在合成单位向量测试中有效；在 R2 嵌入上失败（阈值/几何不匹配→立即达到 48 上限）。 |
| 区分外观变化与概念变化？ | **未实现/失败**：R2 嵌入被 nuisance 主导；概念管理器没有学到外观不变性；需先改进表示目标或加入显式不变性。 |
| 发现不同属性之间的组合？ | **未实现**：当前概念管理是对象级原型，不对颜色/形状因子分解；无组合复用/组合概念实验。R2 的线性探针只能说明属性可解码，不等于组合概念。 |
| 两个内部原型是否应合并？ | 机制已实现（余弦近重复+最小证据）；在 R2 嵌入流上未触发（因原型过于分散，且到上限后无合并对象满足条件）；在 **OPAL seed602 真实过分割**上，记忆证据修正合并成功（见 EXPERIENCE-MEMORY.md，96.25%→100%）。 |
| 原型是否应分裂？ | shadow split 机制已实现（边界带重复观测确认）；在 R2 嵌入流上未成功触发（所有观测要么远离被 pending 吞掉，要么形成新原型，未见已分配原型的稳定子模式）；在合成测试中有效。 |
| 保留尚未确认的新概念？ | pending 机制已实现并在合成测试中验证；R2 流中大量 pending（调参时 1–40 个）说明它确实在缓冲，但后续合并/清理失败；没有形成可用新概念。 |
| 避免噪声形成大量错误概念？ | pending 确认避免单个 outlier 立即成概念（合成测试通过）；但 R2 流中 nuisance 变化使真实观测也大量落在阈值外，导致 48 个概念——从外部看仍等于“噪声/变化形成大量错误概念”，失败。 |
| 修正以前的错误判断？ | 概念管理器自身的 merge 在本流未成功；**OPAL seed602 原模型用经验记忆成功合并了重复形状原型**（R6，另一个机制验证，不是 R4 的 R2 嵌入流）。 |

## 6. 特别关注的原 0D 问题

- **seed 602 形状过度分割**：在旧 OPAL 手工特征上仍然存在（4 色/5 形状），本轮通过 R6 的**证据记忆合并**修正到 4 色/4 形状、vocab4 both 96.25%→100%（见 EXPERIENCE-MEMORY.md）。这不是 R2 可学习表示上的概念学习成功；是旧特征上的机制验证。
- **概念边界不稳定**：本轮 R2 嵌入上完全没有稳定边界（48 上限）；形状未学导致无法判断颜色之外的边界。
- **组合记忆丢失**：本轮新概念管理器只做对象原型 + provenance，不做永久组合/关联记忆；**未解决**。FullRefit 0D 的 5/9、7/16 组合格子遗忘是上轮证据，本轮没有在 R2 上重新实现/解决组合记忆。
- **旧知识与新知识冲突**：R2 背景适应显示颜色旧 base 略降（93.75→91.25%）、新背景大幅升（53.75→93.13%）；概念管理器没有解决冲突（R4 在 R2 表示上未达到可用状态）。

## 7. 状态与后续

- **已实现**：`ConceptLearner`（确认/pending/EMA/shadow split/merge/provenance/事件日志/保存恢复），学习与评估脚本，阈值/PCA 诊断。
- **已实际运行**：3 个正式种子 × 2 策略；调参 13 组；正式结果和过程记录已写 JSON。
- **已通过独立测试**：`tests/test_r1_core.py` 中 ConceptTests（创建确认、孤立异常 pending、新概念确认、split、merge、保存恢复、评估）通过；**合成向量测试通过不代表真实表示上成功**。
- **有实验结果但尚未充分验证/失败**：R2 嵌入上的概念形成=失败；object-concept ARI/NMI 很低（best base both ~13%）；因失败未做更多消融/多种子统计。
- **未实现/仅有设计**：属性因子分解与组合概念、因果/关系证据、基于记忆的概念边界修正集成到 R2 流、解决组合记忆遗忘、长时程漂移、在更好的可学习感知上重测。
- **下一步（基于本轮真实失败）**：先修 R2 表示（让形状/不变性进入嵌入，使表示几何可聚类），再复测 ConceptLearner；在此之前不应宣布“自主概念形成”。

## 8. 复现与产物

```bat
.venv\Scripts\python.exe tools\r4_concept_experiment.py --seeds 9411 9422 9433 --out runs\r1\r4_concept_results.json
.venv\Scripts\python.exe tools\r4_concept_experiment.py --seeds 9400 --probe-offset 50000 --out runs\r1\r4_tuning.json
```

- 代码：`mdl/r1/concepts.py`、`tools/r4_concept_experiment.py`、`tests/test_r1_core.py`。
- 结果：`runs/r1/r4_concept_results.json`、`runs/r1/r4_tuning.json`、`runs/r1/r4_geometry_probe.log`、`runs/r1/r4_seed602_probe.log`、`runs/r1/r4_formal log`（`runs/r1_r4_formal.log`）。
- 依赖的感知表示：`runs/r1/perception_encoder.pt`；探针嵌入：`runs/r1/r2_probe_embeddings.npz`。
