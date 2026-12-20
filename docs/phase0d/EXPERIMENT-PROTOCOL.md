# Phase 0D 第一轮实验协议与实际配置

状态：**执行后整理记录**。Phase 0D 任务书 V1.0 由项目方在 2026-12-20 下发；本文件记录实际执行的配置、数据流、评估口径与种子分配。**用于调参/校准的种子（tuning）与正式报告的种子（formal）分开**，正式种子没有用于选阈值。正式结果出来后未修改任何阈值或评估分母；发现并修正的是“测量展示/无效噪声设计”的实现问题，均在下文与对应报告中披露。

## 1. 边界

- 保留 Phase 0A/0B/0C 代码、结果与报告；不修改已通过的 v0.1 环境/数据管线。
- Phase 0D 不使用 GPU；所有 0D 运行均在本机 CPU（Intel i5-14490F，16 逻辑核；Python 3.12.14，numpy 2.3.5，Pillow 12.3.0）。没有导入 torch 的 0D 运行路径。
- Phase 0C 批量 CNN 作为**高资源历史对照**；CPU-only 入口/微基准单独在 torch venv + `CUDA_VISIBLE_DEVICES=''` 下跑（`tools/benchmark_phase0c_cpu.py`）。原 Phase 0C 正式训练是 GPU 历史运行，未在 CPU 重训，也不与 0D 在线模型做同预算强比较。
- **0D 候选共享同一个无标签、手工设计的对象感知前端**（Phase 0B：边框背景估计 → 连通域 → 中位 RGB + 8×8 合并轮廓）。因此 0D 结论只关于“在这些对象特征上的在线学习机制”，不是原始像素端到端概念形成；原始像素基准仍是 Phase 0C。

## 2. 数据：在线按需生成，不写 PNG 语料

- 生成器 `mdl.phase0d.streams`：每次 `experience(i)` 在内存中渲染一个 80×80×3 单对象帧（颜色、形状、大小、背景、抖动/噪声按 spec 随机）；同一 `(seed, stream, i)` 可完全重放；不存任何帧文件。仅保存生成参数、种子、模型状态、日志、评估汇总；关键实验可重现。
- hidden truth（颜色/形状/组合/事件类型）只返回给实验运行器/评估器；学习器接口只接收 `ObjectFeatures`（无标签）与帧（用于有界记忆）。
- 三个评估/校准池由独立种子生成：`cal_stage1/ test_stage1 / cal_stage2 / test_stage2 / test_variation`（`mdl.phase0d.eval.POOL_SEEDS = 9101..9105`），与训练流种子无关。原型→名称的 Hungarian 映射只在 calibration 池上拟合，再冻结到测试池。

## 3. 共享模型 OPAL 与冻结超参

`mdl/phase0d/opal.py`: `OnlinePrototypeLearner`

| 配置 | 值 | 来源 |
|---|---|---|
| `color_tol` | 25.0 | Phase 0B 已用值；颜色类内/类间距离裕量大 |
| `shape_tol` | **2.7** | 仅在 tuning seeds 5/11/41/77/123 上检查；2.5 会在 seed 5 多分一类；2.6–2.8 均稳定 2/2→3/3；3.0 起在 seed 77 合并形状。正式种子未参与 |
| `color_lr`, `shape_lr` | 0.05 | EMA 局部可塑性；相等匹配原型仅更新对应行 |
| `replay_capacity` | 256 条原始帧（uint8 80×80×3） | 任务书建议起点；环形覆盖，固定上限 |
| `max_color_protos`, `max_shape_protos` | 32, 32 | 防止原型无限增长；本轮未触顶（除无差别/固定调度被噪声填充到 31–32） |
| 状态保存/恢复 | pickle：prototype 数组、计数、composition set、replay、统计量 | 600 步断点+恢复后最终 `state_hash()` 与不间断训练一致（三个种子） |

更新规则：对新特征求最近颜色/形状原型；若距离 ≤ 容差，只 EMA 更新匹配到的一行并计数；若超过容差则新建一个原型（受上限）；每个新 (colour_proto, shape_proto) 组合只在首次出现时写入 composition 集合；原始帧写入有界 replay。**没有 oracle 标签、没有全量梯度、没有数据集预加载。**

## 4. 0D-2 / 0D-3 的分阶段概念流（tuning seeds 之外）

`staged_segments` 长度：stage1 600 → novel_combo 150 → new_values 300 → slight_variation 150 = **1200 条**。

- **stage1** 只出现 3 个组合：red-circle, red-square, blue-circle（颜色 {red,blue}，形状 {circle,square}）；**blue-square 留出**。
- **novel_combo**：只出现 blue-square（已有原型的新组合；理论上无需新原型）。
- **new_values**：green-circle, green-square, green-triangle, red-triangle, blue-triangle（引入新颜色 green、新形状 triangle）。
- **slight_variation**：旧组合+blue-square，半径 {4,6,8,10,11}、颜色抖动 ±12（训练 stage1 用 {5,7,9}、±8），检验轻微变化不产生新概念。
- 评估检查点：30, 60, 120, 240, 450, 600, 750, 900, 1050, 1200 条经验（评估单独计时，不进学习耗时）。
- 正式种子：**101, 202, 303**（每个在独立进程中运行；调参仅用 7/5/11/41/77/123 等其它种子）。
- **局部更新 vs 全量重拟合**：`FullRefitLearner` 同特征、同容差、同 256 条有界缓存；**每处理一条经验，就用缓存内全部样本从头重算所有颜色/形状原型与全部 composition 集合**（每次写回全部结构）。不是梯度法，是高资源全量更新对照。两者共享同一帧/特征/流顺序。
- GPU 使用：否。

## 5. 0D-4 惊奇度调度流

- **共享 warmup 300 条**：stage1 组合的标准观察；三种策略都先用同一 OPAL 局部更新建立相同 2/2 原型；warmup 不计入调度统计。
- **调度阶段 1200 条**，确定性随机计划权重：known .60（stage1 组合、标准 nuisance）、slight .12（旧属性、半径 {4,6,8,10,11}、颜色抖动 ±12、像素噪声 σ=4）、noise .08（旧属性、颜色抖动 ±45、像素噪声 σ=4 的一次性有效观察）、novel_combo .06（blue-square）、novel_color .07（green-circle/green-square）、novel_shape .07（red-triangle/blue-triangle）。事件类型只存在 oracle/日志里，调度器看不到。正式种子 **401,402,403**；调度阈值只用调参种子 91/92 校准（见下）。
- 三类策略：
  - `always`：每条经验都调用 OPAL 局部 `learn`（包括更新匹配原型均值/计数与 composition）。
  - `fixed`：归一化惊奇度 `S = max(颜色距离/25, 形状距离/2.7)`；若 `S > 0.8` 或检测到未见组合则调用 `learn`；否则不更新。
  - `multi_indicator`：分别使用（i）属性惊奇度 S、（ii）组合新颖度 composition_novel、（iii）高惊奇异常的历史重复确认（pending 候选，30 步窗口内需出现累计 3 次、且与候选均值归一化最大距离 ≤0.5 才提升为新原型）。若 S ≤ 0.8 且无新组合：跳过（不更新）；若 0.8 < S ≤ 1.0 且非新组合：局部更新匹配原型（轻微变化）；S > 1.0：只进 pending；待确认后才调用 `learn`；组合新颖度在 S ≤0.8 时触发一次 composition 更新。若 S ≤0.8 且无新组合 → 跳过。S=∞（尚无原型）bootstrap 一次。
- **重要设计修正（调参阶段）**：最初把噪声设为 pixels noise σ=25 + colour jitter 45；结果显示感知分割被破坏，返回到了背景色碎片，调度器把它们当新概念——那是无效观测而非可调度的噪声。正式协议改用 **仍然通过感知的干净对象、但颜色偶然偏移**的一次性异常（σ=4 + jitter 45），并要求重复确认；该修改在正式种子运行前完成，只影响噪声事件生成器，不改变任何正式种子/指标。
- 阈值校准只用 tuning seeds 91/92：`known_threshold 0.8, fixed_threshold 0.8, confirm_count 3, pending_match_tol 0.5, window 30`。正式种子 401–403 未参与。

## 6. 0D-6 持续学习流

- 四个阶段：Batch1 400 条（2×2 全 4 组合：red/blue × circle/square）→ Batch2 500 条（5 个含新 green/triangle 的组合：green-circle, green-square, green-triangle, red-triangle, blue-triangle）→ Batch3 600 条（7 个首次含 yellow/diamond 的组合）→ Batch4 200 条（全部 4×4=16 组合）。总 1700 条。
- 比较 `OnlinePrototypeLearner`（局部持久原型）与 `FullRefitLearner`（256 条有界缓存，每步全量重拟合）。正式种子 **601,602,603**（4 形状的调参检查种子 51/52，发现 2.7 容差偶尔多分一个形状原型，未为正式种子另调容差）。
- 评估：vocab2/3/4 三套独立 cal/test 池（seeds 7101–7106）；在 400/900/1500/1700 步评估，分别报告 overall、old batch1 组合、new batch2 组合、new batch3 组合的 both-accuracy、原型数与 composition cell 数。

## 7. 0D-5 主动探索原型

- 先用 OPAL 在 900 条 3×3 组合流（seed 160）上学习到 3 颜色/3 形状原型；试次中**不更新原型**。
- 观测来自独立渲染特征池（seed 7201，每组合 40 个对象）；动作只有 `probe_color` / `probe_shape`，分别返回实际颜色特征或轮廓特征，无标签。
- 条件（每种子 300 试次，按 i%3 均衡）：`color_only`（形状固定、颜色 3 候选）、`shape_only`（颜色固定、形状 3 候选）、`both`（9 候选）。正式种子 **801,802,803**。
- 策略：`random`（每步均匀选动作）、`fixed`（循环 color→shape）、`active_entropy`（比较基于当前后验的颜色/形状边际熵，选更大的；熵<0.01 或置信度≥0.99 停止）。最大 6 步。后验 likelihood 用原型距离的高斯核（带宽 0.5×容差）。学习更新=0；探索成本=动作数 + 后验更新耗时（单独计时）。

## 8. 判定与报告边界

- 本轮是 **Phase 0D 第一轮工程原型**，不是“证明了低资源学习优于一切”。Phase 0C 批 CNN 与 0D 原型输入不同（原始像素 vs 手工对象特征），**没有做同输入、同经验流的三方强对照**；本轮也未实现独立的小型在线梯度神经网络候选（任务书中的“小型神经网络在线更新方案”仅在建议清单，未做）。这些是明确的未完成项，不写成已实现。
- 所有阶段报告区分：已实现 / 已通过测试 / 已有实验观察（未充分验证） / 仅有理论设计 / 尚未实现 / 当前问题。
- 可复现命令见各报告和总 README；正式运行日志与 JSON 位于 `runs/phase0d/`。
