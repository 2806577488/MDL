# SURPRISE-ACTIVE-LEARNING.md — Phase 0D-R1 Task R5 惊奇度驱动的主动学习

## 0. 结论

**状态：机制级验证（OPAL 特征）已实现 / 已实际运行；与 R2 可学习感知/新概念管理器尚未集成；主动探索仅沿用 Phase 0D-5 的抽象属性探测证据。**

本轮没有把预测误差、新颖度、不确定性、历史异常、预期信息价值合成一个不可解释数字；它们是分开记录的。R5 新增 `mdl/r1/surprise.py`（`SurpriseMonitor` / `Signals`）与 `tools/r5_surprise_experiment.py`，在 3 个正式种子（401–403）的 Phase 0D 调度流上照常运行多指标调度器，额外记录分离信号与 A–E 决策。**这是机制验证，不是新感知表示上的成功**；`LEARNABLE-PERCEPTION.md` 与 `CONCEPT-LEARNING.md` 的失败表明主动-惊奇层目前不能声称与可学习表示已闭环。

## 1. 分离的信号

`Signals` 分开记录（每次观测更新前）：

- `novelty`：`max(color_dist/color_tol, shape_dist/shape_tol)` 的 OPAL 属性惊奇度；另有 `color_ratio`/`shape_ratio`；
- `color_margin_norm`/`shape_margin_norm`：最近与第二近原型距离差 / tol；`uncertainty = max(0, 1 - min(margin_c, margin_s))`；在原型少（3×3）时该信号信息量有限，本轮作为诊断，不作为主要门控；
- `composition_novel`：`(colour_proto, shape_proto)` 组合是否尚未出现；
- `history_pending`：当前未解决 pending 候选数；`history_high_novelty_rate`：最近 20 次中 S>1 的比例；
- 期望进一步观察价值/主动探索：**未在本脚本融合**；仅引用 0D-5 独立实验（见 §4）——包括动作数减少与成功率的证据，不等同于已用本表示估计 EIG（期望信息增益）。
- 预测误差（prediction error）：**本轮未在 R5 监控中实现**；R2 的动作/结果预测与重构是自监督训练辅助，不是 R5 信号。报告不把它写成已分离计算。

## 2. 学习决策 A–E（由 0D 多指标调度器 kind 映射，并保留原始 kind）

| 决策 | 映射 kind | 含义 |
|---|---|---|
| A 已知 | `skipped_familiar` | 直接识别，不更新 |
| B 正常变化 | `multi_local_variation` | 0.8<S≤1.0 局部更新匹配原型 |
| C 新组合 | `multi_composition` | 在属性不新时只写组合格子 |
| D 未知 | `multi_pending_new/repeat` | 先进 pending，不立即建概念 |
| E 持续异常 | `multi_new_concept` | 重复相似证据确认后创建/更新 |

配置沿用冻结值：OPAL color_tol 25、shape_tol 2.7、lr .05、replay 256；多指标 known_threshold 0.8、fixed_threshold 0.8、confirm_count 3、pending_match_tol 0.5、window 30。流为 Phase 0D-4 `SchedulingStream`（warmup 300 + 调度 1200；known/slight/noise/novel_combo/novel_color/novel_shape；正式 seeds 401/402/403）。该流的事件隐藏标签仅用于 R5 事后分组。

## 3. 正式结果（R5 新运行；3 seeds）

**最终**：3 seeds 均保持 3 色/3 形状原型、组合 8（未达到 9，和 0D-4 相同），总触发 17/16/17 次（与 0D-4 一致），无噪声伪原型。

### 3.1 各事件类型的分离信号与决策（seed 401/402/403）

| 事件 | n/seed（401/402/403） | 惊奇度 novelty 均值（范围） | 不确定性均值（范围） | 决策分布（三 seeds 合计） |
|---|---:|---|---|---|
| known | 768 / 747 / 700 | 0.39–0.41 | 0.09–0.11 | A 全部（768/747/700） |
| slight | 136 / 143 / 137 | 0.50–0.53 | 0.09–0.11 | A 130–136 / B 5–7 |
| noise | 68 / 87 / 112 | **1.69–1.75** | 0.08–0.12 | D pending 58–101、B 4–7、A 1–4；**E/new proto = 0** |
| novel_combo | 74 / 56 / 65 | 0.32–0.35 | 0（无第二原型 margin） | A 55–73 / C 1（首次组合） |
| novel_color | 82 / 81 / 93 | 0.88–1.09（含形成原型后的熟悉样本） | 0.05–0.10 | A 74–80、D 6–11、E 1、C 1 |
| novel_shape | 72 / 86 / 93 | 0.44–0.53（混入形成后熟悉样本） | 0.04–0.07 | A 66–83、D 4–8、E 1、C 1 |

完整 by-event JSON（均值/中位数/不确定性/pending/历史高惊奇率/触发与新原型数）在 `runs/r1/r5_surprise_results.json`。

### 3.2 如何读这些数字

- **novelty 本身能把一次性离群（noise ≈1.7）与熟悉重复（known ≈0.4）分开**；但 novel_color/novel_shape 的均值被“首次发现后的同属性后续样本（现在已熟悉）”拉低，不能只凭事后均值判断何时发现；需要按过程/事件记录。全部 `novel_color` 事件中只有约 1–2% 触发 E；其余形成后即转 A。
- **多指标调度确实把 58–101/seed 的噪声事件放入 D pending**，只有 4–7 次落入 B 局部更新、1–4 次落入 A；没有噪声成为新原型（E=0）——保留了 0D-4 的正面结果，并给出每个事件的决策轨迹。
- **slight 事件大多 A，少量 B（5–7/seed）**；没有变成新概念。**novel_combo 首次 C（写 1 个组合格子）后重复转 A**；**novel_color/novel_shape 各在确认时 E 一次（创建 1 个原型）并 C 一次**，符合“已知→变化→组合→未知→持续异常确认”的预期机制。但组合格子 8/9 的问题仍在（哪个格子遗漏尚未定位）。
- **uncertainty** 的区分力弱（均值 0.05–0.12 范围重叠）；当前原型数/容差下 margin 信号信息少。应继续分离保留，不能把它当作已成功的不确定性估计；下一步需在更丰富/可学习的表示上重定义。

## 4. 主动探索证据（来自 Phase 0D-5 抽象属性探测；本轮沿用）

Phase 0D-5 文件与结果：`mdl/phase0d/active.py`、`runs/phase0d/active_exploration.json`；任务书允许 R5 先用 OPAL/旧机制验证。设置：先用 OPAL 学 3 色/3 形状原型；待识别对象有 `color_only`/`shape_only`/`both` 三类候选；动作=探测颜色/探测形状；观测来自真实渲染特征池；信念为原型对后验；3 seeds × 300 trials；**试次内 learning_updates=0**。

| 策略 | 平均动作 | color_only / shape_only / both | 成功率（置信且正确） | 准确率 | 后验更新耗时合计 ms/seed |
|---|---:|---|---:|---:|---:|
| random | 3.1178 | 1.9867 / 3.4533 / 3.9133 | 0.910 | 0.9845 | 23.842 |
| fixed color→shape | 2.6866 | 1.0000 / 3.4733 / 3.5867 | 1.000 | 1.000 | 12.721 |
| **active_entropy** | **1.8256** | **1.0000 / 1.7300 / 2.7467** | **1.000** | **1.000** | **11.048** |

- 主动策略比固定顺序少约 **32.0%** 动作、比随机少约 **41.4%**；主要节省在 `shape_only`（先问信息量更大的属性）。
- 这是**抽象属性探测**：动作直接是“查颜色/查形状”，不是 R3 世界的 push/move/grasp；候选集合由实验者给出；试次内不更新原型。**它证明机制原型有效，不证明已在新感知表示或具身环境中有效。**
- 不能声称“主动探索改进了概念学习”：learning_updates=0，没有把获得的经验用于更新概念。

## 5. 与旧 0D 结果的连接（机制参考，不是 R1 新实验）

0D-4 在同等流上：always 触发 1200、fixed 56–81、multi 16–17；always/fixed 产生 27–29 个噪声伪颜色原型，multi 0 个；multi stage2/variation both 100%，always/fixed variation 90–96.7%。这些在 `runs/phase0d/` 与 `docs/phase0d/SURPRISE-SCHEDULER.md` 保留；本轮 R5 没有重写它们，只是新增了分离信号/决策诊断。预测误差、期望信息增益数值、学习率/分辨率的多指标门控未完成。

## 6. 验收与状态

| 任务书关注点 | 本轮结论 |
|---|---|
| 已知直接识别、尽量不重复学习 | ✅ 调度层：known 全部 A；但 **E 未知确认后 repeated novel 变 A**，不会重复学习；仍保留未解决 pending 记录。 |
| 正常变化在既有概念内调整 | ✅ slight 少数 B；多数 A；R2 表示上的变化尚不能稳定适应（见 R2）。 |
| 新组合优先复用已有概念 | ✅ OPAL 组合 novelty 触发 C（1 个 cell）+属性原型复用；但组合格子 8/9 仍有遗漏；R2 表示上没有组合因子分解能力。 |
| 未知保留为候选而非立即成概念 | ✅ noise 58–101/seed 进 D pending；新属性先 D 后 E；pending 留在内存中，未丢。 |
| 持续异常进一步观察/主动探索 | ⚠️ 多指标确认创建新概念（E）实现；**把 pending 异常转为主动探测动作未实现**；主动探测只独立在 0D-5 抽象任务中验证。 |
| 动作信息价值/减少观察次数/比随机有效 | ✅ 0D-5 证据：1.83 vs 3.12 actions，成功率 100% vs 91%；但仅抽象属性探测、无学习更新。 |
| 能识别哪些问题仍未解决 | ⚠️ pending 未解决保留；未把 unresolved 状态作为主动动作选择输入；无 EIG 估计集成。 |
| 用主动获得的经验修正概念 | ❌ 未实现（learning_updates=0）。 |
| 分离记录预测误差/新颖度/不确定性/…/信息价值 | 部分：novelty/uncertainty/margins/composition/history 分开实现并运行；**prediction error 与 info value 未在本 R5 模块中实现**。 |

## 7. 状态清单与下一步

- **已实现/已实际运行**：`mdl/r1/surprise.py`、`tools/r5_surprise_experiment.py`；OPAL 流上分离信号与 A–E 决策，3 seeds 输出 JSON；主动探索证据沿用 0D-5 JSON（可复跑 `mdl.phase0d active`）。
- **已通过独立测试**：surprise/residual 相关核心函数经 `tests/test_r1_core.py` 与整流程运行验证（未单列 torch 测试）；完整 R1 测试见 BASELINE-REGISTRY。
- **有结果但未充分验证**：分离信号的诊断性、边距弱、pending→主动探测未闭环；0D-5 的抽象探测。
- **未实现/仅有设计**：预测误差（嵌入/世界模型预测残差）作为独立信号；预期信息增益数值与新表示上的熵策略；主动探测与 R3 世界动作/概念学习的结合；组合格子 8/9 的定位；阈值敏感性/多训练种子。
- **当前问题**：R5 仍工作在 OPAL 手工特征与旧调度流上；R2/R4 的可学习表示未达可用概念形成，故不能声称学到了“知道何时学习”。

## 8. 复现

```bat
:: R5 新诊断（bundled Python；无需 torch）
python tools\r5_surprise_experiment.py
:: 0D-5 主动探测复跑（bundled Python）
python -m mdl.phase0d active --out runs\phase0d\active_exploration.json --seeds 801 802 803
```

- 数据：`runs/r1/r5_surprise_results.json`、`runs/phase0d/active_exploration.json`、`runs/phase0d/scheduler_seed-40{1,2,3}.json`。
- 代码：`mdl/r1/surprise.py`、`tools/r5_surprise_experiment.py`、`mdl/phase0d/scheduler.py`、`mdl/phase0d/active.py`。
