# INTERACTIVE-ENVIRONMENT.md — Phase 0D-R1 Task R3 连续交互经验环境

## 0. 结论

**状态：已实现 / 已实际运行 / 已通过独立测试（50 项单测）/ 已有机制演示，尚未充分验证长期交互学习。**

在 Phase 0A `World` 之上（**未修改 `mdl/world.py`**）新增了 `mdl/r1/env.py` 与 `mdl/r1/experience.py`。环境现在支持连续交互经验、成功与失败动作、外部背景/遮挡/出现消失事件、同初态成对干预，以及由智能体选择动作（demo 用 hold-aware 随机探索策略）。R2 感知训练实际使用了该环境的连续经验流（见 LEARNABLE-PERCEPTION.md）。

## 1. 环境能力

### 1.1 动作空间（10 个）
`R1_ACTION_NAMES = ("noop","left","right","up","down","grasp","grow","shrink","push","rotate")`

- 0–7 与既有 `World.step` 完全一致（noop/left/right/up/down/grasp/grow/shrink；grasp 是抓取/释放切换）。
- **8 push**：未持有时寻找距 effector 最近且在 `radius + 3.0` 范围内的对象，沿 effector→对象方向推 4 px；成功 `moved`，越界/重叠 `blocked`，范围外 `missed`，持有时 `busy_holding`；失败不移动对象。
- **9 rotate**：持有时对象角度 `+30° mod 360`（`rotated`），否则 `no_object_held`。
- 非法/越界动作抛 `ValueError` 且不改变状态；动作失败是正常观察结果并记录在 `events["outcome"]` / `events["success"]`。

### 1.2 外部观察/世界事件（非 agent 动作）
- `set_background(name_or_rgb)`：支持 `BG_RGB` 名称、`(name, rgb)` 或裸 `(r,g,b)`；只改变外观，不改变对象身份/状态。
- `add_occluder` / `set_occluders` / `clear_occluders`（覆盖/遮挡）。
- `spawn_object(...) -> track_id | None`、`remove_object(track_id) -> bool`（对象出现/消失；合法性与重叠检查，移除当前 attached 对象会释放夹持）。
- 所有渲染仍只调用 `World.render()`；位置/大小变化来自 carry/grow/shrink 与 push，角度变化来自 rotate。

### 1.3 观察与隔离
- 学习器可见：`render()` → uint8 80×80×3 原始帧；`sensors()` → float32 `[fx/79, fy/79, holding(0/1)]`；动作控制信号；交互结果的事件。
- `truth()` 是 **oracle-only**（对象真实 shape/color/radius/position/angle、attached、背景等），不进入 learner 输入。
- `paired_intervention(initial, actions_a, actions_b)` 从同一初始状态克隆 A/B 两个分支；每支有 `frames`（初始+每动作后）、`sensors`、`actions`、`events`、`truth`；初始帧逐字节相同，初始 env 不被修改。

### 1.4 连续经验 episode
`generate_episode(seed, n_steps=8, backgrounds=("dark","slate","light"), bg_change_prob=0.6, start_attached_prob=0.5, ...)` 返回：

- learner 可见：`episode_id`, `seed`, `n_steps`, `initial_frame`, `frames`（n+1 帧）, `actions`（n 个）, `sensors`（n+1）, `events`, `backgrounds`/`background_rgb`, `external_changes`；
- 隐藏真值只在 `oracle` 下（initial_truth/final_truth/truth/state），测试检查 learner-facing 字段不包含颜色/形状标签。
- 动作由 **hold-aware 随机探索策略**选择：只依赖可见 `holding` 和 RNG（不使用 `truth()`/颜色形状）。未持有时偏向 grasp（~.45）/push（~.25）/移动合计 .2；持有时移动合计 .35/grow .15/shrink .15/rotate .15/noop .05 等；**允许失败动作、无效动作与意外状态**。
- 背景变化在步骤 t（1..n−1）动作前发生并记入 `external_changes`，不增加 agent step；frames/sensors 的顺序保持一致。
- 同一 seed + 参数 ⇒ 字节级可复现；没有预生成静态图像数据集。

## 2. 实际运行演示（`tools/r3_env_demo.py` → `runs/r1/r3_env_summary.json`）

参数：100 episodes × 8 steps，seeds 0–99，bg_change_prob=0.6，start_attached_prob=0.5。

| 指标 | 实测 |
|---|---:|
| Episodes / transitions / frames | 100 / **800** / **900**（100 初始帧） |
| 初始 attached | 53 / 100 |
| 动作成功 / 失败 | **666（83.25%）/ 134（16.75%）** |
| 失败类型 | missed 78、busy_holding 27、blocked 16、no_object_held 13 |
| 动作分布 | noop 34、left 59、right 74、up 50、down 74、grasp 176、grow 77、shrink 65、push 95、rotate 96 |
| 外部背景变化 | 419 次（100/100 episodes 至少一次） |
| Oracle 覆盖 | 4 色、4 形、3 半径 {5,7,9}、2 角度 {0,30}、**16/16 shape×color 组合**、3 标准背景全部覆盖 |
| 前向重放一致性 | 100/100 episodes，900 观测 / 800 转移，0 失败（帧、传感器、事件逐项一致） |
| 全量重生成一致性 | 初始帧/帧/传感器/动作/事件/背景 `all_identical=True` |

**成对干预示例**：
- push vs noop（seed 2）：首动作 `moved` vs `noop`，后续分支帧 **234 字节不同**；
- 持有下 rotate vs push（seed 0）：`rotated` vs `busy_holding`，**66 字节不同**；
- 未持有 rotate vs noop（seed 0）：`no_object_held` vs `noop`，两者都记录为失败/无操作，帧相同。

## 3. 对 R3 任务书要求的回应

| 要求 | 状态/证据 |
|---|---|
| 对象移动/大小变化/接触/遮挡/出现消失/推动/拿放/不同动作不同结果 | 已实现：carry/grow/shrink/rotate/push、World 接触/夹持、occluder、spawn/remove；demo 实际覆盖动作与失败（见上表）。 |
| 成对干预（同初态不同动作分支） | 已实现：`paired_intervention` + 演示；后续 followup 可相同。 |
| 不能只靠脚本保证行为都成功 | 已实现：探索策略不读 oracle，真实失败 16.75%；环境记录失败结果不抛异常；主动选择动作的接口已存在。 |
| 允许模型自主选择动作 | **部分**：环境接口接受任意 agent 动作；本轮的 demo/R2 使用 hold-aware 随机探索，**未**在 R3 世界动作空间实现“根据认知缺口主动选择动作”的学习智能体。R5 的主动探测是抽象颜色/形状探测（见 SURPRISE-ACTIVE-LEARNING.md），二者尚未集成。 |
| 不预生成数万张图 | 满足：环境按需渲染，demo 仅在内存中生成，结果只写 JSON 汇总。 |

## 4. 测试与实际运行

- `tests/test_r1_env.py`：**50 项全部通过**（bundled Python 3.12.14，约 0.5 s）。
- 覆盖：确定性/连续动作/传感器与 holding 一致性；push `moved`/`missed`/`blocked`/`busy_holding`；rotate 成功与 `no_object_held`；grow/shrink 仅在 held 时生效且失败不改状态；背景变化/遮挡帧变化但不改 truth；spawn/remove 影响渲染；`paired_intervention` 初始一致与动作分叉；`generate_episode` 结构/长度/可复现/事件成功失败/oracle 隔离。
- R2 主实验实际调用了 `generate_experience_bank`：300 episodes 生成 0.34 s；另 120 episodes novel-background 适应流（682 次背景变化）实际运行。R6 的记忆实验也使用了 R2 经验与种子流（见 EXPERIENCE-MEMORY.md）。

## 5. 限制与当前问题

- **经验生成器当前只生成单对象 episode**；环境 API 支持多对象与 spawn/remove，但 hold-aware 探索策略/演示/R2 数据只验证了单对象；多对象接触、碰撞、遮挡下的连续身份与关系学习尚未实验。
- push 是离散 4 px、仅沿 effector→对象方向；rotate 只对持有对象 +30°；不是完整连续物理/任意力反馈模型。动作 outcome 的“失败”语义是环境事件的一部分（真实执行结果），不当作语义答案。
- 观察不绘制 effector（沿用 Phase 0A/0C）；sensors 提供位置/持有一维信号。这对定位/控制感知是一个重要限制。
- 没有 GPU 渲染（80×80 numpy 渲染已足够快）；没有长时程多 episode 记忆/世界模型训练；R3 中**没有**实现真正的“主动探索策略学习”（仅接口 + 随机探索 demo）。R5 证明了另一套抽象动作探测中熵策略可减少动作，不等于 R3 世界动作。
- 任务书所说的“对象转动/推动”等的物理合理性与视觉一致性只做了演示级检查，没有独立物理性质测试（仅世界 old tests + 新环境 tests）。

## 6. 复现

```bat
:: bundled Python（numpy/Pillow；无 torch）
python -m unittest tests.test_r1_env -v
python tools\r3_env_demo.py
:: R2 经验 bank 使用同一 API
.venv\Scripts\python.exe tools\r2_perception_experiment.py
```

- 代码：`mdl/r1/env.py`、`mdl/r1/experience.py`、`tools/r3_env_demo.py`、`tests/test_r1_env.py`。
- 结果：`runs/r1/r3_env_summary.json`；R2 中使用该经验流的结果见 `runs/r1/r2_perception_results.json`。
