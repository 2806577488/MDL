# MULTI-OBJECT-EXPERIENCE.md — Q1-R2.5 Task 1 多对象连续经验环境与 Stage A

**日期**：2026-12-22  
**状态**：**已实现 / 已运行 / Stage A 环境与可辨识性审计全部通过**。  
**代码**：`mdl/q1_r2_5/env.py`、`protocol.py`；**工具**：`tools/q1_r2_5_env_audit.py`；**证据**：`runs/q1_r2_5/env_audit.json`。  
**边界**：固定摄像机；不包含主动观察策略；环境包含故意不可辨识的歧义交换子集；Oracle 只在评估器中使用。

## 1. 环境设计

- **固定摄像机**：80×80 RGB 观察；摄像机状态恒为 `pan_x=0, pan_y=0, zoom=0, fixed=true`；无 pan/zoom 动作，不混入 Q1-R2.4 主动观察。对象自身在 80×80 视野中运动、旋转、缩放、被遮挡、离开/重现。
- **Episode 预算**：2–3 个对象；**8 个动作位、9 个观察**（t=0..8）。动作是低级全局冲量 `control=[dx,dy,dtheta]`（dx,dy∈{-0.5,0,0.5}px、dtheta∈{-15,0,15}°；确定性动作表），作用于所有对象；动作不是身份/类别标签；每个动作位与观察均计数。合计每 run 300 train episodes（2400 动作位/2700 观察），val 100（800/900），test 120（960/1080）。
- **外观**：4 形状×4 颜色×半径 {4,5,6,7}px；重复外观高频存在（完全同外观、共享 shape 或 color、明显不同）；不会给每个对象唯一固定颜色。同一样本 seed 的所有基线共享完全相同场景/对象/动作；仅在表示/提议不同。
- **事件计划**（episode index 轮转覆盖）：
  0 `move` 连续移动；1 `rotate_scale` 旋转与尺寸变化；2 `partial_occlusion` 目标准星遮挡约半体；3 `full_occlusion` 目标完全遮挡 2–3 步再出现；4 `leave_return` 一对象移出视野 2 步后回轨迹重现；5 `crossing` 两个完全同外观对象相向交叉（存在实际 mask 重叠）；6 `background_change` 中途背景切换；7 `multi_motion` 3 对象不同轨迹（含旋转/缩放）；8 `ambiguous_swap` 两个完全同外观对象在共同全遮挡期间交换实际身份，交换前后渲染逐像素不可区分；正确行为应保留两个候选/未知，不应强制唯一确认。

## 2. Oracle 与可观察信息分离

- `learner_view` **只含** `episode_id, seed, split, index, n_steps, frames, actions, sensors, observation_references, observation_timestamps`。不包含 `track_id/object_id/plan/n_objects_true/bbox/shape/color/radius/visible_mask/candidate_ids/events/oracle/truth`；`LEARNER_FORBIDDEN_KEYS` 在审计中逐 episode 核对。
- Oracle 独立字段：真实身份（track_id，仅评估）、每帧真实位置/角度/速度/尺寸、visible mask/bbox/像素、in-view/full 像素与可见比例、遮挡/离开状态、事件计划与标签、真实对象关系（距离/dx/dy/实际完整 mask 重叠、same_appearance）、`candidate_ids`（歧义期间为两个真实身份；清晰场景为单例）。
- A/B/D 学习与策略只读 learner_view；C 是唯一使用 Oracle 对象区域裁剪的诊断上界，不进入正式排名，也不称为自主发现。
- 动作不等同于对象身份；传感器只给固定 camera 状态与逻辑时间；无未来帧、无父对象标签、无人工语义类别标签进入训练。

## 3. Stage A 审计结果（`runs/q1_r2_5/env_audit.json`）

- 审计 seeds `2591,2592`（不用于训练/门评价），每个 split 27 episodes → **162 episodes**；每个计划恰 **18 episodes**，9 个计划全部出现；对象数 **2 对象 116 / 3 对象 46**；至少含一对完全同外观对象（shape/color/radius 相同）的 episode **95/162**（含 crossing/ambiguous 18+18 及随机重复对）；所有事件均出现：movement 162、rotation 99、resize 36、partial_occlusion 18、full_occlusion 18、offscreen/leave 18、reappear 54、crossing 18、background_change 18、ambiguous 18。
- **可辨识性审计**：
  * 18/18 crossing episodes 的实际完整对象 mask 有重叠（`full_mask_overlap_pixels>0`），交叉是真实遮挡/重叠而非仅轨迹示意；同外观 twins 在 crossing/ambiguous 计划中出现。
  * 18/18 ambiguous_swap：交换与不交换的渲染 **逐像素完全相同**；`candidate_ids` 在 t≥2（遮挡开始/期间及之后）均为 `{0,1}`；t<2 之前为单例。**环境在交换后不提供可区分线索，模型被要求保留候选/未知；该情形不能用来惩罚猜测的身份值本身，只能惩罚没有证据的强制确认。**
  * 非歧义 episode 的所有帧、所有对象 `candidate_ids` 为单例（真实身份由连续轨迹/外观定义；模型是否学会是 Stage B 的问题）；没有把无法判断的非歧义样本伪装成唯一可辨。
- **隔离/预算/确定性**：162/162 learner 隔离通过；162/162 固定 camera 状态全零；162/162 8 动作位/9 观察一致；visible_fraction 无越界（full_px=max(投影面积, in-view, visible)，避免网格采样相位导致 >1）；6/6 重复生成（frames/actions/truth 含 masks）逐值一致；6/6 replay 完全一致；动作输入不改变环境 RNG 结果以外的隐藏身份（无 oracle 输入）。
- `all_checks_ok=true`。**Stage A 通过**：环境本身给出了事件、相似对象、遮挡/离开重现、交叉与歧义的生成证据；后续失败不能归咎于“环境没有事件/身份过程”。

## 4. 已知限制

- 80×80 简单纯色几何、每个 episode 只有 2–3 对象、8 步；不是复杂自然图像；结论限定在该最小多对象世界。
- 事件是脚本化/确定性的轨迹，事件计划按 index 轮转；不是学习得到的场景分布。动作是全局小冲量，不包含抓取/工具/语言；不研究物体间动作因果。
- 部分遮挡/全遮挡是规则矩形 occluder（可见 mask 精确计算）；不是遮挡物自身被学习。
- 同外观 twins 在 crossing/ambiguous 中密集存在；自然随机重复也保留，因此统计报告的“相似实例”子集不依赖单一计划。
- 本环境**固定摄像机**，没有 Q1-R2.4 主动控制动作；不把本阶段结果外推到主动观察。
