# Q2-EXPERIENCE-PREP.md — Q2（P2）多对象经验准备：关系学习的数据与接口

**日期**：2026-12-20  
**任务**：Q1-R2.1 执行书 Task Q2（优先级 P2）  
**性质**：**仅数据/接口准备**。本轮没有训练或评估任何关系学习器，没有运行任何关系/因果学习实验，**不主张关系或因果学习成功或失败**。正式关系实验以 Q1 通过为前提（Q1 的通过与否由 Q1 报告判定，本任务不评价）。  
**改动边界**：未修改 `mdl/world.py`、`mdl/r1/` 已有文件、`mdl/q1/`、`mdl/q3/`、`README.md` 或其他 docs；未做 git 操作。

## 0. 状态分级

| 分级 | 本轮事实 | 证据 / 边界 |
|---|---|---|
| **已实现** | 在未改动的 `World` / `r1.InteractiveEnv` 上新增 `mdl/q2/multi_experience.py`：合法放置的 2–3 对象场景（`track_id` 1..n、标准 shape/color/radius、rgb）、`hold-aware` 随机探索的多对象连续 episode、真实成功/失败动作、背景切换与矩形遮挡（新增/移除）、oracle-only 的空间关系 / 接触-分离代理事件 / 遮挡分数 / 状态差分归因 / 完整事件、同初态成对干预（≥2 分支，任意分支名/动作序列）、`learner_view` 隔离、预算函数、覆盖摘要、JSON 往返与逐步前向重放检查 | [multi_experience.py](../../mdl/q2/multi_experience.py)、[__init__.py](../../mdl/q2/__init__.py)、[q2_experience_prep.py](../../tools/q2_experience_prep.py)、[test_q2_experience_prep.py](../../tests/test_q2_experience_prep.py) |
| **已实际运行** | bundled Python 3.12.14 运行 `tools/q2_experience_prep.py`：24 个独立多对象 episode × 8 步 + 1 对干预（2 分支 × 8 步）。输出只有一个小 JSON（29,962 B；未写任何帧/PNG/episode 文件），`verification.all_ok = true` | [q2_experience_summary.json](../../runs/q2/q2_experience_summary.json)；SHA-256 `AFB8EC67FDE37ECD94BC3E322B3E3BB79EBD911CE499B956A3CC41BD5FFF1333`；连续两次运行文件哈希一致 |
| **已独立验证** | `python -m unittest tests.test_q2_experience_prep -v`：**40 tests OK**（bundled Python 3.12.14，约 2.6 s）。覆盖：合法放置/不重叠、near/spread 布局、2/3 对象、确定性、`track_id` 连续性（仅 oracle）、learner view 无真值、动作可失败、多对象 push/grasp/carry、成对分支同初态与分叉、每分支预算、遮挡（全/部分）与背景事件、预算函数、摘要与 oracle 一致、JSON 往返重放、篡改可检测、carry 导致最小间距非法会被 oracle 记录 | 见本文 §5 与测试文件；这是同一交付内的独立单测/自检，不是外部第三方评审 |
| **部分成功（仅代理/有限语义）** | ① “接触/分离”是**几何代理**：对象–对象 `adjacent` = extent gap ≤ 4 px（沿用 `World.relation_truth`），effector `contact` = 距离 ≤ radius + 2.5 px；**不是碰撞力/受力接触**。② 关系真值是从世界状态计算的 oracle 标签，**不是被学到的关系**。③ 遮挡分数由 oracle 的（6 位小数）状态坐标重算掩码，可能有 1 像素级舍入差异；24/24 重放一致。④ 随机 episode 的副作用（carry）可能产生非法布局，见下 | §2、§5；demo 中 202/216 个观测合法、14 个非法（4 episodes），全部如实记录在 oracle `state_valid` |
| **失败（本轮）** | 没有正式关系学习运行，因此**没有可报告为“成功”或“失败”的关系学习结果**；数据准备脚本的自检全部通过。下面“尚未实现”是能力缺口，不是学习失败，也没有被包装成成功 | 不要把 demo 的动作成功率、事件计数当作关系学习指标 |
| **尚未实现（明确）** | ① **重力/支撑/被支撑/堆叠：未实现，仅设计，需要环境扩展**（见 §7）。② 对象–对象碰撞响应、接触力、摩擦力/质量、对象–对象推挤：未实现（push 只作用于 effector–对象）。③ 关系驱动的主动干预策略：未实现（随机探索只读可见 holding；成对动作由实验者指定）。④ Q2 生成器/演示未调度 `spawn/remove`（底层 `InteractiveEnv` API 支持并有 R1 测试，但本轮 Q2 数据未使用、未测）。⑤ 关系学习器、关系探针、正式协议与验收：未实现/未开始。⑥ 长时程/多对象身份追踪学习器：未实现 | §6、§7 |

**一句话**：本轮交付了“以后可以认真研究关系学习”的多对象经验数据、oracle 真值与预算接口，并做了数据层面的自检；**距离“关系学习已被验证”仍差一个尚未开始的正式实验**，世界也没有重力/支撑物理。

## 1. 与 Q1 单对象属性学习的分开说明

- Q1（`mdl/q1/`、[Q1-PROTOCOL.md](Q1-PROTOCOL.md)）是**单对象**属性/形状可辨识性与表示学习：固定 train/val/test 300/100/120 个单对象 episode，每个 8 步，Q1 的 `roll`/光照/遮挡/预算全部属于 Q1；其报告与结论由 Q1 负责。
- Q2 使用独立包 `mdl/q2/`、独立种子范围（demo：seeds 0..23）和独立结果目录 `runs/q2/`。Q2 代码只依赖 `mdl.world`、`mdl.r1.env.InteractiveEnv` 与 `mdl.r1.experience.hold_aware_action`，不导入 `mdl.q1`，不消费/改写 Q1 的任何数据、种子或预算。
- **Q2 的 24+2 条 demo 数据不计入 Q1 的 train/val/test，也不能拿 Q2 的数字支持 Q1 通过；同理，Q1 的结果也不证明 Q2 的关系数据有效。** 未来正式的 Q2 关系实验必须另行冻结自己的种子范围与交互预算，不得挪用 Q1 的 300 个训练 episode。
- **Q1 尚未通过前不开始关系实验**：本轮只运行数据生成与数据自检（不是关系学习实验），没有关系学习器、没有关系 probe、没有关系/因果结论。

## 2. 真实环境语义（world/r1 实际提供的，不改物理）

动作沿用 R1 的 10 个 id：`noop, left, right, up, down, grasp, grow, shrink, push, rotate`（`R1_ACTION_NAMES`）。学习器可见事件只含动作 id/名、结果等白名单字段（§3.1）。

| 能力 | 实际语义（来自 `mdl/world.py` / `mdl/r1/env.py`） | 状态 |
|---|---|---|
| 多对象放置 | 2–3 个对象，中心在各自半径的 `center_bounds` 内；任意两对象满足 `d ≥ 1.3*(r_a+r_b)+3.0`；`is_valid_state()` 通过 | 已实现并测试 |
| 对象属性/渲染 | shape ∈ {circle, square, triangle, diamond}，color ∈ {red, blue, green, yellow}，radius ∈ {5,7,9}，angle ∈ {0°,30°}，`rgb = COLOR_RGB[color]`；`World.render()` 原样渲染；控制场景中同一帧可见多个对象 | 已实现并测试 |
| 移动 | 四方向移动 effector 2 px/步，越界被 clamp（outcome `blocked`，success False）；持有对象时对象随 effector 平移（同样只在中心边界 clamp） | 已实现 |
| grasp/release | `grasp` 在未持有时选距离 ≤ `radius + 2.5` 的**最近**对象并附着（`attached`）；否则 `missed`；已持有时释放（`released`）；**没有可移动/不可移动物体或摩擦** | 已实现；失败是正常观测 |
| carry 的真实限制 | 持有对象时的平移**只检查对象中心边界，不检查与其他对象的重叠**；因此 carry 可能把对象带入 `< 3 px` 最小 extent gap 的非法状态。Q2 不修改它，而是在 oracle `state_valid` / `relations[t].state_valid` / `min_gap_ok` 中如实记录 | 世界限制；**未修复**；demo 实测 14/216 观测非法（4 episodes） |
| push | 未持有时选距离 ≤ `radius + 3.0` 的最近对象，沿 effector→对象方向移 4 px；成功 `moved`；越界或会违反最小间距时 `blocked`（不移动）；范围内无对象 `missed`；持有时 `busy_holding`。**只作用于 effector 附近的对象，不会推动/碰撞另一个对象** | 已实现；多对象真实失败已覆盖（demo：moved 7、missed 20、blocked 2、busy_holding 3） |
| grow/shrink | 仅持有对象 ±1，且 `fits_resize` 检查新半径的边界与与其他对象的最小间距；不满足时 `blocked`/`no_object_held` | 已实现 |
| rotate | 仅持有对象角度 +30° mod 360，否则 `no_object_held` | 已实现 |
| 背景变化 | 从 `dark/slate/light`（或给定背景池）切换到另一项；只改外观，不改对象状态/身份 | 已实现（外部事件，不是 agent 动作） |
| 遮挡 | `add_occluder(x0,y0,x1,y1,rgb)` 矩形在对象之后绘制；Q2 用计划好的“全遮挡/右半部分遮挡”矩形，支持外部移除；遮挡**哪些对象/多少像素**只在 oracle | 已实现并测试（demo：12 episodes，31 个对象观测被遮挡） |
| spawn/remove | `InteractiveEnv.spawn_object/remove_object` 存在并有 R1 测试（合法位置/不重叠、移除时释放 attached） | 底层已有；**Q2 生成器/演示未调度、未演示**（尚未实现于 Q2 数据接口使用层） |
| 对象–对象碰撞/力/推挤 | 无碰撞响应、无质量/摩擦力、无对象间推力；两个对象仅可能在几何上邻近或被 carry 叠入 | **未实现** |
| 重力/支撑/被支撑/堆叠 | 2D 俯视世界没有竖直轴、重力、接触约束、堆叠或支撑面。`relation_truth` 中的 `above/below` **只是图像 y 坐标方向**，不是“在上方支撑”；遮挡矩形也不是支撑面 | **未实现，需环境扩展（仅设计）** |

### 2.1 关系真值的操作定义（全部 oracle-only）

- **对象–对象 `adjacent`（接触代理）**：`d = hypot(x_b-x_a, y_b-y_a)`，`extent_gap = d - 1.3*(r_a+r_b)`；`adjacent ⇔ extent_gap ≤ 4.0 px`。这与 `World.relation_truth()` 的 `adjacent` 规则一致。合法初始布局要求 `extent_gap ≥ 3.0 px`，因此正常邻近只出现在 `[3, 4]` 的窄带；非法 carry 重叠也会被标为 adjacent 且 `min_gap_ok=False`。
- **接触/分离事件**：同一步前后对同一有序对象对比较 `adjacent`：`false→true = contact_onset`，`true→false = separation`，`true→true = contact_persisted`，`false→false = remained_separated`。它们是**几何标记变化**，不是物理接触/分离的力学历程。
- **effector–对象 `contact`**：中心距离 ≤ `radius + 2.5 px`（与 grasp 的 reach 规则一致）；同样只是 reach 代理，没有力反馈。
- **方向**：`b_relative_to_a.horizontal ∈ {left,right,same_x}`，`vertical ∈ {above,below,same_y}`，由 `dx_px=x_b-x_a`、`dy_px=y_b-y_a` 的符号决定（图像 y 向下）。
- **遮挡**：对每个对象用 `world.shape_mask` 生成剪影，与所有遮挡矩形并集求交；记录 `occluded_pixels/total_pixels/occluded_fraction/any_occlusion/partially_occluded/fully_occluded`。
- **归因**：相邻两帧 oracle 状态的差分：`moved`（track_id 与 dx/dy）、`resized`、`rotated`、`appeared/disappeared`、`held_before/held_after`。仅是状态差分描述，不是因果模型。

## 3. 数据 Schema

### 3.1 多对象 episode（`generate_multi_episode`）

```text
{
  "schema": "mdl-q2-multi-experience-v1",
  # ---- learner-visible (learner_view keeps exactly these) ----
  "episode_id": str, "seed": int, "n_steps": int,          # T
  "initial_frame": uint8[80,80,3],                          # == frames[0]
  "frames":  uint8[T+1,80,80,3],                            # in-memory frames, not PNG
  "sensors": float32[T+1,3],                                # [fx/79, fy/79, holding(0/1)]
  "actions": [int] * T,                                     # ids 0..9
  "events":  [learner_event] * T,                           # whitelist, see below
  "backgrounds": [str] * (T+1), "background_rgb": [[r,g,b]] * (T+1),
  "external_changes": [ ... ],                              # see below; not agent actions
  # ---- oracle-only sidecar (dropped by learner_view) ----
  "oracle": {
    "schema": "mdl-q2-oracle-v1", "seed": int,
    "scene": {"layout": "near|spread", "requested_layout": str,
              "n_objects_initial": int, "initial_state_valid": bool},
    "initial_state": <InteractiveEnv.state_dict()>,         # replay 的完整真值状态
    "initial_truth": truth[0], "final_truth": truth[T],
    "truth": [truth] * (T+1),                               # env.truth() 每观测
    "relations": [relation_snapshot] * (T+1),
    "relation_events": [relation_transition] * T,
    "occlusion": [occlusion_snapshot] * (T+1),
    "occlusion_plan": None | {target_track_id,start_step,end_step,duration,mode,rect,rgb},
    "attribution": [attribution] * T,
    "events_full": [full_r1_event] * T,                     # 含 track_id/绝对坐标等
    "state_valid": [bool] * (T+1)                           # World.is_valid_state 的 oracle 镜像
  }
}
```

**learner-visible 事件白名单**（`visible_event`）：`action_id, action_name, outcome, success, step_index, effector_delta, holding_before, holding_after`，以及按动作存在的 `grasp:{result}`、`push:{result[, dx, dy]}`（仅 `moved` 带 dx/dy）、`resize:{result}`、`rotate:{result}`。**不含** `track_id`、对象位置/半径/角度、颜色/形状、`from/to`、`reason`、`effector_distance`。`outcome`/`success` 是真实执行结果（失败也是观测，不重采样）；`action_name`/`action_id` 是可见控制信号，`holding_*` 与传感器的 holding 一致，`effector_delta` 可由位置传感器差分得到。

**`external_changes`**（学习器可见的外部外观事件，均带 `before_step`）：

- `{"kind":"background","before_step":t,"from":"dark","to":"slate"}`（RGB 在 `background_rgb[t]`）；
- `{"kind":"occluder_added","before_step":t,"rect":[x0,y0,x1,y1],"fill":[r,g,b]}`（像素矩形，x1/y1 排他）；
- `{"kind":"occluder_removed","before_step":t}`。

遮挡的**目标对象、遮挡比例/是否全遮挡**只在 oracle（`occlusion_plan` / `occlusion[t]`），不在 `external_changes`。

**oracle 子结构**：

- `truth[k]` = `env.truth()`：`objects[{track_id,shape,color,radius,x,y,position,angle,rgb}]`、`attached`、`holding`、`effector{x,y,position}`、`bg_name/bg_rgb`、`occluders`。
- `relations[k]`：
  `{pairs:[{a,b,dx_px,dy_px,distance_px,extent_gap_px,b_relative_to_a:{horizontal,vertical},adjacent,min_gap_ok}], effector_contacts:[{track_id,distance_px,contact}], holding:[track_id], n_adjacent_pairs, n_effector_contacts, state_valid}`。
- `relation_events[k]`：
  `{pairs:[{pair:[a,b],from,to,event,distance_before_px,distance_after_px,extent_gap_before_px,extent_gap_after_px}], effector:[{track_id,from,to,event}], holding_changes:[{track_id,event:"grasped"|"released"}], pairs_added, pairs_removed}`。
- `occlusion[k]`：`{n_occluders, n_occluded_objects, objects:[{track_id,total_pixels,occluded_pixels,occluded_fraction,any_occlusion,partially_occluded,fully_occluded}]}`。
- `attribution[k]`：`{moved:[{track_id,dx_px,dy_px,distance_px}], resized:[{track_id,from,to}], rotated:[{track_id,from,to}], appeared:[track_id], disappeared:[track_id], held_before, held_after}`。

**身份连续性**：一个 episode 内的对象集合保持不变（Q2 不调度 spawn/remove），`track_id` 1..n 在 oracle 各观测中恒定；被 push/carry/grow/rotate 后仍是同一个 `track_id`。**学习器永远拿不到 `track_id`**，只能从可见帧/传感器/结果推断对象对应。

### 3.2 成对干预（`run_paired_intervention` / 别名 `paired_intervention`）

```text
{
  "schema": "mdl-q2-paired-intervention-v1", "pair_id": str, "n_branches": int,
  "initial_frame": uint8[80,80,3], "initial_sensors": float32[3],   # learner-visible
  "branches": [ { ...与 §3.1 同样的 learner 字段..., "pair_id": str, "name": str,
                  "seed": None, "external_changes": [],
                  "oracle": { ...同 §3.1 的 oracle 结构... } } ],
  "oracle": {"shared_initial_state": dict, "shared_initial_truth": truth,
             "shared_initial_state_valid": bool}
}
```

- 输入 `branches` 可为 `[{"name": str, "actions": [ids]}, ...]` 或 `{name: actions}`；至少 2 个分支、名字唯一、动作必须在 0..9，否则 `ValueError/TypeError` 且不触碰传入 env。每个分支从**同一个初始 env 的 clone** 独立执行完整动作序列；分支长度可不同。
- 所有分支的初始帧/传感器/真值/完整 state 逐字节（数组）或逐值相等；`initial_env` 不被修改。
- 成对 rollout 不注入背景/遮挡事件，先隔离动作效应；`learner_view(pair)` 递归删掉顶层与每个分支的 `oracle`。
- 每个分支是独立 rollout：`episode_id = f"{pair_id}:{name}"`。

### 3.3 接口清单（均在 `mdl.q2.multi_experience`，并由 `mdl.q2` 导出）

- 场景：`make_multi_object_env(seed, n_objects=None, *, episode_id=None, layout="mixed"|"near"|"spread", start_attached_prob=0.2, backgrounds=None, near_effector_prob=0.75, angle_choices=(0.0,30.0))`；`make_controlled_pair_env()`（手工固定场景，见 §5.3）。
- 数据：`generate_multi_episode(seed, n_steps=8, episode_id=None, n_objects=None, *, layout="mixed", backgrounds=None, bg_change_prob=0.3, occluder_prob=0.5, full_occlusion_prob=0.35, start_attached_prob=0.2, near_effector_prob=0.75)`；`run_paired_intervention(initial_env, branches, pair_id="q2-pair")`。
- 真值：`relation_truth(truth_snapshot)`、`occlusion_truth(truth_snapshot)`、`attribution_from_truth(before, after)`、`relation_transition_events(before_rel, after_rel)`、`visible_event(full_event)`。
- 隔离：`learner_view(episode_or_pair)`。
- 预算/摘要：`episode_budget(episodes)`、`paired_budget(branches_or_pair_or_pairs)`、`summarize_episodes(episodes, pairs)`。
- 重放/序列化：`check_episode_consistency(episode)`、`check_pair_consistency(pair)`、`to_jsonable(obj)`、`episode_to_serializable(ep)`、`episode_from_serializable(data)`、`paired_from_serializable(data)`。

## 4. 动作策略、外部事件与确定性

- **策略**：随机 episode 用 `mdl.r1.experience.hold_aware_action(holding, rng)`，RNG 流为 `random.Random(f"{seed}:q2-actions")`；只读可见 `sensors[t][2] > 0.5`。测试 `test_actions_are_selected_from_visible_holding_sensor_only` 从 `oracle.initial_state` 重放：只用可见 holding + 同一 RNG 重新采样，得到的动作序列与记录**完全相同**。策略没有读取 shape/color/track_id/坐标。它是探索数据生成器，不是会主动选关系干预的学习智能体。
- **外部事件**：独立 RNG 流 `f"{seed}:q2-events"`。对中段观测 `t = 1..n_steps-1`：以 `bg_change_prob`（默认 0.3）从背景池切换到另一背景；若该 episode 有遮挡计划，则在 `start_step` 选一个 oracle 目标对象，以其当前位置生成全遮挡（`full`）或右半部分遮挡（`partial`）矩形并 `add_occluder`，在 `end_step` 调用 `clear_occluders`。事件在观测 t 捕获**之前**施加，并重渲染 `frames[t]/sensors[t]/truth[t]`；不增加 `step_index`、不计 agent 动作。`n_steps < 4` 不调度遮挡。背景变化只改外观，不改对象真值/attached。
- **确定性**：相同 seed + 参数 ⇒ frames/sensors/actions/events/external_changes/oracle 全部一致（demo 重复生成 24/24 + pair 一致；`to_jsonable` 后 JSON 往返再重放一致）。场景 RNG、动作 RNG、事件 RNG 三流分离。
- **序列化**：`frames` 是内存中的 ndarray，不落盘 PNG/episode；demo 只写 1 个汇总 JSON。`to_jsonable` 可把 episode/pair 转换成纯 JSON 类型；`episode_from_serializable`/`paired_from_serializable` 恢复 uint8/float32 数组，随后 `check_*_consistency` 可逐步重放比较（帧、传感器、完整事件、可见事件、truth、relations、occlusion、attribution、relation events）。
- **初始状态构造**：`track_id` 按放置顺序 1..n；`layout="near"` 让后放置对象以 `(3.06, 3.94)` px 的 extent gap 贴近已有对象（12/12 seeds 实测至少一对 adjacent，且状态合法）；`"spread"` 初始 gap ≥ 8 px；`"mixed"` 每集按场景 RNG 选 near/spread。初始 attached 概率 0.2；默认 75% 概率把 effector 放在随机对象附近（距离 0.6r..r+2 px），否则全画布均匀。所有初始状态通过 `World.is_valid_state()`。

## 5. 实际运行：demo 数字与验证

### 5.1 命令与输出

```powershell
# 在 MDL 目录；bundled Python（numpy+Pillow，无 torch 需求）
& 'C:\Users\Administrator\.dsh\dsh-runtimes\dsh-next-primary-runtime\dependencies\python\python.exe' tools/q2_experience_prep.py
& 'C:\Users\Administrator\.dsh\dsh-runtimes\dsh-next-primary-runtime\dependencies\python\python.exe' -m unittest tests.test_q2_experience_prep -v
```

输出只写 [runs/q2/q2_experience_summary.json](../../runs/q2/q2_experience_summary.json)（**29,962 字节**，SHA-256 `AFB8EC67FDE37ECD94BC3E322B3E3BB79EBD911CE499B956A3CC41BD5FFF1333`；同一命令重复运行哈希不变。JSON 内含 `preparation_only=true, relation_learning_run=false, relational_learning_claimed=false`、`verification.all_ok=true` 与全部数字）。`frames_written_to_disk=0`；24 集帧只在内存中存在（4,147,200 B）。

### 5.2 预算（这是 demo 自检预算，不是正式训练预算）

| 账本 | episodes | actions | initial observations | follow-up observations | total observations | unique initial states |
|---|---:|---:|---:|---:|---:|---:|
| 独立多对象 episodes（seeds 0..23） | 24 | 192 | 24 | 192 | 216 | 24 |
| 成对干预（1 pair × 2 branches） | 2 | 16 | 2 | 16 | 18 | 1 |
| **合计（combined）** | **26** | **208** | **26** | **208** | **234** | **25** |

- 每个 episode：`len(frames)=len(sensors)=len(actions)+1`，每个动作（含失败动作）都算一次真实动作并产生一个后续观测；`initial_observations=1`、`followup_observations=len(actions)`。`noop`/`missed`/`blocked` 等失败动作不重采样、不剔除。
- `episode_budget` 输出 `episodes/actions/initial_observations/followup_observations/total_observations/unique_initial_states/actions_per_episode/per_episode`；`paired_budget` 输出同样总量 + `n_branches/per_branch/accounting`。`episode_budget` 可接单个 episode、列表或 pair（pair 的每个 branch 按一个 episode 计）。
- **成对分支不免费**：两个分支共享 1 个初始状态（`unique_initial_states=1`），但配额按分支各计 1 个 episode、1 个初始观测、8 个后续观测、8 个动作 → pair 预算为 2/16/2/16/18。`unique_initial_states` 只用于披露共享，不用于扣减。每个 `per_branch` 行都有 `pair_id/name/episode_id` 与上述五项计数。
- `summarize_episodes` 的覆盖统计只针对独立 episodes；成对分支单列在 `paired` 并计入 `budget.combined`。

### 5.3 对象、覆盖与动作（独立 24 episodes）

- 对象数：2 对象 13 集、3 对象 11 集；初始对象总数 **59**。布局：near 7、spread 17。
- 属性：shape circle 17 / square 15 / triangle 15 / diamond 12；color red 14 / blue 20 / green 11 / yellow 14；radius 5:20 / 7:18 / 9:21；angle 0°:27 / 30°:32；**16/16 个 shape×color 组合均出现**（`standard_combos_missing=[]`）。
- 动作：192 次；成功 **113**、失败 **79**（`success_rate=0.588542`）。
  - outcome 计数：`attached 16, blocked 9, busy_holding 3, grown 6, missed 62, moved 55, no_object_held 5, noop 13, released 9, rotated 8, shrunk 6`。注意 `outcome="moved"` 同时包括方向移动成功（48）与 `push` 的 `moved`（7）。
  - push 结果（32 次）：`moved 7, missed 20, blocked 2, busy_holding 3`；grasp 结果（67 次）：`attached 16, missed 42, released 9`。
  - 逐动作次数：noop 13、left 12、right 12、up 11、down 13、grasp 67、grow 12、shrink 7、push 32、rotate 13。
- 多对象真实效果：100/192 个转移帧发生变化；53 个转移在 oracle 中有对象位移/缩放/旋转（`attribution`）；所有 24 集第 0 帧都完整渲染了全部初始对象（按对象 rgb + 掩码核验）。push/grasp/carry 实际作用于**多个对象中的一个**（oracle 归因给出 track_id=2 等）。

### 5.4 关系/接触-分离、遮挡、背景（oracle 统计）

- 对象对观测 414 次；`adjacent` 观测 **79** 次；有 adjacent 的 episode **7** 个；有 `contact_onset` 的 episode **2** 个；有 `separation` 的 episode **4** 个。
- 对事件计数：`contact_onset 2, separation 4, contact_persisted 67, remained_separated 295`（合计 368 = 414 − 初始 46 对观测）。方向计数：left 225、right 189；above 244、below 170（无 same_x/same_y）。
- effector–对象 contact 观测 **117**；holding 观测 **82**；effector 事件：`contact_onset 0, separation 8, contact_persisted 99, remained_separated 365`。
- **状态合法性**：`state_valid` 观测 202，非法 **14**（来自 4 个 episode）；全部由真实 carry 造成并保留在 oracle（见 §2）。未来若需“无碰撞/合法布局”子集，应在 oracle 侧按 `state_valid` 过滤并报告过滤数量，不得静默删除或篡改。
- 遮挡：**12** 个 episode 有遮挡；`occluder_added=12`、`occluder_removed=12`；被遮挡的对象观测 **31**（部分遮挡 18、完全遮挡 13）；6 个 episode 出现完全遮挡对象；`max_occluded_fraction=1.0`。测试另外直接核验：遮挡矩形内像素等于其 fill；全遮挡时目标 `occluded_fraction=1.0`；部分遮挡时 `0<fraction<1`。
- 背景：背景变化 **49** 次，涉及 **22** 个 episode；观测背景计数 dark 60 / light 71 / slate 85（合计 216）。

### 5.5 成对干预 demo（`q2-pair-demo`）

受控场景 `make_controlled_pair_env()`：对象 1 = circle/red/r5 @ (31.75,40)；对象 2 = square/blue/r5 @ (48.25,40)；effector @ (41.25,40)；两对象中心距 16.5 px → extent gap **3.5 px**（合法且 `adjacent=True`，在 push 范围内仅对象 2：7.0 ≤ 5+3）。

| 分支 | actions（8） | 首动作 | 观测 0 adjacent | 观测 1 adjacent | 观测 1 extent gap | 步 0 关系事件 | 步 0 归因 |
|---|---|---|---|---|---:|---|---|
| `push_then_common` | `[8,1,2,3,4,0,0,0]` | `push` → `moved`（dx=4.0, dy=0） | True | **False** | 7.5 px | **separation** | track 2 移动 +4 px |
| `noop_then_common` | `[0,1,2,3,4,0,0,0]` | `noop` → `noop` | True | **True** | 3.5 px | **contact_persisted** | 无对象移动 |

- 初始帧、初始传感器、初始完整 state、初始 truth 两分支**完全相同**（`initial_*_identical=true`）；首动作不同（8 vs 0），其余 7 个 follow-up 动作相同；初始 env 不被修改（测试验证）。
- 分叉真实可见：观测 1 两分支帧相差 **72** 像素；`frame_divergence_counts_by_step` 与 `relation_divergence_counts_by_step` 在步 1..8 均为 `1`（两个分支之间，每个后续观测都保持分叉）；观测 1 传感器差为 `[0.0,0.0,0.0]`（该受控对比中差异来自对象位置而非 effector/holding）。
- 该对是**实验者指定的动作干预**（用 oracle 设计受控几何），用于打通“同初态/不同动作/不同关系真值/预算计数”的数据链路；**不是**关系学习或因果学习实验。学习器视角只看到两次独立的 episode 观测/动作/可见结果。

### 5.6 demo 自检与单元测试结果

`verification`（均在 bundled Python 实跑）：

| 检查 | 实测结果 |
|---|---|
| 确定性重现 | episodes 24/24 identical；pair identical；比较 frames/sensors/actions/events/backgrounds/background_rgb/external_changes/oracle；两次写出的 JSON 哈希相同 |
| 前向重放 | episodes 24/24 OK：216 个观测、192 个转移；pair OK：两分支共 18 个观测、16 个转移；帧、传感器、events_full、可见事件、truth、relations、occlusion、attribution、relation_events 全等 |
| JSON 往返再重放 | 24/24 episodes + pair 全部 OK（`episode_to_serializable→json.dumps→loads→episode_from_serializable→check`） |
| oracle 隔离 | 24 episodes + pair + 2 branches 的 learner_view 扫描：0 违规；27 个 oracle sidecar 存在；learner key 无 track_id/shape/color/radius/x/y 等；无颜色/形状词值；JSON 中无 `"oracle"/"track_id"/"relations"/"occlusion"/"attribution"` |
| 渲染/动作效果 | 24/24 集第 0 帧按 oracle rgb+掩码核验可见全部初始对象；100 个转移帧发生变化；53 个转移有 oracle 对象运动；push moved 7 次、grasp attached 16 次；pair 初帧相同、观测 1 相差 72 像素且关系分叉 |
| 预算一致性 | `combined = independent + paired`（episodes 26=24+2，actions 208=192+16，initial 26=24+2，follow-up 208=192+16）；pair 每分支各 1/8/1/8/9 计数 |

**单元测试**：[tests/test_q2_experience_prep.py](../../tests/test_q2_experience_prep.py)，**40 tests OK**（约 2.6 s，bundled Python 3.12.14）。覆盖点见 §0 与 §3。——注意：这些是数据管线测试，不是关系学习评估。

## 6. 未来关系学习的使用要求（反共同出现频率混淆；本轮未执行）

本轮只准备数据和接口，以下为**给后续正式关系学习实验的约束/建议**，不是本轮已完成的实验设计：

1. **关系不能由共同出现频率判定**。对象经常同时出现、颜色/形状/位置共变、遮挡/背景相关性都可能被当作捷径；任何关系判断必须来自**受控对比 + 动作干预**以及能在反例上失效的预测，而不是共现统计/聚类标签。
2. **数据侧已具备的受控手段**：
   - 成对干预：同一初始状态/同一初始帧/同一初值真值，分支只在动作（如 push vs noop，或首动作不同后续相同）上不同；oracle 逐步给出 `relations`、`relation_events`、`attribution`，可直接构造“动作→关系变化”的对照。示例 pair 中对象共现完全相同，adjacent/separation 仅随动作改变。
   - 单集内连续观测：对象身份只在 oracle；学习器必须从像素/控制信号/结果中建立对应，不能读 `track_id`。
   - 遮挡/背景外观事件可独立于动作变化，用于对照“关系变化是否只是外观/遮挡变化”。
   - 可指定 `layout="near"`（初始 adjacent 合法）与 `"spread"`，覆盖近/远初始几何；也可用 `make_controlled_pair_env` 构造受控查询。
3. **正式实验前必须冻结**（建议的最小清单）：
   - 独立于 Q1 的种子范围与真实交互预算；把每个独立 episode 与每个成对分支都计入（用 `episode_budget`/`paired_budget` 的口径，成对分支绝不当免费）；预注册失败动作/非法 carry 状态是否保留或按 oracle `state_valid` 过滤（过滤数量必须报告）。
   - 关系查询/标签仅从 `oracle` 生成，不进入学习器输入；评估时对关系查询做**动作分支对照**（相同初态、不同动作的 oracle 关系差）与**空白/非干预对照**（相同动作、仅外观/背景变化，关系应不因共现/外观被误判），并报告正向/负向对照的准确率、反事实敏感度、匹配共现频率基线的差值、跨布局/遮挡/背景的泛化。
   - 控制混淆：匹配两个对比组的目标对象共现次数、颜色/形状/大小/位置分布、遮挡与背景；不得用“关系标签与颜色/形状分类器可读”替代功能性关系检验；预留 held-out 空间布局/遮挡条件；报告随机种子方差与失败。
   - 关系标签以本文件的代理定义为准；若要声称物理“接触/支撑”，必须先做环境扩展并重新验证，不能沿用本轮的几何代理。
4. 本轮**没有**运行上述任何关系学习/评估；没有关系 probe、没有 relation learner、没有关系或因果结论。Q1 未通过前不得启动这些正式实验。

## 7. 尚未实现 / 需要环境扩展（请勿误读）

- **支撑与被支撑（含堆叠、重力、支撑面）**：**未实现—仅设计—需要环境扩展**。当前世界是 2D 俯视：没有竖直坐标、重力、下落/静置、支撑约束、堆叠稳定性、质量或“某对象在另一对象之上”的状态。`relation_truth` 的 `above/below` 只是图像 y 方向；遮挡矩形仅覆盖绘制层，不是支撑体。本轮未修改 `World`，因此无法在不伪造物理的前提下提供支撑真值。若未来需要：需在一个获准的环境扩展中新增高度/支撑层、重力与静置规则、支撑图判定（谁支撑谁、是否稳定/滑落）、相应碰撞与动作语义，并单独做物理测试与数据版本化；不能把本轮的 `above/below`、遮挡或 adjacency 冒充支撑。
- **对象–对象接触力/碰撞响应/相互推挤**：未实现。push 只作用于 effector 附近对象；对象间没有力或碰撞传递；“接触”只是几何邻近阈值。
- **carry 的碰撞检查**：未修复（保持 `World` 原语义）；carry 可使对象间距 `< 3 px`，已记录在 oracle `state_valid`（demo 14/216 观测非法）。正式数据若需要合法布局，应在 oracle 侧过滤并披露。
- **主动关系干预策略**：未实现。随机 episodes 使用不会读 oracle 的 hold-aware 随机策略；成对动作是实验者指定的；没有基于认知缺口/关系不确定性的动作选择。
- **spawn/remove**：底层 `InteractiveEnv` 支持（合法性/重叠拒绝、移除时释放 attached，R1 测试覆盖），但 Q2 生成器不调度出现/消失，demo 未演示，Q2 测试未覆盖；需要时须扩展 Q2 外部事件 schema 与 oracle `pairs_added/pairs_removed` 的统计/重放。
- **关系学习器/关系探针/正式验收**：未实现、未运行（本轮就是 P2 准备，不正式验收关系学习）。

## 8. 文件与复现

| 文件 | 角色 |
|---|---|
| [mdl/q2/multi_experience.py](../../mdl/q2/multi_experience.py) | 多对象场景/策略、episode、成对干预、关系/遮挡/归因真值、learner 隔离、预算、摘要、重放与序列化 |
| [mdl/q2/__init__.py](../../mdl/q2/__init__.py) | 包导出 |
| [tools/q2_experience_prep.py](../../tools/q2_experience_prep.py) | 24×8 + pair demo；自检确定性/重放/往返/隔离/渲染/预算；只写 `runs/q2/q2_experience_summary.json` |
| [tests/test_q2_experience_prep.py](../../tests/test_q2_experience_prep.py) | 40 项单测（bundled Python；约 2.6 s） |
| [runs/q2/q2_experience_summary.json](../../runs/q2/q2_experience_summary.json) | demo 小结果 JSON（29,962 B；SHA-256 见 §0） |
| 本文 | Q2 数据准备报告（状态分级 / schema / 预算 / 限制） |

复现（MDL 目录下）：

```powershell
$py = 'C:\Users\Administrator\.dsh\dsh-runtimes\dsh-next-primary-runtime\dependencies\python\python.exe'
& $py tools/q2_experience_prep.py
& $py -m unittest tests.test_q2_experience_prep -v
```

预期：demo 末行 `verification` 全部 `True`、`all_ok: True`，写出 29,962 B JSON；测试 `Ran 40 tests ... OK`。
