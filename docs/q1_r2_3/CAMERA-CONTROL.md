# CAMERA-CONTROL.md — Q1-R2.3 Task 1 摄像机控制基础验证

**日期**：2026-12-22  
**状态**：环境 **已实现 / 已运行 / 已通过独立测试**（只验收环境，不验收学习能力）。  
**代码**：`mdl/q1_r2_3/camera.py`、`mdl/q1_r2_3/experience.py`、`mdl/q1_r2_3/policies.py`、`tools/q1_r2_3_camera_audit.py`、`tests/test_q1_r2_3.py`。  
**数据**：`runs/q1_r2_3/camera_audit.json`、日志 `runs/q1_r2_3/camera_audit.log`。

## 1. 接口（冻结）

### 1.1 场景与观察

- 独立 `CameraScene`：逻辑场景 160×160；对象由 `(shape, color, radius, x, y, angle, rgb)` 决定；观测为 80×80 RGB。默认相机中心 (80,80)，`pan=(0,0)`，`zoom=0`，默认视野 `[40,120]×[40,120]`。
- Episode 中的对象中心在合法 margin（`1.3·r+2`）内随机，默认视野内完整可见；对象为单对象（Level 1）。相机动作不改变对象物理状态，不改变对象角度，不改变背景；相机仅改变观察位置/范围。
- 渲染是几何矢量采样，不是把旧 80×80 帧简单放大；更高 zoom 给出真实采样分辨率。

### 1.2 摄像机状态与动作

- `camera_state_sensor = {"pan_x": px, "pan_y": py, "zoom": z}`，各值均在 `[-1,1]`。
- `camera_action = {"pan_x": ax, "pan_y": ay, "zoom": az}`，各值均为有限数且 `[-1,1]`；stop 为全零。非法数值、越界、bool、NaN、缺少/多余 key 均抛 `ValueError`，且环境保持不变。
- 冻结的固定最大变化：`zoom'=clip(zoom+az,-1,1)`，`pan_x'=clip(pan_x+ax,-1,1)`，`pan_y` 同理；一个 action 单位等于一个归一化状态单位。
- 视野跨度 `span(z)`：

| zoom | span（世界单位） | 相对默认视野线性放大 |
|---:|---:|---:|
| -1.0 | 160.00 | 0.5×（整场景） |
| -0.5 | 113.14 | 0.707× |
| 0.0 | 80.00 | 1×（默认视野） |
| 0.25 | 56.57 | 1.414× |
| 0.5 | 40.00 | 2× |
| 0.75 | 28.28 | 2.828× |
| 1.0 | 20.00 | 4× |

- `span(z)=80·4^{-z}`（z≥0），`80·2^{-z}`（z<0）。相机中心 `cx=clip(80+40·pan_x, span/2, 160-span/2)`，y 同理；实际中心对应的归一化 pan 会写回传感器。视野边界始终在场景 [0,160] 内；当 zoom<0 缩小到整个场景时 pan 无可见效果且事件标 `blocked`。
- 每个 episode 固定 8 个动作位、9 个观察（初始观察 + 动作后观察）。**每个动作都产生一次新观察并计数，包括 stop/重复渲染**。动作不改变对象状态。

### 1.3 经验格式与可见/Oracle隔离

单 episode（`mdl/q1_r2_3/experience.py`）：

```text
episode_id, seed, split, policy（编排元数据）, n_steps=8
initial_frame: uint8[80,80,3]
frames:         uint8[9,80,80,3]           # frames[0]=initial_frame
camera_actions: 8 × {pan_x,pan_y,zoom}     # 实际执行动作
camera_states:  9 × {pan_x,pan_y,zoom}     # camera_state_sensor，初始+每次动作后
events:         8 × {step_index, action, camera_state_before, camera_state_after,
                     span_before, span_after, changed_pose, outcome}
oracle:         {shape,color,combo,radius,angle,heldout_combo,initial_truth,truth[9],policy}
```

- **learner-facing 字段**（`learner_view`）：`episode_id, seed, split, n_steps, initial_frame, frames, camera_actions, camera_states, events`；不含 `oracle`、`decision_info`、`policy` 或任何 shape/color/track_id/truth。
- Taskbook 风格的 transition helper（`as_transitions`）：每条包含 `episode_id, step, observation, camera_action, camera_state_sensor（动作后的状态）, next_observation, camera_state_before, outcome`。`observation` 与 `next_observation` 保留原始帧数组；不写 PNG，不增加观察预算。
- **Oracle-only**：对象世界坐标/半径/角度/形状/颜色/真实身份、实际相机中心/span/view_bounds、每帧 object pixels/visible pixels/bbox/遮挡情况。只供独立评估和报告；D 控制器/学习器绝不读这些字段。
- `replay_episode(seed, split, actions)` 只使用种子和已记录动作序列，重新渲染得到同一帧/状态/事件；`replay_episode(..., episode_id=原 id)` 也得到同一 oracle truth。

## 2. 验收结果（独立审计）

`tools/q1_r2_3_camera_audit.py` 对 A_fixed / B_preset / C_random 的 train+val+test 共 1,560 个 episodes（每策略 520 = 300+100+120）进行审计；每集 8 动作/9 观察：

| 验收项 | 结果 |
|---|---:|
| 总 episodes | 1,560 |
| 逐 episode 对象状态不变（相机动作未移动/缩放/旋转对象） | **1,560 / 1,560** |
| 动作-状态-观察可追溯（action=before→after；states 索引一致） | **1,560 / 1,560** |
| 重放对照（全部 C_random 每集 + A/B 每 50 集抽样） | **542 / 542 完全一致**（frames/states/events/oracle truth） |
| 视野外帧（对象完全不在镜头内） | 3,210 |
| 其中帧像素完全等于背景 RGB（无对象像素/Oracle 泄漏） | **3,210 / 3,210** |
| 非法动作（越界、NaN、bool、缺 key 等） | 全部抛错且环境不变 |
| stop 后帧与上一帧一致、状态不变 | 通过 |
| 全场景 zoom=-1 时 pan 被约束为 `blocked`，状态不越界 | 通过 |
| C_random 验证幅度集合 | `{0.125, 0.375, 0.625, 0.875}`（与训练幅度 `{0.5,1.0}` 不重叠） |
| 所有契约 `all_contracts_ok` | **True** |

### 2.1 动作预算与策略观察统计

审计中的 520 episodes 是每策略的 300 train + 100 val + 120 test；每个 episode 8 动作位/9 观察：

| 策略 | 动作位 | 观察 | stop 数 | 对象可见帧/总帧 | 对象可见像素均值（占画面） |
|---|---:|---:|---:|---:|---:|
| A_fixed | 4160 | 4680 | 4160 | 4680/4680 | 153.66 px（**2.40%**） |
| B_preset | 4160 | 4680 | 0 | 2665/4680 | 209.31 px（3.27%） |
| C_random | 4160 | 4680 | 1078 | 3485/4680 | 111.74 px（1.75%） |

- A 的 9 帧逐字节相同（每步 stop 仍作为新观察计入）；B/C 的预设/随机路径频繁让对象离开视野，这是策略行为，不是数据泄漏。D（主动策略）的任务正是仅在必要时 pan/zoom，用同一 8 动作位获得更多有效观察；其结果在 `ACTIVE-OBSERVATION-REPORT.md`。
- Audit 中 C_random 的 train 使用已见幅度 `{0.5,1.0}`；val/test 使用未见幅度 `{0.125,0.375,0.625,0.875}`（同时作为 Task 3 校准评估）；所有幅度均在 [-1,1]。
- 三项真实环境动作位与观察严格计数，不因 stop/blocked/失败而退预算；回放不冒充新交互。

## 3. 复现与测试

```bat
:: 在仓库根目录、torch 环境
..\.venv\Scripts\python.exe -m unittest tests.test_q1_r2_3 -v
..\.venv\Scripts\python.exe tools\q1_r2_3_camera_audit.py
```

`tests/test_q1_r2_3.py`（17 项）覆盖：zoom 上下限/单调性、pan/zoom 边界、非法动作原子性、stop 不变但计数、pan/zoom 真实像素变化、对象物理不可变、视野外纯背景、动作/状态/观察可追溯、seed 隔离、A/B 冻结动作、C 随机训练/未见幅度、learner_view oracle 隔离、summary 一致性、saliency fallback 只读可见像素、默认/zoomed 探针的确定性/条件/尺度。

**状态**：Task 1 环境部分 **已实现 / 已运行 / 已通过独立测试**；不要把工程测试通过当成认知能力或 Task 2 通过。
