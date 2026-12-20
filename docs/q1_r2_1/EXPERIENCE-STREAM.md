# EXPERIENCE-STREAM.md — Q1-R2.1 统一 Episode 经验流

**状态**：已实现 / 已实际运行 / 已独立验证（数据结构与 oracle 隔离测试见 `tests/test_q1_stream.py` 及本报告统计）。**日期**：2026-12-20。代码：`mdl/q1/experience.py`、`mdl/q1/env.py`；统计：`runs/q1/experience_stream_summary.json`。

## 1. 单位与预算（固定，不追加）

| Split | Episodes | Actions | Initial obs | Follow-up obs | Total obs | Seeds |
|---|---:|---:|---:|---:|---:|---|
| train | **300** | **2400** | 300 | 2400 | **2700** | 20000–20299 |
| val | **100** | 800 | 100 | 800 | 900 | 21000–21099 |
| test | **120** | 960 | 120 | 960 | 1080 | 22000–22119 |

每集恰好 8 动作、9 观察（1 初始+8 后续，`Observation_0 → Action_0 → Observation_1 → …`）。**train 是唯一用于 C/D 学习的真实交互**；val 只用于候选/阈值选择；test 只用于冻结后的最终评价。数据按需在内存渲染（`runs/q1/*.npz` 不存帧、无 PNG 语料）；生成 train/val/test 约 0.34/0.11/0.14 s。每个动作（包括失败/无效动作）都计数；没有为失败动作重采样。

## 2. Episode 数据结构（learner-facing vs oracle）

```text
{
  "episode_id": "train-20000", "seed": 20000, "split": "train", "n_steps": 8,
  "initial_frame": uint8[80,80,3],
  "frames": uint8[9,80,80,3],             # 1 initial + 8 follow-up
  "actions": [9 ints], "sensors": float32[9,3],   # [fx/79, fy/79, holding]
  "events": [8 dicts],                    # visible: action_id, action_name, outcome, success, step_index; roll: result, dx
  "backgrounds": [9 names], "background_rgb": [9 triples],
  "external_changes": [...],              # background/occluder external view events (no object labels)
  "oracle": {...}                         # ONLY evaluation; never passed to learner
}
```

- **Oracle-only**（`oracle` 字段）：`shape, color, combo, radius, angle, initial_truth/truth (objects track_id, rgb, positions, attached), full_events, lighting factor/bias, occlusion schedule, roll_px, heldout_combo`。
- 没有 `track_id`、颜色名、形状名、类别名、位置真值进入 learner-facing keys；`visible_event` 白名单过滤（`mdl/q1/env.py`）连底层事件中的 `track_id`/`shape`/`color` 都不复制。测试断言 learner view 不含这些键/值。视觉输入只有原始 RGB 帧；动作控制信号（11 维 one-hot/整数）与三传感器是交互输入，不是语义答案。
- 每集对象、初始姿势、背景、光照/遮挡等由固定 seed 确定；同一 seed 生成逐字节相同。

## 3. 交互环境扩展与经验组成

- 用 Q1 `Q1Env` 包装既有 R3 `InteractiveEnv`/`World`（**未改旧 world/R3 文件**）。动作 0–9 同 R3；新增 **roll (10)**：最近对象按形状相关位移（circle 6 / diamond 4 / triangle 3 / square 2 px，先 +x 再 −x；受边界/夹持时可见部分位移或 blocked；持有对象时 effector 同步移动）。事件只给可见 `result/dx`，不给 shape 名。依据见 `IDENTIFIABILITY-AUDIT.md`。
- 策略：hold-aware 随机（仅用可见 holding + RNG，不看 oracle/语义），详见 `Q1-PROTOCOL.md §3.2`；held 时 roll/rotate 多，not held 时 grasp/roll 多。初始 attached 概率 0.35。
- 训练对象分布：只从 `TRAIN_COMBOS` 12 个 shape×color 组合均匀采样（排除 Phase 0C 的 4 个留出组合）；Validation/Test 从全部 16 组合采样（含留出组合），用于未见组合泛化评估。所有语义真值仅 oracle。
- 背景：train 前 240 集仅 dark/slate/light；**后 60 集**加入 teal/sand/plum；val/test 均可用 6 背景；另有 `background_unseen` 评估探针用 rust/navy（经验流从未出现）。每集动作之间可能外部变背景（prob .22）。
- 局部遮挡：约 25% episode 在中段 2–3 步加入竖直遮挡条（只保留在经验帧，不改变对象状态/身份）；光照/渲染变化：约 25% episode 以亮度×[0.70,1.25]+偏置[−12,12] 渲染（作为环境外观因子，单列为 view/render 变换，**不是新增交互**）。
- **roll 边界效应**：当对象靠近边界时实际 dx 可能被裁剪为小于规范值（或 blocked）；功能目标仍按规范形状位移类 {2,3,4,6} px 定义（由 oracle shape 决定，仅评估）。经验统计显示主要规范值出现次数远高于裁剪值（见下）。

## 4. 实际统计（`runs/q1/experience_stream_summary.json`）

### 4.1 Train（300 episodes，2400 动作，2700 观察）
- 动作计数：roll **631**、grasp 455、rotate **338**、grow 203、shrink 181、push 153、right 96、left 90、up 93、down 88、noop 72。
- 可见 outcome：rolled 631、moved 406、rotated 288、attached 209、grown 161、shrunk 148、released 121、no_object_held 90、busy_holding 77、noop 72、missed 154、blocked 43。失败/无效真实存在并计入预算。
- oracle 覆盖：12/12 训练组合（triangle 78、square 76、circle 78、diamond 68 个 episode 对象）；红 72、黄 69、绿 85、蓝 74；半径 5/7/9；角度 0/30/60/90；背景观察帧 dark 791、light 819、slate 813、teal 105、sand 84、plum 88；背景变化 479 次；遮挡 77 集；光照 59 集；初始 attached 100/300。
- roll 规范位移主要计数：6 px 132、4 px 132、3 px 145、2 px 162；另有边界裁剪产生的小 dx 计数约 60 个（1 次为主），说明 roll 在大多数情况产生可辨规范位移。

### 4.2 Val（100 episodes，800 动作，900 观察）与 Test（120，960，1080）
- Val 动作：roll 214、grasp 138、rotate 111、grow 78、shrink 68、push 48、左右上下 31/31/27/29、noop 25；outcome rolled 214、moved 135、rotated 106、attached 74、grown 68、shrunk 60、missed 32、busy_holding 22、released 40、no_object_held 14、blocked 10、noop 25。
- Test 动作：roll 252、grasp 183、rotate 139、grow 79、shrink 72、push 65、down 34/up 38/left 38/right 32、noop 28；outcome rolled 252、moved 166、rotated 123、attached 79、grown 59、shrunk 55、released 39、missed 76、no_object_held 34、busy_holding 27、blocked 22、noop 28。
- 两集均覆盖全部 16 组合（含 4 留出组合共 288 观察帧）；背景/遮挡/光照分布单列于 JSON；Val 初始 attached 35、Test 40。

## 5. 隔离与可复现验证（测试）

`tests/test_q1_stream.py`（bundled Python）验证：
- 每个 split 的预算精确等于上表（episodes/actions/initial/follow-up/total/每集 8 动作）；
- 相同 seed 生成逐字节一致；不同 split seed 不相交；
- learner_view keys 不含 oracle；递归检查 learner-facing values/keys 不含 `track_id`/`shape`/`color` 等真值字段；oracle 保留 truth；
- 动作长度/传感器/帧对齐，初始 frame=frames[0]；roll 位移四形状分别 6/2/3/4（对中心/边界内初始化），失败动作存在；
- train 只含 TRAIN_COMBOS（12），val/test 含留出组合；背景阶段：train 前 240 集不含新背景、后 60 集含；
- 遮挡/光照 episode 改变帧但不改变对象 truth（光照见帧均值/遮挡见 changed pixels）；
- 探针池尺寸/确定性/条件（Q1 probes）；8/9 套件均存在。

## 6. 限制与失败/未实现

- 单对象 episode（Q1 主实验）；多对象/关系留给 Q2 准备。世界为 80×80 顶视、2D、无量力/支撑/真实光照，遮挡条为矩形覆盖。
- roll 是**人为设定的形状相关交互原语**（6/4/3/2 px），不是自然物理；仅用于在有限预算下使形状具有可观察行为结果。若三个候选在 900 步/300 episode 内仍不能利用它学到形状，报告将如实说明并分析，不追加预算/不换人工特征。
- 光照/外观变化通过乘法/加法实现，可能与现实光照不同；背景变化/遮挡的随机种子由经验生成器固定；没有记录像素级增强图像副本（仅 59 个训练 episode 使用光照因子）。
- 验证/测试 episode 的 oracle 标签只在评估/探针 readout 时使用；未用于 C/D 更新。探针池（1440 帧）与经验流独立种子；它们是评估合成帧，不增加真实交互预算也不参与训练。
- 无 GPU 渲染；全部 numpy CPU 按需渲染；没有保存经验帧 PNG（符合精简快照原则）。

## 7. 复现

```bat
:: bundled Python（数据生成/统计，无需 torch）
python -m unittest tests.test_q1_stream -v
:: 生成统计（本报告数字）或直接读下方 JSON
python -c "from mdl.q1.experience import generate_q1_bank, summarize_q1_bank; print(summarize_q1_bank(generate_q1_bank('train'))['budget'])"
```
产物：`runs/q1/experience_stream_summary.json`；代码 `mdl/q1/experience.py`、`mdl/q1/env.py`、`mdl/q1/probes.py`。
