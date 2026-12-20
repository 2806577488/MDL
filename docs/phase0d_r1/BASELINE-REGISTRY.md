# Phase 0D-R1 Task R1：现有基线保留与统一 + CPU/GPU 资源测量

**状态**：R1 Task R1 的代码、测试、实测与报告已落地。本报告只覆盖 **保留并统一现有实验基线（A/B/C 登记）、统一经验输入接口、评估入口/实验记录工具、CPU/GPU 资源测量**。C（R1 新学习器）的算法、R2–R6 实验与结果由 R1 主任务负责并在 R2 报告中给出；本报告**不记录、不推测 C 的任何指标**。

**日期**：2026-12-20。资源基准实测时间 `2026-12-20T13:41:21Z`（北京时间 21:41:21）。  
**范围与只读约束**：未修改任何既有 Phase 0A/0B/0C/0D 代码、结果或文档；未 `git commit/push`。本任务新增/修改的文件只有：

- [`mdl/r1/registry.py`](../../mdl/r1/registry.py)
- [`tools/r1_resource_benchmark.py`](../../tools/r1_resource_benchmark.py)
- [`tests/test_r1_registry.py`](../../tests/test_r1_registry.py)
- [`runs/r1/resource_benchmark.json`](../../runs/r1/resource_benchmark.json)
- [`docs/phase0d_r1/BASELINE-REGISTRY.md`](BASELINE-REGISTRY.md)（本文件）

`mdl/r1/` 下的其他模块由 R1 主任务提供，只被 registry **引用**，本任务未改动它们。  
**路径说明**：仓库中**没有** `docs/phase0c/` 目录；Phase 0C 的事实来自 [`docs/PHASE0C-TASKBOOK.md`](../PHASE0C-TASKBOOK.md)、[`docs/PHASE0C-REPORT.md`](../PHASE0C-REPORT.md) 与 `runs/phase0c/seed-20261220/`；Phase 0D 的事实来自 [`docs/phase0d/README.md`](../phase0d/README.md) 与 `runs/phase0d/`。

---

## 1. 状态口径

沿用任务书的六状态口径，本报告与 registry 使用同一组英文键 + 中文标签（`mdl.r1.registry.STATUS_LEVELS`）：

| 键 | 中文口径 | 本报告中的例子 |
|---|---|---|
| `implemented` | 已实现 | `UnifiedExperience` / `BASELINES` / `ExperimentRecord` / 资源测量脚本 |
| `actually_run` | 已实际运行 | R1 资源基准；0D OPAL 正式种子（历史）；0C 正式训练（历史 GPU） |
| `passed_independent_tests` | 已通过独立测试 | 见 §6–§7 的测试结果（仅指本任务新测试与列出的已有测试） |
| `has_results_not_fully_validated` | 已有实验结果但尚未充分验证 | A 的 OPAL 局部更新结果；B 的 Phase 0C 正式结果（且 P2/P3 未通过）；本轮资源数字 |
| `design_only` | 仅有设计 | 自动跨基线评估执行、C 在本 registry 中的自动接入 |
| `not_implemented` | 未实现 | C 的 `adapt_experience`（由主任务负责）、帧引用读取器、数据库 |

**不夸大**：资源数字来自单机、单进程、单次运行；A/B 的结果均为既有历史结果，R1 只保留与重新登记，不重写旧结论。B 的预注册判定仍是 **P1 通过 / P2、P3 未通过 → 第一轮 Phase 0C 未全部门槛通过**。

---

## 2. 保留的基线与版本证据

### 2.1 A — 手工对象特征 + OPAL（Phase 0D 基线）

| 项 | 内容 |
|---|---|
| id / letter | `handcrafted_opal` / `A` |
| 家族 | 非梯度在线原型学习：按属性 EMA 的原型 + composition cells + 有界原始帧 replay |
| 输入 | 原始 RGB 帧经**手工无标签**前端：背景估计 → 连通域 → 中位 RGB(3) + 8×8 合并轮廓(64) + 几何量（`mdl/phase0d/features.py`） |
| 人工语义特征 | **是**（`human_semantic_features: true`）：前端与颜色/形状属性轴由人预先设计；0D 报告从未把它称为原始像素自主学习 |
| 设备 | **CPU-only**（numpy/Pillow；0D 路径不导入 torch） |
| 入口模块 | `mdl/phase0d/features.py`, `opal.py`, `streams.py`, `eval.py`, `experiments.py`, `mdl/perception.py`, `mdl/learner/concepts.py` |
| 学习状态 | 无 `model.pt`；状态 = 原型数组 + composition cells + 上限 256 帧的原始 replay（不进本 registry） |
| 冻结配置 | `OpalConfig`：`color_tol=25.0`, `shape_tol=2.7`, `color_lr=0.05`, `shape_lr=0.05`, `replay_capacity=256`, `max_color_protos=32`, `max_shape_protos=32`（registry 由 live `OpalConfig()` 读取；与 [0D 协议 §3](../phase0d/EXPERIMENT-PROTOCOL.md) 一致） |
| 种子策略 | 0D-2/0D-3 正式种子 **101, 202, 303**（每种子独立进程）；调参种子另列；评估池固定为 `mdl.phase0d.eval.POOL_SEEDS = 9101..9105`，与训练流种子不相交 |
| registry 状态 | `status = has_results_not_fully_validated`；`status_levels = [implemented, actually_run, has_results_not_fully_validated]` |
| 版本标识 | `model_version = opal-v0.1` |

**保留的既有正式结果（来自旧报告/旧 JSON，不是 R1 重跑）**：

- 3 seeds × 1200 条单遍 staged 流（stage1 600 → novel_combo 150 → new_values 300 → slight_variation 150）；所有检查点/阶段 **both 100%**（既有 0D 报告口径）。
- 最终内部规模：颜色原型 3、形状原型 3、composition cells 9；原型浮点 **201**（3×3 + 3×64）；状态字节 **4,916,124 B**（含 256 帧原始 replay）。
- 增量运行的局部更新均值（seed 101/202/303）：**0.0466 / 0.0492 / 0.0406 ms/条**；local-vs-full 运行中 1200 条局部更新总耗时 **63.2342 / 69.3016 / 58.6243 ms**（来自 `runs/phase0d/summary.json`）。
- 既有证据：[`runs/phase0d/summary.json`](../../runs/phase0d/summary.json)、[`runs/phase0d/seed-101/result.json`](../../runs/phase0d/seed-101/result.json)、[`docs/phase0d/RESOURCE-BENCHMARK.md`](../phase0d/RESOURCE-BENCHMARK.md)。

**保留的限制（不改写）**：只在手工对象特征流上验证，不是原始像素端到端学习；`shape_tol=2.7` 手调，4 形状持续学习流（0D-6）seed602 出现过分割 4/5、both acc 96.25%；未完成与 Phase 0C 同输入、同经验流的三方对照；**不能用 OPAL 的 100% 与 Phase 0C 的 28.48% 做同输入胜负比较**。

### 2.2 B — Phase 0C 原始像素 CNN（action checkpoint）

| 项 | 内容 |
|---|---|
| id / letter | `phase0c_cnn` / `B` |
| 家族 | 批量训练卷积世界模型：encoder → FiLM 条件残差 transition → decoder + 传感器头（PyTorch） |
| 输入 | 原始 RGB 80×80×3（[0,1]）+ 可见 effector(x,y)、holding + 动作 one-hot(8)；**无**人工颜色/形状/位置特征进入模型或损失 |
| 人工语义特征 | **否**（`human_semantic_features: false`） |
| 设备 | 历史正式训练 **CUDA**；推理路径支持 CPU 与 CUDA（`mdl.phase0c.train.resolve_device`）；`uses_gpu: true` |
| 入口模块 | `mdl/phase0c/model.py`, `train.py`, `evaluate.py`, `probes.py` |
| checkpoint | `runs/phase0c/seed-20261220/models/action/model.pt` |
| checkpoint 指纹 | **3,638,784 B**；SHA-256 `32c13f6f7753401329435f6c2d564a8d7587d83ffc33de9d293ea2be6de7d9a1`（`describe_baseline('phase0c_cnn')['live']` 从磁盘现读） |
| 参数量 | **906,790**；state_dict **3,627,160 B**（R1 资源基准再次加载核对，与旧记录一致） |
| 训练元数据 | `action/train_summary.json`：`device=cuda`, `torch=2.9.1+cu130`, `params=906790`, `elapsed_sec=156.44`, `best_epoch=16`；`train_config`: `seed=0`, `epochs=16`, `batch_size=64`, `lr=0.001`, `weight_decay=0.0001`, `use_action=true`；`model_config`: `enc_channels=[32,64,96,128]`, `cond_dim=64`, `action_dim=8`, `sensor_dim=3`, `use_action=true` |
| 历史数据 | base train 7,473 + interventions train 3,000 = **10,473 transitions**；val 1,518 + 600 = **2,118**；每 epoch 164 个 batch；16 epochs → 167,568 示例呈现、2,624 优化器步（由计数/配置推导，与旧 `phase0c_cpu_bench.json` 一致） |
| 训练 GPU | 训练日志：`NVIDIA GeForce RTX 5060`；no_action 对照 16 epochs / **160.39 s**（同参数、同数据、同预算） |
| 种子策略 | 世界/数据 seed **20261220**；训练 seed 0；每模型单次训练；评估探针种子由 Phase 0C 协议冻结 |
| 版本标识 | `model_version = phase0c-cnn-v0.1-seed20261220-action` |
| registry 状态 | `status = has_results_not_fully_validated`；`status_levels = [implemented, actually_run, has_results_not_fully_validated]` |

**预注册结果（保留原判，不回改）** — 来源：`runs/phase0c/seed-20261220/reports/phase0c_analysis.json`、[`docs/PHASE0C-REPORT.md`](../PHASE0C-REPORT.md) §8：

| 判据 | 结果 | 关键实测 |
|---|---|---|
| P1 预测技能 | **通过** | action 变化区 MSE 0.0702 vs copy 0.170309（比值 0.41219…） |
| P2 使用动作 | **未通过** | G3 单步变化区 MSE 仅比 no_action 低 2.94%（比值 0.970557…，门槛 <0.9）；五 horizon 平均反事实方向余弦 0.09278（门槛 >0.10） |
| P3 表示可读性 | **未通过** | 颜色 100%、身份 top-1 99.86% 达标；形状 28.48%、同时 28.48%、未见组合同时 5.64% 未达标 |
| 整体 | **未通过** | 仅 P1 通过 |

**边界**：本轮只有单训练种子、单架构；线性探针读不出形状不等于没有形状信息；未知检测/开放集拒绝未实现。完整证据：[`docs/PHASE0C-TASKBOOK.md`](../PHASE0C-TASKBOOK.md)、[`docs/PHASE0C-REPORT.md`](../PHASE0C-REPORT.md)、`runs/phase0c/seed-20261220/models/action/{train_summary,history,eval_metrics}.json`、`runs/phase0c/seed-20261220/reports/phase0c_report.json`。

### 2.3 C — R1 经验驱动学习器（新模块，主任务实现/接入）

| 项 | 内容 |
|---|---|
| id / letter | `r1_experience_learner` / `C` |
| 名称 | R1 经验驱动学习器（新模块；由 R1 主任务实现/接入） |
| 家族 | 可学习感知 + 轻量认知（自适应概念 / 记忆 / 惊奇度等；算法与协议以 R2 报告为准） |
| 输入 | 原始 RGB 帧 + 可见传感器/动作（R1 交互经验流）；按 `mdl/r1/perception.py`、`concepts.py` 的模块文档，学习器更新不使用颜色/形状名称；`mdl/r1/env.py` 的动作空间为 10 个整数 id（0–9），传感器为 3 维 `[fx/79, fy/79, holding]` |
| 人工语义特征 | `false`（依据上述模块文档；若主任务后续改变设计，以 R2 报告为准） |
| 设备 | `uses_gpu: null` — **registry 不替 C 决定设备**。`mdl/r1/perception.py` 的 `choose_device('auto')` 可选择 CPU 或 CUDA，torch 为可选依赖；实际设备与轻量认知模块 CPU 运行情况见 R2 报告 |
| 入口模块（本报告写作时实际存在，registry 引用） | `mdl/r1/perception.py`, `concepts.py`, `memory.py`, `surprise.py`, `experience.py`, `env.py`, `probes.py` |
| checkpoint / 配置 | 本 registry **不记录**（`checkpoint: null`, `config: null`）；由主任务保存并在 R2 报告/实验记录中给出 |
| 种子策略 | 由 R1 主任务设定；实际种子用 `ExperimentRecord` 记录，registry 不预测 |
| 版本标识 | `model_version = r1-pending-R2-report` |
| registry 状态 | `status = integrated_by_r1_main`；`implementation_status = integrated_by_r1_main`；`result_status = 见 R2 报告（不在本 registry 中预填或臆造任何指标）`；`status_levels = []` |
| 结果 | `documented_results: null`；**本报告不写 C 的任何数字** |

**说明**：C 在本 registry 中只是一条可被 `get_baseline("C")` / `get_baseline("r1_experience_learner")` 解析的登记条目；它的 probe 池与线性读出入口已作为“已有外部入口”被引用（见 §4），但端到端 C 运行器与结果由主任务/R2 报告负责。

---

## 3. 统一经验输入接口（已实现，逻辑隔离）

代码位置：[`mdl/r1/registry.py`](../../mdl/r1/registry.py)（`UnifiedExperience`、`EXPERIENCE_SCHEMA`、`as_sensor_vector`、`as_action_vector`、`assert_learner_mapping`、`adapt_experience`）。纯标准库 + numpy，torch 不参与导入。

### 3.1 八个 learner-facing 字段（任务书 §5.1）

| 字段 | 允许形式 | 说明 |
|---|---|---|
| `episode_id` | 非空 `str`，或非负 `int` | episode 标识 |
| `step` | `int >= 0` | episode 内步号 |
| `observation` | `np.uint8` HxWx3 数组（环境规范为 80×80×3），或帧引用：非空 `str`/`Path` 或 `{'ref': str}` / `{'path': str}` | 可见帧/张量 |
| `previous_observation` | 同 `observation`，或首步为 `None` | 仅此字段允许 `None` |
| `action` | 非负整数，或非空、有限的一维数值控制向量 | **统一 schema 不写死动作维度**；R1 交互环境的 10 个整数动作（0–9）与 Phase 0C 的 0–7 都通过 `validate()`；各 baseline adapter 负责按原生维度转换/拒绝 |
| `next_observation` | 同 `observation` | 下一步可见帧 |
| `sensor_state` | 长度 3 的有限向量 `[effector_x, effector_y, holding]`，或恰好 `{'effector': [x, y], 'holding': h}` | `holding ∈ [0,1]`；R1 env 传感器为 `[fx/79, fy/79, holding]`（3 维） |
| `next_sensor_state` | 同 `sensor_state` | 下一步可见本体感受 |

**规范化**：Phase 0C visible JSONL 行中的 `sensors` / `next_sensors` 由 `UnifiedExperience.from_visible_transition(row)` 映射为 `sensor_state` / `next_sensor_state`，行内 `observation`/`next_observation` 路径原样保留为引用。`previous_observation` 在行内不存在时记为 `None`。

**JSON 往返**：`to_json_dict()` 把内存中的 uint8 帧写为嵌套整数列表；`from_dict()` 会把合法的 HxWx3、取值 0–255 的整数列表还原为 uint8 ndarray（`to_json_dict()` 的结果可以经 `from_dict()` 往返）。`from_visible_transition` 会把可见传感器映射规范化为 float32 向量 `[effector_x, effector_y, holding]`。

**实现状态**：

- **已实现并测试**：`validate()` / `is_valid()`、`to_dict(serialize_arrays=...)`、`to_json_dict()`、`from_dict()`、`from_visible_transition()`（别名 `from_visible_row`）、`as_sensor_vector()`、`as_action_vector(action, action_dim=8)`、`canonical_vectors(action_dim=8)`、`assert_learner_mapping()`。
- **未实现**：帧引用读取器（registry 不打开图片；`adapt_experience` 要求 uint8 ndarray）；C 的 adapter（由主任务负责）。**不是 OS 级隔离**，是字段白名单 + 逻辑隔离。

### 3.2 Oracle 隔离规则（已实现并测试）

- **白名单唯一**：learner record 顶层恰好只能有上述 8 个字段；任何额外顶层键都被 `validate()`/`from_dict()`/`assert_learner_mapping()` 拒绝。
- **Oracle 字段示例**：`shape`, `shape_name`, `color`, `color_name`, `combo`, `combo_unseen_in_train`, `track_id`, `radius`, `rgb`, `truth`, `object_truth`, `relation_truth`, `meaning_truth`, `label(s)`, `event_type`, `segment`, `split`, `scene_id` 等（完整列表见 `registry.ORACLE_FIELDS`）。在 learner record 顶层出现时抛 `OracleLeakError`（`ExperienceValidationError` 的子类）；其他额外字段抛 `ExperienceValidationError`。dataclass 构造时传未知关键字直接 `TypeError`。
- **`from_visible_transition` 只取可见列**：只读 `episode_id, step, observation, previous_observation, action, next_observation, sensors, next_sensors, sensor_state, next_sensor_state`；即使传入的 row 带有 `shape` / `color` / `shape_name="SECRET…"` / `truth` / `labels` / `track_id` 等，也不会进入返回对象（`__dict__` 也只有 8 个字段）。
- **嵌套防护**：`sensor_state` 映射必须恰好是 `{effector, holding}` 或 `{effector_x, effector_y, holding}`；在 `sensors` 中夹带 `shape` 等额外键会被拒绝，而不是复制。帧引用映射只许 `{'ref': ...}` 或 `{'path': ...}`。
- Oracle 标签只允许出现在**评估侧**（例如 Phase 0C/0D 的探针、评估池与报告）；不进入 learner record 或 registry 的训练输入。
- 测试证据：[`tests/test_r1_registry.py`](../../tests/test_r1_registry.py) `ExperienceSchemaTests`（详见 §6）。

### 3.3 统一经验 → 各基线原生输入（`adapt_experience`）

| baseline | 已实现的真实转换（numpy） | 约束 |
|---|---|---|
| A `handcrafted_opal` | `observation` 帧 → `single_object_features(frame)` 的 `ObjectFeatures`（中位 RGB + 8×8 轮廓）；同时返回原帧 | 输入必须是 uint8 数组；OPAL 不消费 action/next，只用于决策流/评估 |
| B `phase0c_cnn` | `frame`/`next_frame`/可选 `previous_frame` → CHW float32 /255；`sensors`/`next_sensors` → float32 (3,)；`action` → float32 8 维 one-hot/向量 | **B 的 adapter 动作空间固定为 8**：R1 扩展动作 id 8/9 或非 8 维控制向量会抛 `ExperienceValidationError` |
| C `r1_experience_learner` | `NotImplementedError` | adapter 由 R1 主任务定义；registry 只提供 `UnifiedExperience` 输入契约与登记 |

示例：R1 env 的 `action=9` 可以通过 `UnifiedExperience.validate()`，也能用 `canonical_vectors(action_dim=10)`，但 `adapt_experience("phase0c_cnn", ...)` 会拒绝；A 不消费 action，因此仍可适配。

---

## 4. 统一评估入口、配置与版本记录

### 4.1 评估入口：**已实现的只是“计划解析器”**

代码：`EvaluationRequest`、`get_evaluation_entry(baseline_id)`、`resolve_evaluation_plan(request)`、`evaluate_record(request, record=None)`（都在 `mdl/r1/registry.py`）。

**明确边界**：这些函数**不导入/不运行**任何模型或评估脚本、不生成数据、不算指标；返回的 plan 固定带 `"executed": false`、`"status": "resolved_not_executed"`。真正执行评估仍走既有入口脚本或 CLI。`evaluate_record` 只额外做：把 `ExperimentRecord` 的 baseline 与请求核对，并把 `experiment_id/model_version/config_hash/seed/result_paths` 附在 plan 里。自动跨基线重跑、统一结果表计算：**仅有设计，未实现**。

| baseline | 评估池（registry 级名称） | 指标名（registry 级名称） | 指向的既有入口（已存在） |
|---|---|---|---|
| A `handcrafted_opal` | `cal_stage1`, `test_stage1`, `cal_stage2`, `test_stage2`, `test_variation`（固定种子 9101–9105） | `color_acc`, `shape_acc`, `both_acc`, `ari_color`, `ari_shape`, `nmi_color`, `nmi_shape`, `stage1_seen_both_acc`, `unseen_combo_both_acc`, `new_values_both_acc`, `stage2_old_seen_both_acc` | `mdl.phase0d.eval`: `build_eval_pools`, `evaluate_stage1`, `evaluate_stage2`, `evaluate_variation`；`mdl.phase0d.experiments`: `run_incremental`, `run_local_vs_full`；CLI `python -m mdl.phase0d run-all --out-root runs\phase0d --seeds 101 202 303` |
| B `phase0c_cnn` | `base_val`, `base_test`, `interventions_val`, `interventions_test`, `g2_bg/noise/size/rotation/occlusion/novel_shape/novel_color`, `probe_suites(base_test + G2)` | `mse_all`, `mse_changed_region`, `change_iou`, `effector_mae_px`, `holding_acc`, `rollout_weighted_mse`, `counterfactual_cosine`, `color_acc`, `shape_acc`, `both_acc`, `unseen_combo_both_acc`, `identity_top1_same_object_acc`, `leave_one_color_out_shape_acc`, `leave_one_shape_out_color_acc` | `mdl.phase0c.evaluate`: `evaluate_model`, `transition_metrics`, `rollout_dataset`, `counterfactual_metrics`, `probe_suite`；`mdl.phase0c.cli`: `cmd_eval`；`tools/analyze_phase0c.py`（预注册判据核算）；CLI 见 §5/§6 |
| C `r1_experience_learner` | `probe_fit`, `base`, `position`, `size`, `rotation`, `background`, `noise`, `occlusion`, `novel_color`, `novel_shape`（`mdl/r1/probes.py`；种子 9301–9310） | `color_acc`, `shape_acc`, `both_acc`, `combo_centroid_acc`, `ood_auroc_known_vs_novel`, `embedding_effective_rank` | `mdl.r1.probes.build_probe_pools`；`mdl.r1.perception`: `representation_report`, `ridge_probe_fit`, `ridge_probe_predict`, `encode_frames`；**没有 registry 侧 runner CLI**（由主任务负责） |

说明：表中的池/指标是 registry 层的名称；既有评估 JSON 里的实际嵌套键名（例如 `unseen_combo.both_acc`、`probe` 条目下的 `color_acc`、`identity.*.top1_same_object_acc`）以各入口脚本和 `get_evaluation_entry` 的 `entry_points` / `notes` 为准。`get_evaluation_entry` 还返回 `availability`（指向的脚本路径当前是否存在）、`pool_seeds`、`runner_cli`、`executed_by_registry: false`。`EvaluationRequest` 支持 `pools`/`metrics` 子集选择，未知名称会抛 `RegistryError`。

### 4.2 实验记录、配置哈希与持久化（已实现）

- **`ExperimentRecord`**（frozen dataclass）字段：`experiment_id`, `baseline_id`（规范化为 canonical id）, `model_version`, `config`, `config_hash`, `seed`, `result_paths`, `command`, `notes`, `status`, `created_at`。
- **`config_hash`**：对 JSON 规范化后的 config 做 SHA-256（键排序、无多余空白、`allow_nan=False`；numpy 标量/数组归一化）。对字典插入顺序稳定；对值、键、类型改动敏感（如 `1` 与 `"1"` 不同）。构造与 `from_dict` 时都会重新计算/核对，**篡改 config 或 hash 会被拒绝**。
- **`record_experiment(baseline_id, *, config, seed, experiment_id=None, model_version=None, result_paths=(), command=None, notes="", status=None, created_at="")`**：从 baseline 填默认 `model_version`，生成确定性默认 `experiment_id = f"{baseline}-seed{seed}-{config_hash[:10]}"`；`config` 取 JSON 规范化快照（调用方之后修改原 dict 不影响记录）。
- **`ExperimentRegistry` / `save_registry_json(path, experiments=None)` / `load_registry_json(path)`**：写入 `format = mdl-phase0d-r1-registry-v0.1`、A/B/C 摘要 `baselines`、`experiments` 列表；拒绝重复 `experiment_id`；往返后相等；接受 `ExperimentRegistry` / 单条 record / mapping 列表 / `None`（空实验列表）。不使用数据库。
- **版本指纹**：`describe_baseline()` 每次现读磁盘，返回 `live_evidence`（证据文件字节数与 SHA-256）与 `live`（Phase 0C checkpoint sha256、train_config、model_config、summary；C 当前 `mdl/r1/*.py` 列表与缺失入口模块检查）。
- **状态说明**：`ExperimentRecord` 工具已实现并测试；**没有**自动为历史 0C/0D 运行批量生成记录文件（本任务只被授权写 5 个文件，不新增额外 registry JSON）。`BASELINES` 是静态登记 + 实时指纹；主任务/后续实验可调用 `record_experiment` 写自己的记录文件。

---

## 5. CPU / GPU 资源测量结果（本次实测）

**数据源**：[`runs/r1/resource_benchmark.json`](../../runs/r1/resource_benchmark.json)（183,634 B，`generated_at_utc=2026-12-20T13:41:21Z`）。所有数字由 `.venv\Scripts\python.exe` 实际运行产生；`errors` 四项全为 `null`（无 GPU 失败）。

**复现命令（在 MDL 目录下）**：

```bat
.venv\Scripts\python.exe tools\r1_resource_benchmark.py --repeats 30 --warmup 3 --batch-size 16 --threads 1
```

### 5.1 环境与测量口径

| 项 | 实测 |
|---|---|
| Python | 3.12.14（venv） |
| PyTorch / CUDA | `2.9.1+cu130`；`torch.version.cuda = 13.0`；cuDNN 91200 |
| CUDA available | `True`；设备数 1 |
| GPU | **NVIDIA GeForce RTX 5060**；总显存 **8,150.562 MiB**（8,546,484,224 B）；compute capability 12.0；30 SMs |
| CPU | Intel64 Family 6 Model 191 Stepping 2, GenuineIntel；**16** 逻辑核 |
| numpy / Pillow | 2.3.5 / 12.3.0 |
| `CUDA_VISIBLE_DEVICES` | 未设置（脚本不清空它；旧 CPU-only 脚本显式清空的做法未被沿用） |
| 计时 | CPU：`time.perf_counter_ns`，`torch.set_num_threads(1)`（与旧 CPU 微基准一致）；GPU：每次迭代 `torch.cuda.synchronize()` + `perf_counter_ns`，并另记录 CUDA Event（`start.record()` / `end.record()`）elapsed time。预热 3 次，计时 **30** 次。 |
| 输入 | `runs/phase0c/seed-20261220/data/base/visible/test/transitions.jsonl` 的前 16 条（首条 `episode_id=tst-e0000, step=0`）；CPU/CUDA 用同一批张量；仅用于计时，不用于任何结果指标。 |
| 内存 | Windows `GetProcessMemoryInfo`（`mdl.phase0d.bench.process_memory_bytes`）：整个 Python 进程的 WorkingSet / PeakWorkingSet；GPU 显存来自 PyTorch 显存统计与设备级 nvidia-smi。**不是模型独占内存**。 |
| 并发负载 | nvidia-smi 在 GPU 阶段开始前显示设备已用 **1,303 MiB**、空闲 6,594 MiB、利用率 1%（设备级，包含其它进程/桌面）；推理后模型/张量仍驻留时 1,708 MiB / 6,189 MiB、16%。**该值不是本进程归属**。 |

### 5.2 Phase 0C CNN：同一 checkpoint、同一输入下的 CPU vs GPU

模型规模/版本：参数量 **906,790**；state_dict **3,627,160 B**；checkpoint 文件 **3,638,784 B**；SHA-256 `32c13f6f7753401329435f6c2d564a8d7587d83ffc33de9d293ea2be6de7d9a1`。

| 指标（前向，batch=1，除注明外） | 实测 |
|---|---|
| **CPU**（1 线程，n=30，预热 3） | mean **22.529 ms**；median 19.120 ms；p95 38.681 ms；min 14.712 ms；max 38.917 ms；stdev 8.370 ms（30 次总 675.860 ms） |
| **CUDA**（同一条输入，n=30；同步墙钟） | mean **2.026 ms**；median 1.576 ms；p95 3.364 ms；min 1.506 ms；max 4.090 ms；stdev 0.784 ms（30 次总 60.772 ms） |
| CUDA Event elapsed（同 30 次） | mean **1.995 ms**；median 1.557 ms；p95 3.302 ms；min 1.487 ms；max 3.999 ms；stdev 0.766 ms |
| **CUDA batch=16 每示例耗时**（n=30） | mean **0.25775 ms/示例**；median 0.25714 ms；p95 0.31995 ms；min 0.21242 ms；max 0.33228 ms；stdev 0.03716 ms |
| CUDA batch=16 批次总耗时 | mean **4.124 ms**；median 4.114 ms；p95 5.119 ms；min 3.399 ms；max 5.317 ms；stdev 0.595 ms；吞吐 **3,879.71 示例/s**；CUDA Event 批次总均值 4.069 ms（每示例 0.2543 ms） |
| **峰值 GPU 显存**（PyTorch，本进程） | `max_memory_allocated` = **154.406 MiB**（161,906,176 B）；`max_memory_reserved` = **274.000 MiB**（287,309,824 B） |
| 推理前已分配/保留（模型+输入，reset 后） | allocated 4.637 MiB（4,862,464 B）；reserved 24.000 MiB（25,165,824 B） |
| **CPU 阶段进程峰值 RSS** | **521.598 MiB**（546,934,784 B）— CPU 阶段结束、任何 CUDA 初始化之前；模型加载前 working set 496.156 MiB / peak 496.852 MiB |
| 进程峰值 RSS（GPU 阶段后） | **1,069.992 MiB**（1,121,968,128 B）（working set 1,067.570 MiB）— 含 CUDA context/runtime |
| CPU↔CUDA 数值一致性（同条输入） | next_frame 最大绝对差 **0.00015253**；sensors 最大绝对差 **0.0001049**（float32，正常数值差异） |

**读法（只陈述事实，不夸大）**：

- 本轮同进程同输入下，CUDA 单条同步墙钟均值 **2.026 ms**，CPU 单条（1 线程）均值 **22.529 ms**：CPU 单条均值是 CUDA 单条的 **11.12 倍**（由 `22.52868 / 2.02573` 计算）；CUDA batch=16 的每示例均值 **0.258 ms** 又比 CUDA 单条均值小约 **7.86 倍**（`2.02573 / 0.25775`）；相对 CPU 单条均值则小约 **87.4 倍**（`22.52868 / 0.25775`）。这是固定输入上的延迟/吞吐对比，**不是**训练或端到端任务能力的比较。
- 峰值显存 `allocated` **154.406 MiB** / `reserved` **274.000 MiB** 是本进程 PyTorch 统计；`nvidia-smi` 设备级 used 在推理后为 1,708 MiB（含其它进程/桌面），两者不可混用。
- **CPU 时间**：`time.thread_time_ns()` 在 Windows 上粒度粗（约 15.6 ms），逐次采样没有意义（首轮尝试中位数=0，已废弃并改为整段聚合）；最终 JSON 只保留整段聚合 281.25 ms / 30 次 ≈ 9.375 ms/次（粗粒度，仅参考），CPU 延迟以 `perf_counter` 墙钟为准。
- **与上一轮 CPU-only 微基准对照**：旧 [`runs/phase0d/phase0c_cpu_bench.json`](../../runs/phase0d/phase0c_cpu_bench.json)（`CUDA_VISIBLE_DEVICES=''`、1 线程、n=20）CPU 单条 mean **20.063 ms**、median 18.264 ms、min 14.897、max 30.494；本轮 n=30 mean **22.529 ms**、median 19.120 ms。二者同量级；本轮 CPU 均值是旧轮均值的 **1.123 倍**（`22.52868 / 20.063`），差异可能来自系统负载/进程状态（不同轮次、n 不同），不能解释为模型变慢，也不构成受控对比。旧轮额外测过 1 次 batch=8 CPU 优化器步 536.4/428.9 ms（仅微基准），本轮**没有**重做训练步；旧轮进程峰值 783.9 MB 是在那次优化器步之后记录的，本轮 `cpu_peak_rss` 是 CUDA 之前的 CPU 阶段快照，口径不同，不可直接相减比较。

### 5.3 OPAL（CPU-only，numpy）：`staged_stream(seed=7)` 完整 1200 条

- 运行设备：**CPU**；实现 `mdl.phase0d.opal.OnlinePrototypeLearner`；配置 `color_tol=25.0, shape_tol=2.7, color_lr=shape_lr=0.05, replay_capacity=256, max_color_protos=max_shape_protos=32`；流为完整 staged 1200 条（600/150/300/150），**seed 7 仅作 R1 微基准流**（不是正式种子 101/202/303）；缺失特征 0；评估池为固定的 `mdl.phase0d.eval` 池，池构建 281.939 ms（与循环分开计）。
- 说明：`prototype_assignment` 的 `learner.assign(feat)` 是**诊断项**；`learner.learn()` 内部还会再次做归属匹配，其成本计入 `learning_update`。`generation` 是环境渲染成本，不是学习器成本；`evaluation` 只计 4 个检查点（600/750/1050/1200），不计入更新。

| 计时（n=1200 除注明外） | mean (ms/条) | total (ms) | median | p95 | min–max |
|---|---:|---:|---:|---:|---:|
| 生成 generation（环境侧） | 0.09844 | 118.131 | 0.0820 | 0.1515 | 0.0679–0.4055 |
| 感知 perception（`single_object_features`） | **0.57632** | 691.580 | 0.5376 | 1.0654 | 0.2560–1.8582 |
| 原型归属（诊断，单独 `assign`） | 0.02489 | 29.862 | 0.0177 | 0.0421 | 0.0072–0.2321 |
| **学习更新 learning update** | **0.03712** | **44.540** | 0.0259 | 0.0652 | 0.0216–0.2014 |
| 评估 evaluation（n=4 检查点） | 4.51325 /检查点 | 18.053 | 3.7289 | 8.2030 | 1.9173–8.6780 |

各检查点评估耗时：600 步 1.9466 ms；750 步 1.9173 ms；1050 步 8.678 ms；1200 步 5.5111 ms。学习循环墙钟 **903.803 ms**（含生成/感知/诊断归属/更新/4 次评估，不含池构建）。

**实际更新的参数/内部结构（`learner.stats()` 与派生值）**：

| 项 | 实测 |
|---|---|
| experiences / updates | 1200 / 1200（每条都调用一次 `learn`） |
| 最终颜色 / 形状原型数 | **3 / 3**；创建 3 / 3；更新 1197 / 1197 |
| composition cells / new combinations | **9 / 9** |
| 原型浮点 / 字节 | **201**（颜色 3×3=9，形状 3×64=192）/ **804 B** |
| 写入 | scalar writes **23,579**（≈19.649/条）；structure writes **2,409**（≈2.0075/条） |
| 最终状态字节 | **4,916,124 B**（含 256 条原始帧 replay 的 **4,915,200 B**）；replay entries **256** |
| 最终 state hash（含 replay） | `fb8e0a789ca299e87452c664f109b7e0ed55cc586eb50dd4d6879a6666ddc9be` |

**前 300 条前缀（同一次运行，不是另跑）**：generation 0.09266、perception 0.5432、prototype assignment 0.02415、learning update **0.03431 ms/条**；300 步 `stats`：2 颜色/2 形状原型、3 个 composition cells、structure writes 603、scalar writes 7,036、state_bytes 4,915,792 B、replay 256。这覆盖了任务书提到的“300 条短流”口径，同时正式做了完整 1200 条。

**合理性检查（微基准 seed 7，不作为新正式结果）**：4 个检查点 both 均为 1.0（stage1 n=120；stage2 n=180；variation n=120），最终 3/3 原型、9 个 cells。与旧 0D 正式结果同向，但旧正式结论仍以 seeds 101/202/303 的 `runs/phase0d/` 为准。

**内存（仅作参考）**：整进程 working set 从 OPAL 前 522.027 MiB 到后 528.762 MiB（peak 同值）。该进程此前已跑过 CPU 段 Phase 0C（torch/模型已加载），所以**不是 OPAL 独占内存**。

### 5.4 手工特征前端（CPU）：`single_object_features` 每帧耗时

| 项 | 实测 |
|---|---|
| 输入 | `staged_stream(seed=7)` 前 **100** 帧，渲染在计时之前完成（生成被排除）；预热 5 帧；缺失特征 0 |
| 每帧耗时（n=100） | mean **0.49141 ms**；median 0.45435 ms；p95 0.85138 ms；min 0.2702 ms；max 1.1888 ms；stdev 0.19364 ms；总 49.1411 ms |
| 说明 | 仅人手工无标签感知前端（中位 RGB + 8×8 轮廓 + 几何量），不是学习更新；与 OPAL 的 perception 计时为同一函数（OPAL 段 mean 0.57632 ms/条，含循环上下文差异） |
| 整进程 working set | 前 529.148 MiB → 后 529.266 MiB（已含 OPAL/CNN 残留，不是独立内存） |

### 5.5 历史 Phase 0C GPU 训练（**不是本次微基准**，单独列）

来源：`runs/phase0c/seed-20261220/models/{action,no_action}/train_summary.json`、`runs/phase0c_train_action.log`、`runs/phase0c/seed-20261220/data/.../transitions.jsonl` 行数；由 `tools/r1_resource_benchmark.py` 读取/推导，**R1 没有重跑训练**。

| 项 | action（主模型） | no_action（对照） |
|---|---:|---:|
| device / torch | cuda / 2.9.1+cu130（日志 GPU：NVIDIA GeForce RTX 5060） | cuda / 2.9.1+cu130 |
| params | 906,790 | 906,790 |
| epochs / batch / best_epoch | 16 / 64 / 16 | 16 / 64 / 16 |
| lr / weight_decay / seed | 1e-3 / 1e-4 / 0 | 同 |
| **训练耗时** | **156.44 s**（历史 GPU） | **160.39 s**（历史 GPU） |
| 数据 | base train 7,473 + interventions train 3,000 = **10,473**；val 2,118 | 同 |
| 示例呈现 / 优化器步（推导） | 10,473×16 = **167,568**；164 batch/epoch × 16 = **2,624** | 同 |

**对照边界**：156.44 s 是**历史正式训练**（16 epochs、10,473 transitions 的离线批量训练）在 CUDA 上的一次记录；本轮微基准只测已训练 checkpoint 的前向延迟/显存，**没有**训练 0C 或测训练步。OPAL 的 0.037 ms/条是 CPU 在线局部更新的微基准；两者的输入、训练/更新机制、经验消耗与任务口径不同，**不能把 156.44 s / 2,624 步与 OPAL 的每条更新时间直接比“快多少倍”**。

---

## 6. 测试与复现

### 6.1 测试文件覆盖（[`tests/test_r1_registry.py`](../../tests/test_r1_registry.py)）

- `ExperienceSchemaTests`：schema 8 字段与 oracle 策略；有效构造/`validate`/规范化向量；非法帧、动作、传感器、step 等拒绝（含 R1 扩展动作 id=9 通过统一校验、但被 Phase 0C 8 维 adapter 拒绝）；`from_visible_transition` 对带 `shape/color/shape_name/truth/labels/track_id` 等的 row 只产出 8 字段，oracle 值不出现在序列化结果；真实 Phase 0C visible 行往返；`from_dict`/`assert_learner_mapping` 拒绝 oracle/额外字段（`OracleLeakError`）；A/B 适配器真实输出形状与数值，C adapter 抛 `NotImplementedError`。
- `BaselineRegistryTests`：A/B/C 三条及必需字段；A/B/C 标志与旧结论（P1 pass、P2/P3 fail）；别名解析；`entry_modules`/`evidence`/checkpoint 路径实际存在；`describe_baseline('phase0c_cnn')` 的 live checkpoint 字节数/SHA-256 与磁盘一致、params=906790、state_dict=3,627,160 B、elapsed=156.44 s、epochs=16、batch=64 等；`registry_summary()` 与 `main()` 输出 JSON。
- `ExperimentRecordTests`：`config_hash` 对键顺序稳定、对值/键/类型改动敏感、numpy 归一化、NaN 拒绝；`record_experiment` 默认值与错误；JSON 保存/加载往返、单条/列表/`None` 形态、重复 id 拒绝、篡改 hash/config 拒绝、未知字段拒绝。
- `EvaluationPlanTests`：三个 baseline 的评估池/指标/入口路径/可用性；`EvaluationRequest` 池/指标子集解析与未知名称拒绝；`evaluate_record` 核对 baseline 并始终 `executed: false`，不返回也不计算任何指标数值。
- `BenchmarkToolHelperTests`：bundled Python 下工具模块可导入（torch 可选）；`summarize_ms` 统计；`collect_historical_training` 读取 156.44 s/160.39 s、10,473、2,118、167,568、2,624、GPU 名称；旧 CPU 微基准引用读取；若 `runs/r1/resource_benchmark.json` 存在，则核对顶层段与关键字段（params、state_dict/file bytes、n=30、VRAM、OPAL n=1200 等）。
- `TorchCheckpointTests`（`skipUnless(torch 可用)`）：`load_checkpoint(action model.pt)` 加载，params=906,790、state_dict=3,627,160 B、文件=3,638,784 B，`train_summary` 值核对，一次真实零帧 CPU 前向形状；工具在 torch 解释器下能看到 torch 并读取环境（GPU 可用时含 GPU 名称/总显存）。

### 6.2 实跑测试结果

- **bundled Python（无 torch）**：在 `MDL/` 下运行
  `C:\Users\Administrator\.dsh\dsh-runtimes\dsh-next-primary-runtime\dependencies\python\python.exe -m unittest tests.test_r1_registry -v`
  → **Ran 22 tests in 0.411s — OK (skipped=2)**。2 项 `TorchCheckpointTests` 因无 torch 自动 skip；其余 20 项通过。
- **.venv（torch 2.9.1+cu130，CUDA 可用）**：运行
  `.venv\Scripts\python.exe -m unittest tests.test_r1_registry -v`
  → **Ran 22 tests in 0.625s — OK**。22 项全部通过，包含真实加载 `action/model.pt`（params=906,790、state_dict=3,627,160 B）并做一次 CPU 前向，以及工具在 torch 环境中读取 GPU/环境。
- **全量回归（当前工作区 `unittest discover -s tests`，含 R1 主任务新增测试与旧 0A/0B/0C/0D 测试）**：bundled → **Ran 151 tests in 54.935s — OK (skipped=5)**；`.venv` → **Ran 151 tests in 64.650s — OK**（`test_phase0c_model.py` 出现一条既有 PyTorch UserWarning，不影响通过）。该数字是写作时的当前测试集；主任务后续新增/修改测试后总数可能变化，以各自运行结果为准。
- 说明：前两条结果严格对应 `tests/test_r1_registry.py`（R1 Task R1 的测试）；bundled 下 torch 部分被 skip 是预期行为。0C/0D 旧结论没有因全量测试通过而被重新解释为“更充分验证”。

### 6.3 复现命令

在 `MDL/` 目录下：

```bat
:: 资源基准（必须有 .venv 的 torch/CUDA；写 runs\r1\resource_benchmark.json）
.venv\Scripts\python.exe tools\r1_resource_benchmark.py --repeats 30 --warmup 3 --batch-size 16 --threads 1

:: registry 摘要 / 单个 baseline 详情（bundled 或 venv 均可）
<bundled_python> -m mdl.r1.registry
<bundled_python> -m mdl.r1.registry --id phase0c_cnn --no-live

:: 本任务测试（bundled：torch 测试自动 skip；venv：全部执行）
<bundled_python> -m unittest tests.test_r1_registry -v
.venv\Scripts\python.exe -m unittest tests.test_r1_registry -v

:: 既有 Phase 0D 正式基线（CPU；无 torch 依赖；历史结论，不是本任务重跑）
<bundled_python> -m mdl.phase0d run-all --out-root runs\phase0d --seeds 101 202 303
```

本机 bundled Python 路径：`C:\Users\Administrator\.dsh\dsh-runtimes\dsh-next-primary-runtime\dependencies\python\python.exe`；`.venv\Scripts\python.exe` 为带 torch 2.9.1+cu130 的虚拟环境。

---

## 7. 状态清单与未完成项

### 已实现 / 已实际运行 / 已测

- **已实现**：`mdl/r1/registry.py`（统一经验 schema/校验/oracle 白名单、A/B/C 注册表、live 版本指纹、`ExperimentRecord` + `config_hash` + JSON 持久化、评估 plan 解析、A/B numpy adapters）；`tools/r1_resource_benchmark.py`（CPU/CUDA CNN 计时与显存/RSS、OPAL CPU 计时/stats、手工特征逐帧计时、历史元数据读取）。
- **已实际运行**：资源基准一次完整运行（`errors` 全空；JSON 183,634 B）；OPAL seed 7 的 1200 条 CPU 微基准（含 300 条前缀统计）；A/B 的历史正式结果保留引用（未在 R1 重跑）；Phase 0C 正式训练为历史 GPU 记录（未重跑）。
- **已测**：见 §6.2 结果（bundled 与 venv 下的 `tests.test_r1_registry`）。

### 已有实验结果但尚未充分验证

- A（OPAL 局部更新 vs FullRefit）的干净对象特征流结果与成本优势：3 seeds，单机，阈值手调；0D-6 出现过分割/关联遗忘。
- B（Phase 0C 原始像素 CNN）：单训练种子、单架构；P1 通过但 P2/P3 未通过；形状表示失败。
- 本轮 CPU/GPU 资源数字：单机、单进程、单次运行；CPU 结果受同时运行负载影响（CPU mean 22.529 ms vs 旧轮 20.063 ms）；GPU 单条均值 2.026 ms（最小 1.506 / 最大 4.090 ms）；nvidia-smi 开始时已用 1,303 MiB 说明有其它进程/桌面的设备占用。**不是硬件基准，不应当作精确常数或外推到其它机器/训练全流程**。

### 仅有设计 / 未实现

- **统一评估入口的自动执行**：未实现。`evaluate_record` / `get_evaluation_entry` / `resolve_evaluation_plan` 只解析池、指标与入口指针（`executed: false`），不调用模型、不算指标；实际评估仍运行各 baseline 的既有脚本/CLI。
- **跨基线统一结果表/自动对比**：未实现（也没有把不同输入口径的 0C 与 0D 分数放在同一胜负表）。
- **C 的 adapter、端到端评估 runner 与结果**：由 R1 主任务实现/R2 报告给出；registry 中 C 为 `integrated_by_r1_main` 登记，`adapt_experience` 对 C 抛 `NotImplementedError`，`documented_results=null`；`uses_gpu=null` 未擅自固定。
- **帧引用加载器**：未实现（registry 不打开图片文件）；`adapt_experience` 需传入 uint8 数组。
- **批量登记历史 0C/0D 运行的 registry JSON**：未创建（只提供 `record_experiment` / `save_registry_json` 工具；本任务只被授权写 5 个文件）；没有数据库。
- **OS 级隔离**：未实现；oracle 隔离是逻辑/字段级。

### 当前问题与边界提醒

1. **不能混比**：A 的 100% 是手工对象特征上的结果，B 的颜色/形状探针是原始像素 + 离线批量训练 + 线性探针口径；两者输入/任务不同，100% ≠ 比 28.48% “更会理解”。C 的结果在 R2 报告中，本 registry 不写。
2. **旧结论未改**：0C 的 P2/P3 失败与 0D 的阈值/过分割缺陷原样保留；0C 的预注册判定不是本轮可修改的。
3. **内存口径**：`cpu_peak_rss` 是 CPU 阶段结束时的整进程峰值工作集（521.598 MiB），之后 GPU 阶段整进程峰值升到 1,069.992 MiB（含 CUDA context）；`peak_vram_allocated`/`peak_vram_reserved` 只是本进程 PyTorch 统计（154.406 / 274.000 MiB）；`nvidia-smi` used 是设备级（推理后 1,708 MiB，含其它进程/桌面）。三者不是同一维度。
4. **计时波动**：CPU 墙钟波动大（min 14.712 / max 38.917 ms）；GPU 同步墙钟 min 1.506 / max 4.090 ms；CUDA Event 均值 1.995 ms 接近墙钟均值 2.026 ms；请按数量级与同一进程内对照阅读。Windows `thread_time_ns` 粒度粗，仅保留整段聚合值作参考。
5. **动作空间**：R1 交互环境有 10 个整数动作（`mdl/r1/env.py`），Phase 0C 只有 8 个；统一 schema 不写死动作维度，B adapter 按 8 维转换/拒绝；不要拿 R1 扩展动作 id 直接送进 0C `adapt_experience`。
6. **路径**：`docs/phase0c/` 不存在；Phase 0C 事实取 `docs/PHASE0C-TASKBOOK.md` / `docs/PHASE0C-REPORT.md`；C 的模块文件由主任务维护，本 registry 只引用当前实际存在的文件。

---

## 8. 主任务回填（2026-12-20，R2–R6 接入后）

本报告 §2.3 的 C 条目在子任务交付时为 `integrated_by_r1_main` 占位；主任务现在已实现并实测 C 的新感知/概念/记忆模块（入口仍为 C 的登记条目，registry JSON 未回填指标）：

- **C / R2**：`LEARNABLE-PERCEPTION.md` —— 686,557 参数原始像素自监督编码器（RTX 5060 / torch 2.9.1+cu130），`runs/r1/r2_perception_results.json`。结果**部分成功/核心失败**：颜色线性探针 93.75%，形状 18.12%（≈随机），OOD AUROC 0.477；背景自适应后新背景颜色 53.75→93.13%。不能把 C 描述为“已形成可迁移形状概念”。
- **R3**：`INTERACTIVE-ENVIRONMENT.md` —— 10 动作交互环境、50 项单测；R2 使用其 300 集×8 步连续经验流。
- **R4**：`CONCEPT-LEARNING.md` —— 在 C 的嵌入上概念形成**失败**（48/48 原型上限，base both 3.75–9.38%）；不是成功的新概念能力。
- **R5**：`SURPRISE-ACTIVE-LEARNING.md` —— 分离信号/决策仅在 OPAL 特征流做机制验证；主动探索沿用 0D-5 证据；未与 C 集成。
- **R6**：`EXPERIENCE-MEMORY.md` —— 经验/来源记忆、1700/1700 原始帧恢复；在旧 OPAL seed602 上证据合并使 96.25→100%（单案例机制验证）。

因此 R1 报告原“C 的结果见 R2 报告 / registry 不回填指标”的口径保持不变；但审查时应把结果表中的 C 一列替换为上述 R2 事实，且不要把 R2 的 100% 颜色/部分成功写成整体成功。CPU/GPU 资源可与本报告 §5 的 A/B 数据同表阅读，但因输入前端/训练方式不同，不能直接横向判胜。
