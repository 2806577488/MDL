# Q3-CALIBRATION.md — Q1-R2.1 Task Q3：认知不确定性与未知检测校准（仅 OPAL 人工特征）

日期：2026-12-20。状态总览：**已实现 / 已实际运行 / 已在独立验证-测试划分上验证（阈值 validation 冻结）/ 部分成功（含明确负面结果）**。

## 0. 边界声明（先读）

- 本报告全部结果都在 **Phase 0D OPAL 冻结的手工特征**上得出：3 维 median RGB 颜色 + 64 维 8×8 池化轮廓（`mdl/phase0d/features.py`）。**没有使用、没有连接、也没有在 R2 可学习表示（encoder / R4 概念嵌入）上验证**。R2 表示上的未知检测/校准仍是尚未实现。不能把这里任何数字写成“R2 新表示上的成功”。
- 数据集全部是 `mdl/phase0d/streams.py` 的**渲染经验流**（80×80 单对象帧，特征由冻结前端口径提取），标签只给评估器，学习器只看到特征/帧。
- 所有阈值只在 validation 上选择后冻结；**test 种子从未参与任何阈值/配置/温度选择**。种子全部是新种子，与 Phase 0D / R1 旧种子（101/202/303、401–403、601–603、801–803、160、7201、7101–7106、9101–9105 等）不重叠（单测 `test_tool_helpers_and_seed_disjointness` 检查）。
- 没有修改任何已有文件：新增且只新增 `mdl/q3/__init__.py`、`mdl/q3/uncertainty.py`、`mdl/q3/calibration.py`、`tools/q3_calibration.py`、`tests/test_q3_calibration.py`、`docs/q1_r2_1/Q3-CALIBRATION.md`、`runs/q3/*`。没有 git commit/push。
- 复现入口：`runs/q3/q3_calibration_results.json`（全部数字的机器可读来源）、`runs/q3/q3_calibration_run.log`（运行日志）、`runs/q3/uncertainty_stage1_seed3101.pkl`（训练后状态检查点）。

### 0.1 关键数字速览（全部为 OPAL 人工特征）

| 指标 | 结果（test，n=3 独立种子，均值±样本 std；另注者除外） |
|---|---|
| 未知检测 AUROC（primary `novelty_max`） | **0.9948**，pooled 1440 未知 vs 1440 已知，bootstrap 95% CI [0.99184, 0.99701]；逐种子 0.99485 ± 0.00217 |
| 冻结阈值（validation，目标 FPR 5%） | `novelty_max > 0.721595`；验证 FPR 0.05000、TPR 0.98056（720/720） |
| 已知→未知误判率（FPR，pooled） | **0.04167**（60/1440），CI [0.03125, 0.05208]；其中标准 known 0.00278±0.00481、slight 变体 0.08056±0.01735 |
| 未知→已知误判率（FNR，pooled） | **0.01806**（26/1440），CI [0.01111, 0.02500]；noise 0.96389 TPR / 26 个漏检；novel_color、novel_shape TPR 均 1.0 |
| 置信度 ECE（pooled，4320 个属性预测） | **校准前 0.16556** → **校准后 0.00005498**（T*=0.25，**命中网格下界**，见 §5 的重大限制）；MCE 0.42571 → 0.00005498；accuracy 始终 1.0 |
| 噪声事件被提升为稳定新原型的比例（test 流） | **0/261 = 0.0000**（3 种子：79/91/91 个 noise 事件，共 0 个噪声新原型）；对照 always-OPAL 为 29 个噪声颜色原型/种子，33.48%±2.79% 事件 |
| 真新概念发现（test 流） | novel_color 颜色原型 1/1/1、novel_shape 形状原型 1/1/1；最终 3 颜色 / 3 形状原型，final stage2 both 准确率 1.0±0.0（每 seed 180 个独立测试样本） |
| 主动探索平均动作数（900 trials/policy） | EIG-greedy **1.9144±0.0562**；marginal-entropy **1.9144±0.0562（完全相同）**；fixed 2.1311±0.0391；random 2.5122±0.0069 |
| 无效探索率（执行动作中事前 EIG≤1e-4 的比例） | EIG-greedy **0.0000**；fixed 0.2653±0.0043；random 0.3693±0.0136 |
| 信息增益为正 vs 不为正（动作级汇总，全部策略） | EIG>1e-4 的 6281 个动作：实际熵降 **0.7391±0.4468** nats，93.01% 有正熵降；EIG≤1e-4 的 1344 个动作：**3.12e-6±3.19e-5**，仅 1.86% 有正熵降 |
| 内存（test 流结束后，3 seeds） | 全状态 pickle **61,768±3,562 B**；其中 ledger 358±32 条 / 32,675±2,936 B，history 384 条 / 8,768±14 B，Welford mean+M2 3,216 B，pending 2±1 条 / 2,838±1,278 B；OPAL 原始数组仅 852 B |
| MDL toy 预序列描述长度（test 流） | novel_color 事件：颜色 NLL **81.33→13.96 nats**（降 67.38±0.38）；novel_shape 事件：形状 NLL 83.97→81.37（降 2.60±0.17） |

## 1. 实验协议（种子、样本量、验证/测试隔离）

所有种子均为本次新定义，代码常量见 `tools/q3_calibration.py` 顶部。

| 用途 | 种子 | 说明 / 样本量 |
|---|---|---|
| 基学习器训练（stage1，300 步） | 3101 | stage1 3 组合（red-circle、red-square、blue-circle）；always-accept；结果 2×2 原型；missing=0 |
| 属性标签映射池 | 3201 | stage1 2 色×2 形，20/组合 = 80 样本 |
| stage2 标签映射池（评估后处理） | 3203 | 3 色×3 形，10/组合 = 90 样本 |
| **validation** 检测池 | 3301, 3302 | 每 seed：known 180、slight 180、noise 180、novel_combo 90、novel_color 90、novel_shape 90（合计 810；负类 360、正类 360）；两 seeds 合并 n_neg=720、n_pos=720 |
| **validation** 调度流 | 3311, 3312 | 每 seed 1200 事件（`SchedulingStream`）；用于 27 组调度配置网格选择 |
| **test** 检测池 | 3401, 3402, 3403 | 每 seed：known 240、slight 240、noise 240、novel_combo 120、novel_color 120、novel_shape 120（合计 1080；负类 480、正类 480）；合并 n_neg=1440、n_pos=1440；三 seeds 全样本合计 3240 |
| **test** 调度流 | 3501, 3502, 3503 | 每 seed 1200 事件；冻结配置后一次评估 |
| 最终 stage2 测试池 | 3414 | 3 色×3 形，20/组合 = 180 样本 |
| 主动 EIG 训练（all-9 组合） | 3601 | 900 步；3 色 / 3 形原型 |
| 主动观测池 | 3701 | 3×3 组合，每组合 40 → 360 帧；颜色字母表 354 行、形状字母表 206 行 |
| **validation** 主动试次 | 3801, 3802 | 每 seed 300 trials；用于 4 组 ProbeConfig 选择（仅 eig_greedy） |
| **test** 主动试次 | 3901, 3902, 3903 | 每 seed 300 trials × 4 策略；每策略合计 900 trials |

- **检测标签定义**：负类（known）= `known` + `slight`（合法类内变化：radii {4,6,8,10,11}、颜色抖动 ±12、像素噪声 σ=4、抖动 ±8/背景 ±4）；正类（unknown）= `noise`（颜色抖动 ±45、σ=4 的一次性离群）+ `novel_color`（green）+ `novel_shape`（triangle）。`novel_combo`（blue-square，两个属性都已知、仅组合未出现）**不计入 primary unknown**，单独报告——属性距离检测器本来就不是为组合新颖性设计的，其“未检出”是预期限制而不是借口。
- **流事件权重**（`SchedulingStream`）：known .60、slight .12、noise .08、novel_combo .06、novel_color .07、novel_shape .07；seed 决定具体计划。三 test seeds 实际 counts 见 §6。
- **冻结规则（检测）**：在 validation 合并负类分数上取满足 `P(neg > t) ≤ 0.05` 的最小次序统计量 `t`，再原样用于所有 test seed。
- **冻结规则（调度）**：检测阈值 `known_threshold = t` 直接沿用；`confirm_count ∈ {2,3,4} × pending_match_tol ∈ {0.4,0.5,0.65} × confirm_window ∈ {20,30,45}` 共 27 组在 validation 流上评估；筛选 `all_novel_discovered`（每个 validation seed 在 novel_color 新建 ≥1 个颜色原型、novel_shape 新建 ≥1 个形状原型，且最终恰好 3 颜色/3 形状原型），再依次按 `noise_false_events_total` 升序、`mean_final_stage2_both_acc` 降序、`mean_pending_remaining` 升序、配置元组字典序确定性排序。27 组中 18 组通过筛选；选中 **confirm_count=2, pending_match_tol=0.5, confirm_window=20**（noise 误建 0 个、final both acc 1.0、平均剩余 pending 1.0；其余通过筛选的配置 pending 1.5–3.5）。
- **冻结规则（置信度校准）**：共享温度 T 在 validation 的 known+slight+noise 样本上按真实属性名 NLL 最小化选择（网格 [0.25, 4.0]，121 点 geomspace∪{1.0}）；test 不参与。
- **冻结规则（主动 EIG）**：`confidence_stop ∈ {0.95,0.99} × eig_stop ∈ {1e-3,1e-2}`，`max_steps=4`、`entropy_stop=1e-3`、`eig_zero_tol=1e-4` 固定；在 validation 试次（仅 eig_greedy）按成功率降序、平均动作数升序、confidence_stop 降序、eig_stop 升序选配置；选中 `confidence_stop=0.95, eig_stop=1e-3`（验证成功率 0.7783，平均动作 1.9067；c_stop=0.99 两组为 0.7717、2.0983）。
- **独立验证**：检测、ECE、调度、主动四块均使用完全独立的 validation / test 种子；test 只在配置冻结后运行一次（本次交付即该次）；bootstrap 仅用于报告 CI（B=1000，percentile 95%，固定 rng seed 12345+偏移），不参与选择。

## 2. 实现清单与状态

| 组件 | 文件 | 状态 | 实测证据 |
|---|---|---|---|
| 原型不确定性跟踪：Welford 均值/M2/方差、support、首次/最近更新步、有界更新历史、有界 provenance（raw index + source） | `mdl/q3/uncertainty.py` (`ProtoStats`, `UncertaintyOPAL`) | **已实现 / 已实际运行 / 已独立单测** | 与 numpy 精确 mean/var 对齐（rtol 1e-9）；历史 64 上限、provenance 8 上限；训练后 4 原型 |
| 原型置信度（启发式，非概率） | 同上 `prototype_confidence` | **已实现 / 已运行**；仅作原型级辅助量，**不用于 ECE** | `support_conf=n/(n+5)`，`stability=exp(-rms_dispersion/(0.5·tol))`，`confidence=两者乘积`；训练后颜色 0.657/0.643、形状 0.952/0.885（仅 2×2 原型、各 seed 固定） |
| pending 候选（高新颖度观测入 pending；同 pending 归一化距离 ≤ pending_match_tol 才累计；窗口内 count≥confirm_count 才提升） | 同上 `observe` | **已实现 / 已实际运行 / 单测覆盖** | test 流 0 个噪声原型；真新概念各 1 个；pending 结束残余 3/1/2 条 |
| 已知未知清单 ledger：possible_new_concept、unexplained_experience、unverified_hypothesis、rejected_anomaly、tentative_boundary（+confirmed_new_concept） | 同上 | **已实现 / 已实际运行**；`unverified_hypothesis` 在冻结 test 配置下 **0 条**（见 §6/§9） | 每 test 流 328/354/392 条；样例见 §6、JSON `ledger_examples` |
| 状态保存 / 断点恢复 / 语义 state_hash / fresh_runtime / clone | 同上 `save/load/from_state/state_hash/fresh_runtime` | **已实现 / 已实际运行 / 单测 + 运行脚本双验证** | `runs/q3/uncertainty_stage1_seed3101.pkl` 11,278 B；reload hash 相等、恢复后下一步决策相等、恢复后再观察状态 hash 相等（均 true） |
| 未知检测指标（AUROC、阈值、误判率）+ validation 冻结 | `mdl/q3/calibration.py` + `tools/q3_calibration.py` | **已实现 / 已实际运行 / 已独立验证（test）** | §4 |
| 距离 softmax 置信度 + validation 温度校准 + ECE/MCE + 等宽/等质量分箱 + bootstrap | 同上 | **已实现 / 已实际运行 / 已独立验证（test）**；**部分成功：温度命中网格下界，校准解退化** | §5 |
| 在线流式误转正统计 + always-OPAL 对照 | 同上 | **已实现 / 已实际运行 / 已独立验证（test）** | §6 |
| 统一信息价值 EIG 探针（3×3 假设，动作=探颜色/探形状，候选集已知） | 同上 `EIGProbeEnv`, `run_probe_trial`, `eig_contrast` | **已实现 / 已实际运行 / 已独立验证（test）**；**部分成功：EIG 与边际熵启发式完全打平，成功率仅 0.77** | §7 |
| 预测描述长度（预序列 NLL toy） | 工具 `mdl_nll_components` | **已实现 / 已实际运行（探索性 toy）**；不是完整 MDL 决策框架 | §8 |
| 通用信息价值调度（学习/探索/世界动作统一决策）、描述长度作为决策目标、pending→主动探测联动、R2 表示闭环、真实世界动作 | — | **尚未实现 / 仅设计讨论** | §9 |

被包装的 `OnlinePrototypeLearner` 未改一行：最近原型分配与中心仍是 inner 的 EMA 中心；wrapper 的 Welford mean 是独立的经验均值。训练后两者 L2 差：颜色 2.084 / 1.048，形状 0.0 / 0.172（单位同特征距离）。分配用 inner 中心，置信度/离散度用 Welford 统计，这点在解释数字时需要记住。

测试：`tests/test_q3_calibration.py` 共 **10 项**，覆盖 Welford 精确性、history/provenance 上限、pending 确认/拒绝/六类 ledger 生命周期、save/load/fresh_runtime 隔离、渲染特征集成（80 帧）、AUROC/阈值/Wilson/ECE 手算、softmax/bootstrap、EIG 与全联合熵定义数值一致性（1e-10）、策略与正/负 EIG 对照、工具 helper 与种子隔离。**实际运行：bundled Python，`Ran 10 tests in 0.499s — OK`。**

## 3. 概念不确定性：原型统计与置信度定义

每个原型（颜色/形状分开）保存：
- Welford 精确统计：`mean`、`m2`（float64）、`count`、`first_step`、`last_step`、`n_updates`；`variance=m2/count`，`rms_dispersion=sqrt(mean(variance))`。
- `history`：最近 64 条 `{step, raw_index, kind, count}`（kind ∈ create/known/composition/bootstrap/promoted/update_after_promotion；pending 确认创建的原型把整个 pending cluster 的观测并入 `count` 与 `m2`，`origin="pending_confirmed"`）。
- `provenance`：最近 8 条 `{step, raw_index, source}`（source 例如 `sched:3501`、`train:3101`）；不存原始帧（inner replay 为空），所以不占图像内存。
- 置信度（**启发式**，非贝叶斯后验）：`support_confidence = n/(n+5)`；`dispersion_stability = exp(-rms_dispersion/(0.5·tol))`；`confidence = 两者乘积`。训练后（2×2 原型）颜色：support 199/101、rms 4.935/4.910、confidence 0.657/0.643；形状：support 99/201、rms 0.0/0.1324、confidence 0.952/0.885。该量只用于原型级诊断，**ECE 用的是另一套距离 softmax（§5）**，两者不要混读。
- pending 候选自身也用在线 Welford 维护 `color_mean/m2`、`shape_mean/m2`、`cluster_count`、最近 16 条 provenance；提升时若 inner 新建原型，则新原型统计从整个 pending cluster 初始化（测试：3 次同异常 → 新原型 count=3、mean 精确等于三次观测均值）。

训练后（seed 3101，300 步，0 missing）状态：原型 2 颜色 / 2 形状；inner counts 颜色 [199,101]、形状 [99,201]；Welford support 与 inner counts 一致。训练期间的 ledger 有 4 条 `tentative_boundary`（新原型 support<8 时置 active，support 达到 8 后置 inactive）；结束时 `active_tentative_boundaries=0`。

## 4. 未知检测：AUROC、冻结阈值、已知/未知误判

**分数定义**（全部由基学习器在 stage1 训练后的状态计算；不更新）：
- `novelty_max`（**primary**）：`max(最近颜色原型距离 / 25, 最近形状原型距离 / 2.7)`（即 OPAL 原有的归一化新颖度）。
- `energy`：`log 2 − logaddexp(−0.5·r_c², −0.5·r_s²)`（最近原型归一化距离的 soft-min 能量，越大越 OOD）。
- `entropy_softmax`：`H(softmax(−0.5·r_c² over 颜色原型)) + H(softmax(−0.5·r_s² over 形状原型))`（T=1 距离 softmax 预测熵）。
- `nearest_dispersion`：最近颜色/形状原型的 `rms_dispersion/tol` 的最大值（认知离散度分数）。

**Validation（3301/3302 合并，n_neg=720、n_pos=720）**：AUROC `novelty_max` 0.99191，`energy` 0.99120，`entropy_softmax` 0.63851，`nearest_dispersion` 0.39583；子类 AUROC（novelty_max vs 负类）：noise 0.98382、novel_color 1.0、novel_shape 1.0、novel_combo 0.23810。**冻结阈值 t = 0.7215951863733521**（达到 validation FPR 0.05000：36/720；validation TPR 0.98056，706/720）。

**Test（3401/3402/3403；每 seed 480 负 / 480 正；pooled 1440/1440）**：

| 分数 | pooled AUROC | 逐 seed 均值±std |
|---|---:|---:|
| `novelty_max`（primary） | **0.99481** | 0.99485 ± 0.00217 |
| `energy` | 0.99403 | 0.99406 ± 0.00203 |
| `entropy_softmax` | 0.65621 | 0.65653 ± 0.01656 |
| `nearest_dispersion` | **0.39583（低于随机）** | 0.39583 ± 0.0 |

Pooled `novelty_max` AUROC bootstrap 95% CI **[0.99184, 0.99701]**。

**冻结阈值下的误判（test pooled，n_neg=1440，n_pos=1440）**：

| 量 | 数值 |
|---|---:|
| 未知→未知检出 TP / FN | 1414 / 26 |
| 已知被误报为未知 FP / TN | 60 / 1380 |
| TPR（1−FNR） | **0.98194**（逐 seed ±0.00434） |
| FNR（未知→已知漏检率） | **0.01806**，bootstrap 95% CI [0.01111, 0.02500] |
| FPR（已知→未知误报率） | **0.04167**，bootstrap 95% CI [0.03125, 0.05208]；逐 seed 0.04167±0.00833 |
| precision / accuracy | 0.95929 / 0.97014 |

逐 seed 明细：seed 3401 TPR .97708 / FPR .03333（fp 16, fn 11）；3402 .98542 / .05000（fp 24, fn 7）；3403 .98333 / .04167（fp 20, fn 8）。

**按子类（与 1440 个负类比较，同一冻结阈值）**：

| 子类 | n（3 seeds 合计） | AUROC（均值±std） | TPR（均值±std） | 说明 |
|---|---:|---:|---:|---|
| noise | 720 | 0.98969 ± 0.00435 | 0.96389 ± 0.00867 | **26 个噪声样本低于阈值被当作已知**（漏检）；其余进 pending 后被拒绝 |
| novel_color | 360 | 1.0 ± 0.0 | 1.0 ± 0.0 | green 全部被标为未知 |
| novel_shape | 360 | 1.0 ± 0.0 | 1.0 ± 0.0 | triangle 全部被标为未知 |
| novel_combo（不计入 primary） | 360 | **0.23131 ± 0.01608** | **0.0 ± 0.0** | 两个属性都已知、只是组合未出现；属性距离检测器不报未知，由 composition ledger 单独处理（§6） |

**负类内部拆分**：标准 `known` 的 FPR 为 **0.00278 ± 0.00481**（720 个中合计 2 个误报：seed 3401/3402 各 0、3403 2 个）；`slight` 变体的 FPR 为 **0.08056 ± 0.01735**（720 个中合计 58 个误报；逐 seed 16/24/18）。也就是说：把目标 5% FPR 摊在 known+slight 合并集上时，误报几乎全落在合法轻微变体上，标准已知样本几乎不误报。这是“已知/未知误判率”的分层结论，不能只报合并的 4.17%。

## 5. 置信度校准：ECE / MCE（以及为什么校准后数字要打折看）

**置信度定义（人为定义，不是 OPAL 自带概率）**：对每个样本的属性（颜色 3 维 / 形状 64 维），对全部该属性原型做距离 softmax  
`p(k|x) = softmax_k( −d_k² / (2·(T·tol)²) )`，颜色与形状共享一个温度缩放 T（T=1 为基准 softmax，`tol` 为 OPAL 的 color_tol=25 / shape_tol=2.7）。预测名 = 最近原型经 validation 池（seed 3201）冻结的映射：颜色 {0:red, 1:blue}、形状 {0:square, 1:circle}；`confidence = Σ_{映射到预测名} p(k)`，`correct = (预测名 == 真名)`。每个样本贡献颜色、形状两个预测；**主 ECE 在 known+slight+noise 测试池上对全部颜色+形状预测等权汇总**，10 个等宽箱 `[0,1]`，`ECE=Σ n_b/N·|acc_b−conf_b|`，`MCE=max_b|gap|`；另报 10 等质量（等频）分箱的 ECE 作稳健性检查。

**温度拟合（validation，1080 样本 / 2160 预测）**：T=1 时 NLL 0.20143 nats、ECE 0.16562、accuracy 1.0、平均置信度 0.8344（明显**欠自信**）；网格最小 NLL 在 **T*=0.25**（NLL 0.00013982、ECE 0.00013127）。**T*=0.25 恰好是预注册网格 [0.25, 4.0] 的下界**；额外计算的 validation NLL：T=0.10 为 3.19e-8，T=0.05 与 T=0.01 为 0.0（数值下溢）——NLL 随 T→0 单调下降。原因：validation 上所有预测 **accuracy=1.0（数据在基准带宽下完全可分）**，NLL 最小化把 T 推向 0；T 不是内点可识别参数。因此 **“校准后 ECE≈5.5e-5”只是网格下界解，不是被可靠识别的校准温度**；我们保留并突出校准前 ECE=0.1656（欠自信）与 T 的边界结论，不把它宣传成校准成功。

**Test（每 seed 720 样本 / 1440 属性预测；3 seeds pooled 2160 样本 / 4320 预测）**：

| 量 | 校准前（T=1） | 校准后（T*=0.25） |
|---|---:|---:|
| ECE（10 等宽，pooled） | **0.16556**，bootstrap 95% CI [0.16037, 0.17037] | **0.00005498**，CI [3.37e-5, 8.51e-5]（边界解） |
| MCE（pooled） | 0.42628 | 0.00005498 |
| ECE（10 等质量，pooled） | 0.16556 | 0.00005498 |
| 逐 seed ECE（10 等宽） | 0.16566 / 0.16559 / 0.16543（均值 0.16556±0.00012） | 3.956e-5 / 7.234e-5 / 5.302e-5（均值 5.498e-5±1.647e-5） |
| 逐 seed MCE | 0.42172 / 0.42857 / 0.42685（0.42571±0.00356） | 与 ECE 相同（校准后只有 1 个非空箱） |
| accuracy | 1.0000 | 1.0000 |
| NLL（pooled） | 0.20132 | 0.00005536 |
| 平均置信度 | 0.83444 | 0.999945 |

**校准前 pooled 分箱（10 等宽，只列非空箱）**：`[0.5,0.6)` n=12、平均置信度 0.5737、acc 1.0、gap 0.4263；`[0.6,0.7)` n=2110、0.6686、1.0、gap 0.3314；`[0.7,0.8)` n=38、0.7118、1.0、gap 0.2882；`[0.9,1.0]` n=2160、≈1.0、1.0、gap≈5.8e-12。**校准后**：全部 4320 个预测落在 `[0.9,1.0]` 一个箱，平均置信度 0.999945、acc 1.0、gap 5.498e-5。这说明 T=1 的不足来自形状原型 softmax 的带宽过大（欠自信），而校准只是把所有预测推到接近 1。

**校准后子类（逐 seed 范围）**：known acc 1.0、ECE 2e-5–8e-5、平均置信度 0.99992–0.99996；slight acc 1.0、ECE 1e-5–3e-5、0.99997–0.99999；noise acc 1.0、ECE 6e-5–1.1e-4、0.99989–0.99994。三子类在测试池上的最近原型属性名预测全部正确（acc=1.0），所以 ECE 的改善完全由“把置信度从 0.83 抬到 1”驱动。**结论：在这组容易的已知词汇池上，T=1 距离 softmax 欠自信且 ECE 0.166；validation 上按 NLL 选择温度会退化到网格下界，校准后 ECE≈5.5e-5 只能作为边界情形的参考，不能当作“校准良好”的一般证据。**

## 6. 在线调度流：pending/确认、未知→误转正率、最终概念与清单

**冻结配置**（validation 27 组网格，18 组通过 `all_novel_discovered` 筛选；选中）：`known_threshold=0.721595`（§4 验证阈值）、`confirm_count=2`、`pending_match_tol=0.5`、`confirm_window=20`；其余为固定设计常量：`boundary_min_support=8`、`boundary_dispersion_frac=0.5`、`confidence_support_k=5`、`stability_scale_frac=0.5`、`history_limit=64`、`provenance_limit=8`、`pending_provenance_limit=16`、`pending_limit=256`、`ledger_limit=4096`。规则与全部 27 行在 JSON `stream_scheduler.validation_grid`。

**Test 流（3501/3502/3503）事件构成**（每流 1200）：

| seed | known | slight | noise | novel_combo | novel_color | novel_shape |
|---|---:|---:|---:|---:|---:|---:|
| 3501 | 740 | 131 | 79 | 73 | 95 | 82 |
| 3502 | 703 | 135 | 91 | 87 | 83 | 101 |
| 3503 | 749 | 131 | 91 | 64 | 95 | 70 |

**误转正（核心误差指标）**：noise 事件中被提升/直接新建任何原型的事件数：assert **0 / 79、0 / 91、0 / 91 → false-promotion rate 0.0000±0.0000**；噪声事件新建颜色原型 0、形状原型 0。noise 事件决策：seed 3501 `pending_new 76 / known 3`；3502 `pending_new 88 / known 3`；3503 `pending_new 90 / known 1`（即 7 个噪声事件因分数低于阈值被当 known 接受；没有伪原型产生）。**对照 always-OPAL（同一流、同一特征、每个事件都 `inner.learn`）**：每流在噪声事件上新建 **29 个颜色原型**、0 个形状原型，噪声事件误建率 0.3671 / 0.3187 / 0.3187 → **0.33482±0.02795**；最终颜色原型 32 个、形状 3 个，但 final stage2 both 准确率仍 1.0——准确率掩盖了模型污染（与 Phase 0D 结论一致）。

**真新概念（发现/确认）**：novel_color 新建颜色原型 **1/1/1**，novel_shape 新建形状原型 **1/1/1**；每流最终 **3 颜色 / 3 形状原型**、无额外伪原型；final stage2 both 准确率 **1.0 / 1.0 / 1.0**（n=180 独立池，映射来自 seed 3203 的 90 样本池：颜色 {0:red,1:blue,2:green}，形状 {0:square,1:circle,2:triangle}）。首次提升发生在子类事件内的第 0 索引：novel_color 11 / 7 / 14，novel_shape 2 / 7 / 3——**发现延迟**：此前 11/7/14 个 novel_color 事件与 2/7/3 个 novel_shape 事件被当作 pending 等待确认。novel_color 事件中 `pending_new+promoted` 占 12.6% / 9.6% / 16.8%（确认后其余同子类事件被接受为 known）；novel_shape 为 3.7% / 7.9% / 5.7%。

**known / slight 的误判（进入 pending 比例）**：known 的 `pending_new` 事件 5 / 6 / 6 个（占比 0.00676 / 0.00853 / 0.00801，均值 **0.00777±0.00091**）；slight 为 15 / 9 / 16 个（0.11450 / 0.06667 / 0.12214，均值 **0.10110±0.03007**）。这些 pending 候选绝大多数在窗口内未获相似重复而到期，转为 `rejected_anomaly`；少数（流结束时仍有 3 / 1 / 2 个 pending）保留为未解决记录而非丢弃。novel_combo：每个流恰好 1 次 `composition` 更新（记录 blue-square 组合）+ 其余事件走 known（72 / 86 / 63 个，相应 n=73 / 87 / 64），**0 个 pending**，不消耗属性新概念确认。

**组件计数（每 test 流）**：

| 计数器 | 3501 | 3502 | 3503 |
|---|---:|---:|---:|
| accepted_known | 1086 | 1078 | 1065 |
| accepted_composition | 3 | 3 | 3 |
| high_novelty | 111 | 119 | 132 |
| pending_created | 109 | 117 | 130 |
| pending_matched | 2 | 2 | 2 |
| pending_expired | 104 | 114 | 126 |
| pending_dropped | 0 | 0 | 0 |
| promotions | 2 | 2 | 2 |
| pending_remaining（结束） | 3 | 1 | 2 |

**已知未知清单（ledger）每 test 流条数**：

| kind | 3501 | 3502 | 3503 | 均值±std | 说明 |
|---|---:|---:|---:|---:|---|
| possible_new_concept | 109 | 117 | 130 | 118.67±10.50 | 高新颖度观测首次形成 pending 候选 |
| unexplained_experience | 111 | 119 | 132 | 120.67±10.69 | 每条未被接受的高新颖度观测（含 pending 重复）；链接 pending_id、novelty、ratios |
| unverified_hypothesis | 0 | 0 | 0 | 0 | “重复到第 2 次、但未达确认数”的假设；**冻结 test 配置 confirm_count=2，第二次即确认，故不产生**；单测在 confirm_count=3 下直接断言其生成，validation 网格中 confirm_count=3/4 的配置也走同一分支（该分支的 ledger 计数未单独导出） |
| rejected_anomaly | 104 | 114 | 126 | 114.67±11.02 | pending 超过 confirm_window 未确认 → 到期拒绝（reason=`expired_unconfirmed`），保留特征摘要与计数 |
| tentative_boundary | 2 | 2 | 2 | 2.0±0.0 | 新提升原型（support=2<8）标记为待确认边界，后续同概念观测使 support 达 8 后自动解除（结束 active=0） |
| confirmed_new_concept | 2 | 2 | 2 | 2.0±0.0 | 一次 novel_shape、一次 novel_color；support=2、分别 `created_shape=True/created_color=True` |
| **ledger 总条数** | **328** | **354** | **392** | **358.0±32.19** | 结束时 active pending = 3/1/2；active tentative boundary = 0 |

样例（seed 3502，来自 JSON `ledger_examples`）：`possible_new_concept` status=rejected、pending_id=0、step=0、novelty=2.4777、cluster_count=1、confirm_count=2、confirm_window=20；`rejected_anomaly` pending_id=0、reason=expired_unconfirmed、step=21、cluster_count=1；`tentative_boundary` proto=`shape:2`、step=124、support=2、rms_dispersion=0.0610、tol=2.7、status=inactive；`confirmed_new_concept` pending_id=23、step=124、support=2、created_shape=True。完整逐条事件在运行时内部状态（checkpoint 仅 stage1 训练后）与 JSON 的 examples/counters 中；运行脚本只导出每类 ≤3 条样例以避免 JSON 膨胀。

**失败/限制（保留）**：①7 个噪声事件（3+3+1）落在阈值以下被当 known 接受（未污染原型，但检测漏检）；②known/slight 分别有 0.78%/10.11% 的事件误入 pending（多数随后被拒绝，但占用 pending 与 ledger 内存）；③发现真新概念前有 2–14 个同子类事件处于 pending，未立即确认；④“unverified_hypothesis” 在 confirm_count=2 的冻结配置下不会出现——清单支持这一类别并在单测/其它配置下实际产生，但 test 运行的计数为 0，不能说“test 流中观察到了该类别”；⑤所有阈值是验证集选出的单点配置，对事件权重/base rate 敏感；换混合比例未测试。

## 7. 主动探索：EIG 属性探针（仅抽象传感器、推理期不更新原型）

**环境**：3×3 原型（训练 seed 3601，900 步；3 颜色/3 形状）；独立观测池 seed 3701（360 帧，40/组合）按最近的已学原型分组；颜色字母表 354 行、形状字母表 206 行。每个原型 h 的观测似然是定义在有限字母表 V 上的归一化高斯核 `P(x|h)=k(x,μ_h)/Σ_{x'∈V}k(x',μ_h)`，`k=exp(-‖x-μ‖²/(2·bw²))`，`bw=0.5·tol`（颜色 12.5、形状 1.35；固定设计，未重调）。**动作空间 = {probe_color, probe_shape}**（查看对象的颜色/形状特征；抽象传感器，不是世界动作）；每 trial 候选假设集由实验者给出：`color_only`（3 色×1 形状，只有颜色未知）、`shape_only`（1 色×3 形状）、`both`（3×3）；先验为候选上的均匀分布；隐藏对象从观测池采样。**试次内 learning_updates=0，原型冻结**；每策略每 seed 300 trials（按 i%3 均衡），3 test seeds 共 900 trials/策略。

**EIG 定义（实际计算，不是设计口号）**：`EIG(a) = H(b_t) − E_{x~P(x|a)}[H(b_{t+1}|a,x)]`，对二元动作分别精确枚举有限字母表上的所有观测 x（无采样近似）；属性似然只依赖被探测的属性，故条件熵的另一属性项严格抵消，实现用 `EIG(a)=H(p_a)−Σ_x P(x)H(p_a(·|x))`。单测用完整 3×3 联合后验的 `H(P)−Σ_x P(x)H(P(·|x))` 暴力核对，误差 <1e-10。停止规则：置信度 `max P ≥ confidence_stop`；`eig_greedy` 另在 `max(EIG_c,EIG_s) ≤ eig_stop` 时停；marginal-entropy 基线选边际熵大的属性（与旧 0D-5 同型启发式，`entropy_stop=1e-3`）；random 每步均匀选属性；fixed 按 color→shape 循环；后三者 max_steps=4。**没有用测试调阈值**：配置由 validation seeds 3801/3802 在 4 组网格（c_stop∈{0.95,0.99}×eig_stop∈{1e-3,1e-2}）中按成功率降序、动作数升序选出 `confidence_stop=0.95, eig_stop=1e-3`；validation 上成功率 0.7783、平均动作 1.9067（c_stop=0.99 时 0.7717、2.0983）。

**Test 结果（3 seeds×300 trials = 900 trials/策略；均值±std 为逐 seed 统计；CI 为 pooled trials 的 bootstrap 95%）**：

| 策略 | 平均动作数 | 成功率（正确且 conf≥0.95） | 准确率 | 无效探索率（EIG≤1e-4） | 低价值动作率（EIG≤1e-3） | 未解决且无进展率 | 命中步数上限的未解决率 | 平均最终置信度 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **eig_greedy** | **1.9144±0.0562**，CI [1.8300, 1.9944] | **0.7733±0.0203**，CI [0.7467, 0.8000] | 0.9633±0.0100 | **0.0000** | **0.0000** | 0.0000 | 0.2267±0.0203 | 0.9360±0.0064 |
| marginal_entropy | **1.9144±0.0562**（与 eig 完全相同） | 0.7733±0.0203 | 0.9633±0.0100 | 0.0000 | 0.0000 | 0.0000 | 0.2267±0.0203 | 0.9360±0.0064 |
| fixed | 2.1311±0.0391，CI [2.0566, 2.2089] | 0.7678±0.0195，CI [0.7400, 0.7945] | 0.9522±0.0168 | 0.2653±0.0043 | 0.2653±0.0043 | 0.0000 | 0.2322±0.0195 | 0.9189±0.0062 |
| random | 2.5122±0.0069，CI [2.4356, 2.5923] | 0.7144±0.0069，CI [0.6844, 0.7433] | 0.8956±0.0150 | 0.3693±0.0136 | 0.3750±0.0139 | 0.0356±0.0102 | 0.2856±0.0069 | 0.8768±0.0101 |

按条件的平均动作数（eig_greedy / fixed / random）：color_only **1.0** / 1.0 / 1.8367±0.0569；shape_only **2.0567±0.1443** / 2.7067±0.0924 / 2.5633±0.0577；both **2.6867±0.0306** / 2.6867±0.0306 / 3.1367±0.0643。eig_greedy 的停止原因（3 seeds 合计）：confidence 692 次（76.9%）、max_steps 208 次（23.1%）；逐 seed 成功率 0.76 / 0.7633 / 0.7967，平均动作 1.9533 / 1.94 / 1.85。

**“信息增益为正 vs 不为正”对照**（动作级；正的判据是事前 EIG>1e-4；全部策略的动作日志合并）：

| 组 | 动作数 | 平均实际熵降（nats） | 实际熵降>1e-9 的比例 | 平均事前 EIG |
|---|---:|---:|---:|---:|
| EIG>1e-4（正） | 6281 | **0.7391 ± 0.4468** | **0.9301** | 0.6803 |
| EIG≤1e-4（非正） | 1344 | **3.12e-6 ± 3.19e-5** | **0.0186** | 1.15e-7 |

分策略：eig_greedy 的 1723 个动作全为正（0 个非正），实际熵降 0.6876±0.4668、90.6% 有正熵降；random 正组 1426（0.7758）、非正组 835（5.02e-6，仅 2.99% 有正熵降）；fixed 正组 1409（0.8278）、非正组 509（1.74e-18，0% 有正熵降）；marginal_entropy 与 eig_greedy 完全一致。**结论：事前 EIG 是否为正与实际是否获得熵降高度一致；EIG-greedy 相比 random 节省 23.8% 动作（1.9144 vs 2.5122）、相比 fixed 节省 10.2%（1.9144 vs 2.1311），并把无效动作率从 0.369/0.265 降到 0。但相对更便宜的边际熵启发式没有任何优势（所有指标逐位相同），所以在本环境不能声称“完整 EIG 优于简单熵启发式”。**

**部分成功/负面结果（必须一起读）**：
- 成功率仅 **0.7733**（准确率 0.9633）。约 23% 的试次用满 4 步仍未达 `confidence_stop=0.95`，其中绝大多数预测其实是正确的（未解决试次的平均最终置信度约 0.71–0.73，来自形状模型）；原因是有限字母表归一化核似然对 circle/triangle 的形状观测分布较宽（`bw=1.35`，池内 `dist/bw` 中位数 0.53/0.72），EIG 每步只有约 0.08 nats、后验置信度停在 0.5–0.9。把成功定义成 `correct only` 会得到 0.9633，但协议的成功判据是“正确且置信度≥0.95”。这与旧 Phase 0D active.py 的 1.8256 动作 / 100% 成功不可直接比较：旧实现用 `softmax(-−0.5d²/bw²)` 的判别式似然（没有按字母表归一化密度），且训练/观测/试次种子与 max_steps=6 都不同。这里没有复现旧数字，也没有宣称改进。
- eig_greedy 与 marginal_entropy 的逐项指标（逐种子与 pooled）完全相同；没有任何证据表明在这个 3×3、两动作、已知候选集的任务中 EIG 比边际熵多带来收益。
- 候选集由实验者给定；不是开放世界主动探索；没有把 pending/未知送入主动探测（联动未实现）；主动试次内不学习。

## 8. 信息价值 / 预测描述长度（MDL toy，探索性）

**定义**：预序列 NLL（nats）——在每次学习前，用当前 OPAL 中心（权重 = inner counts）的等方差不降高斯混合编码当前观测，带宽固定 0.5·tol；越高表示编码该观测所需比特越多。它是 toy 诊断，不是跨模型类的完整 MDL 比较，也没有被用作决策目标。

- 训练流（seed 3101，300 步，299 条可计算记录）：早窗 `i<50`（n=49）颜色 NLL **14.804±24.018**、形状 **78.892±0.310**；晚窗 `i≥250`（n=50）颜色 **11.228±0.397**、形状 **78.767±0.200**。颜色平均下降 3.58 nats，形状仅下降 0.125 nats（64 维形状混合编码几乎不改善；早窗颜色方差大是因为前几步只有 1 个原型）。
- 测试流上的新概念下降（预序列、事件前计算；逐 seed 再均值±std，n=3）：novel_color 事件第一次提升之前颜色 NLL **81.332±0.382** nats（每流 11/7/14 条），提升之后 **13.955±0.013**（83/75/80 条）→ 下降 **67.377±0.379** nats；novel_shape 事件之前形状 NLL **83.970±0.207**（2/7/3 条）→ 之后 **81.373±0.089**（79/93/66 条）→ 下降 **2.597±0.174** nats。经验让新概念特征的预测编码明显变短（颜色巨大下降；形状只小幅下降，与形状混合 coder 带宽/维度的保守性一致）。

## 9. 信息价值框架：哪些已统一/实做，哪些只是设计

- **已实做并有数字**：(a) 惊奇度 = 归一化最近原型距离 `novelty_max`（及能量/熵/离散度对照）；(b) 待确认区 = pending 候选（Welford 聚类 + 确认计数/窗口 + 到期拒绝），对应“未验证假设/可能新概念/被拒绝异常”；(c) 主动探测 = 精确 EIG 贪心（有限假设集、有限字母表、两种属性传感器）；(d) 原型不确定性 = Welford 方差/支持度/离散度稳定度/有界历史与 provenance；(e) 预测描述长度 = 预序列 NLL toy 前后对比。这些量在同一实验框架与同一套种子协议下被测量，但**没有被合成一个统一的数值目标函数**。
- **仅设计 / 尚未实现**：把惊奇度、pending 确认、主动探测、描述长度统一为单一信息价值调度器并在线选择“学习/等待/探测/忽略”；以期望描述长度下降作为学习门控；pending→主动探测→确认/修正概念的闭环（本次 pending 只等待自然重复，不会主动选动作）；通用最优 EIG/长程规划（当前 greedy、单步、2 个动作）；世界动作（move/grasp/grow 等）上的 EIG；R2 可学习表示上的任何未知检测/校准/EIG；多对象/遮挡/连续特征上的验证。
- 因此本报告的定位是：**OPAL 人工特征上的机制级、单步、小规模校准与 EIG 验证**，不是通用认知不确定性系统。

## 10. 内存占用（真实测量）

`memory_report()` 实测（`len(pickle.dumps(...))` 字节数；平均为 3 test seeds 均值±std）：

| 结构 | 训练后（2×2 原型，300 步） | test 流结束后（3×3 原型，+1200 事件） |
|---|---:|---:|
| 原型数（颜色/形状） | 2 / 2 | 3 / 3 |
| **全状态 pickle（total_pickle_bytes）** | **11,278 B**（= checkpoint 文件大小） | **61,768 ± 3,562 B** |
| tracked_total_bytes（分项之和） | 8,799 B | 48,805 ± 2,702 B |
| inner OPAL 数组（means+counts+composition 等） | 568 B（inner state 592 B） | 852 ± 0 B |
| Welford mean 字节 / M2 字节 | 1,072 / 1,072 B | 合计 3,216 ± 0 B |
| 更新历史 history | 256 条 / 5,360 B | 384 条（6 原型×64 上限）/ 8,768 ± 14 B |
| provenance | 32 条 / 850 B | 48 条 / 约 1,300 B（逐 seed 1,311/1,278/1,322 B） |
| ledger | 4 条 / 435 B | **358 ± 32 条 / 32,675 ± 2,936 B** |
| pending | 0 条 / 5 B | **2 ± 1 条 / 2,838 ± 1,278 B**（pending_provenance 1–3 条） |
| tentative_boundary 活表 | 0 条 / 5 B | 0 条 / 5 B（训练/流过中曾活跃 2–4 个） |
| replay 帧 | 0 条 | 0 条（wrapper 只存 raw index provenance，不存帧） |
| 对照：always-OPAL inner.state_bytes | — | 1,824 ± 8 B（仅数组，无方差/历史/ledger） |

解释：wrapper 的全状态 pickle（61.8 KB）约是自身 inner 数组（852 B）的 72×，也约是同流 always-OPAL 状态（1,824 B，32 个颜色原型但只存数组/计数）的 34×；主要开销是 ledger（约 67% 的 tracked 字节）与固定上限的 per-prototype history。内存**有界**：每个原型 history ≤64、provenance ≤8、pending 每条 provenance ≤16，pending 队列 ≤256，ledger 全局 ≤4096 条；结构上限是固定设计常量，不是 validation 选出的。ledger 与 pending 在 1200 步流中分别 328–392 与 1–3 条，没有逼近上限。

## 11. 状态分级（按任务书口径逐项）

| 任务要求 | 状态 | 证据 / 备注 |
|---|---|---|
| 原型不止中心：均值/方差/离散度、support、更新历史、置信度、经验来源 | **已实现 / 已实际运行 / 已独立单测** | Welford 与 numpy 对齐；history 64/provenance 8；启发式 confidence；见 §3、§10 |
| 已知未知清单（可能新概念、无法解释经验、未验证假设、被拒绝异常、待确认边界） | **已实现 / 已实际运行**；test 配置下 `unverified_hypothesis` 计数为 0 | 其他五类在 test 均有实际条数；六类生命周期均有单测；见 §6 |
| 统一信息价值：EIG 为主要决策依据 | **部分成功**（EIG 精确计算并选择动作、零无效动作；但与边际熵打平，成功率 0.77，未统一数值框架） | §7、§9 |
| 惊奇度、待确认区、主动探测统一到信息价值 | **部分实现**（分别实做并在同一协议下测量；统一决策未实现） | §9 |
| 经验带来预测描述长度下降 | **已实现 toy / 已运行**（预序列 NLL：颜色大幅下降、形状小降；不是完整 MDL 目标） | §8 |
| 未知检测 AUROC | **已实现 / 已独立验证（test）** | primary 0.9948 CI [0.9918,0.9970]；其它分数 0.9940/0.6562/0.3958；§4 |
| 置信度 ECE、校准方法、分箱 | **部分成功**（ECE/MCE 已实际计算并报告分箱；温度缩放命中网格下界、validation 完全可分导致退化） | §5：ECE 0.16556→5.5e-5（边界解） |
| 已知/未知误判率 | **已实际运行 / 已独立验证** | FPR 4.17%（pooled），FNR 1.81%；分层 known 0.28%、slight 8.06%；§4 |
| 未知概念误转正率（novel/noise 被提升为稳定新原型） | **已实际运行 / 已独立验证** | noise 0/261 误转正；真 novel 颜色/形状 1/1/1 各 seed；always 对照 29 噪声颜色原型/seed；§6 |
| 主动探索平均动作数 | **已实际运行 / 已独立验证** | EIG 1.9144 vs fixed 2.1311 vs random 2.5122；§7 |
| 无效探索率 | **已实际运行 / 已独立验证** | 定义：执行动作事前 EIG≤1e-4 比例；EIG 0、fixed 0.2653、random 0.3693；另报未解决且总熵降≤0.01 的比例；§7 |
| 内存占用（原型/方差历史/pending 字节或结构数） | **已实际运行**（3 seeds 均值±std，分项字节；固定上限） | §10：全状态 61,768±3,562 B；ledger 32,675 B；history 8,768 B 等 |
| 信息增益为正 vs 不为正对照 | **已实际运行 / 已独立验证** | 正 0.7391 nats/动作（93%有降）vs 非正 3.12e-6（1.9%有降）；§7 |
| 独立验证集标定、最终测试冻结阈值、验证/测试种子分离 | **已实现 / 已实际运行** | 种子表 §1；检测/调度/ECE/EIG 四块均 validation-only 选择后冻结；test 仅评估一次 |
| 真实指标、样本量、CI、失败案例 | **已完成** | 本报告；JSON 中保留每 seed/每个 pooled CI 与全部配置网格 |
| 实际测试并运行通过 | **已完成** | 10 项单测全部通过，`Ran 10 tests in 0.499s — OK`；工具脚本实际运行 27.19 s 退出码 0 |
| **R2 新表示上的验证** | **尚未实现（明确未做）** | 全部结果仅 OPAL 人工特征；不得外推为 R2 结果 |
| 通用最优 EIG / 世界动作 / 开放式未知未知 / pending→主动探测闭环 | **尚未实现 / 仅设计** | §7、§9 |

## 12. 失败案例与负面结果清单

1. **ECE 校准温度命中网格下界**（T*=0.25）：validation accuracy 1.0（完全可分）→ NLL 随 T→0 单调下降（T=0.10 时 3.19e-8、0.05/0.01 为 0）；校准后 ECE≈5.5e-5 是边界解，不是可靠识别出的校准。校准前 ECE=0.1656 表示 T=1 距离 softmax 欠自信（平均置信度 0.834 vs 准确率 1.0）。在此容易池上“校准前后 ECE”不能外推到有错误预测的分布。
2. **nearest_dispersion 不是可用的 OOD 分数**：test pooled AUROC 0.39583（低于随机），val 0.39583；不同原型类内离散度相近（颜色 rms≈4.9–5.2，形状 0–0.13），无法区分未知。
3. **entropy_softmax 作为 OOD 分数也弱**：AUROC 0.65621（val 0.63851）；它更多反映类内模糊度而非“离所有原型都远”。
4. **novel_combo 完全不被属性新颖度检出**：AUROC 0.2313、TPR 0.0（360/360 判为 known）；它被 composition 机制正确处理（每流 1 次 `composition` 更新后接受），但“属性 OOD 检测器”不能声称发现 unseen combination。
5. **噪声漏检 26/720（3.6%）**：noise 颜色抖动 ±45 的尾部可落到阈值以下，被当 known 接受；不会创建伪原型（因为 accepted known 只 EMA 更新已有中心），但本应作为一次性异常拒绝的观测被接纳了。test 流内也分别有 3/3/1 个噪声事件走 known 分支。
6. **合并 FPR 4.17% 掩盖分层差异**：标准 known FPR 0.28%，合法 slight 变体 FPR 8.06%（> 目标 5%）；validation 阈值在 combined pool 上只保证整体 ≤5%。
7. **主动 EIG 成功率仅 0.7733**（accuracy 0.9633），23% 试次达 max_steps=4 仍未到 0.95 置信度；未解决试次大多预测正确但置信度 0.5–0.9（形状似然带宽过宽/模型失配）；未做 max_steps 网格或事后调参，以免测试泄漏。
8. **EIG 与边际熵启发式在所有 test 指标（以及验证选择）上完全打平**；不能声称“完整 EIG”优于旧式边际熵选择。相对 random/fixed 的动作数优势（−23.8% / −10.2%）主要来自“不选已确定属性/不为零信息动作付步数”的停止与选择规则。
9. **unverified_hypothesis 在冻结 test 配置下 0 条**（confirm_count=2）；它只在 confirm_count≥3 的 validation 配置和单测中产生。
10. **相对旧 Phase 0D 结果未复现也没有改进声明**：旧 active 1.8256 动作 / 100% 成功（900 trials）用了不同（判别式、非归一化）似然、旧种子与 max_steps=6；本次是归一化生成式似然、新种子、max_steps=4，结果 1.9144 动作 / 77.33% 成功。两者不可直接比较；本节只报告新协议下的真实结果。
11. **always 对照的最终准确率同样 100%**（尽管每流 29 个噪声颜色原型、32 个颜色原型）；准确率本身不能暴露模型污染——必须同时看原型数、误转正与 ledger。
12. 所有数字来自单机 CPU、单次正式运行（验证网格选择是确定性的；重复运行同种子应复现）；多权重/多事件混合比例/阈值敏感性曲线未做；Welford mean 与 inner EMA 中心不同（L2 差 0–2.08），分配用 EMA 中心、置信度用 Welford 统计，这一分裂是设计选择而非已知最优。

## 13. 复现命令与实际结果

在 `MDL/` 下、bundled Python（numpy 2.3.5、Python 3.12.14，无 torch）：

```bat
cd C:\Users\Administrator\Documents\deepseek-harness\default-workspace\MDL
set "PY=C:\Users\Administrator\.dsh\dsh-runtimes\dsh-next-primary-runtime\dependencies\python\python.exe"

:: 单元测试（10 项）
"%PY%" -m unittest tests.test_q3_calibration -v

:: 完整实验（validation 选择 -> 冻结 -> test；约 27 s；--bootstrap 1000 为默认）
"%PY%" tools\q3_calibration.py --out runs\q3\q3_calibration_results.json
```

**实际结果**（本次交付前最后运行）：
- `tests.test_q3_calibration`：`Ran 10 tests in 0.499s — OK`（exit 0）。
- `tools\q3_calibration.py --out runs\q3\q3_calibration_results.json`：exit 0，`runtime_seconds=27.190`，JSON 167,857 B，stdout 日志 3,831 B；`runs/q3/q3_calibration_run.log` 记录关键行：`detection: threshold=0.7216 val_auroc=0.9919 test pooled AUROC=0.9948 CI=[0.9918, 0.9970]`、`ECE: T*=0.250 test ECE before=0.1656 after=0.0001 (pooled)`、`stream selected {'known_threshold': 0.7215951863733521, 'confirm_count': 2, 'pending_match_tol': 0.5, 'confirm_window': 20}; test noise false-promotion rate=0.0000; final stage2 both acc=1.0000`、`active: config={...'confidence_stop': 0.95, 'eig_stop': 0.001...}; mean actions eig=1.9144 random=2.5122 fixed=2.1311 marginal=1.9144`。
- 检查点：`runs/q3/uncertainty_stage1_seed3101.pkl` 11,278 B；`reload_state_hash_equal=True`、`post_restore_next_decision_equal=True`、`post_restore_state_hash_equal=True`。

### 新增文件

- `mdl/q3/__init__.py`：包导出。
- `mdl/q3/uncertainty.py`：`UncertaintyConfig`、`ProtoStats`、`UncertaintyOPAL`（Welford、pending/确认、ledger、置信度、memory_report、save/load、语义 state_hash、fresh_runtime）。
- `mdl/q3/calibration.py`：`auroc`、`wilson_ci`、`bootstrap_ci`、`threshold_at_fpr`、`classification_metrics`、`ece_mce`、`softmax`、`EIGProbeEnv`、`ProbeConfig`、`run_probe_trial`、`summarize_probe_rows`、`eig_contrast`。
- `tools/q3_calibration.py`：全部四块实验 + MDL toy + JSON/日志/检查点。
- `tests/test_q3_calibration.py`：10 项单测。
- `docs/q1_r2_1/Q3-CALIBRATION.md`：本报告。
- `runs/q3/q3_calibration_results.json`、`runs/q3/q3_calibration_run.log`、`runs/q3/uncertainty_stage1_seed3101.pkl`。

**机器可读结果索引**（`runs/q3/q3_calibration_results.json`）：`protocol`（全部种子、样本量、规则）；`base_learner`（原型统计、persistence）；`detection.{validation,test.{per_seed,aggregate_across_seeds,pooled}}`；`ece.{validation,test}`（含分箱、温度、bootstrap CI、边界标志）；`stream_scheduler.{validation_grid,selected_config,test.{per_seed,aggregate,novel_nll_drop},always_control}`；`active_eig.{environment,validation_grid,test.{per_seed,aggregate_by_policy,eig_contrast_*},definitions}`；`mdl_toy`；`negative_results_and_limitations`；`runtime_seconds`。
