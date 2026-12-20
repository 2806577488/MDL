# MDL Q1-R2.1（V1.0）交付索引 — 有限交互预算下的在线自主表示学习

**日期**：2026-12-20。**公开仓库**：https://github.com/2806577488/MDL 。本阶段保留 Q1-R2.1 之前的全部代码/结果/报告；新增 `mdl/q1`、`mdl/q2`、`mdl/q3`、`tools/q1_*`/`q2_*`/`q3_*`、`tests/test_q1_stream.py`、`tests/test_q2_experience_prep.py`、`tests/test_q3_calibration.py`、本目录文档与结果。

## 结论先行（必须按失败报告）

**Q1 第一轮严格按预注册协议执行，结论是失败。** 在固定 **300 训练 episodes / 2400 真实动作 / 2700 观察 / 0 语义标签**预算下，三个自监督候选（S1 TCR、S2 JEPA-roll、S3 SilhouetteRecon）在独立验证集上形状 balanced accuracy 都≈随机（base 26.56–29.06%，background 20.62–24.07%）；按验证选择规则冻结 **S3_SIL**（微弱领先）后，正式 5 种子 Test 的在线 D 得到：

- base 形状 **31.00%**（95% CI 25.98–36.02）；background **23.75%**、size **23.50%**、position **29.00%**；chance 25%。
- D 的颜色 base 仅 **33.25%**，kNN shape 30.63%；形状 pair AUROC **0.5017**，k-means4 形状 ARI **−0.0073 / NMI 0.0125**（无聚类几何）。
- 跨条件组合检索四套件均值 **7.19%**（B raw 基线 11.25%，chance 6.25%）；形状相关 `roll` 功能读出未见环境均值 **25.75%**，逐维置换消融 **26.33%**（均≈随机）。
- C 离线同指标同样失败（base 形状 30.62%、颜色 35.63%）；D 在线略低于/不优于 C/B；在线验证曲线始终 20–28%，CKA 60→300 为 0.245–0.709（表示在变，但未朝形状/颜色可聚类方向变）。
- **G1–G5 五个预注册门槛全部 false；总体失败。** 不追加第四个候选、不在看 Test 后调参、不删失败结果、不把人工特征 A 的 100% 当作自主成功。
- 按执行书“三个候选都无效→停止本轮架构扩展，重新分析可辨识性、学习信号与表示几何”，本轮到此停止新增架构。详细失败分析/下一步建议见 [Q1-R2.1-REPORT.md](Q1-R2.1-REPORT.md) §6/§8。

**为什么值得继续但还不能宣称成功**：可辨识性审计显示形状在像素中确实可辨（监督 oracle-crop MLP/CNN 100%；全帧 raw 25%），且 Q1 新增 `roll` 使四形状产生互不相同的可见位移（circle 6 / diamond 4 / triangle 3 / square 2 px；train 中 631 次），但三个自监督候选都没有学出形状，也未学出可聚类颜色几何。**信息存在 ≠ 自监督目标会提取它**；这是下一阶段的核心问题。

## 六个交付物（状态按任务书口径）

| 任务 | 文件 | 状态 | 关键结论/证据 |
|---|---|---|---|
| 1 协议冻结 | [Q1-PROTOCOL.md](Q1-PROTOCOL.md) | 已实现（训练前写定） | 固定预算/种子划分、3 候选与超参、验证选择规则、readout/几何/功能评价、G1–G5；不追加 |
| 2 可辨识性审计 | [IDENTIFIABILITY-AUDIT.md](IDENTIFIABILITY-AUDIT.md) | 已实际运行 | 监督 crop 100%、全帧 raw 25–29%；旧动作离散 outcome 全形状相同；rotate 可见 diff 依形状；roll 四类位移 6/2/3/4 px |
| 3 统一 episode 经验流 | [EXPERIENCE-STREAM.md](EXPERIENCE-STREAM.md) | 已实现/已运行/已独立测试（9 项） | 300/2400/2700 train；100/800/900 val；120/960/1080 test；oracle 隔离、组合/背景/遮挡/光照/失败动作、roll/rotate 高频；`runs/q1/experience_stream_summary.json` |
| 4–7 四组表示对照 + 在线更新 + 完整评估 + 正式 5 种子 | [Q1-R2.1-REPORT.md](Q1-R2.1-REPORT.md) | 已实现/已实际运行/**失败** | A 手特征+OPAL 100%（非自主参照）；B raw shape 26.25%/色 71.88%；旧 R1 encoder shape 34.38%；C/D S3_SIL 形状≈31%、颜色≈33–36%、roll≈25%、几何≈随机；G1–G5 全 false |
| 8 Q3 校准 | [Q3-CALIBRATION.md](Q3-CALIBRATION.md) | OPAL 上已实现/已运行/独立验证；部分失败/未在新表示验证 | 未知 AUROC 0.9948；FPR 4.17%/FNR 1.81%；噪声→新原型误转正 0/261（always 33.48%）；ECE 0.1656→0.000055 但温度 T*=0.25 命中网格边界（退化，不能当一般校准证据）；EIG 主动 1.914 动作 vs random 2.512，成功率 0.773，且与 marginal-entropy 完全打平（未证明 EIG 更优）；**未连接 R2/Q1 表示** |
| 9 Q2 多对象经验准备 | [Q2-EXPERIENCE-PREP.md](Q2-EXPERIENCE-PREP.md) | 已实现/已实际运行/独立测试（40 项）；仅数据准备，不做关系验收 | 24 多对象 episodes×8 步 + 1 对干预；2–3 对象、16/16 组合覆盖；预算每分支单列（24+2 pairs 等）；接触/分离是几何代理；**支撑/重力未实现—仅设计**；关系学习器未训练、未验收 |

## 关键结果（可直接核对）

- **预算**：`runs/q1/experience_stream_summary.json` — train 300/2400/300 initial+2400 follow-up/2700，val 100/800/900，test 120/960/1080；行动结果含失败（train 中 no_object_held 90、busy_holding 77、missed 154、blocked 43 等）；roll=631、rotate=338、grasp=455、grow=203、shrink=181、push=153。
- **Q1 验证（3 候选×1001/1002，900 步）**：`runs/q1/q1_validation_results.json`、`runs/q1/q1_selected_candidate.json`：S1 base/bg/size shape 27.50/20.62/28.43；S2 26.56/24.07/23.44；S3 29.06/21.26/24.69；roll_unseen_env ~24.2–24.7%；验证几何 shape AUROC ~0.49–0.50、kmeans 形状 ARI ~−0.007–0.008；选择 S3（min=0.2126）。
- **Q1 正式（S3_SIL；C 离线/D 在线；5 seeds 1101–1105）**：`runs/q1/q1_aggregate.json`。D base shape 均值 31.00% CI [25.98,36.02]（5 值 .3187/.2687/.275/.3688/.3187）；background 23.75%、size 23.50%、position 29.00%、rotation 25.75%、background_unseen 24.75%、noise 19.12%、occlusion 22.37%、episode_test 24.81%；D base 颜色 33.25%；roll 未见环境均值 25.75%（shuffle 26.33%）；检索 base 8.50%、bg 5.88%、size 10.13%、pos 5.75%、rot 7.00%（四套件均值 7.19%，B raw 11.25%）；kmeans 形状 ARI −0.0073/NMI 0.0125、颜色 ARI 0.0237/NMI 0.0521；shape pair AUROC 0.5017（CI 0.4999–0.5036）；有效秩 7.77 [6.28,9.27]；D 训练 12.57–13.50 s GPU、峰值 VRAM allocated 197,894,656 B、494,336 encoder 参数。C base 形状 30.62% [26.67,34.58]、背景 24.00%、颜色 base 35.63%、roll base 30.62%、检索 base 10.62%。
- **在线曲线（验证探针 offset+1000；5 seeds 均值）**：base shape 60/120/180/240/300 步=25.63/26.00/27.87/26.25/27.50%；background=24.63/21.00/20.87/22.50/24.25%；size=23.38/23.63/22.25/22.38/24.13%；position=25.75/28.87/27.75/27.88/26.75%；episode_val=20.77/23.01/26.22/27.62/26.02%。CKA 相邻 0.3201–0.9864（中位 .89），60→300 各 seed .245/.566/.445/.649/.709。G4：seed1101 final base 23.13% < 0.85×早期最高 33.13% → 失败；其余 4 seed 通过各自 retention/gap，但整体 G4=false。
- **门槛**：G1 false（base 31%<50%；bg/size/pos 未达 45%；0/5 seed≥50%；CI 下界 25.98%≤30%）；G2 false（D 7.19% < B 11.25%+10pp 且 <40%）；G3 false（25.75% <50%；对 chance +0.75pp、对 shuffle −0.58pp）；G4 false（seed1101）；G5 false（0/5）；overall false。
- **A/B/旧 R1**：`runs/q1/baselines.json`：A 手特征 base 形状/颜色/roll 100%、bg 形状 100%、roll unseen 100%、检索四套件 1.0/1.0/1.0/0.456；OPAL 2700 帧→18 色/21 形/110 组合（过分割但 Hungarian 探针仍 100%）；B raw 形状 26.25%、颜色 71.88%、roll unseen 22.5%、检索四套件 0.1625/0.125/0.0688/0.0938（均值 .1125）；旧 R1 encoder 形状 34.38%、bg 26.87%、roll unseen 22.5%。
- **Q3（仅 OPAL 手工特征）**：`runs/q3/q3_calibration_results.json`，详见 Q3 报告；**不是 Q1/R2 表示上的结果**。未知 AUROC 0.9948（CI [0.9918,0.9970]）；validation 冻结阈值 0.721595（目标 FPR5%）；test FPR 4.167%、FNR 1.806%；novel_color/novel_shape TPR 1.0、noise 0.9639、novel_combo TPR 0（属性新颖度不检出组合，另有 composition 机制）；ECE 0.16556→0.00005498（T*=0.25 命中网格边界，**退化/部分失败**）；noise→新原型 0/261 vs always 29 个/seed、误转正 33.48%±2.79%；ledger 每测试流 358±32 条；EIG 1.9144±0.0562 动作 vs fixed 2.1311、random 2.5122；成功率 0.7733；EIG 与 marginal entropy 逐项相同（未证明更优）；state pickle 61,768±3,562 B。
- **Q2 准备**：`runs/q2/q2_experience_summary.json`；24 个多对象 episodes（2 对象 13 集、3 对象 11 集；59 初始对象；16/16 组合；192 动作 113 成功/79 失败）+ 1 对 push-vs-noop 干预（2 分支×8 步）；预算 combined 26 episodes/208 actions/26 initial/208 follow-up/234 obs；相邻几何代理 79/414 对观测，遮挡 12 集，背景变化 49 次；**支撑/重力未实现**；World carry 无对象碰撞导致 demo 14/216 观测违反最小间距（已记录未修复）。**关系学习未进行、未验收。**

## 测试与复现

- 本轮新增测试：`test_q1_stream.py` 9 项、`test_q2_experience_prep.py` 40 项、`test_q3_calibration.py` 10 项；**三者独立运行均 OK**（bundled Python）。全量测试 **210 项**：bundled Python `Ran 210 tests — OK (skipped=5)`；`.venv` `Ran 210 tests — OK`（日志 `runs/q1_r2_1_all_tests_bundled.log` / `runs/q1_r2_1_all_tests_venv.log`）。Q1 的 GPU 训练/正式实验为实际运行（非单测）。
- **GitHub 干净克隆验收**：见 [CLEAN-CLONE-VERIFICATION.md](CLEAN-CLONE-VERIFICATION.md)。代码/结果 commit `7520629`，273 文件/约 66 MB；全新克隆中 Q1/Q2/Q3 **59 项测试 OK**，全量 `unittest discover` **210 项 OK（skipped=6：5 项旧 torch + 1 项依赖未上传 Phase0C 生成数据的 R1 registry 测试）**。干净克隆测试通过不改变 Q1 失败结论。
- Q1 GPU 实验（`.venv`，RTX 5060，torch 2.9.1+cu130）：`tools/q1_run.py validation|formal|baselines`；Q1 数据/审计/聚合可用 `.venv` 或 bundled Python。完整命令见 `Q1-R2.1-REPORT.md §9`；Q3/Q2 命令见各自报告。

## 主要缺口/诚实声明

- Q1：**失败**；形状与颜色几何/功能性全接近随机；C 离线与 D 在线都失败；D 没有优于 C/B；未达到任何 Q1 最低门槛。停止本轮架构扩展。
- 记录缺口：Q1 训练进程**峰值 RSS 未采集**（只记录 VRAM allocated/RSS 之外的 wall/CPU/参数/更新/回放）；监督上界脚本为临时脚本（只保留日志）；正式第一次打印在线曲线时 KeyError 后修复重跑（不影响模型/门槛）。
- Q3：仅 OPAL 人工特征；ECE 温度边界退化；EIG 与边际熵打平；novel_combo 属性 novelty TPR=0；未在 Q1/R2 表示上验证。
- Q2：仅数据/接口准备；关系/因果学习未开始，不得宣称关系学习成功；支撑/重力未实现；几何接触不是物理受力；demo 部分 carry 状态违反最小间距（已记录）。
- 没有用人工特征结果替代自主成功；没有删除失败模型/种子；没有在看到正式 Test 后改动任何候选/超参/阈值/判据。
