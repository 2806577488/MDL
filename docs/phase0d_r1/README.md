# Phase 0D-R1（V2.0）第一轮：经验驱动的自主感知与认知学习架构

本目录是 **Phase 0D-R1 V2.0 任务书** 的工程交付。保留了 Phase 0A/0B/0C/0D 的全部代码、结果、历史失败与报告；新增原始像素可学习感知、交互经验环境、无标签概念管理、分离惊奇信号、经验/来源记忆与 CPU/GPU 资源测量。

**日期**：2026-12-20。公开仓库：<https://github.com/2806577488/MDL>。

## 最重要的话

这一轮不是“六个任务全部成功”。最重要的三个问题里：

1. **从原始感知形成可复用内部表示**：部分成功、核心失败。自监督编码器学到了可线性读出的**颜色**（base 93.75%），但没有学到**形状**（18–31%，≈随机或更差）；OOD AUROC 0.477。在线背景适应能把新背景颜色从 53.75% 提到 93.13%，但形状仍失败。
2. **通过经验/交互形成概念**：环境（R3）已能产生连续交互与真实失败，但 R4 在 R2 学到的嵌入上做无标签概念形成**失败**（48 原型上限，base both 3.75–9.38%）。原因不是只靠超参：颜色线性可读但嵌入的余弦几何被 nuisance 主导（同色/异色距离中位数 0.83/0.87），形状信息基本缺失。
3. **知道何时学习/何时探索**：在 **OPAL 手工特征**上做了机制级验证——分离信号、A–E 决策、噪声进 pending 后不被确认、主动探测减少动作（前轮 0D-5：1.83 vs 固定 2.69 vs 随机 3.12）；**尚未与 R2/R4 的可学习表示闭环**。

正面且真实的工程结果：

- **R1** 基线登记/统一经验接口/实验记录工具与 CPU/GPU 资源基准已实现并实测（RTX 5060：Phase 0C CNN CPU 单条 22.53 ms vs CUDA 单条 2.03 ms；峰值 VRAM allocated 154.4 MiB；OPAL CPU 更新 0.037 ms/条）。
- **R3** 交互环境在现有 2D 世界上新增 push/rotate/背景/遮挡/出现消失/成对干预；100 集×8 步 demo 中 16.75% 是真实失败；50 项测试通过；相同 seed 逐字节可复现。
- **R6** 经验记忆可恢复 1700/1700 原始帧（48 anchor + 确定性再生成）；召回 OPAL seed602 的真实失败证据后合并重复形状原型，vocab4 both **96.25%→100%**（单案例机制验证，事后阈值）。

## 六份任务报告（状态一目了然）

| 任务 | 报告 | 状态（按任务书口径） | 一句话结果 |
|---|---|---|---|
| R1 统一基线 | [BASELINE-REGISTRY.md](BASELINE-REGISTRY.md) | 已实现 / 已实际运行 / 已通过独立测试（22 项）；有实验结果但未充分验证（计时单机单次）；统一评估入口仅计划解析器、未实现自动执行 | GPU 型号/显存/CPU 时间/峰值内存/每条经验耗时/更新结构数已实测；A/B/C 登记与版本哈希已落地 |
| R2 可学习感知 | [LEARNABLE-PERCEPTION.md](LEARNABLE-PERCEPTION.md) | 已实现 / 已实际运行；**核心目标部分失败**（颜色成功、形状与 OOD 失败）；无独立 torch 单测 | 686,557 参数；300 集×8 步经验、800 步 GPU 自监督；base 颜色 93.75%、形状 18.12%、OOD 0.477；背景适应后新背景颜色 93.13% |
| R3 交互环境 | [INTERACTIVE-ENVIRONMENT.md](INTERACTIVE-ENVIRONMENT.md) | 已实现 / 已实际运行 / 已通过独立测试（50 项）；主动策略未在学习中实现 | 10 动作；800 转移中 83.25% 成功、16.75% 真实失败；16/16 组合覆盖；成对干预分支可复现 |
| R4 概念形成 | [CONCEPT-LEARNING.md](CONCEPT-LEARNING.md) | 机制已实现 / 已运行 / 合成单测通过；**在 R2 表示上失败**（未充分验证 = 否，结果明确失败） | 3 正式 seeds 均 48/48 原型上限、base both 7.5/8.13/3.75%；颜色线性可读但嵌入几何不可聚类；形状未学 |
| R5 惊奇/主动 | [SURPRISE-ACTIVE-LEARNING.md](SURPRISE-ACTIVE-LEARNING.md) | 机制级（OPAL）已实现/已运行；主动探测沿用 0D-5 证据；与 R2/R4 未集成；预测误差/信息价值未融合 | 噪声 novelty≈1.7 vs known≈0.4；noise 进入 D pending、0 个噪声原型；novelty 均值被形成后已熟悉样本拉低；主动 1.83 动作、100% 成功（抽象） |
| R6 经验记忆 | [EXPERIENCE-MEMORY.md](EXPERIENCE-MEMORY.md) | 已实现 / 已实际运行 / 已通过独立测试；单案例机制验证有效；未接入 R2/R4 闭环 | 1700 记录、48 anchors；1700/1700 原帧哈希恢复；seed602 重复形状 0/2 距离 1.43，证据合并后 both 96.25→100% |

另读：[R1 资源基准 JSON 说明/复现命令见 BASELINE-REGISTRY.md](BASELINE-REGISTRY.md#5-cpu--gpu-资源测量结果本次实测)；本轮实验协议/种子/阈值选择可在各报告中查到；全部结果 JSON 在 `runs/r1/`。

**测试（最终实跑）**：R1 新增 84 项单测（`test_r1_env.py` 50、`test_r1_core.py` 12、`test_r1_registry.py` 22）；全量测试在 bundled Python 下 **151 项 OK（skipped=5，旧 torch 测试自动跳过）**，在 `.venv` 下 **151 项全部 OK**（约 45 s）。R2 的 GPU 训练、R4 概念流、R5/R6 实验为实际运行验证，不能等同于单元测试覆盖；R2/R4 的失败结果真实保留。

## 关键数字（便于审查快速核对）

- R1 资源（`runs/r1/resource_benchmark.json`）：RTX 5060，torch 2.9.1+cu130；Phase 0C 参数量 906,790；CPU batch1 平均 22.53 ms、CUDA batch1 2.03 ms、CUDA batch16 每例 0.258 ms；峰值 VRAM allocated 154.4 MiB / reserved 274.0 MiB；CPU 阶段整进程峰值 RSS 521.6 MiB；OPAL 1200 条 staged seed7：perception 0.576 ms/条、update 0.0371 ms/条、最终 201 原型浮点、structure writes 2,409；手工特征 0.491 ms/帧。历史 0C 训练（旧 GPU）：action 156.44 s / no_action 160.39 s、16 epochs、167,568 示例呈现、2,624 步。
- R2（`runs/r1/r2_perception_results.json`）：encoder 686,557 参数；训练 800 步/30.0 s，峰值 VRAM allocated 400,173,568 B；bank 300 集/2,700 帧；base C/S/B=93.75/18.12/17.50%；background C/S/B=53.75/26.25/14.37%；adaptation（160 步/5.93 s）：background 93.13/31.25/30.63%，base 91.25/26.87/23.75%。
- R3（`runs/r1/r3_env_summary.json`）：800 transitions，666 成功 / 134 失败（missed 78、busy_holding 27、blocked 16、no_object_held 13），419 次背景变化，16/16 组合覆盖，50 单测 OK。
- R4（`runs/r1/r4_concept_results.json`）：adaptive seeds 9411/9422/9433：48 原型、create 48 only、base both 7.5/8.13/3.75%、background both 6.25/7.5/1.25%；tuning 最好 base both 13.13%（PCA32 白化，20 原型）。
- R5（`runs/r1/r5_surprise_results.json`）：3 seeds 原型 3/3、总触发 17/16/17；noise novelty 1.69–1.75，known 0.39–0.41；noise→D pending 58–101，E(new proto)=0；novel_color/novel_shape 各 E=1、C=1；最终组合 8/9。主动探测证据沿用 `runs/phase0d/active_exploration.json`：1.8256 / 2.6866 / 3.1178 动作，成功率 100/100/91%。
- R6（`runs/r1/r6_memory_results.json`）：1700 records、48 anchors（921,600 B）、records.jsonl 727,042 B；raw recovery 1700/1700；seed602 形状原型 5→4、组合 20→16、both 96.25→100%；召回证据 24+24，证据质心距离 1.1531。

## 明确未完成（不得被上面的数字掩盖）

- **R2 核心失败**：形状表示、OOD 未知识别、多训练种子方差、更强自监督/对比负例机制、纯 RGB 以外多视角方案的系统比较。颜色成功和背景适应不能替代“形成了可复用形状概念”。
- **R4 未达成**：在 R2 表示上自主概念形成失败；属性因子分解/组合概念、组合记忆持久化、seed602 问题在 R2 流上的解决都未实现。当前只有**旧 OPAL 手工特征**上的 seed602 证据合并修正。
- **R5 未闭环**：`mdl/r1/surprise.py` 的分离信号/决策只在 OPAL 旧流上；预测误差、预期信息价值数值、pending→主动探测→修正概念、与 R2/R4 集成都未实现；主动探测仍是抽象属性探测。
- **R6 限制**：单案例、事后阈值；没有在训练中途暂停 OPAL 学习者并续跑（记忆保存/重载有验证）；没有自动反例发现/主动召回；未在 R2 概念链上闭环。
- **R1 限制**：统一评估入口目前只是计划解析器（`executed:false`），未实现自动跨基线重跑/结果表；C 组结果在 R2 报告，不在 registry JSON；GPU/CPU 计时是单机单次。
- **R3 限制**：R2 只用了单对象交互经验；多对象接触/遮挡/出现消失的交互数据与关系和事件学习未实验；主动探索策略未在 R3 世界动作中实现。

## 主要文件与复现

代码（新增，未改旧 0A/0B/0C/0D）：

- `mdl/r1/`: `__init__.py`, `env.py`, `experience.py`, `probes.py`, `perception.py`, `concepts.py`, `memory.py`, `surprise.py`, `registry.py`。
- `tools/`: `r1_resource_benchmark.py`, `r2_perception_experiment.py`, `r2_tuning_experiment.py`, `r3_env_demo.py`, `r4_concept_experiment.py`, `r5_surprise_experiment.py`, `r6_memory_experiment.py`。
- `tests/`: `test_r1_env.py`（50）, `test_r1_registry.py`（22）, `test_r1_core.py`（12）。
- 数据/模型/结果：`runs/r1/`。GitHub 精简快照包含结果 JSON、日志、4 个感知 checkpoint（约 8.8 MB）与 R6 记忆记录（约 0.73 MB）；**不包含** `.venv/`、生成帧/数据、`r2_probe_embeddings*.npz` 探针缓存（可由脚本重建）。详见 [`runs/r1/DATA-NOT-INCLUDED.md`](../../runs/r1/DATA-NOT-INCLUDED.md)。

复现（在 `MDL/` 下）：

```bat
:: 无 torch 的模块/测试：bundled Python
python -m unittest tests.test_r1_env tests.test_r1_registry tests.test_r1_core -v
python tools\r3_env_demo.py
python tools\r5_surprise_experiment.py
python tools\r6_memory_experiment.py
:: GPU 脚本：.venv（torch 2.9.1+cu130, CUDA 可用）
.venv\Scripts\python.exe tools\r1_resource_benchmark.py
.venv\Scripts\python.exe tools\r2_perception_experiment.py
.venv\Scripts\python.exe tools\r2_tuning_experiment.py
.venv\Scripts\python.exe tools\r4_concept_experiment.py --seeds 9411 9422 9433 --out runs\r1\r4_concept_results.json
```

**阅读顺序建议**：R1 `BASELINE-REGISTRY.md` → R2 `LEARNABLE-PERCEPTION.md`（含全部失败诊断）→ R4 `CONCEPT-LEARNING.md`（下游失败）→ R3/R5/R6（环境、机制验证、记忆证据）。
