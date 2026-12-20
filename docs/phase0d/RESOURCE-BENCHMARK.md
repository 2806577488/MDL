# RESOURCE-BENCHMARK.md — Phase 0D 任务 0D-1 低资源测量体系

状态：**已实现 / 已通过测试 / 已有实测数字**。测量结果来自本机 CPU-only 运行；Phase 0C 训练成本来自已保存的历史 GPU 运行日志，CPU 微基准来自 `tools/benchmark_phase0c_cpu.py`。本文件明确区分数据生成、数据交接、感知推理、学习更新与评估耗时。

## 1. 测量口径

| 项 | 如何测 | 边界 |
|---|---|---|
| 数据生成 generation | 计时 `ConceptStream.experience(i)`：内存渲染一帧并构造 truth | 不含任何模型计算；不写 PNG |
| 数据加载 data loading | 流返回数组到实验循环的交接（内存引用）；计 `perf_counter_ns` 差值 | 本轮无磁盘训练数据，所以接近 0；不是把生成耗时混入加载 |
| 感知/推理 inference | `single_object_features(frame)`：背景估计→连通域→颜色/形状特征+最近原型匹配 | 对 OPAL 候选；与学习更新分开计时 |
| 学习更新 update | `learner.learn(...)`（OPAL 或 FullRefit）或 `scheduler.observe(...)`；含修改原型、composition、replay 拷贝、调度判断 | 评估调用完全在 update 计时之外 |
| 评估 evaluation | Hungarian 命名映射 + 测试池前向/准确率；单独累计，绝不混入学习耗时 | 每检查点单列 |
| 参数量/内部结构 | OPAL：原型浮点数 + composition cell + replay 帧字节；Phase 0C：`n_params` + state_dict 字节 | replay 原始帧与概念参数分开报告 |
| 内存 | Windows `GetProcessMemoryInfo`：WorkingSet / PeakWorkingSet（整个 Python 进程，含解释器/池），另加模型 `state_bytes` | 不是纯模型独占内存；只作同机资源对比 |
| GPU | 0D 全部未导入 torch；Phase 0C CPU 微基准显式 `CUDA_VISIBLE_DEVICES=''`、`device=cpu`、`torch.set_num_threads(1)` | 历史 Phase 0C 训练是 GPU，单列 |

计时：`time.perf_counter_ns`。报告 mean / median / p95 / min / max；本文件列三种子范围或均值（如有）。本机：Intel i5-14490F（16 逻辑核），Windows，Python 3.12.14，numpy 2.3.5，Pillow 12.3.0。负载为实验单进程；不是严格隔离的硬件基准，绝对值仅供本机比较。

## 2. Phase 0A/0B — 手工特征基线（背景）

- 手工特征 + 原型聚类的正式运行在 v0.1 两个种子完成（GPU 无关，numpy CPU）。0A/0B 评估全部 100%（见 `docs/PHASE0-REPORT.md`）。
- 它不是时间序列在线学习器，资源数字不与学习机制混比；作为“同一环境、静态特征聚类”的背景基线。

## 3. Phase 0C 批量 CNN — CPU-only 微基准 + 历史训练成本

实现入口：原 `mdl.phase0c` 已支持 `--device cpu`（`resolve_device`）；本次新增脚本 `tools/benchmark_phase0c_cpu.py` 在清空 CUDA 的 venv 进程中加载已训练 action checkpoint 并测量。

| 指标 | 实测 |
|---|---:|
| 参数量 | **906,790** |
| state_dict 字节 | 3,627,160 B |
| 模型文件（model.pt） | 3,638,784 B |
| CPU 单条前向（batch 1，20 次，1 线程） | mean **20.063 ms**，median 18.264 ms，min 14.897，max 30.494 |
| CPU 单次优化器步（batch 8，2 次） | 536.4 ms / 428.9 ms（**仅微基准**，未做完整训练） |
| 进程 working set：基准前 → 后 / 峰值 | 528.7 MB → 713.6 MB / **783.9 MB**（含 torch 与解释器） |
| 历史正式训练（action 模型，原 Phase 0C） | **CUDA**；16 epochs；批 64；10,473 train transition；167,568 示例呈现；2,624 优化器步；**156.44 s**；GPU 已用于原运行 |
| 历史正式训练（no_action） | CUDA；16 epochs；160.39 s |

说明：Phase 0C 在 base test 上既有结果为颜色探针 100%、形状 28.48%、未见组合同时 5.64%（见 Phase 0C 报告）；该结果来自不同的原始像素输入、全量离线训练与线性探针口径，**不与 OPAL 的 100% 直接作同输入胜负比较**。完整 Phase 0C CPU 重训未做，不能把微基准的 1 步耗时外推为完整训练；按此单步成本估算，全量 2,624 步 CPU 训练将远超本机轻量实验预算（未作为正式测量声称）。

## 4. Phase 0D 在线候选 — 同流、同特征、同评估

### 4.1 OPAL 局部更新（正式种子 101/202/303，1200 条经验）

| 指标（每 seed） | seed 101 | seed 202 | seed 303 |
|---|---:|---:|---:|
| generation mean（ms/条） | 0.0990 | 0.1041 | 0.0924 |
| data loading mean（ms/条） | 0.0003 | 0.0003 | 0.0003 |
| 感知+分配 inference mean（ms/条） | 0.5877 | 0.6114 | 0.5352 |
| 学习更新 mean（ms/条） | 0.0466 | 0.0492 | 0.0406 |
| 校验点 evaluation mean（ms/检查点） | 3.255 | 3.333 | 3.642 |
| 学习循环墙钟（含 10 次评估） | 913.9 ms | 952.4 ms | 839.6 ms |
| 最终经验记忆（raw replay 256 帧） | 4,916,124 B | 4,916,124 B | 4,916,124 B |
| 进程峰值 working set（增量运行前后记录） | 42.8 MB | — | — |

最终内部规模：3 个颜色原型（3×3=9 floats）+ 3 个形状原型（3×64=192 floats）= **201 个原型浮点数（约 0.8 KB）**；9 个 composition cell；另有 256 条原始帧环形记忆。**不是 906k 参数模型**。每条约 0.045 ms 学习更新，单条感知推理约 0.58 ms 是主要耗时；生成约 0.10 ms 单独计。

### 4.2 FullRefit 对照（同一流、同一 256 条上限）

- 学**习更新**时间均值（1200 条×3 seed）：local **63.72 ms** vs full **9,367.75 ms** → **约 147.0 倍**；每条 local mean 0.0531 ms vs full 7.81 ms（seed 101/202/303 的 full/local 比 146.3×/144.5×/150.7×）。
- 写操作：scalar writes local 平均 **23,117.7** vs full **197,352**（8.54×）；structure writes local **2,409** vs full **11,517.3**（4.78×）。
- 状态字节：local 4,916,124 B vs full 约 4,984,660 B（都含 256 条缓存；full 另存颜色+形状特征）。
- 同为 CPU、同特征提取（共享同一帧特征；特征推理不计入 update）、同评估池。

### 4.3 调度器（0D-4）与持续学习（0D-6）更新开销

- 0D-4 调度阶段 1200 条（3 种子均值）：`always` 73.52 ms，`fixed` 24.93 ms，`multi_indicator` 25.50 ms（仅 update 调用；不含共享感知/生成/评估）。多指标与固定阈值时间相近，但模型规模差很多（见 SURPRISE-SCHEDULER 报告）。
- 0D-6 持续学习 1700 条（3 种子）：local update 均值 90.70 ms vs full refit 14,056 ms（**约 155×**）；state/记忆都保持 256 条上限。
- 0D-5 主动探索：试次内 learning_updates=0；探索成本为动作数（见 ACTIVE-LEARNING 报告），与学习成本分开。

## 5. 同条件资源对照表（结论先行）

| 方案 | 输入 | 参数/内部规模 | 训练/更新设备 | 经验消耗 | 学习/更新成本（本机） | 结果口径 |
|---|---|---|---|---:|---:|---|
| Phase 0C 批量 CNN | 原始 RGB+动作+本体感受 | 906,790 参数；3.6 MB checkpoint | 历史训练 CUDA（CPU 推理入口已实测） | 10,473 transitions × 16 epochs = 167,568 示例呈现 | 历史 156.44 s GPU 训练；CPU 单条前向 20.06 ms | 变化区 MSE 0.0702 vs copy 0.1703；颜色探针 100%、形状 28.48% |
| OPAL 局部更新 | 共享无标签对象特征 | 201 原型浮点 + 9 组合 + 256 原始帧记忆 | **CPU-only** | 1200 条单遍（阶段流） | 更新均值 0.0454 ms/条；总 63.72 ms/1200 条（local-vs-full 运行） | 阶段测试 100%，3/3 原型，9/9 组合（3 seeds） |
| FullRefit 全量更新 | 同上 | 同家族；缓存 256 条，每步重算全部 | CPU-only | 1200 条单遍 | 更新均值 7.81 ms/条；总 9,367.75 ms/1200 条 | 多数 100%；seed303 在 stage1 瞬时过分割、组合格子 5/9（见局部报告） |

**能支持的结论**：在本机同条件（共享特征/同一数据流/同一评估）下，OPAL 的局部更新比全量重拟合便宜约 147 倍（同模型家族对照），CPU-only 可完整运行；相比 Phase 0C 的 GPU 批量 CNN，这是一个数量级更小的学习开销和模型规模。**不能支持的结论**：OPAL 比 Phase 0C CNN 更“会理解”（输入前端与任务/口径不同，且 0D 只用了手工对象特征）；资源效率优势不能外推到原始像素感知、大型网络或通用认知任务。

## 6. 状态清单与未完成项

- **已实现/已通过测试**：`mdl/phase0d/bench.py` 计时/内存工具（Windows API 已实测；非 Windows 回退 maxrss）；`tools/benchmark_phase0c_cpu.py`；每阶段计时区分；正式运行日志 JSON。
- **已观察到效果但未充分验证**：OPAL 局部更新相对 FullRefit 的时间/写入/规模优势（3 训练种子、单机）；Phase 0C CPU 推理入口可用（仅 microbench，未做全量 CPU 训练）。
- **尚未实现**：小型在线梯度神经网络对照；同一原始像素流上的三方公平对照；GPU/CPU 同硬件的完整训练曲线；能耗测量；长时间运行内存漂移；多机复测。
- **当前问题**：内存峰值是整个 Python 进程的工作集（含解释器/池），不同进程启动状态会有差异；CPU 计时受系统负载影响，应看数量级与同进程对照；0D-1 的“CPU-only 入口”对 Phase 0C 只测了推理+单步，不是完整训练。

复现：
```bat
:: 0D 主实验（numpy-only；无需 torch/GPU）
python -m mdl.phase0d run-all --out-root runs\phase0d --seeds 101 202 303
:: Phase 0C CPU-only 微基准（先清空 CUDA 可见设备）
set CUDA_VISIBLE_DEVICES=
.venv\Scripts\python.exe tools\benchmark_phase0c_cpu.py
```
原始数据：`runs/phase0d/seed-{101,202,303}/result.json`、`runs/phase0d/phase0c_cpu_bench.json`、`runs/phase0d/summary.json`；逐表控制台汇总见 `runs/phase0d_summary_console.txt` 与 `runs/phase0d_all_details.txt`。
