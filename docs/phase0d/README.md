# Phase 0D 第一轮：低资源、增量式、持续学习工程原型

本目录是 **Phase 0D 第一轮**文档。目标不是让模型变大/多用 GPU，而是把“逐条经验学习、局部更新、惊奇度调度、主动探测、持续学习”落成可运行、可测、可复现的最小系统，并如实记录哪些成立、哪些失败。

**先读**：[实验协议与实际冻结配置](EXPERIMENT-PROTOCOL.md)（种子/流/阈值/调参与正式划分）。

## 六份任务书对应报告

| 任务 | 报告 | 实现 | 正式种子 | 一句话结果 |
|---|---|---|---|---|
| 0D-1 资源测量 | [RESOURCE-BENCHMARK.md](RESOURCE-BENCHMARK.md) | `mdl/phase0d/bench.py`, `tools/benchmark_phase0c_cpu.py` | 测量脚本 + 101/202/303 | Phase 0C CNN 906,790 参数、CPU 单条前向 20.06 ms、历史 GPU 训练 156.44 s；OPAL 原型更新 0.045 ms/条、最终 201 浮点 + 256 帧(4.92 MB)；局部 vs 全量更新便宜约 147× |
| 0D-2 在线增量基线 | [INCREMENTAL-BASELINE.md](INCREMENTAL-BASELINE.md) | `mdl/phase0d/opal.py`, `streams.py`, `experiments.py` | 101, 202, 303 | CPU-only 单遍 1200 条，逐条更新；所有检查点 stage1/stage2/variation both 100%；断点恢复后 state hash 3 seeds 完全一致；可重复播放 |
| 0D-3 局部更新 | [LOCAL-UPDATE-REPORT.md](LOCAL-UPDATE-REPORT.md) | 同上 + `FullRefitLearner` 对照 | 101, 202, 303 | OPAL 只改相关原型行/新组合；旧知识保持 100%；更新总耗时 63.7 ms vs 全量重拟合 9,367.8 ms；但全量重拟合 seed303 stage1 瞬时过分割、1050 步组合格子只 5/9 |
| 0D-4 惊奇度调度 | [SURPRISE-SCHEDULER.md](SURPRISE-SCHEDULER.md) | `mdl/phase0d/scheduler.py` | 401, 402, 403（调参 91/92） | 多指标触发 16–17 次、3/3 原型、variation 100%、0 个噪声伪原型；无差别 1200 次/固定阈值 56–81 次都产生 27–29 个噪声伪颜色原型；多指标仍只有 8/9 组合格子 |
| 0D-5 主动探索 | [ACTIVE-LEARNING-REPORT.md](ACTIVE-LEARNING-REPORT.md) | `mdl/phase0d/active.py` | 801, 802, 803（每 seed 300 试次） | 熵驱动主动探测 1.83 动作/试次（成功率 100%）vs 固定 2.69（100%）vs 随机 3.12（91%）；**抽象属性探测**，试次内学习更新=0 |
| 0D-6 持续学习 | [CONTINUAL-LEARNING-REPORT.md](CONTINUAL-LEARNING-REPORT.md) | `mdl/phase0d/experiments.py::run_continual_seed` | 601, 602, 603 | 4 色×4 形状分阶段：OPAL final 2/3 seeds 4/4 原型/16 组合/100%，seed602 过分割 4/5、96.25%；FullRefit 最终 100% 但中间遗忘组合格子（5/9、7/16）；未发现合并，发现“过分割”与“关联遗忘” |

## 必须同时读到的限制

- **不是原始像素上的自主学习**：0D 候选共享 Phase 0B 手工无标签对象感知前端（颜色中位 RGB + 8×8 轮廓）。Phase 0C 才是原始像素模型；0D 的 100% 是干净对象特征上的结果，不能直接与 Phase 0C 的 28.48% 形状探针做同输入胜负比较。
- **没有完成严格三方同条件对照**：Phase 0C 批 CNN 未在 0D 同一经验流/同一输入上重新训练或评估（只做了 CPU 微基准 + 历史 GPU 参考）；没有实现独立的小型在线梯度神经网络候选。本轮的 local vs full refit 是同家族同流对照。
- **0D-5 只是抽象探测原型**：动作是“探测颜色/探测形状”，观测来自渲染特征池；候选集给定、试次内不学习新概念；不是具身主动探索或开放式发现。
- **阈值仍手调且边界不稳**：`shape_tol=2.7` 在 3 形状流稳定，但 4 形状（方/菱形）在 tuning seed52 与正式 seed602 都会多分一个形状原型；OPAL 没有自动合并/修正机制。
- **只跑了 3 个正式种子/任务**（主动探索还有 300 trials），没有置信区间；环境/特征非常干净，结果是工程可行性证据，不是通用学习能力或“意义”的证明。
- 已上传 GitHub 公开仓库：https://github.com/2806577488/MDL （2026-12-20 精简快照：只提交代码、文档、测试、结果 JSON、日志与报告；不提交状态 pickle、生成帧/数据或完整本地环境）。

## 复现（bundled Python，numpy + Pillow；不需要 torch/GPU）

在 `MDL/` 目录下：

```bat
python -m mdl.phase0d run-all --out-root runs\phase0d --seeds 101 202 303
python -m mdl.phase0d sched-all --out-root runs\phase0d --seeds 401 402 403
python -m mdl.phase0d continual --out runs\phase0d --seeds 601 602 603
python -m mdl.phase0d active --out runs\phase0d\active_exploration.json --seeds 801 802 803
python -m unittest tests.test_phase0d -v
```

Phase 0C 的 CPU-only 微基准（可选；需要 `.venv` 的 torch）：

```bat
set CUDA_VISIBLE_DEVICES=
.venv\Scripts\python.exe tools\benchmark_phase0c_cpu.py
```

## 结果文件索引（相对 MDL 根）

- `runs/phase0d/seed-{101,202,303}/result.json` — 0D-2 增量、0D-3 local vs full、resume、replay。
- `runs/phase0d/scheduler_seed-{401,402,403}.json` — 0D-4 三策略逐事件统计、最终评估。
- `runs/phase0d/continual_seed-{601,602,603}.json` — 0D-6 各阶段 local/full 评估。
- `runs/phase0d/active_exploration.json` — 0D-5 三策略×3 seeds。
- `runs/phase0d/phase0c_cpu_bench.json` — 0D-1 Phase 0C CPU 微基准 + 历史 GPU 训练元数据。
- `runs/phase0d/summary.json`、`runs/phase0d_summary_console.txt`、`runs/phase0d_all_details.txt` — 聚合/控制台汇总。
- `runs/phase0d/*.log` 与 `runs/all_tests.log` — 正式运行与测试日志。

## 状态分级（本轮）

- **已实现 + 已通过测试**：六项任务的代码路径（17 项新增 Phase 0D 单测；全量测试 67 项通过，bundled 无 torch 时自动 skip 3 项旧模型测试）；3 正式种子的结果 JSON 与复现入口。
- **已有实验观察但未充分验证**：OPAL 局部更新在干净对象特征流上的保持与成本优势（3 seeds）；多指标确认对一次性离群的原型保护（3 seeds，单一事件分布）；熵主动探测减少动作（3 seeds×300 trials，抽象任务）；4 形状下的过分割风险与 FullRefit 组合关联遗忘（3 seeds）。
- **仅有理论设计 / 尚未实现**：感知可靠性/无效观测检测；学习到的惊奇度（非规则指标）；原型置信度驱动的拆分/合并；原始经验按需回放修正；真正未知-未知发现；在世界动作空间中的主动探索与新概念学习；小型在线梯度神经网络基线与同输入三方对照；更多 seeds/置信区间与消融。
- **当前问题**：阈值边界（尤其 4 形状）、`composition_cells=8/9` 的组合遗漏未追查、0D-5 抽象动作不等于具身探索、Phase 0C 对照不满足严格同条件。
