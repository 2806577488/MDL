# Phase 0D GitHub 精简快照：包含与不包含

本目录是提交到 https://github.com/2806577488/MDL 的 Phase 0D 结果快照（2026-12-20）。仓库目的：让审查方直接看到代码、配置、测试、六份报告与可核对的结果数字。

## 包含

- `result.json`（3 seeds）：0D-2 在线增量、0D-3 局部 vs 全量重拟合、断点恢复哈希、重复回放、逐条计时。
- `scheduler_seed-{401,402,403}.json`：0D-4 三策略逐事件统计与最终评估。
- `continual_seed-{601,602,603}.json`：0D-6 各阶段 local/full 评估。
- `active_exploration.json`：0D-5 三策略 × 3 seeds。
- `phase0c_cpu_bench.json`：0D-1 Phase 0C CPU-only 微基准 + 历史 GPU 训练元数据。
- `summary.json`、`runs/phase0d_summary_console.txt`、`runs/phase0d_all_details.txt`、运行/测试日志。

## 不包含（本地保留）

- `seed-*/state_at_600.pkl`（每个约 4.93 MB）：这是 0D-2 断点恢复测试的中间状态快照；同一 seed 可一行命令重建，结果哈希已在 `result.json → resume` 记录（三 seeds `hashes_equal=true`）。仓库只提交代码与哈希/JSON，不提交这些二进制状态。
- 生成帧/数据（Phase 0A/0B/0C 的旧数据同样不在仓库）：0D 的每一条经验都由 `(seed, stream, index)` 在内存中渲染，**本轮从未写 PNG 语料**；不提交任何帧文件。
- `.venv/`、Python 缓存、临时探针/调参目录、本地完整 release/zip。

## 重建/核对

在 `MDL/` 目录下（只需 numpy + Pillow；0D 主路径无需 torch/GPU）：

```bat
python -m mdl.phase0d run-all --out-root runs\phase0d --seeds 101 202 303
python -m mdl.phase0d sched-all --out-root runs\phase0d --seeds 401 402 403
python -m mdl.phase0d continual --out runs\phase0d --seeds 601 602 603
python -m mdl.phase0d active --out runs\phase0d\active_exploration.json --seeds 801 802 803
python -m unittest tests.test_phase0d -v
```

完整说明与限制见 `docs/phase0d/README.md` 与 `docs/phase0d/EXPERIMENT-PROTOCOL.md`。
