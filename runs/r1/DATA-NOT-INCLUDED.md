# Phase 0D-R1 GitHub 精简快照：包含与不包含

本目录随 Phase 0D-R1（V2.0）第一轮代码、文档、测试、报告一起提交到 https://github.com/2806577488/MDL （2026-12-20 精简快照）。

## 包含（审查可直接核对）

- `resource_benchmark.json`（CPU/GPU 资源实测，183 KB）、`r3_env_summary.json`、`r2_perception_results.json` 及第一版失败记录 `r2_perception_results_v1_globalpool.json`、`r2_tuning_results_v1_globalpool.json` / `_v2_spatialpool.json` / `_v3_action_edge.json`。
- `r4_concept_results.json`、`r4_tuning.json`、`r4_geometry_probe.log`、`r4_seed602_probe.log`。
- `r5_surprise_results.json`、`r6_memory_results.json` 与 `r6_memory_seed602/`（records.jsonl / anchors.npz / state.json，约 0.73 MB；经验来源与证据可追溯）。
- 感知模型 checkpoint：`perception_encoder.pt`（最终）、`perception_encoder_adapted.pt`（新背景在线适应后）、`perception_encoder_v1_globalpool.pt` / `perception_encoder_adapted_v1_globalpool.pt`（第一次失败对照）；共约 8.8 MB。
- 运行日志：`runs/r1_*.log`（包括失败记录）。`runs/r1/r1_r2_tuning_v*.log` 等同内容保留用于失败轨迹。

## 不包含（本地保留 / 可由命令重建）

- `runs/r1/r2_probe_embeddings*.npz`（探针嵌入缓存，4×~350 KB）：可由 `.venv\Scripts\python.exe tools\r2_perception_experiment.py` 与 `runs/r1/r2_probe_embeddings.npz` 重新生成（或读取 `runs/r1/r2_perception_results.json` 的完整指标）；推理需要 encoder checkpoint + probes（均在仓库）。
- 生成帧/数据集（Phase 0A/0B/0C 同样不包含）：R1 的交互经验由 `mdl/r1/experience.py` 按 seed 在内存中按需渲染，**本轮从未落盘 PNG 帧集**；R6 的 48 个 anchor 原始帧随 `r6_memory_seed602/anchors.npz` 提交（小），其余 1652 条经验通过注册的确定性 regenerator `continual_stream(seed=602,index=i)` 恢复（结果记录 1700/1700 哈希一致）。
- `.venv/`、Python 缓存、临时探针脚本（`runs/r1/_probe_*` 等已清理，相关结果另存为 `r2_spatial_feature_probe.log` / `r2_grayscale_probe.log`）、Phase 0C 大数据与本地完整 release。
- 本机 `runs/phase0c/.../data` 没有上传；如需重跑 R1 资源基准中的 Phase 0C 段，需要本地已有旧数据或按旧 README 重建；其历史结果 JSON（`resource_benchmark.json`）已提交。

## 重建/核对（在 `MDL/` 下）

```bat
:: 无 torch / 轻量
python -m unittest tests.test_r1_env tests.test_r1_registry tests.test_r1_core -v
python tools\r3_env_demo.py
python tools\r5_surprise_experiment.py
python tools\r6_memory_experiment.py
:: GPU（torch 2.9.1+cu130；CUDA 可用）
.venv\Scripts\python.exe tools\r1_resource_benchmark.py
.venv\Scripts\python.exe tools\r2_perception_experiment.py
.venv\Scripts\python.exe tools\r2_tuning_experiment.py
.venv\Scripts\python.exe tools\r4_concept_experiment.py --seeds 9411 9422 9433 --out runs\r1\r4_concept_results.json
```

完整状态与失败说明见 `docs/phase0d_r1/README.md` 与六份 R1 报告；不要把 R2 的颜色成功/背景适应或 R6 的旧 OPAL 单案例修正写成 R2/R4 整体成功。
