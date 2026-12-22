# Q1-R2.6 索引（Oracle 区域下的对象时间连续性与身份诊断，V2.0）

**日期**：2026-12-22。**前置**：Q1-R2.5 / `406549f`。**状态**：Stage A 通过；Stage B 仅 dev seeds 2601/2602 validation 完成；**未运行正式 Test、未读取 2701–2705、无训练、无新数据/交互/标签**。

## 先读
1. [Q1-R2.6-REPORT.md](Q1-R2.6-REPORT.md)：最终报告、10 个问题回答、K 趋势、事件/hard/歧义/历史质量/Bootstrap、判定。
2. [Q1-R2.6-PROTOCOL.md](Q1-R2.6-PROTOCOL.md)：冻结协议（V2.0，只 A/B/C；位置-only 历史 builder；指标与判定）。
3. [Q1-R2.6-DATA-ISOLATION.md](Q1-R2.6-DATA-ISOLATION.md)：Oracle/真实 ID 隔离、可见 mask 裁剪、历史候选与 Matcher 输入边界、Stage A 审计。
4. [Q1-R2.6-IMPLEMENTATION-NOTES.md](Q1-R2.6-IMPLEMENTATION-NOTES.md)：冻结参数、实现修复/重跑、结果口径与限制。
5. [CLEAN-CLONE-VERIFICATION.md](CLEAN-CLONE-VERIFICATION.md)：GitHub 干净克隆验收。

## 关键结果速览（pooled seeds 2601/2602 validation；Frozen A_global S3；K=6 主）

| 方法 | Primary Rank-1 | hard Rank-1 (n=1698) | Recovery endpoint Rank-1 (n=45) |
|---|---:|---:|---:|
| A 单帧外观 | **74.04%** | **61.43%** | 82.22% |
| B_max 多帧外观 | 73.55% | 58.42% | 77.78% |
| B_mean（次要） | 71.03% | 58.78% | 82.22% |
| **C 外观+可见位置** | **91.31%** | **86.98%** | **95.56%** |
| C K=1（零速度，仅最后可见位置） | **91.67%** | 88.75% | 95.56% |

- **B−A** primary Rank-1 −0.49pp，Bootstrap 95% CI [−1.78,+0.88]；两 seed 均为负；B 在 hard、crossing、rotate_scale 更差 → **B 未优于 A**。
- **C−A** +17.27pp CI [+14.98,+19.70]；**C−B** +17.76pp CI [+15.52,+20.05]；两 seed 同向；但 **C_K1 91.67% ≈ C_K6 91.31%**，K≥2 速度/多帧轨迹无额外收益 → 优势来自**最后可见位置/位置接近度**，不是运动历史/速度动力学；不是多帧外观历史。 
- **ambiguous_swap**：A/B forced-unique 0%、multi-candidate retention 100%、coverage 1.0，但 clear stable coverage 仅 41.32%/33.70%（不是成功）；C K6 forced-unique 64.39%、retention 35.61%、coverage .678，clear stable 83.78%、wrong-confident 1.17%——对不可辨识 twins 过度确定。wrong-confident（唯一 ID∉允许 twins）全为0，但 forced-unique 本身即过度确定。无新区分证据可验证后续恢复；不要求猜中。 
- **历史候选质量**：非歧义 8 plans purity 1.0、mixed 0、break 0、tracker recovery correct 100%；全部 mixed（44 tracks）/breaks（44）/wrong recovery（44）只在 ambiguous_swap（隐藏交换，purity .6、break .25）；全局 purity .9774、mixed .0946（<.10）、breaks .0128；case-six 预注册标记未触发，但 mixed 近阈值且需按 plan 解读。 
- 全量 **275 tests OK**（torch skipped=1；bundled skipped=10）；Stage A `all_checks_ok=true`；18 项新测试全部通过；无正式 Test、无 Test checkpoint/日志。准备/运行/评估日志在 `runs/q1_r2_6/logs/`（含 `known_issues_and_fixes.md`）。

## 证据路径
- 代码：`mdl/q1_r2_6/{protocol,oracle_observation,history_builder,identity_experiment,metrics,evaluation,__init__}.py`；工具：`tools/q1_r2_6_{prepare,run,evaluate}.py`；测试：`tests/test_q1_r2_6_{oracle,history,identity,ambiguity,isolation}.py`。
- 结果：`runs/q1_r2_6/dev/seed-{2601,2602}/`（features.npz、observations_oracle.jsonl、queries_oracle.jsonl、predictions.jsonl、query_eval.jsonl、metrics.json、track_quality.json）、`runs/q1_r2_6/summary/{summary.json,summary.csv,paired_bootstrap.json,event_breakdown.json,ambiguity_report.json}`、`runs/q1_r2_6/logs/`。无 `runs/q1_r2_6/test/`；未读取 2701–2705。
