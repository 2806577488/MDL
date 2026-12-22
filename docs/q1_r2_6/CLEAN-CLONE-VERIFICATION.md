# CLEAN-CLONE-VERIFICATION.md — Q1-R2.6 V2.0 干净克隆验收记录

**日期**：2026-12-22。**状态**：已通过（GitHub 全新克隆 + 双环境全量测试 + Stage A/Stage B 重跑复现 + Test seed 隔离扫描）；本记录随后作为 docs-only 提交推送。

## 1. 验收对象
- 仓库：`https://github.com/2806577488/MDL`
- **被验收代码/结果提交**：`989d8061224735c9811f7ba51a8f46cff05a880c`（`Q1-R2.6 V2.0: Oracle-region time-identity diagnostic with position-only history builder; A/B/C, ambiguity, episode bootstrap and reports`），父提交 `406549f`（Q1-R2.5 最终验证）。
- 干净克隆目录：`C:\Users\Administrator\Documents\deepseek-harness\default-workspace\MDL-github-clean-r26`。
- 验收前：HEAD=`989d806...`；`git status --porcelain=v1` 为空。
- 推送结果：`406549f..989d806 main -> main` 成功。Token 仅在 push 进程内存中计算临时认证头，不写 remote/config/仓库/日志。

## 2. 干净克隆全量测试
在克隆根运行（代码/数据均来自 GitHub；torch 环境使用工作区父目录 `.venv` 可执行文件，cwd=克隆根）：
| 环境 | 结果 | skipped | 主仓库日志 |
|---|---:|---:|---|
| torch 2.9.1+cu130 `.venv` | **Ran 275 tests — OK** | 1（既有 Phase0C 数据未上传 registry 测试） | `runs/q1_r2_6/logs/clean_github_tests_torch.log` |
| bundled Python（无 torch） | **Ran 275 tests — OK** | 10（既有 6 + R2.3 sensorimotor 2 + R2.4 controllers 2） | `runs/q1_r2_6/logs/clean_github_tests_bundled.log` |

- 新增 Q1-R2.6 18 项测试（oracle 3、history 4、identity 5、ambiguity 2、isolation 4）在两环境均通过；旧 R2.1–R2.5 测试仍通过（未破坏旧行为）。

## 3. 干净克隆中的 Stage A / Stage B 重跑复现
- 在克隆根运行：
  ```
  <workdir>\.venv\Scripts\python.exe tools\q1_r2_6_prepare.py --device cuda
  <workdir>\.venv\Scripts\python.exe tools\q1_r2_6_run.py --device cuda
  <workdir>\.venv\Scripts\python.exe tools\q1_r2_6_evaluate.py
  ```
  退出码均 0；日志 `clean_github_prepare.log`、`clean_github_run.log`、`clean_github_evaluate.log`（及 `*2.log` 为第二次重跑/恢复后复验）。
- **Stage A**：`dev/stage_a_audit.json all_checks_ok=true`；detections 1,907+1,989；tracks 228+237；queries 1,679+1,752；no forbidden fields/history strictly before query/current obs not in candidates/no cross-episode/A=B K1/only dev seeds/features finite/norm one 全 True。仅使用 seeds 2601、2602 的 validation；**未读取/生成 2701–2705**；克隆中无 `runs/q1_r2_6/test/` 目录。
- **Stage B 复现**：`summary/summary.json`、`summary.csv`、`paired_bootstrap.json`、`event_breakdown.json`、`ambiguity_report.json` 五个文件在克隆重跑后与主仓库提交**逐字节相同**（SHA-256 相同）；`dev/stage_a_audit.json`、`dev/seed-2601/metrics.json`、`dev/seed-2602/metrics.json` 在剔除绝对 checkpoint 路径与运行耗时字段后**完全相等**（见 `clean_github_repro_compare.json`/`clean_github_repro_hashes.json`）。关键复现值：pooled primary Rank-1 A .7404 / BmaxK6 .7355 / CK6 .9131；global track purity .9774/mixed .0946；ambiguous C K6 forced-unique .6439；与提交结果一致。 
- 复跑后 `git checkout -- .` 恢复克隆到被验收提交字节；`git status --porcelain=v1` 为空；HEAD=`989d806...`。 
- `tools\check_doc_links.py`：`checked 252 relative links; all relative links resolve`。
- 隔离扫描：`tests/test_q1_r2_6_isolation.py` 验证 tools 源码无 2701–2705 字面量/驱动仅使用 DEV_SEEDS；Stage A observed_seeds 仅为 {2601,2602}；无 Test 文件/checkpoint；未执行 `--stage test`（V2.0 无 Test 阶段）。
- 说明：Windows `core.autocrlf=true` 可能使 fresh checkout 的文本文件带回 CRLF；复现时 `prepare/run/evaluate` 以 LF 写出的五个 summary 文件在复跑后与主仓库一致。提交的 per-seed metrics/stage-a 仅绝对路径/耗时不同，规范化后相等；该差异不是结果数值变化。

## 4. 不声称事项
- 本诊断**不是自主对象认知成功**；仅证明（受限条件下）多帧外观历史 B 未优于 A、C 的强增益已由 K=1 最后可见位置/位置接近度获得、K≥2 无额外增量；A/B 保留歧义但清晰覆盖低，C 过度确定；没有方法同时做好两者。
- Oracle 可见 mask 仅用于诊断裁剪/位置几何；真实 ID/plan/隐藏状态/未来/语义属性未进入历史 builder/Matcher；Oracle 只在独立 evaluator 使用；**不声称历史库由模型自主建立**。
- 未训练任何模型、未使用 C_oracle checkpoint、未使用 Raw Pixel/D/E/F 分支（V2.0 只 A/B/C）、未读取/运行 2701–2705、未运行正式 Test、无 Test checkpoint。
- 本记录本身在验收提交 `989d806` 之后写入并作为 docs-only 推送；其余被验收的代码/结果/报告来自该提交。
