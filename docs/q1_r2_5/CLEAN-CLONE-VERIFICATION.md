# CLEAN-CLONE-VERIFICATION.md — Q1-R2.5 干净克隆验收记录

**日期**：2026-12-22。**状态**：已通过（GitHub 全新克隆 + 双环境全量测试 + Stage A 审计 + 环境重生成 + 阶段门失败记录 + Test 硬拒绝）；本记录随后作为 docs-only 提交推送。

## 1. 验收对象
- 仓库：`https://github.com/2806577488/MDL`
- **被验收代码/数据提交**：`50df825299e5d7906d871b9b7a3ad064b5adf827`（`Q1-R2.5: multi-object continuous experience, Stage A audit, A/B/C/D baselines and D_motion; Stage B gates failed, formal Test not run`），父提交 `b1d1d4b`（Q1-R2.4 最终验证）。
- 干净克隆目录：`C:\Users\Administrator\Documents\deepseek-harness\default-workspace\MDL-github-clean-r25`。
- 验收前：`git rev-parse HEAD` = `50df825...`；`git status --porcelain=v1` 为空。
- 推送结果：`b1d1d4b..50df825 main -> main` 成功。Token 仅在 push 进程内存中计算临时 auth header，不写 remote/config/仓库/日志。

## 2. 最终干净克隆全量测试
在克隆根运行（代码/数据/checkpoint 均来自 GitHub；torch 环境用工作区父目录 `.venv` 可执行文件，但 cwd=克隆根）：
| 环境 | 结果 | skipped | 主仓库日志 |
|---|---:|---:|---|
| torch 2.9.1+cu130 `.venv` | **Ran 257 tests — OK** | 1（既有 Phase0C 生成数据未上传 R1 registry） | `runs/q1_r2_5/clean_github_tests_torch.log` |
| bundled Python（无 torch） | **Ran 257 tests — OK** | 10（既有 6 + R2.3 sensorimotor 2 + R2.4 controllers 2） | `runs/q1_r2_5/clean_github_tests_bundled.log` |

- 新增 `tests.test_q1_r2_5_env` 5 项在两环境都通过；R2.4/R2.3 旧测试同样通过。
- 测试通过只证明工程可执行，**不代表对象认知/身份持续能力通过**；本轮按门控停止。

## 3. 干净克隆中的 Stage A / Stage B / Test 拒绝
- `tools\q1_r2_5_env_audit.py`（torch 环境）：退出 0；`runs/q1_r2_5/env_audit.log` 与 `clean_github_env_audit.log` 显示 all_checks_ok True；关键计数：162 episodes、9 计划各 18、2/3 对象 116/46、95/162 同外观、18/18 crossing mask 重叠、18/18 ambiguous 交换渲染相同+candidate 保留、isolation/fixed_camera/budget 162/162、determinism/replay 6/6。
- `tools\q1_r2_5_verify_regeneration.py`：退出 0；`all_equal_and_replay=True`、`matches_previous=True`、`formal_test_dir_exists=False`、`frozen_exists=False`；日志 `runs/q1_r2_5/clean_github_regeneration.log`。
- `tools\q1_r2_5_gate.py`：退出 0；`all_gates_passed=False`、`formal_test_authorized=False`、`formal_test_run=False`；G1_region/G2_identity/G3_similar/G4_history/G5_uncertainty/G6_stability **全部 False**；日志 `runs/q1_r2_5/clean_github_gate.log`。
- `tools\q1_r2_5_train_representations.py --stage test --methods D_motion`：**退出码 1**，`Q1-R2.5 Stage B FROZEN record missing; formal Test is not allowed`；日志 `clean_github_guard_train.log`。
- `tools\q1_r2_5_evaluate.py --stage test --methods D_motion`：**退出码 1**，`Q1-R2.5 Stage B FROZEN missing; Test evaluation not allowed`；日志 `clean_github_guard_eval.log`。
- 验收后确认 `runs/q1_r2_5/dev/FROZEN.json` **不存在**、`runs/q1_r2_5/test/` **不存在**（拒绝命令不会创建目录）；无正式 Test checkpoint/metrics，seeds 2701–2705 未运行。
- `tools\check_doc_links.py`：`checked 234 relative links; all relative links resolve`。
- 重生成/审计/门控工具在克隆中重写了三个 JSON（`env_audit.json`、`gate_stage_b.json`、`regeneration_record.json`，主要是行尾/运行字段）；验收后 `git checkout --` 这三项恢复被验收提交字节，随后 `git status --porcelain=v1` 为空（`__pycache__` ignored）。

## 4. 最终不声称事项
- **不声称**模型已形成稳定对象身份/属性/状态分离、遮挡历史恢复、同外观实例区分、不确定性校准或功能复用；Stage B 0/6 门通过、D1 未过。
- **不声称**B CTF-1 是自主对象发现（手工先验）；不声称 C Oracle 裁剪是正式成功（仅诊断上界）；不把 A 固定网格的高身份 Rank-1（位置/粗布局线索、区域 recall=0）当作对象发现。
- D0 slot attention 失败（槽塌缩、recall/IoU=0）仅作诊断；正式 D1 是学习型时序变化对象性 + 共享 A 编码器 + 公共 tracker，未端到端学成身份/状态/不确定性；D1 的 Gate 设计缺陷（G2 对 A 的 +0.15 相对门槛在 A=.865 时不可达）已如实记录、未改阈值。
- Stage C 正式 Test **未运行**；无正式 Test 结果/checkpoint。这是按冻结协议的合法停止，不是成功或缺失证据。
- 本记录文件本身在验收提交 `50df825` 之后写入并作为 docs-only 推送；其余被验收的代码/数据/报告/checkpoint 来自 `50df825`。
