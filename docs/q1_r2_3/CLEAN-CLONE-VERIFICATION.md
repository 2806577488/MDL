# CLEAN-CLONE-VERIFICATION.md — Q1-R2.3 干净克隆验收记录

**日期**：2026-12-22。**状态**：已通过（GitHub 远端干净克隆 + 全量测试 + 阶段门拒绝 + 固定种子重生成）；本记录随后作为最终 docs-only 提交推送。

## 1. 验收对象与来源
- 仓库：`https://github.com/2806577488/MDL`
- 被验收提交：`5fa413ee14eeae0e9395eb34e1ec98519284aefd`（`Q1-R2.3: camera control, equal-budget four-policy study, sensorimotor calibration; gates failed, formal Test not run`）
- 推送结果：`cf4e157..5fa413e main -> main` 成功；使用仅在 push 进程内存中临时计算的 Basic auth header，未写入 remote URL/Git 配置/仓库文件/日志。
- GitHub 干净克隆目录：`C:\Users\Administrator\Documents\deepseek-harness\default-workspace\MDL-github-clean-r23`
- 验收前：`git status --porcelain=v1` 为空；`git rev-parse HEAD` = 上述提交。
- 前置 Q1-R2.2 旧提交/产物未被覆盖；`git log` 保持 Q1-R2.2 `cf4e157` 为 R2.3 提交的父提交。

## 2. GitHub 干净克隆全量测试
命令（在克隆根目录；torch 环境以工作区父目录 `.venv` 作为运行环境，代码/数据均来自 GitHub 克隆；bundled 无 torch）：
```bat
"C:\Users\Administrator\.dsh\dsh-runtimes\dsh-next-primary-runtime\dependencies\python\python.exe" -m unittest discover -s tests -v
"C:\Users\Administrator\Documents\deepseek-harness\default-workspace\.venv\Scripts\python.exe" -m unittest discover -s tests -v
```
| 环境 | 结果 | skipped | 主仓库收集日志 |
|---|---:|---:|---|
| bundled Python 3.12（无 torch） | **Ran 246 tests — OK** | 8（6 个既有 torch 跳过 + 2 个 R2.3 sensorimotor torch 跳过） | `runs/q1_r2_3/clean_github_tests_bundled.log` |
| torch 2.9.1+cu130 `.venv` | **Ran 246 tests — OK** | 1（既有未上传 Phase0C 数据的 R1 registry 测试） | `runs/q1_r2_3/clean_github_tests_torch.log` |

- 新增 `tests.test_q1_r2_3` 18 项在两种环境均通过；`tests.test_q1_r2_3_sensorimotor` 2 项在 torch 环境通过、bundled 按设计跳过。
- 测试通过只证明代码/流程可运行，不代表认知能力或阶段门通过。

## 3. 干净克隆中的阶段门拒绝与重生成
在 GitHub 克隆根目录运行：
- `tools\q1_r2_3_verify_regeneration.py`（torch 环境）：退出码 0；`two_generations_equal True`、`replay_all_equal True`、`matches_previous True`；日志 `runs/q1_r2_3/clean_github_regeneration.log`。
- `tools\q1_r2_3_train.py --stage test --policies A_fixed B_preset C_random D_uncertainty --device cuda`：**退出码 1**，输出 `Task 2 development gate has not passed; formal Test is not allowed`；日志 `runs/q1_r2_3/clean_github_guard_task2_test.log`。
- `tools\q1_r2_3_sensorimotor.py --stage test --device cuda`：**退出码 1**，输出 `Task 2 development gate has not passed; formal Test of the phase is not allowed`；日志 `runs/q1_r2_3/clean_github_guard_task3_test.log`。
- 验收后确认 `runs/q1_r2_3/test/` **不存在**，`overall_status.json`: `task1_camera_all_contracts_ok=True`、`task2_gate_passed=False`、`task3_gate_passed=False`、`formal_test_run=False`、`official_test_checkpoints=0`。

注：`verify_regeneration.py` 在克隆中更新了 `regeneration_record.json` 的运行时间/匹配字段；验收后执行 `git checkout -- runs/q1_r2_3/regeneration_record.json` 恢复被验收提交的字节状态，随后 `git status --porcelain=v1` 为空（`__pycache__` 为 ignored）。

## 4. 不声称的事项
- 干净克隆/246 测试通过 ≠ 主动感知认知能力通过：Task 2 冻结门失败（AUROC 0.5880、ARI 0.0705 未过），Task 3 dev 门失败（0/3），Task 4/Level 2 未进入，正式 Test 未运行。
- 不存在“正式 Test checkpoint”；`runs/q1_r2_3/dev/` 中 20 个 checkpoint 是开发诊断 checkpoint，`sensorimotor_dev/` 中 5 个是 Task 3 dev checkpoint。
- 本记录文件本身在验收提交 `5fa413e` 之后写入并单独 docs-only 推送；其余被验收的代码、数据、报告、日志、checkpoint 都来自该 GitHub 提交。
