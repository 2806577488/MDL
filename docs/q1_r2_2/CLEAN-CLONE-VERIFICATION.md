# CLEAN-CLONE-VERIFICATION.md — Q1-R2.2 干净克隆验收记录

**日期**：2026-12-22。**状态**：已通过（GitHub 远端干净克隆 + 全量测试）；本记录随后与最终报告一起提交/推送。

## 1. 验收对象与来源

- 仓库：`https://github.com/2806577488/MDL`
- 验收提交：`06c926fa6b26230d9ab4671ea174e08513c04023`（`Q1-R2.2: baseline audit, frozen protocol, A/B diagnosis; B gate failed, formal Test not run`）
- 远端：本地 `origin` 指向上述 GitHub 仓库；`06c926f` 已成功 push 到 `origin/main`（`1ab4971..06c926f`）。push 使用仅在进程内存中临时计算的 Basic auth header，未写入 remote URL、Git 配置、仓库文件或日志。
- GitHub 干净克隆目录：`C:\Users\Administrator\Documents\deepseek-harness\default-workspace\MDL-github-clean-r22`
- 验收前：`git status --porcelain=v1` 为空，`git rev-parse HEAD` 为 `06c926fa6b26230d9ab4671ea174e08513c04023`。
- 同一提交的本地非 GitHub 干净克隆（`..\MDL-clean-r22`）也通过相同全量测试；本记录以 GitHub 克隆为主。

## 2. GitHub 干净克隆测试结果

命令（在 `MDL-github-clean-r22` 根目录）：

```bat
:: bundled Python（无 torch；路径为本机 DSH 自带 Python）
"C:\Users\Administrator\.dsh\dsh-runtimes\dsh-next-primary-runtime\dependencies\python\python.exe" -m unittest discover -s tests -v
:: torch 环境（工作区父目录 .venv；仅作为运行环境，代码/文档来自 GitHub 克隆）
"C:\Users\Administrator\Documents\deepseek-harness\default-workspace\.venv\Scripts\python.exe" -m unittest discover -s tests -v
```

| 环境 | 结果 | skipped | 日志（主仓库收集） |
|---|---:|---:|---|
| bundled Python 3.12（无 torch） | **Ran 226 tests — OK** | 6（3 个 Phase0C torch + 2 个 torch registry + 1 个未上传生成数据的旧 R1 registry） | `runs/q1_r2_2/clean_github_tests_bundled.log` |
| torch 2.9.1+cu130 `.venv` | **Ran 226 tests — OK** | 1（未上传生成数据的旧 R1 registry） | `runs/q1_r2_2/clean_github_tests_torch.log` |

新增的 16 项 `tests.test_q1_r2_2` 在两个环境均通过，不依赖 torch（门逻辑已拆到纯 numpy 的 `gate_logic.py`）。全量测试通过只证明代码/实验流程可运行，不代表认知能力通过。

## 3. GitHub 干净克隆中的重生成与阶段门拒绝

运行 `tools/q1_r2_2_verify_regeneration.py --device cuda`（torch 环境）：

- 退出码 0；日志：`runs/q1_r2_2/clean_github_regeneration.log`
- 两次生成 train/val/test episode bank / learner-view 摘要哈希一致；
- 与已提交 `regeneration_record.json` 的摘要一致：`matches_previous: True`；
- 重载 5 个 Q1 `S3_SIL/D_online` checkpoint 并重算：`all_configs_ok=True`、`all_metrics_reproduced_within_1e4=True`；
- `C dev allowed False`、`formal Test allowed False`。

阶段门拒绝命令（GitHub 干净克隆根目录，torch 环境）：

| 命令 | 退出码 | 实际结果 |
|---|---:|---|
| `tools\q1_r2_2_train.py --stage test --conditions C_ctf1 --device cuda` | 1 | 拒绝：`B: frozen B gate passed=false`；`C: C gate record missing`；没有创建 `runs/q1_r2_2/formal/` |
| `tools\q1_r2_2_train.py --stage dev --conditions C_ctf1 --device cuda` | 1 | 拒绝：B gate passed=false；提示仅 `--exploratory` 可复现未授权探索性诊断，永不授权正式 Test |

日志：`runs/q1_r2_2/clean_github_guard_formal.log`、`clean_github_guard_cdev.log`。验收还确认：`gate_b.json passed=false`、规范 `runs/q1_r2_2/dev/gate_c.json` 不存在、`aborted_formal_attempt/ABORTED.md` 存在。

注：`verify_regeneration.py` 会在其运行目录写 `regeneration_record.json`（elapsed/matches 字段更新），因此验收后在克隆中执行了 `git checkout -- runs/q1_r2_2/regeneration_record.json` 恢复验收提交的字节状态；再次 `git status --porcelain=v1` 为空。克隆测试过程中生成的 `__pycache__` 为 `.gitignore` 忽略项，不影响工作树清洁状态。

## 4. 不声称的事项

- 干净克隆/测试通过不等于 Q1-R2.2 认知门槛通过：B 冻结门仍 false，C 未授权，正式 Test 未运行。
- 本验收提交为 Q1-R2.2 工程交付（含失败与探索性记录）；不是正式 Test checkpoint 验收，不存在正式 Test checkpoint。
- 此记录文件本身在验收提交 `06c926f` 之后加入并单独推送；其余被验收的代码、JSON、日志、文档均来自该 GitHub 提交。
