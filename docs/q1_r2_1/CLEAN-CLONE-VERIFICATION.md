# Q1-R2.1 GitHub 干净克隆验收记录

**日期**：2026-12-20。**远端**：https://github.com/2806577488/MDL (`main`)。

## 快照信息（被验收的代码/结果 commit）

- **代码/结果 commit**：`7520629c8b55d9bc3431027667a39dc8acd2c731`（`Q1-R2.1 round 1: limited-interaction online representation study (formal gates failed), Q2 prep, Q3 OPAL calibration`）。
- **跟踪文件数**：**273**（GitHub 精简快照，clone 统计与本地 staged 一致）；约 66.0 MB；包含 Q1 验证（6 个失败候选 checkpoint）、正式 5 种子 C/D checkpoint（10 个，约 30 MB）、Q2/Q3 代码/文档/结果；不含 `.venv`、生成帧/PNG 数据、缓存或临时脚本。
- 本记录文件本身是随后的小文档 commit；不改变代码、模型或结果。

## 干净克隆实际执行的验收

在 `C:\Users\Administrator\Documents\deepseek-harness\default-workspace` 以公开 HTTPS **重新 `git clone --depth 1 https://github.com/2806577488/MDL.git`** 到临时目录，然后在该目录（**只用克隆中的文件**，bundled Python 3.12.14；无 `.venv`、无本地 `runs/phase0c/.../data`）：

1. **Q1/Q2/Q3 专项测试**（`python -m unittest tests.test_q1_stream tests.test_q2_experience_prep tests.test_q3_calibration -q`）：
   - `Ran 59 tests in 2.653s — OK`（Q1 流 9 + Q2 准备 40 + Q3 校准 10）。exit 0。
2. **全量 unittest discover**（`python -m unittest discover -s tests -q`）：
   - `Ran 210 tests in 40.758s — OK (skipped=6)`。exit 0。
   - skipped=6 说明：5 项为本仓库一贯的旧 torch 模型测试（bundled Python 无 torch 自动跳过；本地 `.venv` 下全量 210 OK）；1 项是 R1 registry 的真实 Phase0C 可见数据往返测试（依赖本地生成数据、按设计不提交到精简仓库；有数据时本地会运行）。
3. 未在克隆中重新执行 O1/Q1 GPU 训练（PyTorch+CUDA 训练 5 种子/全部候选需重新花费 GPU 时间）；克隆验收覆盖所有可执行的数据/模型导入/评估辅助/独立测试。Q1 GPU 实际运行的配置、种子、checkpoint、metrics/logs 均已提交在 `runs/q1/`，并在原机按报告命令实际运行过。

## 额外本地验证（非克隆）

- Q1/Q2/Q3 文档中的数字均来自本机实际运行的脚本/JSON（`runs/q1/`、`runs/q2/`、`runs/q3/`）；本地全量 bundled `Ran 210 tests — OK (skipped=5)`，本地 `.venv` `Ran 210 tests — OK`。
- 干净克隆中可执行的数据生成/测试均不依赖未上传的本地文件（除已明确 skip 的 Phase0C 生成数据测试与 torch 测试）。

## 注

- Git 快照保留了 Q1 的失败模型（包括最低 seed1101/1102）与 Q2/Q3 独立交付；没有删除负面结果或将其改成通过。
- Q1 结论仍为 **失败（G1–G5 全 false）**；干净克隆测试通过只证明工程可复现/可执行，不改变 Q1 的研究结论。
