# CLEAN-CLONE-VERIFICATION.md — Q1-R2.5 干净克隆验收记录

**状态**：待提交/推送后从 GitHub 全新克隆执行并回填。

计划验收：
1. 提交 Q1-R2.5 代码、dev 表示/评估 JSON、D1 checkpoint、报告、日志与测试到 GitHub `2806577488/MDL`；记录最终 commit。
2. 在 `workspace/MDL-github-clean-r25` 干净克隆；核对 HEAD/工作树。
3. 两个环境运行全量 unittest、新增 R2.5 env 测试、doc links。
4. 干净克隆中运行 `q1_r2_5_verify_regeneration.py`、`q1_r2_5_gate.py`，核对 Stage A audit、Stage B 全 failure、无 FROZEN/无 Test 目录，验证 `--stage test` 命令被拒。
