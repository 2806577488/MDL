# CLEAN-CLONE-VERIFICATION.md — Q1-R2.4 干净克隆验收记录

**状态**：待提交/推送后从 GitHub 全新克隆执行并回填。

计划验收：
1. 提交 Q1-R2.4 代码、Stage1/Test 结果、JSON、checkpoints、报告与日志到 GitHub `2806577488/MDL`；记录最终 commit hash。
2. 在 `workspace/MDL-github-clean-r24` 全新克隆；核对 HEAD、干净工作树。
3. 两个环境运行全量 unittest、新 R2.4 测试与 doc links。
4. 干净克隆中运行 `q1_r2_4_verify_regeneration.py`；核对 FROZEN/source hashes、25 个 Test checkpoint、5 seeds 完整性、停止/阈值判决。
5. 记录日志与最终 docs-only 提交。
