# CLEAN-CLONE-VERIFICATION.md — Q1-R2.3 干净克隆验收记录

**状态**：待本机 Git 提交/推送后从 GitHub 干净克隆执行并回填。

计划验收：
1. 从 `https://github.com/2806577488/MDL` 全新克隆已提交的 Q1-R2.3 提交，记录 commit hash 与初始干净工作树。
2. bundled Python 与 torch 环境分别运行全量 unittest，记录通过数/skipped。
3. 验证阶段门拒绝 `--stage test`（Task 2 gate false；无正式 Test 目录）；验证 Task 3 test 同样被拒。
4. 在干净克隆中运行 `tools/q1_r2_3_verify_regeneration.py`，核对两次生成/重放一致；核对核心 JSON 状态。
5. 记录日志与最终提交；若 GitHub 访问失败如实记录。
