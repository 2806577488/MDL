# CLEAN-CLONE-VERIFICATION.md — Q1-R2.2 干净克隆验收记录

**状态**：待本机 Git 提交后执行并回填。最终记录将包含克隆源、提交哈希、干净克隆路径、测试结果、阶段门拒绝验证与产物一致性。

计划验收项：

1. 从本机已提交的 Git 仓库/提交克隆到全新目录；核对工作树干净、提交哈希。
2. 使用 bundled Python（无 torch）运行新增 `tests.test_q1_r2_2` 与全量 unittest。
3. 验证 `runs/q1_r2_2/summary.json → compliance_status`、`gate_b.json → passed=false`、`C_ctf1_unauthorized_gate.json → exploratory/authorized/valid_for_stage_gate`。
4. 验证训练入口在无授权时拒绝 C dev 与正式 Test（无 `--exploratory`，或 Test 即使有探索性标志也拒绝）。
5. 验证旧 Q1 `S3_SIL` checkpoint/指标重载一致性（可用 torch 环境）与 `regeneration_record.json` 存在。
6. 如环境没有 GitHub 写凭证，记录“无法推送到 GitHub”，不伪造 GitHub 远端验收；本地干净克隆验收单独注明。
