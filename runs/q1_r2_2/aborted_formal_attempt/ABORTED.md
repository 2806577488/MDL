# ABORTED — 未完成的正式 Test 尝试（不得作为正式结果）

该目录仅保留 2026-12-22 在错误放行后启动的正式 Test 残留物：

- `C_ctf1_regions.json`：Test 探针的区域统计（在读取到 C seed 结果之前写出）；
- `C_ctf1/seed-1101_config.json`：seed-1101 配置；
- 无完整 seed 指标、无正式 checkpoint、无五种子结果。

中止原因：独立审查确认 B 冻结阶段门 `passed=false`，D1 放宽冻结门不合规。任务在第一个 seed 尚未训练完成时被终止。

该目录中的所有内容**不得进入正式报告的数字、门槛核算、成功声明或 checkpoint 列表**。保留文件只为可审计，不作为可复现正式结果。

参见 `docs/q1_r2_2/Q1-R2.2-PROTOCOL-AMENDMENT-02-D1-REVOKED.md` 与 `runs/q1_r2_2/dev/review_d1_revoked.json`。
