# C_ctf1 开发运行状态：未获授权，仅探索性

本目录下 `C_ctf1/` 的 5 个开发种子（1001–1005）是在错误启用 D1 后完成的，**不是冻结阶段门的有效通过证据**。

- B 冻结阶段门：`gate_b.json → passed=false`；
- 原协议：B 未全通过 → 不启动 C；
- D1 已撤销，见 `docs/q1_r2_2/Q1-R2.2-PROTOCOL-AMENDMENT-02-D1-REVOKED.md`；
- `gate_c.json → passed=true` 仅是这次探索性运行的计算结果，不能用于放行正式 Test。

保留原因：不删除已经产生的真实计算记录；为下一轮提供“Oracle/低层工程先验区域下形状学习明显改善”的探索线索。任何引用都必须同时写明“未获协议授权”和“非学习得到的自主对象发现”。

正式 Test 没有完整结果：`runs/q1_r2_2/aborted_formal_attempt/`。
