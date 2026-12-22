# Q1-R2.2 索引与状态（对象发现、经验分解与自主感知失败定位）

**日期**：2026-12-22。**合规最终状态：B 冻结阶段门失败 → C 未授权 → 正式五种子 Test 未运行。** 旧 Q1-R2.1 的失败报告、checkpoint、结果全部保留未改。

## 先读什么

1. [Q1-R2.2-REPORT.md](Q1-R2.2-REPORT.md)：最终工程报告、状态、要求回答的问题、协议偏离披露。
2. [Q1-R2.2-BASELINE-AUDIT.md](Q1-R2.2-BASELINE-AUDIT.md)：旧失败复现与数据审计。
3. [Q1-R2.2-PROTOCOL.md](Q1-R2.2-PROTOCOL.md)：训练前冻结协议与门槛。
4. [OBJECT-IDENTIFIABILITY-REPORT.md](OBJECT-IDENTIFIABILITY-REPORT.md)：A 完整场景 vs B Oracle 裁剪诊断；B 冻结门 false。
5. [OBJECT-DISCOVERY.md](OBJECT-DISCOVERY.md)：未授权探索性 C_ctf1（工程先验，不是学习得到的自主发现；不作验收证据）。
6. [OBJECT-CONTINUITY-REPORT.md](OBJECT-CONTINUITY-REPORT.md)：Task 4 未进入/尚未实现；仅探索性限制说明。
7. [Q1-R2.2-PROTOCOL-AMENDMENT-02-D1-REVOKED.md](Q1-R2.2-PROTOCOL-AMENDMENT-02-D1-REVOKED.md)：D1 事故与撤销、正式 Test 中止。
8. [Q1-R2.2-IMPLEMENTATION-NOTES.md](Q1-R2.2-IMPLEMENTATION-NOTES.md)：探针 mask 澄清、fallback、中心相关、资源缺口等实现注记。

## 一句话结果

- 旧 `S3_SIL/D_online` 失败已可靠复算：**5 个旧 checkpoint，620 个字段最大差 0.0**；base 形状 BA 31.00%，形状 AUROC 0.5017，ARI −0.0073，roll 未见环境 25.75%，仍全部未过。
- A 完整场景 base 形状 BA **26.88%**；B Oracle 裁剪 **89.25%**（bg/size/position 86.50/87.63/90.63%，5-NN 87.88%，ARI 0.3909）——隔离对象后现有目标能学出强形状；但深度不变量（rotation BA 47.25%、occlusion 49.13%、颜色/组合检索弱）仍未解决。
- B 的冻结六项活门 4/6 通过，`shape_pair_auroc=0.7423<0.75`、四套件检索均值 `0.3594<0.40` → `gate_b.json passed=false`。
- 曾错误启用事后偏离 D1 并运行探索性 C_ctf1（dev 5 种子 base 90.62%）；独立审查否决后 **D1 撤销、C 记录标 unauthorized、正式 Test 在首个 seed 完成前中止**。探索性 C 不是验收证据；“模型自主发现对象”仍是尚未实现/未证明。
- **正式 Test 未运行，无正式 checkpoint/Test 指标；Task 4 未进入/尚未实现。**

## 产物路径

- 引擎：`mdl/q1_r2_2/{protocol,stats,audit,regions,conditions,evaluate,gate_logic,gating}.py`。
- 工具：`tools/q1_r2_2_{baseline_audit,baseline_retrain,train,aggregate,verify_regeneration}.py`。
- 测试：`tests/test_q1_r2_2.py`（16 项）；全量测试日志 `runs/q1_r2_2/full_tests.log`。
- 结果：`runs/q1_r2_2/summary.json`（最终状态聚合）、`baseline_audit.json`、`baseline_retrain.json`、`regeneration_record.json`、`environment.json`。
- A/B 诊断：`runs/q1_r2_2/dev/{A_full_scene,B_oracle_crop}_summary.json` 及各 seed checkpoint/metrics/config。
- 探索性 C：`runs/q1_r2_2/dev/C_ctf1*`，已标 `unauthorized_exploratory_only`；规范 `gate_c.json` 不存在。
- 误启动中止残留：`runs/q1_r2_2/aborted_formal_attempt/`（`ABORTED.md`；不可作为结果）。
- 干净克隆/固定种子重生成证据：`docs/q1_r2_2/CLEAN-CLONE-VERIFICATION.md`、`runs/q1_r2_2/regeneration_record.json`。

## 关键文件上的状态标记

- `runs/q1_r2_2/dev/gate_b.json` → `passed: false`（保留原冻结结果；已补齐协议/种子/步数来源元数据，不改变判定）。
- `runs/q1_r2_2/dev/C_ctf1_unauthorized_gate.json` → `passed: true` 仅探索性；`authorized:false, exploratory:true, valid_for_stage_gate:false`。
- `runs/q1_r2_2/summary.json` → `compliance_status: B_FROZEN_GATE_FAILED_C_NOT_AUTHORIZED_FORMAL_TEST_NOT_RUN`。
- 正式 Test 门工具：`mdl/q1_r2_2/gating.py` 要求 B/C 两个有效、非探索性、完整五种子、900 步门；当前 `formal_test_allowed=False`。
