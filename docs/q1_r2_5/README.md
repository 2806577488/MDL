# Q1-R2.5 索引（对象表示形成与持续性学习）

**日期**：2026-12-22。**最终判定**：Stage A 多对象连续环境/可辨识性审计通过；Stage B（dev seeds 2601/2602）A/B/C/D 已运行，但 G1–G6 全部失败 → **Stage C 正式五种子 Test 未运行**（无 FROZEN.json、无正式 Test checkpoint/metrics）。D 未形成稳定对象身份/状态分离/历史恢复/功能复用；按协议停止，不改阈值。

## 先读
1. [Q1-R2.5-REPORT.md](Q1-R2.5-REPORT.md)：最终报告、H1–H5、失败定位、资源/预算。
2. [MULTI-OBJECT-EXPERIENCE.md](MULTI-OBJECT-EXPERIENCE.md)：环境与 Stage A 审计。
3. [OBJECT-REPRESENTATION-BASELINE.md](OBJECT-REPRESENTATION-BASELINE.md)：A_global / B_ctf1 / C_oracle / D 及门槛表。
4. [OBJECT-CENTRIC-REPRESENTATION.md](OBJECT-CENTRIC-REPRESENTATION.md)：D0 槽塌缩失败、D1 正式候选与结果。
5. [OBJECT-CONTINUITY.md](OBJECT-CONTINUITY.md)：身份检索、ID Switch、遮挡/离开恢复、歧义/不确定性。
6. [OBJECT-FUNCTIONAL-TEST.md](OBJECT-FUNCTIONAL-TEST.md)：对象重识别、遮挡恢复、状态预测。
7. [Q1-R2.5-PROTOCOL.md](Q1-R2.5-PROTOCOL.md) · [Q1-R2.5-IMPLEMENTATION-NOTES.md](Q1-R2.5-IMPLEMENTATION-NOTES.md) · [CLEAN-CLONE-VERIFICATION.md](CLEAN-CLONE-VERIFICATION.md)。

## 关键结果速览（dev 2 seeds 均值；validation 100 eps/seed）

| 方法 | 区域 Recall@IoU .5 | Mean IoU | 像素 ARI | 身份 Rank-1 | Identity AUROC | 硬同外观 Rank-1 | 历史恢复 | 清晰 stable 覆盖 | 歧义 forced / 保留 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_global | 0% | .0555 | .0019 | **86.52%** | .8738 | 79.86% | 87.95% | 51.79% | 64.39% / 35.61% |
| B_ctf1（工程先验） | **95.36%** | **.9356** | **.9289** | 37.90% | .9174 | 38.26% | 94.52% | 8.14% | 1.52% / **98.49%** |
| C_oracle（仅诊断） | 100% | 1.000 | 1.000 | 33.04% | .8157 | 35.39% | 98.89% | 16.43% | 0% / 100% |
| **D1 = D_motion（正式）** | **25.03%** | **.2441** | .3770 | 37.51% | .9026 | 33.08% | **35.43%** | **7.46%** | **2.27% / 46.97%** |
| Raw pixel（Oracle 裁剪；评估基线） | — | — | — | 53.98% | .9461 | 51.50%* | — | — | — |

- Stage B 阈值（G1–G6）全部未过：G1 区域 recall/IoU 绝对不足；G2 Rank-1/覆盖/相对 raw/A 不足；G3 hard twins 不足；G4 历史恢复与相对外观不足；G5 候选保留/清晰覆盖不足；G6 两 seed 不稳（region recall 差 .367）。`runs/q1_r2_5/dev/gate_stage_b.json`。
- D0（slot attention 3+1 槽）槽塌缩：D0 recall/IoU=0、无候选；证据在 `runs/q1_r2_5/dev/D0_slot_attempt/`；D1 是 Stage B 内一次替代，不是端到端身份/状态分离；使用学习型时序变化对象性 + 共享 A 编码器 + 公共 tracker。详细披露见实现注记。
- 功能：对象重识别失败；遮挡/离开恢复失败（.354 vs .277 appearance-only，+7.77pp<.10 门槛）；状态预测 RMSE .03549 vs persistence .03560（+0.33%），失败。
- Stage A：162 audit episodes；9 计划各 18；2/3 对象 116/46；95/162 有同外观对；18/18 ambiguous swap 交换/不交换渲染相同；18/18 crossing 有实际 mask 重叠；隔离/固定相机/预算/确定性/重现全通过。
- 预算：dev 2 seeds×{A,B,C,D1}（+D0 尝试），每 run train 300 eps/2400 动作位/2700 观察/900 更新；无扩数据/扩预算；人工语义标签/外部预训练/模拟/增强=0；fixed camera；RTX 5060、torch 2.9.1+cu130；无 RSS 采集。全量 **257 tests OK**（torch skipped=1；bundled skipped=10）；固定种子环境重生成两代一致；正式 Test 未运行（无 FROZEN/无 test checkpoint）。

## 证据路径
- 代码：`mdl/q1_r2_5/{env,protocol,global_train,slot_model,motion_model,evaluation,__init__}.py`；工具：`tools/q1_r2_5_{env_audit,train_representations,evaluate,gate,functional,verify_regeneration}.py`；测试：`tests/test_q1_r2_5_env.py`。
- 结果：`runs/q1_r2_5/{env_audit.json,env_audit.log,dev/,regeneration_record.json,full_tests*.log}`。正式 Test：`runs/q1_r2_5/test` **不存在**；`runs/q1_r2_5/dev/FROZEN.json` **不存在**。
