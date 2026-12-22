# Q1-R2.3 索引与状态（主动感知与视点控制学习）

**日期**：2026-12-22。**最终判定：Task 1 环境验收通过；Task 2 部分成功但开发阶段门失败（AUROC/几何未过）；Task 3 开发诊断失败；Task 4、Level 2、正式 Test 未进入/未运行。** 旧 Q1-R2.1/Q1-R2.2 全部保留未改。

## 先读什么
1. [Q1-R2.3-REPORT.md](Q1-R2.3-REPORT.md)：最终报告、阶段门、失败定位与交付清单。
2. [Q1-R2.3-PROTOCOL.md](Q1-R2.3-PROTOCOL.md)：冻结协议、预算、四策略与门。
3. [CAMERA-CONTROL.md](CAMERA-CONTROL.md)：Task 1 环境接口与验收（已通过）。
4. [ACTIVE-OBSERVATION-REPORT.md](ACTIVE-OBSERVATION-REPORT.md)：Task 2 四策略比较（部分成功/门失败）。
5. [SENSORIMOTOR-CALIBRATION.md](SENSORIMOTOR-CALIBRATION.md)：Task 3 动作—视觉预测（dev 失败）。
6. [CROSS-VIEW-OBJECT-REPORT.md](CROSS-VIEW-OBJECT-REPORT.md)：Task 4 门控未进入/尚未实现。
7. [ACTIVE-PERCEPTION-POLICY.md](ACTIVE-PERCEPTION-POLICY.md)：Task 5 A–D 策略比较；EIG 未实现。
8. [Q1-R2.3-IMPLEMENTATION-NOTES.md](Q1-R2.3-IMPLEMENTATION-NOTES.md)：pilot 排除、D 工程先验、评估视图选择、资源缺口。
9. [CLEAN-CLONE-VERIFICATION.md](CLEAN-CLONE-VERIFICATION.md)：GitHub 干净克隆、测试与门拒绝记录。

## 一句话结果
- 摄像机 pan/zoom/stop、回放、预算与 Oracle 隔离 **已实现/已验证**：1,560 episodes 的对象状态不可变 1560/1560、轨迹一致 1560/1560、重放 542/542、视野外纯背景 3210/3210。
- 四策略 A/B/C/D ×5 种子、每 replicate 300 episodes/2400 动作位/2700 观察（validation 100/800/900；开发探针 offset +2000，val seeds 34000–34099）。
- D（uncertainty-footprint 主动控制器，工程先验，不是学成策略）在主评估视图（固定 zoom=0.75、仅 Oracle 位置居中）base 形状 BA **77.88%** vs A 61.75%/B 63.37%/C 54.87%；D−A +16.13pp、D−B +14.51pp；训练对象可见像素 1158.1 vs A154.4，in-view 97.12% vs B57.15%/C70.0%。**正面信号：主动控制确实带来更多有效观察与更高线性形状可读性。**
- 但 D 形状 pair AUROC **0.5880<0.65**、形状 k-means ARI **0.0705<0.15**；默认全场景探针 24.13%≈随机；rotation 44.0%、occlusion 33.75%。Task 2 冻结门 **10/12 通过 → 失败**；不运行正式 Test、不进入 Task 4/Level 2；不复用失败结果来宣称主动感知成功。
- Task 3 `SensorimotorNet`（623,395 参数，5 seeds）开发失败 0/3：next-frame MSE 比 copy-current 差约 3×、状态 MAE 0.0676、变化幅度相关 0.079；无正式 Test。Task 4 门控尚未实现；EIG lookahead 尚未实现。

## 产物路径
- 代码：`mdl/q1_r2_3/{protocol,camera,policies,experience,probes,model,evaluate,gate_r23,sensorimotor,stats_r23}.py`。
- 工具：`tools/q1_r2_3_{camera_audit,train,aggregate,sensorimotor,verify_regeneration}.py`。
- 测试：`tests/test_q1_r2_3.py`（18 项，无需 torch）、`tests/test_q1_r2_3_sensorimotor.py`（2 项，torch 环境）；全量 246 项 OK（torch skipped=1；bundled skipped=8）。
- 结果：`runs/q1_r2_3/camera_audit.json`；`runs/q1_r2_3/dev/`（Task2 5 seeds ×4 策略的 checkpoint、metrics、gate、聚合、日志）；`runs/q1_r2_3/sensorimotor_dev/`；`runs/q1_r2_3/datasets/C_random_dev_{train,val}.npz`；`runs/q1_r2_3/regeneration_record.json`；`runs/q1_r2_3/full_tests*.log`。
- Pilot 工程日志：`runs/q1_r2_3/pilot_audit/`（仅摘要/日志；pilot checkpoints 被 .gitignore 排除、不作为结果）；见实现注记。
- 正式 Test：**未运行，无正式 Test checkpoint/指标**（`runs/q1_r2_3/test/` 不存在）。仅有 Task2/Task3 dev checkpoint。
