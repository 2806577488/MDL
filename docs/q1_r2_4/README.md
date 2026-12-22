# Q1-R2.4 索引与状态（主动观察贡献分解与感知信息效率验证）

**日期**：2026-12-22。**最终判定**：五策略 A/B/C/D/E 已实现；Task 1 审查与控制器拆分通过；两验证种子 Stage1 完成并在 Test 前冻结（E `z*=1.0`）；五正式种子 Test 已完成。固定匹配缩放 E 未复现 D；动态仅缩放 B 在 Canonical 视图接近 D；Pan-only/组合收益未达预注册标准；Full Frame 全部≈随机、几何/功能/连续性不支持 → **按停止条件建议停止当前主动观察路线**。不能声称模型已学会主动观察或形成稳定对象认知。

## 先读什么
1. [Q1-R2.4-REPORT.md](Q1-R2.4-REPORT.md)：最终工程报告、六个问题的直接回答、预算/资源、停止依据。
2. [D-CONTROLLER-AUDIT.md](D-CONTROLLER-AUDIT.md)：原 D 完整调用链 8 问、Zoom/Pan 拆分与逐动作等价证明。
3. [Q1-R2.4-PROTOCOL.md](Q1-R2.4-PROTOCOL.md)：运行前冻结的五策略/预算/两视图/规则。
4. [Q1-R2.4-FREEZE.md](Q1-R2.4-FREEZE.md)：Stage1 后、Test 前冻结的 E 匹配缩放与数值阈值。
5. [CAMERA-ABLATION-REPORT.md](CAMERA-ABLATION-REPORT.md)：Q1 放大、Q2 位置、Q3 组合、Q4 动态策略的直接比较。
6. [REPRESENTATION-COMPARISON.md](REPRESENTATION-COMPARISON.md)：Full Frame vs Canonical Object、Linear/5NN/AUROC/ARI/NMI/检索/有效秩/功能/连续性。
7. [OBSERVATION-EFFICIENCY.md](OBSERVATION-EFFICIENCY.md)：实际观察覆盖、可见像素、裁切、zoom 分布、触边等（Oracle 离线评分）。
8. [Q1-R2.4-IMPLEMENTATION-NOTES.md](Q1-R2.4-IMPLEMENTATION-NOTES.md)：实现口径、E 饱和/裁切限制、预算/资源、补充连续性说明与失败边界。
9. [CLEAN-CLONE-VERIFICATION.md](CLEAN-CLONE-VERIFICATION.md)：GitHub 干净克隆、测试、重生成验证。

## 关键数字速览（正式 Test，5 seeds 2501–2505 均值）

| 策略 | Canonical base 形状 BA（95% CI） | Full Frame base 形状 BA（95% CI） | Canonical AUROC | Canonical ARI | Functional roll BA | Test 可见率 / 裁切率 |
|---|---:|---:|---:|---:|---:|---:|
| A_fixed | 72.87% [65.06,80.68] | 28.87% [27.48,30.26] | .5653 | .1407 | 23.00% | 100% / 0% |
| B_zoom_only | 78.50% [74.96,82.04] | 27.75% [25.51,29.99] | .5494 | .0825 | 23.50% | 56.07% / 67.73% |
| C_pan_only | 81.13% [76.96,85.29] | 27.75% [24.34,31.16] | .5579 | .1062 | 25.88% | 100% / 0% |
| D_combo | **82.75% [78.21,87.29]** | 28.37% [26.14,30.61] | .5930 | .1119 | 22.75% | **98.05% / 2.84%** |
| E_matched_zoom (z*=1.0) | 73.12% [68.34,77.91] | 29.00% [26.90,31.10] | .5367 | .0390 | 25.63% | 35.33% / 87.47% |

- Q1：E 固定匹配缩放 73.12%≈A；B 动态仅缩放 78.50% 在 D 的 5pp 内（D−B +4.25pp），B−E +5.38pp CI [0.36,10.39]；按冻结规则“动态仅缩放足够解释 D 的大部分收益”；固定放大不足。B 可见帧率仅 56%、裁切 68%。
- Q2：C−A 均值 +8.25pp，但 CI [−1.45,17.95] 跨 0 → 未认定 Pan-only 独立价值。
- Q3：D−B +4.25pp（CI 跨 0）、D−C +1.62pp（CI 下界 .33>0 但 <5pp）→ 未认定组合收益。
- Q4：D−E +9.63pp CI [2.33,16.92] 预注册比较通过，但 E 在 zoom 上限 z*=1.0 饱和、仅 35.33% 可见、裁切 87.47%；D 相对最佳非主动 C 仅 +1.62pp；不能把差异归因为纯动态时机选择，更不能称学会主动观察。
- 停止触发：Full Frame 全部≈随机（D 28.37%，D−E −0.63pp CI [−4.88,3.62]）；D 几何 AUROC .593<.65、ARI .112<.15；D functional 22.75% [19.34,26.16] ≈chance；对象实例连续性 top1 1.77%≈chance（补充后验评估）。**建议停止当前主动观察路线；先解决表示几何/跨视角/功能重用。**

## 种子、预算与证据路径
- 独立种子：`s*1000+0..299/train`、`+300..399/val`、`+400..519/test`；Stage1 `s=2401,2402`；正式 Test `s=2501..2505`；五策略共享相同 seed 的场景，仅 camera 不同；E 的初始 zoom 固定为 z*=1.0（Stage1 validation 选定）。
- 正式 Test：25 run × (300 train+100 val+120 test) = **13,000 episodes / 104,000 动作位 / 117,000 观察**；含 stop/无对象帧。每 run 494,336 参数编码器、900 步、batch64、回放 57,600 次；人工语义标签/外部预训练/模拟/增强观察均 0；GPU RTX 5060、torch 2.9.1+cu130；run wall 13.7–19.4 s，VRAM allocated≈196–199 MB，**RSS 未采集**。E 选择只用 Stage1 validation 渲染（1800 D + 37,800 E 候选，另行计数）。
- 数据/代码/报告：`mdl/q1_r2_4/`（protocol、controllers、experience、efficiency、probes、evaluate、model、continuity）、`tools/q1_r2_4_*.py`、`tests/test_q1_r2_4_*.py`、`runs/q1_r2_4/stage1/`、`runs/q1_r2_4/test/`、`runs/q1_r2_4/regeneration_record.json`、`runs/q1_r2_4/full_tests*.log`。旧 Q1-R2.3/R2.2/R2.1 产物保持未改。
- 测试：全量 **252 tests OK**（torch skipped=1；bundled skipped=10）。固定种子重生成两代一致、重放一致、数组逐字节一致、same_scene_as_A 全 True。
