# EXPERIENCE-MEMORY.md — Phase 0D-R1 Task R6 记忆与持续认知验证

## 0. 结论

**状态：经验/来源记忆核心已实现并实际运行；已通过独立测试；在上一轮真实失败（OPAL seed602 形状过度分割）上完成一次证据召回修正，效果显著（96.25%→100%）。**

但请同时看限制：这是 **OPAL 手工特征**上的机制验证，不是 R2 可学习表示上的概念纠错；只有一个 seed602 案例，合并阈值是在看到该案例的几何后选的（后验机制验证，非预注册盲测）；R2/R4 新概念链路中的记忆回放纠错尚未完成。

## 1. 经验记忆设计（`mdl/r1/memory.py`）

`ExperienceMemory`：
- 每条经验记录：`id`、`provenance`（来源/流/seed/index 等）、`frame_sha256`、`has_raw`、`action`、`sensors`、`concept_links`（概念成员/关系）、`tags`（如 counterexample/merge_evidence）、`kind`；
- **原始经验可恢复**：有界 anchor 帧（默认最多 48 条；本案例 921,600 B raw uint8）直接保存原始 80×80×3 帧；其余记录通过注册的**确定性 regenerator**（provenance 里 `regenerator.kind/params`）按需重建；`get_raw` 强制重建后 sha256 与记录一致，否则抛 `RawExperienceUnavailable`。**哈希/有损摘要从不被当作原始经验的替代品**；
- `link_concept(record_id, concept_id, relation)` + `concept_index`；`tag(record_id, tag)` + `tag_index`；`recall_concept(cid,k)`、`recall_by_tag(tag,k)`、`get_raw`；
- 持久化：`save(dir)` → `records.jsonl`（每记录一行 JSON）+ `anchors.npz`（有界原帧）+ `state.json`；`load(dir)` 恢复记录/索引/anchor；**调用方必须在恢复后重新注册 regenerator**（本实验脚本已显式做，未注册时非 anchor 记录会正确报不可恢复错误，测试覆盖该错误）。

## 2. 实际运行（`tools/r6_memory_experiment.py`，bundled Python，seed602）

对象：Phase 0D-6 的 seed602 连续流（1700 条：batch1 2×2 → batch2 3×3 新属性 → batch3 4×4 新属性/相似形状 → batch4 4×4），OPAL 默认配置（color_tol 25、shape_tol 2.7、lr .05）。逐条经验记录 provenance（`continual_stream, seed=602, index=i`）到记忆；learning 使用 OPAL 原更新，记忆不参与学习，仅保存依据。

### 2.1 记忆/来源/恢复

| 指标 | 实测 |
|---|---:|
| 记录数 | **1700**（覆盖所有经验） |
| anchor 原始帧 | **48** 帧，921,600 B |
| `records.jsonl` | 727,042 B |
| `anchors.npz`（压缩） | 3,254 B |
| 原始帧恢复验证 | **1700 / 1700 成功**（anchor 或确定性再生成后 sha256 一致），0 失败；耗时约 1.8 s（含训练） |
| 重载 | `reload_ok=True`（记录数/ anchor 数一致），重载后抽样 12 条原始帧恢复全部一致 |
| 索引 | 9 个 concept id（4 色 + 5 形状原型；形状合并前）、`merge_evidence` 标签 70 条（最终最近分配下属于将被合并形状原型的记录；原 OPAL 历史计数为 36 是原型累计计数，不等于最终最近归属数） |

### 2.2 用召回的经验证据修正错误

OPAL 的 seed602 真实失败：4 个颜色原型但 **5 个形状原型**（应为 4 形状）；vocab4 测试 both=96.25%（5 类原型映射导致的误差，旧 0D 报告已记录）。

过程（脚本 `runs/r1/r6_memory_results.json` 有完整字段）：

1. 观察：5 个形状原型里，原型 0 与 2 的质心欧氏距离 **1.4318**（< shape_tol 2.7），历史计数 406 vs 36；其余原型对距离 ≥2.92；
2. **从记忆召回**两原型的最终最近邻证据记录（各取最近 24 条；其原始帧全部经 anchor/regenerator 恢复并重新提取 OPAL 特征）：
   - 原型 0 召回 24 条，质心范数 6.8180；原型 2 召回 24 条，质心范数 6.8195；
   - 两组证据质心距离 **1.1531**，远小于 shape_tol；原件对应计数 406 / 36；
3. 合并规则（阈值事先写进实验脚本）：若最近一对形状原型 `distance < 0.75 × shape_tol (=2.025)` 且 `min_count < 0.25 × max_count`，用计数加权合并质心、合并计数、把组合格子中旧下标映射到保留原型；本案例满足；
4. 结果：形状原型 **5→4**、composition cells **20→16**、vocab4 held-out 测试颜色 100%、形状 96.25%→**100%**、both 96.25%→**100%**；合并后保留原型计数 442。70 条经验记录被打上 `merge_evidence` 标签，可供审查追溯。

**意义**：这不是根据真值标签“改答案”，而是把先前保存的原始经验按 provenance 召回、重新编码，用两组证据的可分性/质心距离支持“原型 0 与 2 实际是同一类”的判断，再修正原型集合与组合映射；同时保留了修正依据的来源（records/tags/原始帧哈希）。

## 3. 与任务书 R6 条款逐项对照

| 要求 | 本轮结论 |
|---|---|
| 保存概念形成的依据 | ✅ 每条经验 provenance+frame hash+concept links；可保存/重载；支持按概念召回证据（OPAL 案例与 `ConceptLearner` 的 evidence 字段两套）。 |
| 保存关键反例 | ✅ 支持 `tags`（如 `merge_evidence`、`counterexample`）并按 tag 召回；本轮只打了 merge_evidence；**尚未**在 R2 概念流中自动识别并标记真正反例。 |
| 根据新经验召回相关旧经验 | ✅ `recall_concept` 按概念索引取最近记录并恢复原始帧；本案例召回 24+24 条用于修正；R2 概念流中概念形成失败，未做召回实验。 |
| 避免相似概念错误合并 | ⚠️ 合并规则包含 distance 与计数比例阈值，理论上避免把远/均衡类合并；**未做多案例验证**；种子 602 的合并改善了结果，但阈值选择看过该例（事后）。 |
| 利用旧经验修正新判断 | ✅ seed602 的 OPAL 原型修正；非 R2 嵌入上的概念修正，也不是在线增量中的自动触发（本轮是最终检查点时触发）。 |
| 避免新知识覆盖旧知识 | 0D/0D-R1 上：R2 背景适应显示旧 base 颜色 93.75→91.25%（轻降）；R4 概念流失败无法评价；记忆模块本身不修改学习器，故它不会导致覆盖；**持续学习中的旧知识保护未在本模块解决**。 |
| 支持中断恢复 | ✅ `ExperienceMemory.save/load` 单元测试 + 实际保存/重载一致；`ConceptLearner.save/load` 单元测试；但 `tools/r6_memory_experiment.py` 没有在训练中途暂停 OPAL 并恢复继续（OPAL learner 状态未保存）；完整学习流程中断续跑仍需接入。 |
| 不要求所有历史图像常驻内存，但不能用不可恢复摘要替代 | ✅ 有界 48 anchor 帧 + 确定性再生成；1700/1700 原始帧哈希一致恢复；未注册 regenerator 时正确报错（单测）；不是只存中心点/哈希。 |

## 4. 失败/未完成与风险

- **表示链路未闭环**：R4 在 R2 表示上的概念学习失败（见 CONCEPT-LEARNING.md）；所以 R6 只在 OPAL seed602 手工特征上做了纠错，不能写成“新感知概念已能靠记忆修正”。
- **单案例与后验规则**：只有 seed602 一个真实过分割；合并阈值 `0.75*shape_tol`、`minority<25%` 是看到分布后选择的；没有第二个盲测案例或多次随机；可能过拟合本案例。
- **合并会覆盖原型计数/统计**：`shape_counts`、`total_scalar_writes` 等未重新计算为最终一致状态；`evaluate` 只用均值和 composition，不影响本结果。需要后续统一审计。
- **可恢复性依赖 regenerator 可确定性重放**：跨程序需重新注册（已在脚本明确）；若 provenance/流生成器丢失，非 anchor 记录不可恢复——这是设计要求，不是可忽略的错误。
- 没有自动 counterexample 选择/旧经验主动召回触发；没有与 R4 ConceptLearner 的 replay 集成；没有多模态/关系/事件记忆；anchor 预算固定 48，值得做预算敏感性。
- **OPAL seed602 有 5 形状原型，本轮合并后的评估为 100%**：是合并后的原型数组直接替换旧 learner 并重映射 composition 后测得的，不是从头重新训练；原 0D 正式结果仍以原报告为准，本轮不改写旧结论。

## 5. 状态清单与复现

- **已实现/已实际运行**：`mdl/r1/memory.py`（provenance/anchor/regenerator/tags/concept links/save-load）；`tools/r6_memory_experiment.py` 实际运行 1700 条并输出结果/保存记忆。
- **已通过独立测试**：`tests/test_r1_core.py → MemoryTests`（anchor+regenerator 恢复与哈希校验、concept/tag 召回、save/load、缺失 regenerator 抛错）；实际运行的重载/抽样恢复也通过。
- **有实验结果但尚未充分验证**：seed602 证据合并修正（单案例、事后阈值；效果明确：96.25→100%）；记忆恢复机制（1700/1700；确定性依赖公开的 stream seed/代码）。
- **未实现/仅有设计**：R2 概念链上的记忆回放修正；自动反例发现；旧经验主动触发召回；完整训练中断续跑；长期记忆增长/压缩；多案例泛化验证。
- **当前问题**：R2 表示失败使“经验→概念→记忆→修正”闭环只打通了 OPAL 手工特征分支；需先修表示再重测 R6 全链路。

```bat
python tools\r6_memory_experiment.py
python -m unittest tests.test_r1_core -v
```

- 数据：`runs/r1/r6_memory_results.json`、保存的记忆 `runs/r1/r6_memory_seed602/`（records.jsonl / anchors.npz / state.json）、`runs/r1_r6_memory.log`、`runs/r1/r4_seed602_probe.log`。
- 代码：`mdl/r1/memory.py`、`tools/r6_memory_experiment.py`、`tests/test_r1_core.py`。
