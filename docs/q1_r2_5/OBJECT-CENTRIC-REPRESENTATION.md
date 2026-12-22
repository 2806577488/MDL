# OBJECT-CENTRIC-REPRESENTATION.md — Q1-R2.5 对象中心表示候选（D）

**日期**：2026-12-22  
**状态**：**部分实现 / D0 失败 / D1（正式主候选 D_motion）已实现并运行 / Stage B 门槛失败；未进入正式 Test**。  
**代码**：`mdl/q1_r2_5/slot_model.py`（D0 尝试）、`mdl/q1_r2_5/motion_model.py`（D1 正式候选）、`mdl/q1_r2_5/evaluation.py`（候选与公共 tracker 接口）。  
**证据**：`runs/q1_r2_5/dev/representations/ckpt/D_motion/`、`.../train_metrics/D_motion/`、`runs/q1_r2_5/dev/eval/D_motion/`、`runs/q1_r2_5/dev/D0_slot_attempt/`、`gate_stage_b.json`。

## 1. D0（slot attention 对象槽；失败尝试，不是正式 D）

- 设计：无监督 slot attention（3 对象槽+1 背景槽，64 维，CNN 20×20 tokens，3 次迭代），重建损失+槽使用正则/时间转移项；**不含 Oracle 区域/身份/类别**。
- 训练结果：第一版（无空间 decoder）900 更新后 argmax 注意力约 **96% 像素**落入背景槽，其余槽只占左边界细条；用“每槽空间 decoder + 槽边际 KL”重试后，仍仅约 2 个槽主导 argmax（5790/600 像素左右），对象槽未覆盖对象。训练重建损失很低但对象未被发现——典型的槽塌缩/退化解，而不是“学会了对象”。
- 评估（归档 `dev/D0_slot_attempt/eval/`）：区域 recall=0、mean best IoU=0；没有任何候选与 GT 的 IoU≥0.30，因此身份 retrieval 无样本（Rank-1=None/coverage=0）。这不是可接受的对象中心候选。
- 结论：**D0 实现失败，不能作为正式结果/成功依据**；保留失败证据，仅作诊断。没有继续堆叠更多槽位网络；在 Stage B 内仅做了一次候选替代（见下）并冻结。

## 2. D1 正式候选（`D_motion`）：学习型时序变化对象性 + 共享视觉编码

### 2.1 实现

- **对象性网络 `MotionObjectnessNet`**（`motion_model.py`）：3 层 CNN 编码（3→32→64→64，stride 2/1）+ 转置卷积解码到 80×80 单通道前景 logits；**97,681 参数**。无 Oracle/身份/类别/坐标/真实 mask 输入。
- **自监督信号**：只用 learner-visible 连续帧 `|frame_t − frame_{t−1}|`（max-channel diff >12）作为时序像素变化目标；经开闭/膨胀后形成软前景监督（无背景变化的整帧突变用面积阈值>30%过滤）；**不是 CTF-1 的前景生成结果，也不是 Oracle mask**。这是手工设计的时序变化自监督目标，必须作为人工先验披露——它帮助 D 学“哪里在变”，不等于学会对象身份。
- **训练**：同一 300 train episodes（2400 动作位/2700 观察），900 次更新×32 帧、回放 28,800 帧样本；BCEWithLogits（pos_weight=4）+ 0.5 Dice；AdamW lr=1e-3/wd=1e-4；无人工标签；train wall 7.5–7.9 s/seed；峰值 allocated≈119 MB、reserved≈168 MB；目标缓冲项 4,632/4,634；loss 1.269→.457 / 1.284→.526。无早停/额外预算。
- **对象候选**：推理时对单帧预测前景概率，阈值 0.5 → 开闭 → 连通域 → 面积≥12，最多 4 个候选；输出：
  * `object_token`：**A 全局 S3 编码器**对候选裁剪（80×80）的 64 维嵌入（共享 A 的编码器；不是新训练的对比/身份头）；
  * `existence/visibility confidence`：候选区域内平均前景概率（存在置信度）；可见程度由 mask 面积/bbox 状态报告；
  * `mask/soft attention region`：学习到的前景组件 mask；
  * `state_representation`：由 mask 计算的中心 `(cx,cy)`、宽高 `(w,h)`、面积；速度/方向/生命周期由公共在线 tracker 维护；
  * `identity_status`：跟踪器输出 `stable / uncertain / unknown` 与 `candidate_track_ids`（top-2 margin 机制）；**这是通用 tracker 的机制，不是 D 端到端学到的身份不确定性**。
- **D1 没有**：学习得到的身份/状态分离头、端到端槽匹配/记忆、专用不确定性校准；槽号不作身份；D1 的对象候选由当前帧对象性网络产生，跨帧关联由 tracker 的嵌入+位置/速度记忆完成（与 A/B/C 共用接口）。

### 2.2 验证结果（dev seeds 2601/2602；mean）

| 指标 | D1 结果 | 说明 |
|---|---:|---|
| 区域 Object Recall@IoU≥0.5 | **25.03%** | seed2601 6.66% / seed2602 43.39%；低于门槛 55% |
| 区域 Mean Best IoU | **0.2441** | seed2601 .1197 / seed2602 .3686；低于门槛 .45 |
| 像素聚类 ARI | 0.3770 | A .0019 / B .9289 / C 1.0 |
| FG/BG 像素准确率 | 96.95% | 前景大面积/边界块导致高 FG 准确率不等于对象召回 |
| 身份 Rank-1（候选嵌入） | **37.51%** | 门槛 65%；低于 A 86.52% 与 raw 53.98%；覆盖仅 37.15% |
| Identity AUROC | **0.9026** | 高于门槛 .80；说明排序有一定信息，但 Rank-1/覆盖失败且 raw .9461 更高 |
| 硬同外观 Rank-1 / AUROC | **33.08% / .7360** | 门槛 .60 / .75；均未过 |
| ID Switch rate | 4.20% | ≤30% 通过（在已匹配对中；受 37% 覆盖率限制） |
| 历史恢复 / appearance-only | **35.43% / 27.66%** | 恢复门槛 .60；history−appearance=+7.77pp <10pp；appearance-only 也低 |
| 清晰帧 stable coverage | **7.46%** | 门槛 50%；多数匹配状态为 unknown/uncertain，stable 输出不足 |
| 清晰帧 wrong-confident | 5.93% | ≤15% 通过，但属保守拒绝/低覆盖，不能单独当成功 |
| 歧义强制 singleton / 候选保留 | **2.27% / 46.97%** | forced 门槛≤20% 通过；retention 门槛≥80% 未过；歧义后大多未知/丢失而非保留两个候选 |
| 两 seed 稳定性 | 差 **0.3673**（region recall） | seed2601 差、seed2602 较好；未过 .15 稳定门槛 |

**D1 的 Stage B 判定：G1–G6 全部失败**（见 `OBJECT-REPRESENTATION-BASELINE.md` §3 / `gate_stage_b.json`）。D1 高于 A 的区域发现（A网格 recall/IoU 0）部分成立，但 D1 的绝对区域/身份/覆盖/稳定性均远未达标；相对 A 的身份 Rank-1 也远低。 **不能声称 D 形成了稳定对象表示或学会自主对象发现。**

## 3. H1–H5 与 D 的对照（摘要）

| 假设 | D1 证据 | 判定 |
|---|---|---|
| H1 跨状态内部关联 | AUROC .9026 有排序信息；Rank-1 .375、coverage .372、ID switch .042 只在匹配对；不能支撑稳定关联 | **未支持/部分弱信号** |
| H2 对象/背景分离 | FG 像素准确率 .9695，但区域 recall .250、IoU .244；B CTF .954/.936；D 的 FG 高源于粗糙区域/背景分类，不等于对象分离质量 | **未支持** |
| H3 身份/状态分离 | D1 身份向量是 A 编码器裁剪，状态为几何 mask 统计；未学成不变身份；AUROC vs Rank-1 冲突；无状态敏感性定量分离证据 | **未实现/未支持** |
| H4 相似实例区分 | 硬同外观 Rank-1 .3308、AUROC .736；B .383/.804、C .354/.731 也弱；D1 未过 | **未支持** |
| H5 经验复用/功能 | 身份检索 coverage/Rank-1 失败；history recovery .354；state prediction RMSE .03549 vs persistence .03560（+0.33%）；无新任务复用证据 | **未支持** |

## 4. 局限

- D1 是**学习型区域提议 + 通用视觉编码**，不是完整端到端的对象槽/记忆/身份分离；其“对象性”由时序变化自监督驱动，不能等同于“身份恒常性”；公共 tracker 的稳定/不确定状态也不是 D1 学到的。
- 两 seed 表现极不稳定（尤其 seed2601 对象性差）；未达稳定门槛；不得选最好 seed 单独报告。RSS 未采集；无 FROZEN、无正式 Test。
- 本轮只保留 D1 作为正式主方案；D0 是失败诊断；没有继续扩大架构/损失搜索。
