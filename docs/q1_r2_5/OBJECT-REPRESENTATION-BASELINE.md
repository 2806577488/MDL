# OBJECT-REPRESENTATION-BASELINE.md — Q1-R2.5 A/B/C/D 基线与验证结果（Stage B）

**日期**：2026-12-22  
**状态**：已实现/已运行/独立测试通过；**Stage B 五种子正式 Test 未获授权（G1–G6 全未通过）**。  
**数据**：dev seeds **2601,2602** 的 validation 100 episodes（每 seed；每 episode 2–3 对象、8 动作位、9 观察）；每方法使用同一 300 train episodes/900 更新预算；不读取 test seeds 2701–2705。  
**证据**：`runs/q1_r2_5/dev/representations/`（checkpoints/train_metrics）、`runs/q1_r2_5/dev/eval/`（每 seed JSON、summary）、`runs/q1_r2_5/dev/gate_stage_b.json`。

## 1. 方法与预算（同一经验来源，不读 Oracle 训练）

| 组 | 实现 | 训练/接口 | 环境经验/更新 | 参数/资源 |
|---|---|---|---|---|
| A_global | R2.4 风格全图 S3_SIL 编码器；固定 2×2 网格作为对象接口（无学习型对象发现） | 300 train episodes 全帧；无 oracle | 300 episodes/2700 观察；900 更新×32 帧；回放 28,800 帧样本 | 编码器 494,336 + decoder 259,476 参数；train wall 9.1–9.7 s；峰值 allocated≈112 MB、reserved 126–149 MB |
| B_ctf1 | CTF-1 手工先验：边框 median 背景估计→颜色前景→开闭/连通域；多连通域（≤4）提议；A 编码器对裁剪编码 | 不额外训练；只读可见像素；人工工程先验 | 与 A 共享编码器/经验预算 | B 不另计学习；不是自主发现 |
| C_oracle | Oracle 可见 mask 裁剪（80×80，pad 1.16）+同一 S3 编码器 | 用 Oracle 对象裁剪训练（**仅诊断上界**）；不进入正式排名 | 300 episodes；crops_seen 5,872/5,927；900 更新；回放 28,800 裁剪 | 编码器 494,336 + decoder 259,476 参数；train wall 10.5–16.6 s；峰值 allocated≈112 MB |
| **D_motion（D1 正式主候选）** | **学习型时序变化对象性**：`MotionObjectnessNet` 从单帧预测前景 logits，监督来自 learner-visible 连续帧的像素变化（diff>12→开闭→膨胀；不是 Oracle，不是 CTF 前景目标）；候选=预测前景连通域；候选身份向量=A S3 编码器对候选裁剪的 64 维编码；跨时间跟踪/不确定性由公共在线 tracker 接口提供 | **无 Oracle 区域/身份/类别**；目标为可见帧自监督变化 | 300 episodes；900 更新×32 帧；28,800 帧样本；4,632/4,634 个变化目标缓冲项 | 97,681 参数对象性网络 + 共享 A 编码器（494,336）；train wall 7.5–7.9 s；峰值 allocated≈119 MB、reserved≈168 MB |

- **D0（Slot attention 3+1 槽）是 Stage B 期间失败的对象槽位尝试**：第一版把所有注意力塌缩到背景槽（≈96% 像素）与少量边界条带；加入空间 decoder + slot-usage KL 后仍基本塌缩（仅 2 个槽出现在 argmax，未覆盖对象）。D0 区域 recall=0、mean IoU=0、无任何 IoU≥0.30 的候选，不能计算身份 retrieval。证据保存在 `runs/q1_r2_5/dev/D0_slot_attempt/`；D0 不是正式主方案，未用于门槛/结论。**只做了一次替代并冻结 D1，没有继续架构搜索。**
- **D1 边界/限制（必须同时阅读）**：对象性是“学习来的”但监督目标是手工设计的时序像素差前景（工程自监督信号）；身份/状态分离没有在 D1 中端到端学成，身份向量来自共享 A 编码器裁剪，连续性由通用 tracker 提供；D1 不是完整端到端对象槽模型，也不声称学会身份/不确定性。C 只用 Oracle 诊断；B 是人工先验。
- 所有方法使用相同 300 train episodes（2400 动作位/2700 观察）、相同 2–3 对象场景/动作/背景；模型参数量/训练费用已记录；无新数据、无扩预算、无人工语义标签；单 run 900 次更新；回放 28,800 帧样本。无 RSS 采集；GPU 为 **NVIDIA GeForce RTX 5060**、torch 2.9.1+cu130（见 run_meta/train_metrics；RSS 未采集）。

## 2. 验证集（dev seeds 2601/2602，均值）主要结果

全部指标由 `tools/q1_r2_5_evaluate.py` 评估；Oracle 仅用于事后匹配/评分。主指标为 **D_motion**；C 只作上界；B 只作工程对照。

| 方法 | 区域 Recall@IoU≥0.5 | 区域 Mean Best IoU | 像素聚类 ARI | FG/BG 像素准确率 | 身份 Rank-1 | Identity AUROC | 硬同外观 Rank-1 | 硬对 AUROC | 身份覆盖率 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_global | 0.00% | 0.0555 | 0.0019 | ≈3.4% | **86.52%** | 0.8738 | 79.86% | 0.8573 | 1.000 |
| B_ctf1（手工先验） | **95.36%** | **0.9356** | **0.9289** | **99.70%** | 37.90% | 0.9174 | 38.26% | 0.8043 | 0.962 |
| C_oracle（诊断上界） | 100% | 1.000 | 1.000 | 100% | 33.04% | 0.8157 | 35.39% | 0.7309 | 1.000 |
| **D_motion（正式 D1）** | **25.03%** | **0.2441** | **0.3770** | **96.95%** | **37.51%** | **0.9026** | **33.08%** | **0.7360** | **0.3715** |
| Raw pixel（Oracle 裁剪 16×16；评估基线） | — | — | — | — | 53.98% | **0.9461** | 51.50%* | 0.7837* | 1.000 |

\* raw 的 hard Rank-1/AUROC 为两 seed 均值；raw pixel 用 Oracle 裁剪，仅评估基线，不是学习器。A 的 identity 指标使用其固定 2×2 网格读出（口径见协议 §3.2 修正：无对象提议的 A 映射到最佳重叠网格；区域发现仍按原 recall/IoU 计为 0）。B 使用 A 的编码器对 CTF 提议裁剪编码；C 使用 Oracle maske 裁剪编码。 

- **D1 的区域发现明显弱于 B 手工先验，且未达门槛**：recall 25.03%（需要≥55%）、mean IoU .2441（需≥.45）；种子间非常不稳（seed2601 recall .0666/IoU .1197，seed2602 recall .4339/IoU .3686）。B 的 CTF-1 达到 .9536/.9356，说明环境中的前景信号很强、工程先验很有效；但这是人工先验，不能称自主发现。
- **D1 身份 Rank-1 低**：37.51%（门槛≥65%），且低于 A 的 86.52%、raw pixel 的 53.98%；硬同外观 subset .3308（门槛≥.60）；AUROC .9026 虽高于 A/raw 的某些均值（raw .9461 更高），但 Rank-1/覆盖率失败；**“相似对象/同外观双胞胎”的实例区分没有得到支持**。C 上界 crop 编码的 Rank-1 也只有 33.04%（但 AUROC .8157、恢复率 .989），说明仅凭单帧标准化外观裁剪学到的向量不能解决本数据中的实例关联；A 的高 Rank-1 主要利用了固定网格位置/粗布局信息，不等于对象身份表征。
- D1 区域像素聚类 ARI .3770（A .0019、B .9289、C 1.0）；FG/BG 准确率 D1 .9695（A≈.034，因为 A 的 4 个固定网格覆盖整帧；B/C 则近完美）。D1 的背景/FG 像素分类看似高，但区域召回/IoU 低，说明它主要把部分对象边缘/大块当作前景，不能替代对象发现门槛。

## 3. 门槛判定（`gate_stage_b.json`）

| Gate | 要求摘要 | D1 实测 | 结果 |
|---|---|---|---:|
| G1 区域发现 | recall≥.55、IoU≥.45、D 高于 A 的 recall≥.20/IoU≥.15 | recall .2503、IoU .2441；D−A recall +.2503、IoU +.1886（相对部分过，但绝对不过） | **FAIL** |
| G2 身份检索 | Rank-1≥.65、AUROC≥.80、覆盖≥.60；D>raw Rank-1 +.10；D>A +.15 | Rank-1 .3751、AUROC .9026、覆盖 .3715；D−raw −.1647、D−A −.4901 | **FAIL** |
| G3 相似实例 | hard Rank-1≥.60、hard AUROC≥.75；ID Switch≤.30；同−异余弦≥.10 | hard Rank-1 .3308、AUROC .7360；ID switch .0420；余弦间隔 .1412 | **FAIL** |
| G4 历史/遮挡 | recovery≥.60、高于 appearance-only≥.10、覆盖≥.50 | recovery .3543、appearance-only .2766、差 .0777；覆盖 .3715 | **FAIL** |
| G5 不确定性 | forced stable≤.20、retention≥.80、clear stable coverage≥.50、clear wrong-confident≤.15 | forced .0227、retention .4697、clear stable .0746、wrong .0593 | **FAIL** |
| G6 种子/场景稳定 | 两 seed 均达 G1/G2 主阈值；seed 差≤.15；≥4/5 主组 recall≥.35、Rank-1≥.40 | seed差异 .3673；两 seed 均未达 G1/G2；seed2601 主组全不达；seed2602 5/5 过 | **FAIL** |
| **合计** | G1–G6 全部 | 0/6 通过 | **Stage B 失败 → Stage C 正式 Test 未运行** |

**结论**：Stage B 的所有重要门槛均未通过，按协议不进入五种子 Test、不生成 FROZEN.json、不创建正式 Test checkpoint；本轮不通过调阈值/增网络/扩数据挽救。对照中 **B CTF-1** 与 **C Oracle** 的区域发现高，但 B 是人工先验、C 只是上界；它们不能算作自主对象发现或本轮 D 成功。
