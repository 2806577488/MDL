# IDENTIFIABILITY-AUDIT.md — Q1-R2.1 可辨识性审计（正式训练前）

**日期**：2026-12-20。**状态**：审计已实际运行；脚本 `tools/q1_identifiability_audit.py`；结果 `runs/q1/identifiability_audit.json`；监督上界补充日志 `runs/q1/identifiability_supervised_upper_bound.log`。本审计发生在 Q1 任何候选训练之前，目的是判断：形状是否**视觉可辨**、旧 R3 动作是否让形状产生**可观察的行为差异**；若行为上不可辨识，则不能把“学不到形状”仅归因于自监督损失。

## 1. 视觉可辨识性（仅审计，不是学习器结果）

审计探针（独立 seeds 25001/25002/…，16 组合×10 帧=160 fit /160 test；位置/大小/背景/±20°旋转分别改变）：

| 条件 | 全帧 16×16 raw 线性（无裁剪/无定位）shape balanced acc | oracle 裁剪 16×16 线性（只用于审计）shape balanced acc |
|---|---:|---:|
| base（4 色×4 形，位置/大小/背景随机，半径 5/7/9） | 25.0% | 50.0% |
| position（极端合法边界位置） | 21.9% | 48.1% |
| size（半径 4/6/8/10/11） | 24.4% | 53.1% |
| background novel（teal/sand/plum） | 23.1% | 50.0% |
| rotation ±20° | 27.5% | 33.1% |

**线性 crop 只有 ~50% 并不表示形状不可辨**：补充的**监督上界**（`runs/q1/identifiability_supervised_upper_bound.log`；只用审计标签，非学习器）显示：
- 16×16 oracle 裁剪 + MLP（768→256→128→4）：**形状 balanced accuracy 100%**（4 类 recall 全 1.0）；
- 24×24 oracle 裁剪 + 小 CNN：**100%**；
- 80×80 全帧 + 小 CNN（无裁剪/无定位，直接分类）：**28.9%**（recall circle 0.0 / square .328 / triangle .422 / diamond .406）。

所以：**形状在视觉像素中确实存在且可辨识（当对象被定位/归一化时监督模型完美区分）；但在随机位置/大小/背景的全帧上，直接从像素学形状非常困难**——旧全帧 raw 基线约 22–28%；这正是表示学习要解决的问题，而不是“形状标签不可从图像中获得”。

掩膜几何（半径 7、中心相同）两两 IoU：circle–square .838、circle–triangle .547、circle–diamond .826、square–triangle .571、square–diamond .697、triangle–diamond .508。形状差异真实但细粒度（尤其 square/diamond）。

> 注意：crop 处理用像素前景边界估计，crop 分类器用 oracle 标签训练——**只用于判断“信息是否存在”**，绝不作为 Q1 学习器输入或训练信号。

## 2. 行为可辨识性（旧 R3 动作 vs Q1 新增 roll）

从同一初始状态（对象在中心、半径 7、angle 0、red、attached）对四种形状分别执行单动作，比较**离散 outcome** 与**可见效应数值**（位移 dx/dy、半径变化、角度变化、>3 灰阶变化的像素数）：

| 动作 | 离散 action outcome 对四形状相同？ | 可见效应签名 distinct 数（4 形状中） | 关键数字 |
|---|---:|---:|---|
| rotate | 是（全部 rotated） | **4** | changed pixels: circle 0, square 52, triangle 74, diamond 40 |
| grow | 是（全部 grown） | 4 | changed pixels: 48/56/40/36（半径增量同） |
| shrink | 是（全部 shrunk） | 3 | 36/48/32/32 |
| push（此处 attached） | 是（busy_holding） | 1 | 0/0/0/0 |
| grasp（已 attached） | 是（released） | 1 | 0/0/0/0 |
| noop | 是（noop） | 1 | 0 |
| right（携带） | 是（moved） | 3 | 56/52/56/64（位移同） |
| **roll（Q1 新增）** | 是（全部 rolled） | **4** | **dx: circle 6, square 2, triangle 3, diamond 4 px**；changed pixels 160/52/82/120 |

**审计结论**：

1. 旧 R3 中离散动作结果（成功/失败/outcome 名称）**完全不随形状变化**；形状只在渲染轮廓上可见，以及 rotate/grow/shrink 的**像素差异幅度**上依形状不同而变化（rotate 最强，4 种形状的 changed-pixel 数不同）。因此旧 R3 中 push/grow/shrink 的离散反馈不能作为形状学习信号；仅靠时间一致性 InfoNCE 也不会被迫编码形状（R1 已观察到形状接近随机）。
2. 为了满足执行书要求“确保环境物理规则确实让形状差异可以被观察、增加形状相关的可控结果”，Q1 **新增一个形状相关交互原语 `roll`（动作 id 10）**：在相同条件下，四形状的可见位移为 6/2/3/4 px，直接可从前后帧观察（不需要读形状名称）。它由 Q1 `mdl/q1/env.py` 在旧 `InteractiveEnv` 之上**附加**实现，未修改旧 `World`/R3 文件/旧动作语义；它是人为定义的假设检验交互原语（类似不同滚动阻力），**不声称为真实物理**。事件只记录 `outcome/success/dx`，不记录 shape/color/track_id。
3. Q1 经验流（见 EXPERIENCE-STREAM.md）显著提高了 roll/rotate 的出现频率（train 中 roll=631、rotate=338 动作/300 集），并把它们与同对象多条件变化、同色不同形状、动作失败一起提供给三个自监督候选；是否足以让自监督表示学出形状，是 Q1-R2.1 正式实验要回答的问题——审计只证明“信息在环境中可辨识”，**不证明模型能学到**。
4. 审计局限：除 `roll` 外其他动作的离散 outcome 仍形状无关；grow/shrink 的可见像素变化幅度依形状不同主要来自几何面积缩放；审计为单对象单步、fixed center/radius；多对象接触/支撑等关系问题留给 Q2 准备。监督上界 CNN 在 16×16 裁剪/24×24 裁剪上为 100%，但脚本为临时脚本（结果日志已保存）；全帧监督 CNN 28.9% 说明全帧定位+形状耦合难度真实存在，不能据 crop 100% 声称学习器成功。

## 3. 与执行书条款的对应

| 条款 | 回应 |
|---|---|
| 审查现有 R3 可辨识性 | 实际完成：视觉（线性/监督 crop 上界、全帧基线、IoU）与行为（单动作×4 形状 outcome/可见效应）审计 |
| 不得出现不可辨识却要求识别 | 形状在图中有足够信息（监督 crop 100%）；但旧动作行为 shape-independent。Q1 引入 roll 使四形状有可见差异位移 |
| 形状相关的可控结果 / 环境物理确实可观察 | roll 位移 6/2/3/4 px（可见、确定性）；rotate 轮廓变化；不把语义标签给学习器 |
| 不伪造/不夸大 | roll 是人为扩展，不是自然物理；crop 监督上界不是学习器；不保证候选能学会 |

复现：
```bat
python tools\q1_identifiability_audit.py
```
（监督上界补充运行日志见 `runs/q1/identifiability_supervised_upper_bound.log`；使用了 .venv GPU/torch；该补充脚本为临时脚本未入库。）
