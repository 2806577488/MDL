# Q1-PROTOCOL.md — Q1-R2.1 实验协议（正式实验前冻结）

**日期**：2026-12-20。**状态**：本文件在 Q1 正式训练/测试之前写定。任何实现偏差必须在 `Q1-R2.1-REPORT.md` 中逐项披露；**不得在看到正式 test 结果后修改模型、阈值或判据**。

## 1. 研究问题与不可协商的边界

在 **0 人工语义标签**、**固定 300 个训练 episode 的真实交互预算**下，在线更新编码器 D 能否形成稳定、可迁移、具有功能价值的内部表示？核心衡量：4 类形状与其组合是否被学到（不是只看总体损失或颜色准确率）。

- 不增加训练 episode/行动次数；不引入外部预训练权重；不把语义标签（颜色/形状/类别名称/解释/纠正）给学习器；不把人工特征结果当作自主成功；不因失败删除记录；不以线性探针替代功能性测试。
- GPU 允许充分使用（不限 FLOPs），真实交互、人工标签、回放、模拟、增强分别计数。
- 概念判据沿用任务书：稳定性、可迁移性、可组合性、预测/解释新经验、对反例修正；聚类编号/线性可读性不是概念。

## 2. 冻结的真实交互预算

| 划分 | 独立 episode | 每集动作 | 初始观察 | 后续观察 | 总观察 | 随机种子 |
|---|---:|---:|---:|---:|---:|---|
| Train（学习器可见） | **300** | 8 → **2400 动作** | 300 | 2400 | **2700** | `20000..20299` |
| Validation（调参/选择） | **100** | 8 → 800 | 100 | 800 | 900 | `21000..21099` |
| Test（仅最终评估） | **120** | 8 → 960 | 120 | 960 | 1080 | `22000..22119` |

- Train 是唯一用于 C/D 表示学习与 D 在线更新的真实经验；Validation 只用于候选/阈值选择；Test 只在配置冻结后评估（不同模型/种子共享同一 Test）。**不允许增加 Train 预算**。若失败，报告失败并分析，不追加 episode。
- Train/Val/Test episode 互不重叠，独立生成；每个实际分支的观察/动作均计数。Q2 的多对象分支不计入 Q1 主预算。
- 每集恰好 8 次环境动作；行动失败（missed、busy_holding、blocked、no_object_held、noop）也是真实交互并计数，不因失败重采样。

## 3. 统一 Episode 经验单位与 Q1 交互扩展

经验单位为 `Observation_0 → Action_0 → Observation_1 → …`（每集 9 个观察、8 个动作）。学习器看到：原始 80×80 RGB 帧、动作控制 id（11 个）、三传感器 `[fx/79, fy/79, holding]`、可见交互结果（动作名/outcome/success，白名单，不含 `track_id`/shape/color）。`shape/color/radius/position/angle/attached/真实完整事件/roll_px` 只在 `oracle` 字段。**禁止把 track_id 或语义标签提前给编码器**。

### 3.1 动作空间（11）

保留 R3 的 10 个动作（`noop,left,right,up,down,grasp,grow,shrink,push,rotate`），新增 **`roll`（id 10）**：

- 对最近对象沿 +x 尝试位移；若越界（含夹持情形 effector 越界）则尝试 −x；仍不可行则 `blocked`；成功 `rolled` 并记录可见 `dx`。持有对象时 effector 同步位移以保持夹持；不持有也可发生。
- **形状相关位移**（物理规则显式写入 Q1 环境扩展）：`circle 6 px, diamond 4 px, triangle 3 px, square 2 px`。位移是可见结果，不包含形状名称；这是为了修复已审查出的旧 R3 形状行为几乎不可区分的问题（见 IDENTIFIABILITY-AUDIT.md）。旧 R3 环境/World 物理未改；roll 是 Q1 新增的假设检验交互原语，不声称为自然物理。
- `rotate` 保持 +30°（仅 held）；`grow/shrink` ±1（仅 held 且合法）；`push` 4 px；失败动作真实存在。

### 3.2 训练经验内容分布（300 episodes）

- **同一对象变化条件**：位置（每集随机合法位置+移动/携带）、角度（初始 0/30/60/90° + rotate）、大小（初始 5/7/9 + grow/shrink）、背景（前 240 集只用 dark/slate/light；后 60 集在 6 个背景 {dark,slate,light,teal,sand,plum} 中采样；每集中间步骤以概率 0.22 外部更换为当前可用背景中的另一个）、局部遮挡（25% episode：在 2–3 个步骤加入约 1/4–1/3 竖直遮挡条）、光照/渲染变化（25% episode：亮度×[0.70,1.25]+偏置[−12,12] 作用到渲染帧，作为环境外观因子；**这是 view/render 变换，不是新交互；计为 augmentation/环境渲染差异，数量单列**）。
- **不同对象、相似外观**：Training 只从 `TRAIN_COMBOS`（12 个 shape×color 组合，排除 Phase 0C 的 4 个留出组合）均匀采样对象；颜色/形状各自 4 类均衡出现；因此存在同色不同形状、同大小不同形状等自然相似对。Validation/Test 从 `ALL_COMBOS`（16 个，包括留出组合）均匀采样，用于**未见组合泛化**评估。所有语义真值仅 oracle。
- **动作与结果**：hold-aware 随机探索策略仅用可见 holding 与 RNG：
  - held：`left/right/up/down` 各 .035、grow .13、shrink .13、rotate .20、roll .24、push .05、grasp(release) .08、noop .03；
  - not held：四移动各 .0425、grasp .35、roll .30、push .08、rotate .04、grow .02、shrink .02、noop .02。
  - 初始 attached 概率 0.35（由初始状态随机决定）；策略不读取 oracle，不按语义选择动作。每集 8 步固定。
- **形状相关可控结果**：roll 在所有形状上都有不同可见位移（四类 2/3/4/6 px）；rotate 在非圆形的像素变化不同；两者在策略中出现频繁（train 初步统计 roll=631、rotate=338 动作/300 集）。
- **可辨识性**：见 `IDENTIFIABILITY-AUDIT.md`（在正式训练前运行）。如果三种候选仍不能学到形状，按执行书停止架构扩展并分析，不回到人工形状特征。

### 3.3 预算/内部过程计数口径

- 真实环境交互：train 300 episode/2400 动作/2700 观察；验证/测试预算单列。**任何重复访问已见 episode 都是 replay，不计新真实交互，但计入 replay 次数**（D 每步 batch64，共 900 步 → 57,600 次样本抽取；C 离线每步也抽取，单列；无环境模拟/模型推演 → simulated=0；无外部预训练；无数据增强额外生成图像，光照/外观因子已在环境观察中产生，单列 episode 数）。
- 人工标签：主要学习器 C/D 为 0；评估用线性/Hungarian/聚类参考标签只用于独立评估，按探针池样本计：`probe_fit` 160 帧 ×（颜色/形状/roll 目标）各 160 标签（合计 480 个评估标签）；Validation/Test 的 oracle 标签只用于打分，不更新表示。
- 计算记录：GPU 型号、GPU elapsed、CPU 时间（可用 process_time）、参数量、峰值 VRAM、峰值 RSS、更新步数、回放抽取数、模拟经验=0。

## 4. 四组表示对照（必须同预算/同评估）

| 组 | 方法 | 预注册实现 |
|---|---|---|
| **A** | Phase 0B 人工特征（median RGB 3 + 8×8 轮廓 64 = 67 维）+ OPAL（`color_tol 25, shape_tol 2.7, lr .05, replay 256`） | 训练帧按顺序提取手工特征供 OPAL 在线局部更新；表示评估使用手工 67 维特征；另报告 OPAL 原型数/原型归属评估。**人工先验对照，不算自主感知成功**。 |
| **B** | 原始像素降采样（16×16 RGB 块平均=768 维）+ 余弦 5-NN（primary） / ridge probe（同表对照） | 无学习；原样特征。 |
| **C** | 离线自监督编码器（本轮选定**单个**自监督目标），在全部 300 训练 episodes 上离线训练 900 步，随后冻结 | 允许重复抽样回放训练数据；训练完成后不再更新；同一表示用于所有测试。 |
| **D** | 在线自监督编码器，与 C **相同架构/目标** | 按 episode 顺序处理 300 个 train episodes；每个 episode 后只使用**已见过的**经验（含当前集）执行 3 次梯度更新 × batch 64（合计 900 步）；不得使用未来 episode/验证/测试；允许 replay 缓冲（全部已见经验，按均匀随机抽 batch）；每 60 集记录一次表示检查点，评估验证集曲线/漂移。D 是主要研究对象。 |

Phase 0C CNN 仅作为前轮世界模型参考（不参与本轮四组主表；历史结果保留）。A/B 无随机种子差异；C/D 各 5 个正式种子。

## 5. 自监督方案：冻结的三个候选（不再加第四个）

共享编码器（来自 R1 `mdl.r1.perception.ExperienceEncoder`）：卷积 3→32→64→96→128（stride2，GroupNorm+SiLU）→ 5×5×128 空间图 → AdaptiveAvgPool2d(2) → 512 → MLP(256) → 64 维嵌入 + LayerNorm；无标签输入；编码器参数量 494,336。三者都使用同一数据、同一预算、同一优化器 AdamW(lr=1e-3, wd=1e-4)、batch 64、**固定 900 步**（C 离线；D 3 步×300 episode）、无早停。

| 候选 | 目标（仅用可见帧/动作/传感器） | 预计解决什么 | 冻结超参 |
|---|---|---|---|
| **S1 TCR** | 时间一致性 InfoNCE（同 episode 隔 1–3 步、可见变化≥0.15 为正对）+ 动作结果预测（11 类，权重 .5）+ 从空间特征图重构当前帧（权重 .5）+ 方差正则 .05 | 颜色/时间连续性基线；预期形状仍弱（R1 经验） | R1 `train_temporal_encoder`；`max_gap=3, temperature=.15, focal=0, cov=0, edge=0` |
| **S2 JEPA-roll** | 动作条件潜在下一状态预测：`e_t + action_onehot(11) → predictor MLP → 预测 EMA target encoder (momentum .99, stop-grad) 的 e_{t+1}` 余弦损失；动作-结果对按 roll/rotate 3× 重采样；方差 .05 + 协方差 .02 正则；从嵌入到 20×20 当前帧 MSE 辅助 .25 防塌缩 | 利用 **roll/rotate 的形状相关结果**迫使几何/轮廓进入表示 | predictor `(64+11)→256→64`；batch 64，900 步 |
| **S3 SilhouetteRecon** | 从 **64 维瓶颈**自编码当前帧：空间解码器输出 80×80 RGB（MSE 权重 .5）+ **前背景 mask**（低层目标：由每帧边界中位数估计背景、像素差>0.15；BCE 权重 2.0）+ 方差 .05 + 协方差 .02 正则；无对比损失 | 由轮廓/前景结构迫使形状进入嵌入；颜色由 RGB 重构保留 | 解码器 MLP 64→256→32×5×5 + 4 层转置卷积→80×80；两输出头 RGB/mask |

**方案选择规则（Validation）**：对 S1/S2/S3 各用验证阶段种子 `1001,1002` 在 train 300 集上离线训练（固定 900 步），在 **验证探针池**（`build_q1_probe_pools(n=10, seed_offset=1000)`；seeds 24001–24009；验证 episode seeds 21000–21099 仅作补充检查）上评估。主选择指标 = `min(shape_balanced_acc on base, background, size)`（四类形状平衡准确率；用 probe_fit 上拟合的 ridge 读出；同一读出协议）。若并列，以 functional roll 读出在 `background_unseen` 上的平衡准确率高者优先，其次有效秩高者。选出 **1 个候选** 后冻结其配置（不再根据 test 修改）；在正式阶段对 **C（离线）与 D（在线）**均使用该候选。**不增加第四个方案**。

## 6. 评估协议（验证用 seed_offset +1000 池；正式只用默认池/验证集冻结后一次）

### 6.1 探针与读出

- 独立探针池（`mdl/q1/probes.py`，无经验训练）：9 个池，每池 16 组合×10 =160 帧；`probe_fit`（clean base）用于拟合读出；测试套件：`base`、`position`（边界极端位置）、`size`（半径 4/6/8/10/11）、`rotation`（±20°）、`background`（teal/sand/plum——训练后 60 集出现）、`background_unseen`（rust/navy——所有经验未出现）、`noise`（σ8）、`occlusion`（约 1/4–1/3 遮挡条）；另用独立 Test episode frames（120×9=1080，oracle 标注）作 `episode_test` 额外检查（含留出组合）。**探针/测试帧仅评估，不是训练交互预算**。
- 主读出：**ridge 线性探针**（在 `probe_fit` 嵌入上 fit；颜色/形状各 160 标签，roll 功能目标 160 标签；λ=1.0 固定；标准化用 fit 统计）。报告 4 类 **balanced accuracy**（每类 recall 平均；本探针池每类均衡）。同时报告余弦 5-NN 的 balanced accuracy；B 组的主要读出按任务书为 kNN。
- 4 类形状：circle/square/triangle/diamond。颜色 4 类。`both`（颜色与形状同时正确）作辅助，不替代形状指标。

### 6.2 无监督几何/检索（必须）

- **聚类**：对 `base` 池嵌入（无标签）做 k-means，k=4，5 次重启取最优 inertia；分别对 oracle 形状/颜色计算 **ARI、NMI**（只为评估）；报告簇数与稳定性（种子内多重启一致率可记录）。
- **距离分布**：同一形状/不同形状、同一颜色/不同颜色、同组合/不同组合的余弦距离中位数；形状 pair 级 AUROC（same-shape 正类 vs different-shape 负类）；颜色同理。
- **跨视角/条件最近邻检索**：gallery=`probe_fit` 嵌入（每组合 10 帧）；query=每个测试套件（background、size、position、rotation、occlusion、background_unseen）；余弦最近邻的 **同组合 top-1 检索准确率**（chance 6.25%）。报告各套件与平均；与 B 组 raw pixel 同协议比较。
- **组合泛化**：`base`/套件中 4 个留出组合子集（heldout combo）与其余 12 个已见组合的形状/颜色/both 准确率分开报告；`episode_test` 另报告。

### 6.3 功能性评价（不是只读探针）

- **形状相关 roll 结果预测**：给定一帧对象观察（未见环境：`background_unseen`、`size`、`position` 套件），预测施加 `roll` 后的位移结果类别（shape-dependent：2/3/4/6 px → 4 类）。在 `probe_fit` 的 160 帧上用其嵌入拟合 ridge 读出（oracle roll 类别作为评估标签，**160 个评估标签，不进入编码器/在线学习**），冻结读出；在未见环境测试套件评估 balanced accuracy。**随机/chance=25%**；消融对照：`probe_fit/test` 嵌入的每个特征维度在测试样本间独立置换（破坏特征—标签对应，期望 25%）；同时报告 B raw pixel、A 手特征、R1 旧感知 encoder（只读 ckpt，不重训）作为功能参考。门槛见 §7。
- **动作条件下一状态功能检查（补充）**：C/D 作为其训练目标一部分的下一状态预测误差（只作解释，不单独作为门槛）。

### 6.4 在线 D 过程指标

- D 在 `episode checkpoint 60/120/180/240/300` 保存/评估：验证探针（offset +1000 的 base/background/size/position）上的形状 balanced accuracy；验证 episode（100）形状 balanced accuracy；记录参数/更新次数。
- **表示漂移**：对固定验证帧（`validation episodes` 的嵌入，n=200）中心化后计算相邻 checkpoint 的 **线性 CKA**，以及 60→300 的总 CKA；同时记录旧任务（验证 base 形状）性能变化。
- **在线吸收检查**：后 60 集引入 teal/sand/plum 背景；比较 checkpoint 240 vs 300 的 `background` 验证形状/颜色准确率与旧 `base` 保留。允许 replay；不得使用未来数据。
- D 与 C 的总梯度更新步数相同（900，batch64）；D 回放取样 57,600（=900×64）来自已见集；无模型内部模拟经验（simulated=0），无人工标签。

## 7. 预注册验收门槛（正式 Test；C/D 各 5 种子 `1101..1105`）

门槛按 **D 在线编码器**判定；C 离线编码器报告同指标供对照，B/A/旧 R1 encoder 为参考（A 为人工先验上限，不算自主成功）。所有套件使用默认探针池（seeds 23001–23009）与 Test episodes（22000–22119）。**未达即报告失败，不改判据**。

1. **G1 形状识别**：D 在 `base` 的 4 类形状 **balanced accuracy 均值 ≥ 50.0%**（随机 25%）；且在 `background`、`size`、`position` 三个套件各自均值均 ≥ 45.0%；至少 **4/5** 个种子的 base ≥ 50.0%；base 的 95% CI 下界 > 30.0%。不能只在一个背景/大小下有效。
2. **G2 几何/跨条件检索**：D 在 `background`、`size`、`position`、`rotation` 四个套件的同组合 top-1 检索平均 **≥ B 原始像素基线同协议平均 + 10.0 个百分点**，且平均 ≥ 40.0%（chance 6.25%）。另报告聚类 ARI/NMI 与距离分布（不单独设硬门槛，但必须报告）。
3. **G3 功能性 roll 预测**：D 在未见环境 `background_unseen`、`size`、`position` 三套件的 roll 结果 4 类 **balanced accuracy 均值 ≥ 50.0%**，且相对 chance 25% 提高 ≥ 20 个百分点；相对测试嵌入**逐维置换消融**（应≈25%）提高 ≥ 20 个百分点；不能只靠颜色/背景线性读出（A/B/旧 R1 encoder 参考须一并报告）。
4. **G4 在线保留/吸收**：D 最终（episode 300）验证 `base` 形状 balanced accuracy ≥ 0.85 × 之前所有 checkpoint（60/120/180/240）中的最大值；最终验证 `background` 形状 balanced accuracy ≥ 最终 `base` − 15.0 个百分点；并报告 240→300 的变化。若 D 从未学到形状，G1/G3 已失败；G4 只评价不掩盖。
5. **G5 种子一致性**：至少 4/5 种子满足 G1 base 门槛；所有正式种子结果全部保存（含失败种子），报告均值±95% CI（t 分布；n=5）。

**总体**：D 同时满足 G1–G5 = Q1 第一轮通过。未通过则明确写 **失败/部分**，列出具体门槛与数值，保留失败模型 checkpoint/日志；不得删除负面结果或回到手工形状特征。

## 8. 版本、记录与失败处理

- 每个正式种子/模型保存：配置 JSON（含超参/种子/候选名）、checkpoint（`runs/q1/...`）、训练 loss/metric 日志、评估 JSON（逐套件、逐指标）、时间/显存/RSS/更新次数。失败候选/种子同样保留；验证阶段所有三个候选的 validation 结果无论好坏都保留。
- 计算预算记录：GPU 型号、GPU elapsed、CPU time（若可采）、参数量、峰值 VRAM、峰值内存、更新步数、回放抽取数、模拟经验=0、增强/光照样本数单列；人工标签：C/D 学习标签=0；评估 readout 标签按探针池单列。
- 允许实现中修复与协议无关的 bug（需在报告披露），但观察到 test 结果后不得更改候选、超参、阈值、探针/门槛或停止条件。三次主要方案已用满；若三个候选均无法学到形状，按执行书停止追加架构/损失，分析可辨识性、学习信号、表示几何并报告。
- 交付代码/可复现命令/报告将在 `docs/q1_r2_1/`；Q3 与 Q2 分开交付、不混入 Q1 成功判断。
