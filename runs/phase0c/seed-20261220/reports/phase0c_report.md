# Phase 0C 实验结果：原始像素 + 动作 → 学习到的内部表示

本报告由 `python -m mdl.phase0c eval` 从 `phase0c_report.json` 生成。

## 1. 模型与训练设置

- Phase 0C 格式：`mdl-phase0c-v0.1`；数据种子：20261220；模型训练种子：0；随机种子只影响训练初始化/批顺序
- 设备：cuda；torch 2.9.1+cu130；参数量：906,790
- 每个模型：epochs ≤ 16，batch 64，AdamW lr 0.001，early stop patience 4
- 训练数据：base train（500 场景，含 holding 传感器）+ interventions train（300 组×2 分支）；验证：base val + interventions val
- 两个模型架构/参数量/训练预算完全相同，唯一差别：`action` 输入是否被置零（no_action 为不看动作的对照）

- action: best epoch 16, params 906,790, 训练耗时 156.44 s
- no_action: best epoch 16, params 906,790, 训练耗时 160.39 s

## 2. 单步预测：动作条件模型 vs 对照

### base_test
| predictor | MSE all px | MSE 真值变化区域 | change IoU | n transitions | effector MAE px | holding acc |
|---|---|---|---|---|---|---|
| action | 0.000982 | 0.070200 | 0.0252 | 1774 | 0.73 | 100.0% |
| no_action | 0.001027 | 0.071366 | 0.0254 | 1774 | 1.29 | 88.9% |
| copy previous frame | 0.000374 | 0.170309 | — | — | — | — |

### interventions_test
| predictor | MSE all px | MSE 真值变化区域 | change IoU | n transitions | effector MAE px | holding acc |
|---|---|---|---|---|---|---|
| action | 0.001557 | 0.080729 | 0.0503 | 1000 | 0.95 | 100.0% |
| no_action | 0.001527 | 0.083178 | 0.0525 | 1000 | 1.39 | 94.6% |
| copy previous frame | 0.000866 | 0.201268 | — | — | — | — |

### G2 迁移测试（只在 test 上；从未参与训练/选模）

| suite | n | copy MSE 变化区 | action MSE 变化区 | no_action MSE 变化区 | change IoU | holding acc |
|---|---|---|---|---|---|---|
| g2_bg | 349 | 0.11204 | 0.06529 | 0.07916 | 0.003 | 100.0% |
| g2_noise | 371 | 0.00265 | 0.00206 | 0.00212 | 0.718 | 100.0% |
| g2_size | 351 | 0.19617 | 0.07914 | 0.08052 | 0.026 | 100.0% |
| g2_rotation | 356 | 0.19044 | 0.07407 | 0.07446 | 0.055 | 100.0% |
| g2_occlusion | 354 | 0.19979 | 0.08088 | 0.08260 | 0.026 | 100.0% |
| g2_novel_shape | 344 | 0.20008 | 0.08252 | 0.08427 | 0.029 | 100.0% |
| g2_novel_color | 352 | 0.17687 | 0.07948 | 0.08075 | 0.015 | 100.0% |

## 3. 开环多步 rollout（从每场景首帧出发，输入动作序列，预测反馈为输入）

| horizon | base 真实变化像素数 | base copy 变化区 | base action 变化区 | base no_action 变化区 | G3 action 变化区 | G3 no_action 变化区 | base copy MSE all | base action MSE all |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | — (无真实变化像素) | — (无真实变化像素) | — (无真实变化像素) | 0.07689 | 0.08013 | 0.00000 | 0.00070 |
| 2 | 0 | — (无真实变化像素) | — (无真实变化像素) | — (无真实变化像素) | 0.08844 | 0.10797 | 0.00000 | 0.00101 |
| 3 | 2507 | 0.16094 | 0.06584 | 0.10824 | 0.09597 | 0.11938 | 0.00052 | 0.00159 |
| 4 | 6143 | 0.17608 | 0.08290 | 0.13231 | 0.10171 | 0.12306 | 0.00141 | 0.00232 |
| 5 | 7690 | 0.17679 | 0.09101 | 0.13883 | 0.11347 | 0.13536 | 0.00177 | 0.00319 |

注意：copy 基线在 horizon h 预测的是**首帧原样复制**；rollout 使用模型自己预测的帧/effector/holding 作为下一步输入。base 场景以 1–2 步 noop 热身，因此 horizon 1–2 没有真实变化像素，变化区 MSE 在数学上无定义（显示为 —）；此时 all-pixel MSE 显示模型输出有轻微重建误差，而 copy 精确为 0。不能把这两个 0 当成模型完美预测变化区。

## 4. G3 成对干预（相同初态、仅首动作不同、后续动作相同）

| model | horizon | 有真实视觉差异的配对数 | 预测差异方向 vs 真实方向 余弦 | 预测出差异的配对比例 |
|---|---|---|---|---|
| action | 1 | 46 | 0.0718 | 8.7% |
| action | 2 | 90 | 0.1225 | 54.4% |
| action | 3 | 98 | 0.1132 | 60.2% |
| action | 4 | 96 | 0.0843 | 59.4% |
| action | 5 | 96 | 0.0721 | 59.4% |
| no_action | 1 | 46 | 0.0000 | 0.0% |
| no_action | 2 | 90 | 0.0000 | 0.0% |
| no_action | 3 | 98 | 0.0000 | 0.0% |
| no_action | 4 | 96 | 0.0000 | 0.0% |
| no_action | 5 | 96 | 0.0000 | 0.0% |

copy 与 no_action 对两分支给出相同预测，故预测差异恒为 0、方向余弦记 0（无正向反事实敏感性）。

## 5. 表示探针（冻结编码器；线性/岭探针；oracle 只用于训练后的评估）

### action（feature h: 20×20×64）

| table | objects | colour acc | shape acc | both acc | unseen combo both |
|---|---|---|---|---|---|
| base_test | 3947 | 100.0% | 28.5% | 28.5% | 0.0564 |
| g2_bg | 802 | 100.0% | 41.5% | 41.5% | 0.0657 |
| g2_noise | 791 | 100.0% | 45.4% | 45.4% | 0.0248 |
| g2_size | 560 | 98.8% | 31.2% | 30.2% | 0.0 |
| g2_rotation | 380 | 100.0% | 33.2% | 33.2% | 0.1556 |
| g2_occlusion | 750 | 85.1% | 42.3% | 38.0% | 0.1399 |
| g2_novel_shape | 746 | 100.0% | 0.0% | 0.0% | — |
| g2_novel_color | 836 | 0.0% | 33.7% | 0.0% | — |

- leave-one-colour-out shape acc: `{'blue': 0.2415, 'green': 0.2119, 'red': 0.094, 'yellow': 0.1959}`
- leave-one-shape-out colour acc: `{'circle': 1.0, 'diamond': 1.0, 'square': 1.0, 'triangle': 1.0}`
- continuous readouts: `{'x': {'lambda': 0.01, 'r2_test': 0.3063, 'mae_test': 0.1499}, 'y': {'lambda': 100.0, 'r2_test': 0.0542, 'mae_test': 0.1885}, 'radius': {'lambda': 100.0, 'r2_test': 0.5317, 'mae_test': 0.9097}}`

### no_action（feature h: 20×20×64）

| table | objects | colour acc | shape acc | both acc | unseen combo both |
|---|---|---|---|---|---|
| base_test | 3947 | 99.8% | 26.1% | 25.9% | 0.0652 |
| g2_bg | 802 | 100.0% | 44.8% | 44.8% | 0.0657 |
| g2_noise | 791 | 100.0% | 47.2% | 47.2% | 0.0165 |
| g2_size | 560 | 97.9% | 34.1% | 33.0% | 0.1011 |
| g2_rotation | 380 | 100.0% | 28.7% | 28.7% | 0.0 |
| g2_occlusion | 750 | 87.2% | 37.2% | 33.7% | 0.0734 |
| g2_novel_shape | 746 | 100.0% | 0.0% | 0.0% | — |
| g2_novel_color | 836 | 0.0% | 44.5% | 0.0% | — |

- leave-one-colour-out shape acc: `{'blue': 0.1865, 'green': 0.3114, 'red': 0.0542, 'yellow': 0.1885}`
- leave-one-shape-out colour acc: `{'circle': 1.0, 'diamond': 1.0, 'square': 1.0, 'triangle': 0.9898}`
- continuous readouts: `{'x': {'lambda': 0.01, 'r2_test': 0.2424, 'mae_test': 0.1602}, 'y': {'lambda': 100.0, 'r2_test': 0.1164, 'mae_test': 0.1814}, 'radius': {'lambda': 100.0, 'r2_test': 0.5656, 'mae_test': 0.8888}}`

### 对象身份探针（相邻帧特征 top-1 匹配同一对象；h）

| model | table | top-1 same object | n pairs | moving subset |
|---|---|---|---|---|
| action | base_test | 99.9% | 3697 | 99.0% |
| action | g2_bg | 100.0% | 750 | 100.0% |
| action | g2_noise | 99.9% | 743 | 98.9% |
| action | g2_size | 100.0% | 524 | 100.0% |
| action | g2_rotation | 100.0% | 356 | 100.0% |
| action | g2_occlusion | 99.9% | 702 | 98.9% |
| action | g2_novel_shape | 99.4% | 698 | 95.0% |
| action | g2_novel_color | 99.9% | 783 | 100.0% |
| no_action | base_test | 99.8% | 3697 | 98.2% |
| no_action | g2_bg | 100.0% | 750 | 100.0% |
| no_action | g2_noise | 99.6% | 743 | 96.7% |
| no_action | g2_size | 100.0% | 524 | 100.0% |
| no_action | g2_rotation | 100.0% | 356 | 100.0% |
| no_action | g2_occlusion | 99.9% | 702 | 98.9% |
| no_action | g2_novel_shape | 99.4% | 698 | 95.0% |
| no_action | g2_novel_color | 99.7% | 783 | 97.3% |

### E3 手工特征对照（Phase 0B 的 RGB 中位色彩 + 8×8 轮廓；同探针协议）

| table | matched objects | colour acc | shape acc | both acc |
|---|---|---|---|---|
| base_test | 3947 | 100.0% | 100.0% | 100.0% |
| g2_bg | 802 | 100.0% | 100.0% | 100.0% |
| g2_noise | 791 | 100.0% | 92.9% | 92.9% |
| g2_size | 560 | 100.0% | 100.0% | 100.0% |
| g2_rotation | 380 | 100.0% | 71.0% | 71.0% |
| g2_occlusion | 750 | 91.5% | 84.4% | 77.7% |
| g2_novel_shape | 746 | 100.0% | 0.0% | 0.0% |
| g2_novel_color | 836 | 0.0% | 100.0% | 0.0% |

该对照只包含手工感知能匹配到真值的对象（未匹配对象不计入分母），且它本身不是预测器；不可与像素模型的预测误差直接比较。

## 6. 判读与限制

- This is the first Phase 0C neural baseline, not evidence of general concept formation or meaning.
- Training uses only visible frames, action, effector and a 0/1 holding proprioception sensor. No oracle labels or hand-crafted colour/shape features enter training.
- The baseline encoder is a small convolutional network trained only on next-frame prediction + current-frame reconstruction; no contrastive, variance/covariance or action-free regulariser was used.
- G2 suites are evaluation-only transfer tests, never used for training or model selection. G3 interventions are minimal pairs from identical initial states.
- Linear probes are fit after training on frozen features using oracle labels; they are evaluation instruments, not part of the learned representation.
- Oracle isolation remains logical (separate trees/process input), not OS-level permission isolation.
