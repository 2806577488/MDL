# 来源文档一：数据与实验设想（用户原文）

> 说明：以下为用户在会话中贴出的第一份文档，原文保留（仅将 Markdown 链接还原为原始地址形式）。标题为落盘时补充。

我觉得你现在遇到的，其实是这个项目最关键、也最容易卡住的地方。

**我们知道想让模型学会什么，但还没有确定，究竟应该给它什么样的经验，才能让它自己学会这些东西。**

而且，你的模型有一个特殊前提：它最初并不理解任何文字。我们不能像训练普通语言模型那样，给它几百万句中文，让它从句子中寻找规律。

我建议换一个思路：

**不要先准备语言数据集，而是先准备一个能够产生意义的实验环境。**

数据集由这个环境自动生成。我们不负责告诉模型某个东西叫什么，而是设计一些场景，让模型通过观察、变化、交互和反馈，逐渐形成概念。

这里需要区分三件事情：

1. 训练数据：模型实际能够观察到的经验。
2. 学习信号：模型通过什么反馈知道自己的理解有没有进步。
3. 测试数据：我们掌握正确答案，但模型不能提前看到，用来检验它究竟学到了什么。

这三件事不能混在一起。

## **一、第一批数据应该长什么样？**

我建议先创建一个非常简单的虚拟世界。

**第一版实验世界**

以下是实验环境示意，不是让工程师直接把这些文字喂给模型。

[🔴 Red Circle on Microsoft Windows 11 24H2 August 2025 Update](https://images.openai.com/static-rsc-4/_1SLp6if4cLSauGZM62nkaXd2xguPjGh_xIiplRh5xxVkfMThHFgFYazB1enDg7SgU_9WeBovn8aQGP4sHTz8RnpYeu0h9X9lZ107ZGIaTcIaoRo_ugh1tKMGwvRXf7NOg8hLrULXJNAht8nz7kPAtZYdewwG0Ppkkuu0uHMtM8?purpose=inline)

对象 A

[Formes et couleurs](https://images.openai.com/static-rsc-4/t7faszJuPGY83141fQG2q1qz4s69Ug91jrEdbroXAVeu08QnL2xAkcW6EVt5GDUE-ejap28gRZE1abKnVeK2aIqpMVDCxFNAlWyYjqPjgcBDdc5lbWSX-4X63mHrdgJ8vOitVOoyc0S7TZRkUV3bw3zkZjkbDv4SFu7fUFUG5NU?purpose=inline)

对象 B

[Основные геометрические фигуры](https://images.openai.com/static-rsc-4/5m0s72m2ZdNHow3PustwafnpfCgSjMrv-Narf4lqVal28kBmZg1ZA1hIe0XKW7EOxb3y_mbmf-jS4gdJXTfiu1XeawYjTVmsNWlCIYeD78X2tBuBbzlfbsr09lTuXc7ILb6FylJFMARWrmtjINdf2rcYmcFtr9wNkyIjiIJ7PAI?purpose=inline)

对象 C

**环境可以发生的变化**

位置变化

移动、靠近、远离

状态变化

变大、变小、消失

行为

推动、拿起、放下

对象关系

接触、覆盖、包含

这里有个重要要求：

模型看到的是图片、传感器数据和动作结果，不应该直接看到：

- 这是红色。
- 这是圆形。
- 这是物体 A。
- 这个行为叫推动。
- 这是因果关系。

这些名称和标签由环境生成器保存在另一个文件里，只供我们测试使用。

也就是说，我们同时维护两套数据：

**模型可见数据**和**评估专用的隐藏真值数据**。

这就是第一步。

## **二、训练数据怎么生成？**

工程上，我们应该开发一个小型的「环境模拟器」。

它每次随机生成一个场景，然后让场景中的物体发生变化。

例如：

- 第一次：红色圆形位于左边。
- 第二次：同一个圆形移动到右边。
- 第三次：圆形旁边出现一个蓝色方块。
- 第四次：蓝色方块接触圆形。
- 第五次：圆形被推动，位置发生变化。

模拟器自动记录每一步。

模型获得的训练数据可以是这样的：

**文件一：**`transitions.jsonl`

```
{
  "episode_id": "e0001",
  "step": 0,
  "observation": "frames/e0001/000.png",
  "action": [1, 0],
  "next_observation": "frames/e0001/001.png"
}
```

它表达的是：

模型观察到一个场景，执行某个动作，然后观察到新的场景。

这里的 `[1, 0]` 是动作控制信号，不是「向右移动」这句中文。

模型需要逐渐发现这个动作和环境变化之间的联系。

**文件二：**`hidden_truth.jsonl`

```
{
  "episode_id": "e0001",
  "step": 0,
  "objects": [
    {
      "track_id": 1,
      "shape": "circle",
      "color": "red",
      "position": [0.2, 0.5]
    }
  ],
  "relations": []
}
```

这个文件模型永远不能读取。

它只是我们的标准答案。用来判断模型是否真的识别了对象、属性及关系。

这样就有了第一批数据。

### **那么模型究竟学习什么？**

第一阶段不要急于让模型学习「红色」和「圆形」这些词。

先让它完成四类任务：

| 任务    | 训练时提供什么反馈           |
| ----- | ------------------- |
| 观察变化  | 预测下一次实际观察结果         |
| 对象连续性 | 同一个对象变化前后，内部表示应保持关联 |
| 属性发现  | 在不同对象和场景中寻找稳定特征     |
| 行为理解  | 根据动作及前后状态，学习行为产生的结果 |

这里特别注意：

预测下一帧图像，与预测下一个字不是一回事。

前者是学习环境中的状态变化，后者是学习语言序列中的统计规律。

不过，仅仅预测下一帧仍然不能证明模型理解了意义。所以后面还必须进行组合泛化和交互测试。

## **三、测试数据应该怎么做？**

这里我建议不要使用普通的随机 8:2 切分。

因为我们想验证的是模型是否真正形成了可以复用的概念，而不是记住训练样本。

例如，环境里存在：

| 形状 | 颜色 |
| -- | -- |
| 圆形 | 红色 |
| 圆形 | 蓝色 |
| 方形 | 红色 |
| 方形 | 蓝色 |

训练阶段可以只给模型看：

- 红色圆形。
- 蓝色方形。

测试阶段专门给它看：

- 蓝色圆形。
- 红色方形。

训练数据

[Kid Sublime verlaat Rednose Distrikt | VPRO 3voor12](https://images.openai.com/static-rsc-4/xZNULsD2l7mFyxofzXgCgykjbymloDteyinAmpFL8cc31cM8KbDinnGK_97sfhVkfK03OcLWen4dnh0Wt1a4su5AM4ffmQlMQq_LkK_mDa7h2IQrpJWBbCI64h9ZoNqfn0jejpGRiWStX-4X63mHrdgJ8vOitVOoyc0S7TZRkUV3bw3zkZjkbDv4SFu7fUFUG5NU?purpose=inline)

红色圆形

[BASIC SHAPES - Basic Geometric Shapes For Children](https://images.openai.com/static-rsc-4/JPsLZLYTQ2AjxFrQKldZFwHR4V94xSIb9Oop5iyqYKLI4JdA4uFBn5sF-muPQLJaGJSzujE7VxzuJi0lzKXsg4GONcfKkkv-xfQNaOIOP5g6keZS3N_mi3UIOza_VZVV3dibSVTA1KwdO5qYBwygJTPMfF2tdlOgbDZN6GMFWns?purpose=inline)

蓝色方形

测试数据：未见过的组合

[Test: Suma, resta, división, multiplicación y figuras geométricas. (2º - primaria - matemáticas)](https://images.openai.com/static-rsc-4/k34B86hNVquGfJb7cOAxtSsqSIsmk9Sqijxayu-4KAdgwQPgmin_J_0Zj2O-2grtlKmDdXLqBzQSdfw4jWLGprNpZ-hty0EWoQePNzWomHLM8S29fIFGrK0xKHCdE8n9HKVAXC8PSN7QlaE8P55IYb5FTWAh10oNVxnYfWK6MeM?purpose=inline)

蓝色圆形

[Appuntamenti con l’infinito: Riempire l’infinito. - Math is in the air](https://images.openai.com/static-rsc-4/YKbZy26Ip-T7h_4gHGkDqlSk1-gg9WkdvXdWhxbgXnIz8NcQDIrHUBs119OLnqPSqYKnZF8ejnepl3oF9nIE3IwFXD5_HZu592FjY-TC4--3jPKpsVsVnN_BxUdngXK8-SaMpuQqpMirYz65MKHMSze_JjCy-awkXNhPUCAU6R8?purpose=inline)

红色方形

这只是说明组合泛化测试的示意。实际训练需要覆盖足够多的其他对象、属性和环境变化。

为什么这个测试很重要？

因为如果模型真的形成了独立的颜色概念和形状概念，那么它不应该必须见过「蓝色圆形」才能理解蓝色圆形。

它应该能够组合已有的意义。

我们可以通过隐藏真值检查：

- 它有没有形成颜色维度？
- 有没有形成形状维度？
- 是否能分别识别这两种属性？
- 能否将它们组合起来？
- 更换背景、位置和大小后，能否保持理解？

另外，测试数据必须按完整实验场景划分。同一场景的连续帧不能一部分进入训练集，一部分进入测试集，否则会发生数据泄漏。

## **四、什么时候才开始准备文字数据？**

我建议等概念层已经具备一定能力，再开始引入文字。

这里可以做一个非常有意思的实验。

假设模型已经学会了：

- 不同颜色的区别。
- 不同形状的区别。
- 对象和属性的关系。

现在我们给它引入几个完全没有意义的符号：

`X7`、`K2`、`M9`。

注意，这些符号对模型而言仍然是未知的。

我们不告诉它：

- X7 = 红色。
- K2 = 圆形。
- M9 = 蓝色。

而是设计一些关联经验。

例如：

| 场景   | 同时出现的符号 |
| ---- | ------- |
| 红色圆形 | X7、K2   |
| 红色方形 | X7      |
| 蓝色圆形 | M9、K2   |
| 蓝色方形 | M9      |

这样，模型可以通过多个场景之间的共同特征，逐渐发现：

- X7 与红色特征有关。
- K2 与圆形特征有关。
- M9 与蓝色特征有关。

这里不是人工提供翻译，而是通过多次共同经验建立绑定。

这个方法可以参考跨情境词汇学习（Cross-Situational Word Learning）。

但有个条件：如果模型不能识别场景中的相关对象和属性，也没有任何注意、指向或交互反馈，那么单纯的共现仍然可能产生歧义。我们需要在实验中安排足够多的变化，让不同假设可以被区分。

这时候再把随机符号换成真正的汉字，例如：

- 红
- 圆
- 蓝

模型学习的仍然不是字与字的排列，而是符号与已有概念之间的对应关系。

## **五、句子意义的数据又应该怎么准备？**

当模型已经掌握概念和单个符号之后，才进入这个阶段。

这里要改变训练数据的组织方式。

传统语言模型的数据：

```
小明打开了门。
小红关上了窗户。
```

模型可能学习文字序列关系。

我们的数据应该是：

**语言符号组合 + 场景经验 + 意义关系。**

例如：

训练样本：

```
{
  "symbols": ["X7", "K2"],
  "scene": "scene_001.png"
}
```

模型需要学习这组符号与场景中对应意义的关系。

再看另一个：

```
{
  "symbols": ["K2", "X7"],
  "scene": "scene_002.png"
}
```

如果两个场景表达相同的意义，但符号顺序发生了变化，模型应该能够学习它们的语义关联，而不是机械地把序列顺序等同于意义。

后续再引入：

- 主体和对象。
- 行为和结果。
- 否定和肯定。
- 时间和因果。
- 条件和假设。

每次增加一种语义能力，都应单独设计训练样本和测试样本。

例如，否定的测试不能只看模型是否认识「不」这个字，而要看它是否真正区分：

「物体移动了。」

和：

「物体没有移动。」

这两者在意义结构上必须不同。

## **六、我建议实际建立的数据集目录**

工程团队可以直接按照下面的方式组织。

```
MDL-Dataset/
│
├── Phase0-World/
│   ├── train/
│   │   ├── observations/
│   │   └── transitions.jsonl
│   ├── validation/
│   └── test/
│
├── Phase1-Concept/
│   ├── train/
│   ├── validation/
│   └── test/
│
├── Phase2-Relations/
│   ├── train/
│   ├── validation/
│   └── test/
│
├── Phase3-Grounding/
│   ├── train/
│   ├── validation/
│   └── test/
│
├── Phase4-Composition/
│   ├── train/
│   ├── validation/
│   └── test/
│
└── Evaluation-Oracle/
    ├── object_truth.jsonl
    ├── concept_truth.jsonl
    ├── relation_truth.jsonl
    └── meaning_truth.jsonl
```

`Evaluation-Oracle` 必须与模型的数据读取权限隔离。

## **七、第一批数据究竟需要多少？**

我不建议一开始追求百万级数据量。

第一版原型可以从以下规模开始：

| 内容        | 建议初始规模     |
| --------- | ---------- |
| 实验对象类型    | 10～30种     |
| 属性维度      | 3～5种       |
| 行为类型      | 5～10种      |
| 独立实验场景    | 500～1000个  |
| 每个场景的变化记录 | 10～20步     |
| 独立组合泛化测试  | 至少覆盖若干未见组合 |

这只是验证数据管线和学习机制的起点，不是达到语义理解所需的数据量。

最重要的是数据生成器必须能够固定随机种子、重新生成相同实验、控制训练和测试条件。

这样以后发现模型失败时，我们才能判断是模型的问题、数据的问题，还是学习目标的问题。

## **八、我认为整个项目还缺少一个非常重要的设计：数据生成器**

实际上，我认为现在应该先让工程团队开发的不是神经网络，而是：

**Meaning Environment Generator（意义环境生成器）**

它负责自动制造模型可以学习的经验。

它需要有四项功能：

1. 生成对象及其属性。
2. 生成对象之间的关系。
3. 生成行为及其结果。
4. 自动保存模型可见数据和评估专用真值。

之后，模型每次学习，我们都可以自动生成一批新经验。

这样就不需要人工逐句编写训练语料了。

还有一个重要区别：我们不能把隐藏真值偷偷当作训练标签，再声称模型自主发现了意义。模型需要通过实际观察、预测误差、对象连续性及环境反馈来形成内部结构；隐藏真值只负责检验结果。

## **九、我想和你确认一个更深层的设计方向**

结合你之前提出的「学习就是不断降低惊奇度」的想法，我认为可以将整个数据设计建立在一个原则上：

**数据不是为了教会模型答案，而是为了让模型不断遇到可以发现规律、形成假设并验证假设的经验。**

这里有两种不同的研发方向：

**方向 A：观察式学习**

以感知为主

给模型大量不同场景，让它从重复、变化、相似和差异中发现概念。

主要研究：概念如何自主形成。

**方向 B：交互式学习**

以经验和反馈为主

让模型能够对环境采取行动，观察行动结果，根据预测与实际结果之间的差异修正自己的内部模型。

主要研究：概念、关系和因果如何形成。

**我倾向于 B，但 A 必须作为基础能力存在。**

原因是，单纯观察两个事物经常同时出现，不足以让模型理解它们之间的因果关系。交互可以让模型尝试不同动作，观察结果，从而获得更强的辨别依据。

我建议我们下一步不要急着继续扩展理论，而是把 Phase 0 变成一份真正能写代码的实验数据规范：明确环境规则、每一条数据如何产生、模型能看到什么、每项训练任务如何计算误差、测试程序如何给出分数。

**先把第一个没有文字、只有经验的学习实验跑通。** 这将是整个意义驱动架构最重要的起点。
