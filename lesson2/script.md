# Lesson 2 上课脚本

> 讲师完整授课指南 · 约 90 分钟
> 格式说明：🎤 = 讲师口述 | 💻 = 现场演示 | ⏱ = 时间标记 | 🎯 = 教学目标 | 💬 = 互动环节

---

## 课前准备（上课前 15 分钟）

### 环境检查清单

- [ ] 安装并登录 Cursor 编辑器
- [ ] 在 Cursor 中打开 `lesson2/` 项目文件夹
- [ ] 确认 Cursor AI 功能可用（按 Cmd+L 能弹出 Chat）
- [ ] 准备一个空的 Python 文件 `demo.py` 用于现场演示
- [ ] 预训练好异常检测模型（`checkpoints/best_autoencoder.pth`）
- [ ] 运行一遍 `python src/train.py --epochs 3` 确认无报错
- [ ] 运行一遍 `python src/visualize.py` 确认可视化输出正常
- [ ] 提前打开 TensorBoard（`tensorboard --logdir=runs`）
- [ ] 准备几段**有 bug 的代码**用于调试演示（见下方"调试演示素材"）
- [ ] Slides 投屏

### 调试演示素材

提前在 `demo.py` 中准备以下有 bug 的代码片段：

```python
# Bug 1: Shape mismatch
import torch
import torch.nn as nn

class BuggyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 64, 3, padding=1)
        self.fc = nn.Linear(256, 10)  # 维度故意写错
    
    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

# Bug 2: Device mismatch
model = BuggyModel()
x = torch.randn(1, 3, 32, 32).cuda()  # 数据在 GPU
output = model(x)                       # 模型在 CPU

# Bug 3: 训练循环缺少 zero_grad
for epoch in range(10):
    for images, labels in train_loader:
        outputs = model(images)
        loss = criterion(outputs, labels)
        # optimizer.zero_grad()   # 故意注释掉
        loss.backward()
        optimizer.step()
```

---

## Part 1：Cursor 快速上手

⏱ **0:00 - 0:15（15 分钟）**

🎯 让学生了解 Cursor 的核心功能，能打开 Chat 和 Composer。

---

### 翻到幻灯片：标题页

🎤 **口述：**

> 大家好，欢迎来到第二节课。上节课我们学了 PyTorch 的核心技能，今天我们来学一个让你开发效率翻倍的工具——Cursor。
>
> Cursor 是什么？简单说，它就是一个**内置了 AI 的代码编辑器**。它基于 VS Code，所以界面和操作你们都很熟悉。但它多了一个超能力：你可以用自然语言告诉它"我想写什么"，它就帮你写出来。
>
> 今天的目标是：用 Cursor 从零搭建一个异常检测项目，体验 AI 辅助开发的完整工作流。

---

### 翻到幻灯片：核心功能速查

🎤 **口述：**

> Cursor 有四个核心功能，对应四个快捷键。我来一个个演示。

💻 **现场演示——Chat：**

> （按 Cmd+L 打开 Chat 面板）
>
> 这是 Chat，就像和 ChatGPT 对话一样。你可以问它任何问题。

🎤 **口述：**

> 来试试——我输入：`什么是 BatchNorm？为什么深度学习中经常使用它？`
>
> （等 AI 回答）
>
> 看到了吗？它不只是给你百度百科式的回答，它理解代码上下文，回答会结合 PyTorch 的 API 来讲。

💻 **现场演示——Composer：**

> （按 Cmd+I 打开 Composer）

🎤 **口述：**

> 这是 Composer，它可以直接帮你改代码，而且支持同时改多个文件。我们等一下会大量使用它。

💻 **现场演示——Tab 补全：**

> （打开一个空 Python 文件，输入 `import torch` 回车，然后输入 `# 创建一个 3x3 的随机矩阵`，等待 Tab 补全）

🎤 **口述：**

> 注意看——我只写了一行注释，按 Tab 以后 AI 就帮我补全了代码。这个功能在写重复性代码的时候特别爽。

💻 **现场演示——内联编辑：**

> （选中刚生成的代码，按 Cmd+K，输入："改成 5x5 矩阵，并打印其形状和数据类型"）

🎤 **口述：**

> Cmd+K 是内联编辑——选中一段代码，用自然语言告诉 AI 怎么改，它直接改在原处。不用切到 Chat 再复制粘贴。

---

### 翻到幻灯片：AI 模型选择

🎤 **口述：**

> Cursor 支持多种 AI 模型。日常写代码用 Claude Sonnet 就够了，它速度快、质量也不错。如果你遇到特别复杂的问题，比如要设计一个复杂的网络架构，可以切换到 Claude Opus，推理能力更强但也更慢一些。
>
> 建议大家先用默认的模型，遇到不满意的回答再手动切换。

---

### 翻到幻灯片：@ 引用上下文

🎤 **口述：**

> 这是 Cursor 最强大的功能之一—— @ 引用。它能让 AI 看到你指定的文件、文件夹，甚至搜索网页。

💻 **现场演示：**

> （在 Chat 中输入：`@lesson1/src/model.py 用中文解释这个模型的架构，有哪些层，参数量大概多少`）

🎤 **口述：**

> 看到了吗？我用 `@model.py` 引用了上节课的模型文件，AI 就能直接读取文件内容来回答。不需要我复制粘贴代码。
>
> 记住一个原则：**给 AI 越多上下文，它的回答越准确。** 用 @ 引用远比口头描述有效。

---

### 翻到幻灯片：Rules 配置

🎤 **口述：**

> 最后一个配置：Project Rules。你可以在项目里放一个规则文件，告诉 AI "在这个项目里，请始终遵循这些规范"。
>
> 比如我这里写了：所有函数都加类型注解、推理时用 torch.no_grad、遵循 PEP 8 命名。这样不管谁来用 Cursor 写代码，AI 生成的代码风格都是一致的。
>
> 这个先了解就好，我们继续。

---

### 💬 动手练习（2 分钟）

🎤 **口述：**

> 现在请大家打开 Cursor，按 Cmd+L 打开 Chat，试试让 AI 解释上节课 `model.py` 的代码。如果你还没安装 Cursor，可以先看我演示，课后再自己试。

---

## Part 2：用 Cursor 写 PyTorch 代码

⏱ **0:15 - 0:35（20 分钟）**

🎯 掌握用 Cursor 生成 PyTorch 模型、Dataset 和训练代码。

---

### 翻到幻灯片：自然语言 → 模型代码

🎤 **口述：**

> 好，现在进入今天最精彩的环节——让 AI 帮你写 PyTorch 代码。
>
> 想象一下：你想做一个异常检测的项目，需要一个卷积自编码器。以前你得自己一层一层算通道数、算特征图尺寸。现在呢？

💻 **现场演示——用 Composer 生成模型：**

1. 打开 Composer（Cmd+I）
2. 在 `demo.py` 中（或新建一个文件）
3. 输入 prompt：

> "创建一个用于异常检测的卷积自编码器（AutoEncoder），输入是 3x256x256 的图片，编码器使用 4 层卷积逐步缩小空间尺寸，通道数为 [64, 128, 256, 512]，每层卷积后加 BatchNorm 和 ReLU。解码器使用转置卷积恢复到原始尺寸。加上编码器到解码器的跳跃连接。输出用 Sigmoid 激活。"

🎤 **讲解生成过程：**

> （等 AI 生成完毕）
>
> 大家看，我用一段自然语言描述，AI 就生成了一个完整的 AutoEncoder。我们来看看它生成的代码质量：
>
> - 通道数 [64, 128, 256, 512] 对不对？对的。
> - 有 BatchNorm 吗？有。
> - 跳跃连接？有，用 `torch.cat` 实现的。
> - 类型注解？有。
>
> 几乎可以直接用。当然如果有不满意的地方，我们可以进一步修改。

---

### 翻到幻灯片：内联编辑

💻 **现场演示——用 Cmd+K 修改结构：**

1. 选中生成的编码器部分
2. 按 Cmd+K
3. 输入：`在每个卷积块中添加 Dropout(0.1)`

🎤 **口述：**

> 看，我选中编码器的代码，用 Cmd+K 告诉 AI "加个 Dropout"，它就精准地在每个块里加上了 Dropout 层。不需要我手动一个个改。
>
> 这就是 Cursor 的价值——**你描述你想要什么，AI 执行具体的代码修改。**

---

### 翻到幻灯片：Tab 补全

💻 **现场演示——注释驱动开发：**

1. 新建空文件
2. 输入以下注释：

```python
# PyTorch Dataset that loads images from a folder
# Supports train/test split
# Training set: RandomCrop, HorizontalFlip, ColorJitter
# Test set: Resize only
# Returns (image_tensor, label)
```

3. 回车，等待 Tab 补全
4. 按 Tab 接受

🎤 **口述：**

> 这叫"注释驱动开发"——你先用注释描述需求，AI 帮你实现。注释写得越详细，补全的代码越接近你的需求。
>
> 这种方式特别适合写模板代码、数据加载器这类有固定模式的代码。

---

### 💬 动手练习（3 分钟）

🎤 **口述：**

> 现在请大家用 Composer 试试生成一段代码。可以是一个简单的 CNN、一个 Dataset、或者一个训练循环——任何你想让 AI 帮你写的 PyTorch 代码。
>
> 3 分钟时间，看看 AI 生成的代码质量怎么样。

（巡视教室，帮助遇到问题的同学）

---

## Part 3：调试与问题排解

⏱ **0:35 - 0:55（20 分钟）**

🎯 掌握用 Cursor 分析报错、审查代码、添加文档。

---

### 翻到幻灯片：Shape Mismatch

🎤 **口述：**

> 写 PyTorch 最常遇到的报错就是维度不匹配。一个 tensor 是 128x512，另一个是 256x10，乘不起来。以前你得自己从模型第一层开始算每一层的输出维度，非常痛苦。
>
> 现在有了 Cursor，debug 变得简单多了。我来演示。

💻 **现场演示——调试 Shape Mismatch：**

1. 打开预先准备的 `demo.py`（Bug 1 代码）
2. 运行代码，触发报错
3. 复制报错信息
4. 按 Cmd+L 打开 Chat
5. 粘贴报错 + 输入：`@demo.py 分析这个 shape mismatch 报错，告诉我应该把 fc 层的输入维度改成多少`

🎤 **讲解 AI 回答：**

> 看，AI 分析出了问题：`nn.Conv2d(3, 64, 3, padding=1)` 处理 32x32 的输入后，输出是 64x32x32，展平后是 64×32×32 = 65536。但 `nn.Linear(256, 10)` 期待的输入是 256。
>
> AI 直接给出修复方案：要么加池化层减小特征图，要么把 Linear 的输入维度改成 65536。
>
> 以前你得自己拿笔算，现在 AI 一秒搞定。

---

### 翻到幻灯片：Device Mismatch

💻 **现场演示——调试 Device Mismatch：**

🎤 **口述：**

> 第二个常见错误：device mismatch。数据在 GPU，模型在 CPU——或者反过来。

> （如果有 GPU 可以直接演示，没有的话口头讲解）
>
> 解决方法很简单，但新手经常忘：
> 1. 模型 `model.to(device)`
> 2. 每个 batch 的数据 `images.to(device)`, `labels.to(device)`
> 3. 新建的 tensor 也要放到对的设备上
>
> 把报错粘贴给 Cursor Chat，它会精确告诉你哪行代码的 tensor 在错误的设备上。

---

### 翻到幻灯片：AI 代码审查

🎤 **口述：**

> Cursor 不只能帮你写代码，还能帮你**审查代码**。这在深度学习项目中特别有用，因为很多 bug 不会报错——代码能跑，但结果不对。

💻 **现场演示——代码审查：**

1. 打开 `lesson2/src/model.py`
2. 选中 `SimpleAutoEncoder` 类
3. Cmd+L，输入：`审查这段 AutoEncoder 的代码，找出设计上的问题和可以改进的地方`

🎤 **讲解 AI 回答：**

> AI 可能会指出：
> - 编码器没有 BatchNorm，训练可能不稳定
> - 没有跳跃连接，重建细节可能丢失
> - 最后一层 Sigmoid 前没有 BatchNorm
> - 可以考虑加 Dropout 防过拟合
>
> 这些都是合理的改进建议。在实际工作中，你可以先写一个快速版本，然后让 AI 帮你审查和改进。

---

### 翻到幻灯片：类型注解与文档

💻 **现场演示——添加文档：**

1. 打开 `demo.py`，写一个简单的训练函数（不带文档）：

```python
def train(model, loader, optimizer, device):
    model.train()
    total_loss = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        loss = nn.functional.cross_entropy(model(images), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(loader)
```

2. 选中这段代码
3. Cmd+K，输入：`添加完整的类型注解和 Google 风格的文档字符串`

🎤 **口述：**

> 看，AI 自动加上了参数类型注解、返回值类型、完整的文档字符串，包括 Args 和 Returns。
>
> 这在写论文配套代码或者交付给团队的时候非常有用——你先快速写完功能，最后批量让 AI 加文档。

---

### 💬 动手练习（3 分钟）

🎤 **口述：**

> 请大家打开 `lesson2/src/model.py`，选中 `SimpleAutoEncoder` 这个类，用 Chat 让 AI 审查并给出改进建议。
>
> 然后试试用 Cmd+K 根据 AI 的建议修改代码。

---

## Part 4：实验管理与可视化

⏱ **0:55 - 1:15（20 分钟）**

🎯 掌握 TensorBoard 集成和训练过程监控。

---

### 翻到幻灯片：TensorBoard 集成

🎤 **口述：**

> 训练深度学习模型，光看 print 出来的数字是不够的。你需要看曲线——loss 是在平稳下降还是在震荡？学习率变化是否合理？模型重建的图片看起来怎么样？
>
> TensorBoard 就是干这个的。PyTorch 对 TensorBoard 有原生支持。

💻 **展示 `src/train.py` 中的 TensorBoard 代码：**

🎤 **口述：**

> 大家看我们的训练脚本，这几行是关键：
> - `SummaryWriter` 创建日志写入器
> - `add_scalar` 记录标量（loss、学习率）
> - `add_images` 记录图片（重建对比）
> - 训练结束后 `writer.close()`
>
> 就这么简单。你只要在训练循环里插入几行 `writer.add_xxx`，TensorBoard 就帮你画出漂亮的曲线。

---

💻 **现场演示——运行训练并查看 TensorBoard：**

1. 运行训练（如果时间紧，用预训练好的结果）：

```bash
cd lesson2
python src/train.py --epochs 10
```

2. 打开 TensorBoard：

```bash
tensorboard --logdir=runs
```

3. 在浏览器中展示：
   - 打开 `http://localhost:6006`
   - 展示 Loss/train 和 Loss/val 曲线
   - 展示 LR 曲线
   - 展示 Reconstruction 标签下的图片对比

🎤 **口述：**

> 这就是 TensorBoard 的界面。上面是损失曲线——训练集和验证集的损失都在下降，说明模型在正常学习。
>
> 下面的 Images 标签更直观——左边是原图，右边是模型重建的图。随着训练进行，重建质量越来越好。
>
> 这种可视化在调参时非常有用。比如你发现训练集 loss 下降但验证集 loss 上升——过拟合了，需要加正则化。

---

### 翻到幻灯片：WandB

🎤 **口述：**

> 除了 TensorBoard，还有一个更强大的工具叫 WandB（Weights & Biases）。它是云端的，支持团队协作、实验对比、超参数搜索。
>
> 集成也很简单——`wandb.init` 初始化，`wandb.log` 记录，`wandb.finish` 结束。
>
> 如果你在写论文或者做团队项目，强烈推荐用 WandB。今天先了解就好，有兴趣的同学课后可以试试。

---

### 💻 现场演示——用 Cursor 生成 WandB 集成代码

🎤 **口述：**

> 来看看用 Cursor 有多快——

💻 **在 Chat 中输入：**

> `@src/train.py 帮我给这个训练脚本添加 WandB 日志记录，保留现有的 TensorBoard，在此基础上额外添加 WandB。记录训练/验证损失、学习率、每 5 个 epoch 记录重建图片。添加 argparse 参数 --use-wandb 控制是否启用。`

🎤 **口述：**

> 看到了吗？AI 几秒钟就生成了完整的 WandB 集成代码，包括初始化、日志记录和参数控制。你手动写可能要 15 分钟，现在 15 秒。
>
> 这就是 AI 辅助开发的魔力——把你从重复性工作中解放出来，专注在**设计和思考**上。

---

### 💬 动手练习（3 分钟）

🎤 **口述：**

> 现在请大家运行训练脚本，然后打开 TensorBoard 看看效果：

```bash
cd lesson2
python src/train.py --epochs 10
tensorboard --logdir=runs
```

> 如果你的电脑运行太慢，可以用 `--epochs 5` 或者 `--model simple`。

---

## Part 5：实战项目演示

⏱ **1:15 - 1:30（15 分钟）**

🎯 展示用 Cursor 从零搭建项目的完整工作流，加深对异常检测任务的理解。

---

### 翻到幻灯片：项目概览

🎤 **口述：**

> 最后一个环节，我们来整体看一下今天的异常检测项目。
>
> 这个项目的思路很简单：我们训练一个 AutoEncoder 来重建正常图片。因为它只见过正常图片，所以对于异常图片——比如有划痕、污渍、破洞的——它重建得不好，重建误差就大。我们用重建误差作为异常得分。
>
> 这个方法叫做 "reconstruction-based anomaly detection"，是工业缺陷检测中最经典的方法之一。你可能听过 PatchCore、DRAEM、Dinomaly 这些更高级的方法，它们的基本思路类似，只是特征提取方式不同。

---

### 翻到幻灯片：AutoEncoder 架构

🎤 **口述：**

> 我们的 AutoEncoder 是一个 U-Net 风格的架构——编码器和解码器之间有跳跃连接。
>
> 编码器：4 层卷积，通道 64→128→256→512，空间尺寸从 256 逐步缩小到 16。
> 解码器：4 层转置卷积，反过来恢复到 256×256。
> 跳跃连接：把编码器的特征 cat 到解码器对应层，帮助恢复细节。

💻 **打开 `src/model.py`，快速讲解关键代码：**

> 重点指出 `Encoder.forward` 中返回的 skips，以及 `Decoder.forward` 中的 `torch.cat`。

---

### 翻到幻灯片：从零搭建（演示）

🎤 **口述：**

> 现在我来回顾，如果我们真的从零开始，用 Cursor 搭建这个项目会是什么体验。

💻 **快速演示四步工作流（不需要完整跑，做意思到即可）：**

**步骤 1：用 Composer 生成模型**

> 打开 Composer，输入对 AutoEncoder 的描述（前面已经演示过了），指出这就是 `model.py` 的来源。

**步骤 2：用 Chat 生成数据加载**

> 在 Chat 中输入：`为异常检测创建一个合成数据集，正常样本是棋盘格纹理加噪声，异常样本在上面添加随机矩形缺陷（划痕、污渍、破洞三种类型）。支持控制异常比例和图像尺寸。`
>
> 指出这就是 `dataset.py` 中 `SyntheticAnomalyDataset` 的来源。

**步骤 3：Tab 补全训练循环**

> 在空文件中写注释：`# Train anomaly detection AutoEncoder with MSE loss, Adam optimizer, ReduceLROnPlateau, TensorBoard logging, and early stopping`
>
> 按 Tab，展示 AI 补全的训练循环。

**步骤 4：用 Chat 生成可视化**

> `为异常检测模型生成可视化代码：1. 原图vs重建vs误差网格图 2. 正常vs异常的分数分布直方图 3. ROC曲线 4. 异常区域热力图叠加`

🎤 **口述：**

> 四步下来，一个完整的项目就出来了。实际上 `src/` 下面的四个文件就是这么来的。整个过程可能不到 30 分钟，而以前手动写至少要半天。

---

### 翻到幻灯片：可视化结果

💻 **运行可视化脚本：**

```bash
python src/visualize.py
```

> （如果有预训练模型，展示生成的四张图。如果没有，用随机权重演示——重建效果会很差但可以展示代码能跑。）

🎤 **讲解每张图：**

> 1. **reconstruction_grid.png** — 第一行是原图，第二行是重建，第三行是误差。正常图片重建得好，异常图片误差明显。
>
> 2. **score_distribution.png** — 正常样本的异常分数聚集在低分区，异常样本在高分区。两个分布分得越开，检测效果越好。
>
> 3. **roc_curve.png** — ROC 曲线，AUROC 越接近 1.0 越好。
>
> 4. **error_heatmap.png** — 误差热力图叠加在原图上，红色区域就是模型认为"异常"的地方。

---

### 翻到幻灯片：工作流最佳实践

🎤 **口述：**

> 最后我总结一下 Cursor 辅助深度学习开发的最佳实践：
>
> 第一步，**需求分析用 Chat**。先和 AI 讨论方案，让它给架构建议。比如"我要做异常检测，用什么方法好？"
>
> 第二步，**代码生成用 Composer**。一次性描述清楚，让 AI 批量生成代码。
>
> 第三步，**快速迭代用 Tab 和 Cmd+K**。小修改用内联编辑，模板代码用 Tab 补全。
>
> 第四步，**调试用 Chat + 报错信息**。遇到报错不要慌，直接粘贴给 AI。
>
> 第五步，**代码审查也用 Chat**。写完以后让 AI 帮你检查 bug 和性能问题。
>
> 养成这个习惯，你的开发效率会有质的飞跃。

---

## 课堂小结与 Q&A

⏱ **1:30 - 1:35（5 分钟）**

---

### 翻到幻灯片：课堂小结

🎤 **口述：**

> 让我回顾一下今天学到的内容：
>
> 1. **Cursor 四大功能**：Chat 对话、Composer 多文件编辑、Tab 补全、Cmd+K 内联编辑
> 2. **AI 写代码**：用自然语言描述需求，AI 生成 PyTorch 代码，注释驱动开发
> 3. **AI 调试**：粘贴报错信息，AI 定位问题并给修复方案
> 4. **实验管理**：TensorBoard 记录训练过程，WandB 做云端管理
> 5. **完整工作流**：从需求分析到代码审查，每个环节都有 AI 辅助
>
> 更多 Cursor 使用技巧，请参考我们准备的 `cursor_tips.md`。

---

### 翻到幻灯片：结束语

🎤 **口述：**

> 最后和大家分享一个观点：**AI 不会取代程序员，但会用 AI 的程序员会取代不会的。**
>
> Cursor 这样的工具不是要代替你思考——你仍然需要理解深度学习原理、需要做架构决策、需要判断代码质量。AI 是你的助手，帮你处理繁琐的部分，让你专注在最有价值的工作上。
>
> 两节课的内容就到这里。希望大家回去以后能把今天学到的东西用起来——打开 Cursor，训练一个模型，用 TensorBoard 看看训练曲线。实践是最好的学习方式。
>
> 谢谢大家！有什么问题可以现在问。

---

## 应急预案

### 如果 Cursor AI 服务不稳定

- 提前准备好几段 AI 生成的代码截图作为备选
- 切换 AI 模型（如 Sonnet → GPT-4o）
- 用 Chat 的离线缓存功能

### 如果训练太慢

```bash
# 用简单模型 + 少 epoch
python src/train.py --model simple --epochs 5

# 或直接用预训练模型演示可视化
python src/visualize.py --checkpoint checkpoints/best_autoencoder.pth
```

### 如果 TensorBoard 打不开

- 检查端口 6006 是否被占用：`lsof -i :6006`
- 换端口：`tensorboard --logdir=runs --port 6007`
- 备选：直接展示 `results/` 下的可视化图片

### 常见学生提问

- **"Cursor 收费吗？"** → 有免费额度，Pro 版按月订阅，学生可以申请优惠。
- **"AI 生成的代码能直接用在生产吗？"** → 需要人工审查。AI 是辅助工具，不能完全依赖。
- **"有什么更高级的异常检测方法？"** → PatchCore（基于特征匹配）、DRAEM（生成式）、Dinomaly（基于 ViT）。推荐阅读 Anomalib 库。
- **"怎么在自己的数据集上用？"** → 修改 `dataset.py`，把 `use_synthetic=False`，指定你的数据目录。MVTecDataset 类已经支持标准目录格式。
