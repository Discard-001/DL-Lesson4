# Lesson 1 上课脚本

> 讲师完整授课指南 · 约 90 分钟
> 格式说明：🎤 = 讲师口述 | 💻 = 现场演示 | ⏱ = 时间标记 | 🎯 = 教学目标 | 💬 = 互动环节

---

## 课前准备（上课前 10 分钟）

### 环境检查清单

- [ ] 打开终端，确认 `python` 和 `torch` 可用
- [ ] 打开编辑器，预加载 `lesson1/src/` 下所有文件
- [ ] 确认 CIFAR-10 数据集已下载（运行 `python src/dataset.py`）
- [ ] 提前运行 `python src/train.py --epochs 5` 确保代码无报错
- [ ] 准备一个 Python REPL / Jupyter Notebook 用于现场演示
- [ ] Slides 投屏到大屏幕
- [ ] 在 `checkpoints/` 下准备一个预训练好的模型（备用，避免现场训练等太久）

---

## Part 1：开场 — 为什么选 PyTorch

⏱ **0:00 - 0:15（15 分钟）**

🎯 让学生理解 PyTorch 在框架生态中的位置，建立学习动机。

---

### 翻到幻灯片：标题页

🎤 **口述：**

> 大家好，欢迎来到 PyTorch 深度学习实战课程。今天是第一节课，我们的目标是：从零开始，掌握 PyTorch 的核心技能，到课程结束时能够独立完成一个 CIFAR-10 图像分类项目。
>
> 我先做个简单的假设——在座的各位应该都了解深度学习的基本概念，比如反向传播、CNN、损失函数这些。今天我们不讲理论，重点是**怎么用 PyTorch 把这些概念落地成代码**。

---

### 翻到幻灯片：学习路线

🎤 **口述：**

> 今天的路线是这样的：先花 15 分钟聊聊为什么选 PyTorch，然后进入 Tensor 和自动求导，这是 PyTorch 的地基。接着我们用 nn.Module 搭建神经网络，再学完整的训练流程。最后留 10 分钟讲一些实用技巧。
>
> 每个环节都会有代码演示和动手练习的机会。

---

### 翻到幻灯片：框架生态

🎤 **口述：**

> 现在深度学习框架主要三家：PyTorch、TensorFlow 和 JAX。
>
> TensorFlow 早些年是霸主，Google 出品，生态很成熟，但它 1.x 版本的静态图写起来实在太痛苦了。2.x 加了 Eager Execution，好了很多，但社区已经转向了。
>
> JAX 是 Google 的另一个项目，函数式风格，适合做高性能计算和 TPU 场景，但学习曲线陡峭，生态还不够丰富。
>
> **PyTorch 是目前学术界和工业界的首选。** 学术界超过 80% 的论文用 PyTorch，Meta、Tesla、OpenAI、字节、腾讯这些公司也在大规模使用。

---

### 翻到幻灯片：四大优势

🎤 **口述：**

> PyTorch 为什么赢？我总结四个关键词：
>
> 第一，**动态图**。你在写 forward 的时候，可以直接用 Python 的 if/else、for 循环来控制数据流。TensorFlow 1.x 你得用 `tf.cond` 这种奇怪的 API，调试起来非常痛苦。
>
> 第二，**Pythonic**。PyTorch 的代码读起来就像普通 Python 代码，没有什么 Session、Graph 这些额外概念。你会写 Python 就会写 PyTorch。
>
> 第三，**生态**。torchvision 处理图像、torchaudio 处理音频，HuggingFace 的 Transformers 库底层就是 PyTorch。你想做什么任务，基本都有现成的轮子。
>
> 第四，**工业采用**。这不是一个只能做实验的玩具，大公司真的在用它做生产系统。

---

### 💬 互动环节

🎤 **口述：**

> 在开始写代码之前，我想先了解一下大家的背景。**你之前用过什么深度学习框架？遇到过什么痛点？**
>
> （等待 2-3 位同学分享，对每位做简短回应）
>
> 好的，记住大家提到的这些痛点，等会你们会看到 PyTorch 是怎么解决它们的。

---

## Part 2：Tensor 与自动求导

⏱ **0:15 - 0:35（20 分钟）**

🎯 掌握 Tensor 的创建、操作和 GPU 加速；理解 Autograd 的工作原理。

---

### 翻到幻灯片：Tensor 基本单位

🎤 **口述：**

> 好，我们正式进入代码环节。PyTorch 的一切始于 Tensor——你可以把它理解为一个**支持 GPU 加速的多维数组**，比 NumPy 的 ndarray 多了两个超能力：能跑 GPU，能自动求导。

💻 **现场演示（打开 Python REPL）：**

```python
import torch

# 创建张量
x = torch.tensor([1.0, 2.0, 3.0])
print(x)
print(x.dtype)   # float32
print(x.shape)   # torch.Size([3])

# 特殊张量
zeros = torch.zeros(3, 4)
rand = torch.randn(3, 4)
print(rand)
```

🎤 **口述：**

> 注意 `torch.randn` 是标准正态分布，`torch.rand` 是 [0,1) 均匀分布，新手容易搞混。
>
> 还有一个小细节：`torch.from_numpy()` 和 NumPy 数组**共享内存**，改一个另一个也变。这在某些场景很方便，但也要小心。

💻 **演示共享内存：**

```python
import numpy as np
a = np.array([1, 2, 3])
t = torch.from_numpy(a)
a[0] = 999
print(t)   # tensor([999, 2, 3]) — 跟着变了！
```

---

### 翻到幻灯片：常用操作

💻 **继续演示：**

```python
x = torch.randn(2, 3, 4)
print(x.shape)          # (2, 3, 4)
print(x.view(2, 12).shape)  # (2, 12) — reshape

# 矩阵乘法
a = torch.randn(3, 4)
b = torch.randn(3, 4)
print((a @ b.T).shape)  # (3, 3)
```

🎤 **口述：**

> `view` 和 NumPy 的 `reshape` 类似，但要求内存连续。如果报错，换成 `reshape` 或先 `.contiguous()` 再 `.view()`。
>
> 矩阵乘法用 `@` 运算符，等价于 `torch.matmul()`。这个会在写全连接层的时候大量用到。

---

### 翻到幻灯片：GPU 加速

💻 **演示：**

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using: {device}")

x = torch.randn(1000, 1000, device=device)
print(x.device)
```

🎤 **口述：**

> 这行代码以后你会写无数遍。它的意思是：有 GPU 就用 GPU，没有就用 CPU。我们把它赋给一个 `device` 变量，后面所有的 tensor 和 model 都往这个设备上放。
>
> Mac 用户如果用 M 系列芯片，还可以用 `"mps"` 后端，Apple 自己的 GPU 加速。

---

### 翻到幻灯片：Autograd

🎤 **口述：**

> 现在来到 PyTorch 最核心的特性——**自动求导**。
>
> 深度学习本质上就是在做优化：定义一个损失函数，然后用梯度下降最小化它。手动算梯度对简单函数还行，对一个几百万参数的网络就不可能了。PyTorch 帮你自动搞定。

💻 **演示——手动 vs 自动对比：**

```python
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2 + 2 * x + 1   # y = x² + 2x + 1
y.backward()
print(x.grad)   # 8.0
```

🎤 **口述：**

> 我们来验证一下：y = x² + 2x + 1，dy/dx = 2x + 2。代入 x=3，得 2×3+2 = 8。和 PyTorch 算出来的一模一样。
>
> 这背后的原理是：当你对一个 `requires_grad=True` 的 tensor 做操作时，PyTorch 悄悄记录了整个计算过程（构建计算图）。调用 `backward()` 就是沿着这个图反向传播，用链式法则算出所有梯度。

---

### 翻到幻灯片：关闭梯度

🎤 **口述：**

> 自动求导虽然方便，但有代价——它要维护计算图，占显存。**推理（预测）的时候不需要梯度**，必须关掉。
>
> 两种方式：`with torch.no_grad():` 上下文管理器，或者 `@torch.no_grad()` 装饰器。这是一个非常重要的习惯，忘了关梯度是显存溢出的常见原因。

---

### 💬 动手练习 1（3 分钟）

🎤 **口述：**

> 现在请大家动手试试：用 PyTorch 做一个线性回归 y = wx + b 的梯度下降。
> 给定 x=3, y_true=10，初始 w=2, b=1，算出 loss = (y_pred - y_true)² 后 backward，看看 w.grad 和 b.grad 是多少。
>
> 给大家 3 分钟。

（等待学生完成，然后一起对答案）

🎤 **对答案：**

> y_pred = 2×3+1 = 7，loss = (7-10)² = 9。
> dloss/dw = 2(y_pred - y_true) × x = 2×(-3)×3 = -18。
> dloss/db = 2(y_pred - y_true) × 1 = -6。
> 大家跑出来是不是 w.grad = -18, b.grad = -6？

---

## Part 3：搭建神经网络

⏱ **0:35 - 1:00（25 分钟）**

🎯 掌握 nn.Module 的使用规范，理解 Sequential vs 自定义 forward 的区别。

---

### 翻到幻灯片：nn.Module 基类

🎤 **口述：**

> 好，有了 Tensor 和自动求导的基础，我们来搭建真正的神经网络。
>
> PyTorch 里所有模型都继承自 `nn.Module`。你只需要做两件事：
> 1. 在 `__init__` 里定义你要用的层
> 2. 在 `forward` 里定义数据怎么流过这些层
>
> 就这么简单。

💻 **演示（打开编辑器展示代码）：**

```python
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

model = MyModel()
print(model)  # 展示模型结构
print(sum(p.numel() for p in model.parameters()))  # 参数量
```

---

### 翻到幻灯片：为什么用 nn.Module

🎤 **口述：**

> 你可能会想：我直接用函数写不行吗？比如定义一个 `forward` 函数，里面用矩阵乘法？
>
> 技术上可以，但你会失去 nn.Module 的所有好处：
> - `model.parameters()` 自动帮你收集所有需要训练的参数，传给优化器
> - `model.to(device)` 一行代码把整个模型搬到 GPU
> - `model.train()` 和 `model.eval()` 控制 BatchNorm 和 Dropout 的行为
> - `model.state_dict()` 让保存和加载模型变得极其简单
>
> 所以，**永远继承 nn.Module**，这是 PyTorch 的最佳实践。

---

### 翻到幻灯片：常用层速查

🎤 **口述：**

> 这张表列出了最常用的六种层。前三个——Linear、Conv2d、BatchNorm——你在几乎每个项目里都会用到。
>
> 几个要注意的点：
> - `Conv2d` 的第一个参数是**输入通道数**不是图片尺寸
> - `BatchNorm2d` 的参数要和上一层的输出通道数匹配
> - `Dropout` 只在 `model.train()` 模式下生效

---

### 翻到幻灯片：Sequential vs 自定义 forward

🎤 **口述：**

> `nn.Sequential` 适合简单的层堆叠——一层接一层，中间没有分叉。
>
> 但很多时候你需要更灵活的控制，比如**残差连接**——把输入加到输出上。这种情况必须自定义 `forward`。
>
> 来看这个例子：`return torch.relu(self.bn(self.conv(x))) + x`，最后这个 `+ x` 就是跳跃连接，Sequential 做不到。

---

### 翻到幻灯片：CIFAR-10 CNN

💻 **打开 `src/model.py`，展示完整模型代码：**

🎤 **口述：**

> 我们的实战项目是 CIFAR-10 分类。这个模型的结构是：一个初始卷积层，然后三组残差块，每组两个 ResidualBlock。通道数 32→64→128→256，空间尺寸 32→32→16→8。最后全局平均池化到 1×1，接一个全连接层输出 10 个类别。
>
> 大家看一下 `ResidualBlock` 这个类——它的 `forward` 里有 `out += self.shortcut(x)`，这就是残差连接。

💻 **运行 model.py：**

```bash
python src/model.py
```

> 展示输出：Input shape、Output shape、Total parameters

---

### 💬 动手练习 2（3 分钟）

🎤 **口述：**

> 请大家打开 `src/model.py`，试试修改 `CIFAR10Model` 的通道数。比如把 layer1 的输出从 64 改成 128，看看参数量会变多少。
> 或者大胆点，加一个 layer4。
>
> 3 分钟时间。

（等待学生尝试，选一位分享结果）

---

## Part 4：训练流程三件套

⏱ **1:00 - 1:20（20 分钟）**

🎯 掌握 DataLoader → 损失函数/优化器 → 训练循环的完整流程。

---

### 翻到幻灯片：DataLoader

🎤 **口述：**

> 有了模型，接下来需要数据。PyTorch 的数据管线有两个核心组件：
> - **Dataset**：定义"怎么读取一个样本"
> - **DataLoader**：自动帮你做 batching、shuffling、多线程加载
>
> 好消息是，对于 CIFAR-10 这种经典数据集，torchvision 已经帮你写好了 Dataset，我们直接用就行。

💻 **打开 `src/dataset.py`，讲解关键代码：**

🎤 **口述：**

> 注意 `transforms.Compose` 这个管线——它把多个数据变换串联起来。训练集我们做了 RandomCrop 和 RandomHorizontalFlip（数据增强），测试集只做 Normalize（不增强）。
>
> 为什么训练集要增强？因为它相当于人为增加了数据多样性，帮助模型泛化。但测试集是你要认真评估的，不能加噪声。

💻 **运行 dataset.py：**

```bash
python src/dataset.py
```

> 第一次运行会自动下载 CIFAR-10 数据集（约 170MB）。

---

### 翻到幻灯片：损失函数与优化器

🎤 **口述：**

> 损失函数和优化器的选择很简单：
> - **分类任务 → CrossEntropyLoss**。它内部包含了 Softmax，不需要你在模型最后一层加 Softmax。这是一个很常见的坑——PyTorch 的 CrossEntropyLoss 接受的是 raw logits，不是概率。
> - **优化器 → Adam**。快速实验首选。等你要追求最后那 1% 的精度时，再换 SGD + Momentum 调参。

---

### 翻到幻灯片：完整训练循环

🎤 **口述：**

> 这一页是整节课最重要的内容。我来逐行讲解这个训练循环。
>
> 第一步，`model.train()`——切换到训练模式。
> 然后遍历 DataLoader，每次拿一个 batch 的 images 和 labels。
> **把数据移到 GPU**——这一步很容易忘，忘了就报 device mismatch 的错。
> 前向传播，算 loss。
>
> 然后是反向传播三连：
> 1. `optimizer.zero_grad()` —— **必须先清零梯度！** PyTorch 默认是梯度累积的。
> 2. `loss.backward()` —— 计算所有参数的梯度
> 3. `optimizer.step()` —— 根据梯度更新参数
>
> 这三步的顺序是固定的，背下来。

---

💻 **打开 `src/train.py`，现场运行：**

```bash
python src/train.py --epochs 5 --model resnet
```

🎤 **口述：**

> 我们来看实际训练的效果。这个脚本整合了我们刚才讲的所有组件：数据加载、模型创建、训练循环、验证评估。
>
> 注意观察：Loss 在逐 epoch 下降，准确率在上升。学习率也在按余弦退火衰减。
>
> （如果训练太慢，可以用 `--model simple` 切换到简单模型）

---

### 翻到幻灯片：三大常见错误

🎤 **口述：**

> 我教深度学习这么多年，新手犯得最多的三个错误就是这三个。你们现在可以拍下来贴电脑上：
>
> 第一，忘记 zero_grad。PyTorch 的梯度默认是**累积**的，不清零的话上一个 batch 的梯度会加到这个 batch 上。
>
> 第二，评估时忘记 model.eval()。BatchNorm 在训练时用 batch 统计量，在 eval 时用全局统计量。Dropout 在训练时随机丢弃，在 eval 时全部保留。模式不对，结果就不对。
>
> 第三，评估时忘记 torch.no_grad()。不会影响结果，但会白白占用大量显存，可能导致 OOM。

---

## Part 5：实用技巧

⏱ **1:20 - 1:30（10 分钟）**

🎯 了解模型保存加载、学习率调度、混合精度训练。

---

### 翻到幻灯片：模型保存与加载

🎤 **口述：**

> 训练完模型要保存下来。PyTorch 有两种保存方式：
> - 保存整个模型：`torch.save(model, 'model.pth')` — 不推荐，依赖具体的类定义
> - **只保存参数**：`torch.save(model.state_dict(), 'model.pth')` — 推荐，灵活且跨版本兼容
>
> 加载的时候，先创建模型实例，再 `load_state_dict`。注意 `map_location` 参数——如果你在 GPU 上训练但想在 CPU 上加载，必须指定它。

---

### 翻到幻灯片：学习率调度器

🎤 **口述：**

> 学习率不应该是固定的。一开始大一点快速收敛，后期小一点精细调优。
>
> 最常用的是 CosineAnnealingLR，余弦退火——它会让学习率按余弦曲线平滑衰减到接近 0。我们的训练脚本里已经用了它。

---

### 翻到幻灯片：混合精度训练

🎤 **口述：**

> 最后介绍一个进阶技巧：混合精度训练。简单说就是用 FP16（半精度）代替 FP32 来做前向传播和部分反向传播。
>
> 好处是巨大的：速度提升 1.5 到 3 倍，显存减少约一半。代价很小——几行代码。
>
> 今天不深入讲，大家知道有这个工具就好。在 Lesson 2 我们会用 Cursor 来自动生成混合精度训练的代码。

---

## 课堂小结与 Q&A

⏱ **1:30 - 1:35（5 分钟）**

---

### 翻到幻灯片：课堂小结

🎤 **口述：**

> 我们今天覆盖了 PyTorch 最核心的内容，让我快速回顾一下：
>
> 1. **Tensor** 是 PyTorch 的基本数据结构，支持 GPU 和自动求导
> 2. **Autograd** 帮你自动计算梯度，记住三步：requires_grad → backward → grad
> 3. **nn.Module** 是搭建模型的标准方式，init 定义层，forward 定义数据流
> 4. **训练循环**的核心是：zero_grad → forward → loss → backward → step
> 5. 实用技巧：state_dict 保存模型、余弦退火调学习率、混合精度省显存
>
> 回去以后请大家运行一下完整的训练脚本，看看能不能在 CIFAR-10 上达到 90% 以上的准确率。

---

### 翻到幻灯片：运行配套代码

🎤 **口述：**

> 这是运行代码的命令。训练 20 个 epoch 大概需要几分钟到十几分钟，取决于你有没有 GPU。
>
> 训练完以后运行 `evaluate.py`，它会生成混淆矩阵和预测可视化图，非常直观地看到模型哪些类分得好、哪些类容易混淆。

---

### 翻到幻灯片：下节预告

🎤 **口述：**

> 下节课我们会学 Cursor AI 编辑器——一个能帮你 10 倍速写代码的工具。我们会用 Cursor 从零搭建一个异常检测项目，演示怎么用自然语言生成 PyTorch 代码、怎么用 AI 调试、怎么自动生成 TensorBoard 可视化。
>
> 请大家提前下载安装 Cursor：cursor.com。
>
> 好，今天的课就到这里。有什么问题可以现在问，或者课后在群里讨论。谢谢大家！

---

## 应急预案

### 如果现场训练太慢

提前准备好 `checkpoints/best_model.pth`，直接跳到 evaluate 演示：
```bash
python src/evaluate.py --checkpoint checkpoints/best_model.pth
```

### 如果数据集下载失败

提前将 CIFAR-10 数据放在 `./data/` 下，或用手机热点。

### 如果 GPU 不可用

所有代码都兼容 CPU，只是慢一些。训练时减少 epochs：
```bash
python src/train.py --epochs 3 --model simple
```

### 如果学生提问超出范围

常见延伸问题及简短回答：
- **"PyTorch 2.0 的 torch.compile 是什么？"** → JIT 编译加速，我们下次可以聊。
- **"分布式训练怎么做？"** → 用 `DistributedDataParallel`，超出今天范围，推荐 PyTorch Lightning。
- **"和 TensorFlow 怎么互转？"** → 用 ONNX 格式做中间桥梁。
