---
marp: true
theme: default
paginate: true
size: 16:9
style: |
  section {
    font-family: 'PingFang SC', 'Microsoft YaHei', sans-serif;
    background-color: #fafafa;
  }
  section.lead {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
  }
  section.lead h1 { color: white; }
  section.lead h2 { color: rgba(255,255,255,0.85); }
  section.lead p { color: rgba(255,255,255,0.75); }
  h1 { color: #2d3748; font-size: 2.2em; }
  h2 { color: #4a5568; }
  code { background: #edf2f7; padding: 2px 6px; border-radius: 4px; }
  table { font-size: 0.85em; }
  blockquote { border-left: 4px solid #667eea; background: #f0f4ff; padding: 12px; }
  img[alt~="center"] { display: block; margin: 0 auto; }
---

<!-- _class: lead -->

# PyTorch 核心技能
## 从 Tensor 到完整训练流程

**Lesson 1** · 约 1.5 小时
CIFAR-10 图像分类实战

---

# 今天的学习路线

```
 ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐
 │  开  场  │ ─→ │ Tensor  │ ─→ │ 搭建网络 │ ─→ │ 训练流程 │ ─→ │ 实用技巧 │
 │  15 min  │    │ 20 min  │    │  25 min  │    │  20 min  │    │  10 min  │
 └─────────┘    └─────────┘    └─────────┘    └─────────┘    └─────────┘
```

**课程目标：** 独立完成一个 CIFAR-10 图像分类项目

---

# 学完你将能够

1. ✅ 熟练使用 PyTorch Tensor 进行数值计算
2. ✅ 理解自动求导机制并手动验证梯度
3. ✅ 使用 `nn.Module` 搭建自定义神经网络
4. ✅ 独立编写完整的训练与评估流程

---

<!-- _class: lead -->

# Part 1
## 为什么选 PyTorch？

---

# 深度学习框架生态 (2024-2026)

| 框架 | 计算图 | 核心特点 | 使用场景 |
|:----:|:------:|:--------:|:--------:|
| **PyTorch** | 动态图 | Pythonic、调试友好 | 研究 + 工业 |
| TensorFlow | 静态→Eager | 生态完整、部署成熟 | 生产部署 |
| JAX | 函数式 | XLA 编译、自动向量化 | 高性能计算 |

> 📊 **现状：** 学术界 > 80% 论文使用 PyTorch；工业界 PyTorch 份额持续增长

---

# PyTorch 四大优势

### 🔄 动态计算图
每次前向传播构建新图 → **可以用 if/for 等 Python 控制流**

### 🐍 Pythonic API
学 PyTorch ≈ 学一个 Python 库，**上手极快**

### 📦 强大生态
torchvision · torchaudio · HuggingFace · Lightning · timm …

### 🏭 工业采用
Meta · Tesla · OpenAI · 字节跳动 · 腾讯 …

---

# 💬 课堂讨论

> 你之前用过哪些深度学习框架？
> 遇到过什么痛点？

---

<!-- _class: lead -->

# Part 2
## Tensor 与自动求导

---

# Tensor — 数据的基本单位

```python
import torch

# 从列表创建
x = torch.tensor([1.0, 2.0, 3.0])

# 特殊张量
zeros = torch.zeros(3, 4)        # 全零
ones  = torch.ones(3, 4)         # 全一
rand  = torch.randn(3, 4)        # 标准正态分布

# 从 NumPy 转换（共享内存！）
import numpy as np
t = torch.from_numpy(np.array([1, 2, 3]))
```

---

# Tensor 常用操作

```python
x = torch.randn(2, 3, 4)

# ———— 形状操作 ————
x.shape               # torch.Size([2, 3, 4])
x.view(2, 12)         # reshape（要求内存连续）
x.permute(2, 0, 1)    # 维度重排 → (4, 2, 3)

# ———— 数学运算 ————
a = torch.randn(3, 4)
b = torch.randn(3, 4)
c = a + b              # 逐元素加法
d = a @ b.T            # 矩阵乘法 (3×4) @ (4×3) → (3×3)
e = torch.sum(a, dim=1)  # 按行求和 → shape (3,)
```

---

# GPU 加速 — 一行代码

```python
# 设备选择
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 创建时直接指定设备
x = torch.randn(1000, 1000, device=device)

# 或手动移动
x_gpu = x.to(device)      # CPU → GPU
x_cpu = x_gpu.cpu()       # GPU → CPU
```

> ⚡ GPU 上的矩阵运算通常比 CPU 快 **10-100 倍**

---

# 自动求导 — Autograd 核心概念

```python
x = torch.tensor(3.0, requires_grad=True)

y = x ** 2 + 2 * x + 1    # y = x² + 2x + 1

y.backward()               # 自动反向传播

print(x.grad)              # dy/dx = 2x + 2 = 8.0 ✅
```

**三步走：**
1. `requires_grad=True` → 追踪操作
2. `.backward()` → 计算梯度
3. `.grad` → 读取梯度

---

# 关键：推理时关闭梯度

```python
# ⚠️ 错误：推理时不关梯度 → 浪费显存
predictions = model(test_data)

# ✅ 正确：用 torch.no_grad() 包裹
with torch.no_grad():
    predictions = model(test_data)

# ✅ 或者用装饰器
@torch.no_grad()
def predict(model, data):
    return model(data)
```

> **为什么？** 不追踪计算图 → 节省 ~50% 显存，速度更快

---

# 🔧 动手练习 1

> 用 PyTorch 实现线性回归 `y = wx + b` 的梯度下降
> 手动计算梯度，对比 `x.grad` 的值是否一致

```python
# 提示
w = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)
x = torch.tensor(3.0)
y_true = torch.tensor(10.0)

y_pred = w * x + b
loss = (y_pred - y_true) ** 2
loss.backward()
# w.grad = ?   b.grad = ?
```

---

<!-- _class: lead -->

# Part 3
## 搭建神经网络

---

# nn.Module — 所有模型的基类

```python
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 256)    # 定义层
        self.fc2 = nn.Linear(256, 10)
        self.relu = nn.ReLU()

    def forward(self, x):                  # 定义前向传播
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x
```

**规则：** `__init__` 定义层 → `forward` 定义数据流

---

# 为什么必须用 nn.Module？

| 能力 | 说明 |
|:----:|:----:|
| **参数管理** | `model.parameters()` 自动收集所有可训练参数 |
| **设备迁移** | `model.to(device)` 一键移到 GPU |
| **模式切换** | `model.train()` / `model.eval()` |
| **保存加载** | `model.state_dict()` 序列化参数 |
| **子模块** | 自动注册嵌套的 Module |

---

# 常用层速查

| 层 | 用途 | 示例 |
|:---|:-----|:-----|
| `nn.Linear(in, out)` | 全连接 | `nn.Linear(256, 10)` |
| `nn.Conv2d(in_c, out_c, k)` | 2D 卷积 | `nn.Conv2d(3, 64, 3, padding=1)` |
| `nn.BatchNorm2d(c)` | 批归一化 | `nn.BatchNorm2d(64)` |
| `nn.Dropout(p)` | 随机丢弃 | `nn.Dropout(0.5)` |
| `nn.ReLU()` | 激活函数 | `nn.ReLU(inplace=True)` |
| `nn.MaxPool2d(k)` | 最大池化 | `nn.MaxPool2d(2)` |

---

# nn.Sequential vs 自定义 forward

```python
# 方式一：Sequential — 简单堆叠
model = nn.Sequential(
    nn.Conv2d(3, 32, 3, padding=1),
    nn.BatchNorm2d(32),
    nn.ReLU(),
    nn.MaxPool2d(2),
)
```
```python
# 方式二：自定义 forward — 灵活控制
class ResBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(32, 32, 3, padding=1)
        self.bn = nn.BatchNorm2d(32)
    def forward(self, x):
        return torch.relu(self.bn(self.conv(x))) + x  # 残差连接！
```

> 🔑 **需要跳跃连接、多输入输出时 → 必须自定义 forward**

---

# 实战模型：CIFAR-10 CNN

```python
class CIFAR10Model(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1   = nn.BatchNorm2d(32)
        self.layer1 = self._make_layer(32, 64, stride=1)
        self.layer2 = self._make_layer(64, 128, stride=2)
        self.layer3 = self._make_layer(128, 256, stride=2)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)
```

> 📁 完整代码见 `src/model.py`

---

# 🔧 动手练习 2

> 打开 `src/model.py`，尝试：
> 1. 把 `CIFAR10Model` 的通道数 [32,64,128,256] 改为 [64,128,256,512]
> 2. 查看参数量变化（运行 `python src/model.py`）
> 3. 试试增加或减少一个残差层

---

<!-- _class: lead -->

# Part 4
## 训练流程三件套

---

# DataLoader 数据管线

```python
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),    # 数据增强
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616)),
])

train_dataset = datasets.CIFAR10('./data', train=True,
                                  download=True, transform=transform)
train_loader  = DataLoader(train_dataset, batch_size=128,
                           shuffle=True, num_workers=2)
```

---

# DataLoader 关键参数

| 参数 | 建议值 | 说明 |
|:-----|:------:|:-----|
| `batch_size` | 64-256 | 越大越快，但吃显存 |
| `shuffle` | 训练 True | 打乱顺序防过拟合 |
| `num_workers` | 2-4 | 多线程加载数据 |
| `pin_memory` | GPU 时 True | 加速 CPU→GPU 传输 |
| `drop_last` | 可选 True | 丢弃最后不满的 batch |

---

# 损失函数与优化器

```python
# 损失函数
criterion = nn.CrossEntropyLoss()   # 多分类（最常用）
```

```python
# 优化器
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
```

| 优化器 | 特点 | 何时用 |
|:------:|:----:|:------:|
| SGD + Momentum | 泛化好、稳定 | 追求最优精度 |
| **Adam** | 自适应、收敛快 | **快速实验首选** |
| AdamW | 权重衰减解耦 | 当前主流默认 |

---

# 完整训练循环 ⭐

```python
for epoch in range(num_epochs):
    model.train()                          # 1. 训练模式
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)  # 2. 移到GPU

        outputs = model(images)            # 3. 前向传播
        loss = criterion(outputs, labels)  # 4. 计算损失

        optimizer.zero_grad()              # 5. 清零梯度 ⚠️
        loss.backward()                    # 6. 反向传播
        optimizer.step()                   # 7. 更新参数
```

> 🔴 **新手最常忘记：** `zero_grad()` 和 `model.train()/eval()`

---

# 评估流程

```python
model.eval()                               # 切换评估模式
with torch.no_grad():                      # 关闭梯度
    correct, total = 0, 0
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
    
    print(f"Accuracy: {100 * correct / total:.2f}%")
```

---

# ⚠️ 三大常见错误

| 错误 | 后果 | 修复 |
|:-----|:-----|:-----|
| 忘记 `optimizer.zero_grad()` | 梯度累积，训练爆炸 | 每个 batch 开头调用 |
| 忘记 `model.eval()` | BN/Dropout 行为错误 | 评估前切换 |
| 忘记 `torch.no_grad()` | 显存浪费/OOM | 评估时包裹 |

---

<!-- _class: lead -->

# Part 5
## 实用技巧

---

# 模型保存与加载

```python
# ———— 保存（推荐只存参数）————
torch.save(model.state_dict(), 'model.pth')

# ———— 加载 ————
model = CIFAR10Model()
model.load_state_dict(
    torch.load('model.pth', map_location=device)
)
model.eval()
```

> 💡 `map_location=device` 确保 GPU 训练的模型也能在 CPU 加载

---

# 学习率调度器

```python
from torch.optim.lr_scheduler import CosineAnnealingLR

scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs)

for epoch in range(num_epochs):
    train_one_epoch(...)
    scheduler.step()        # 每个 epoch 更新学习率
```

常用调度器：
- **CosineAnnealing** — 余弦退火，平滑衰减（推荐）
- **StepLR** — 每 N 个 epoch 乘以 gamma
- **ReduceLROnPlateau** — 验证指标停滞时衰减

---

# 混合精度训练（简介）

```python
from torch.amp import autocast, GradScaler

scaler = GradScaler()
for images, labels in train_loader:
    optimizer.zero_grad()
    with autocast(device_type='cuda'):      # FP16 前向
        outputs = model(images)
        loss = criterion(outputs, labels)
    scaler.scale(loss).backward()           # 缩放梯度
    scaler.step(optimizer)
    scaler.update()
```

> ⚡ 速度提升 **1.5-3x**，显存减少 **~50%**

---

# 课堂小结

| 知识点 | 核心 API |
|:-------|:---------|
| Tensor 操作 | `torch.tensor` · `view` · `permute` · `to(device)` |
| 自动求导 | `requires_grad` · `backward()` · `torch.no_grad()` |
| 模型搭建 | `nn.Module` · `nn.Sequential` · `forward()` |
| 数据加载 | `Dataset` · `DataLoader` · `transforms` |
| 训练循环 | `zero_grad()` → forward → loss → `backward()` → `step()` |
| 模型保存 | `state_dict()` · `torch.save()` · `torch.load()` |

---

# 运行配套代码

```bash
cd lesson1
pip install -r requirements.txt

# 训练模型
python src/train.py --epochs 20 --model resnet

# 评估与可视化
python src/evaluate.py
```

> 📁 代码阅读顺序：`dataset.py` → `model.py` → `train.py` → `evaluate.py`

---

<!-- _class: lead -->

# 下节预告
## Lesson 2: Cursor AI 辅助 PyTorch 开发
用 AI 编辑器 **10 倍速** 写深度学习代码

---

<!-- _class: lead -->

# 谢谢！
## 有问题随时提问 🙋
