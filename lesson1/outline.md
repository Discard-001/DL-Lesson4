# Lesson 1: PyTorch 核心技能

> 时长约 1.5 小时 | 实战项目：CIFAR-10 图像分类

---

## 课程目标

完成本节课后，你将能够：
1. 熟练使用 PyTorch Tensor 进行数值计算
2. 理解自动求导机制并手动验证梯度
3. 使用 `nn.Module` 搭建自定义神经网络
4. 独立编写完整的训练与评估流程

---

## 一、开场 — 为什么选 PyTorch（15 min）

### 1.1 深度学习框架生态

| 框架 | 特点 | 适用场景 |
|------|------|----------|
| **PyTorch** | 动态图、Pythonic、调试友好 | 研究、快速原型、工业部署 |
| TensorFlow | 静态图（2.x 支持 Eager）、生态完整 | 生产部署、移动端 |
| JAX | 函数式、XLA 编译、自动向量化 | 高性能计算、TPU 场景 |

### 1.2 PyTorch 的核心优势

- **动态计算图**：每次前向传播都构建新图，便于调试和使用 Python 控制流
- **Pythonic API**：代码风格接近原生 Python，学习曲线平缓
- **强大生态**：torchvision、torchaudio、HuggingFace Transformers 等
- **工业界采用率高**：Meta、Tesla、OpenAI 等公司广泛使用

### 1.3 课堂讨论

> 你之前用过哪些深度学习框架？遇到过什么痛点？

---

## 二、Tensor 与自动求导（20 min）

### 2.1 Tensor 基础

**创建 Tensor 的多种方式：**

```python
import torch

# 从 Python 列表
x = torch.tensor([1.0, 2.0, 3.0])

# 特殊张量
zeros = torch.zeros(3, 4)
ones = torch.ones(3, 4)
rand = torch.randn(3, 4)  # 标准正态分布

# 从 NumPy 转换（共享内存）
import numpy as np
np_arr = np.array([1, 2, 3])
t = torch.from_numpy(np_arr)
```

**常用操作：**

```python
# 形状操作
x = torch.randn(2, 3, 4)
x.shape              # torch.Size([2, 3, 4])
x.view(2, 12)        # reshape
x.permute(2, 0, 1)   # 维度重排

# 数学运算
a = torch.randn(3, 4)
b = torch.randn(3, 4)
c = a + b             # 逐元素加法
d = a @ b.T           # 矩阵乘法
e = torch.sum(a, dim=1)  # 按维度求和
```

**GPU 加速：**

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = torch.randn(1000, 1000, device=device)
```

### 2.2 自动求导（Autograd）

**核心概念：** PyTorch 通过计算图自动追踪所有对 Tensor 的操作，调用 `.backward()` 后自动计算梯度。

```python
# 手动 vs 自动对比
x = torch.tensor(3.0, requires_grad=True)
y = x ** 2 + 2 * x + 1  # y = x² + 2x + 1
y.backward()
print(x.grad)  # dy/dx = 2x + 2 = 8.0（手动验证一致）
```

**关键要点：**

- `requires_grad=True`：告诉 PyTorch 追踪此 Tensor 的操作
- `.backward()`：反向传播计算梯度
- `.grad`：访问计算出的梯度
- `torch.no_grad()`：推理时禁用梯度追踪以节省内存

```python
# 推理时务必关闭梯度
with torch.no_grad():
    predictions = model(test_data)
```

### 2.3 动手练习

> 尝试对一个简单的线性回归 y = wx + b 手动实现梯度下降，验证 PyTorch 自动求导的正确性。

---

## 三、搭建神经网络（25 min）

### 3.1 nn.Module 规范

所有 PyTorch 模型都继承自 `nn.Module`，需要实现两个方法：

```python
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 在此定义层
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        # 定义前向传播逻辑
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x
```

**为什么必须用 `nn.Module`？**
- 自动注册参数，方便 `optimizer` 访问
- 支持 `.to(device)` 统一移动到 GPU
- 支持 `.train()` / `.eval()` 模式切换
- 支持 `state_dict` 保存/加载

### 3.2 常用层速查

| 层 | 用途 | 关键参数 |
|----|------|----------|
| `nn.Linear(in, out)` | 全连接 | 输入/输出维度 |
| `nn.Conv2d(in_c, out_c, k)` | 2D卷积 | 通道数、卷积核大小 |
| `nn.BatchNorm2d(num_features)` | 批归一化 | 特征数 |
| `nn.Dropout(p)` | 随机丢弃 | 丢弃概率 |
| `nn.ReLU()` | 激活函数 | — |
| `nn.MaxPool2d(k)` | 最大池化 | 池化核大小 |

### 3.3 nn.Sequential vs 自定义 forward

```python
# 方式一：nn.Sequential（简单堆叠）
model = nn.Sequential(
    nn.Conv2d(3, 32, 3, padding=1),
    nn.BatchNorm2d(32),
    nn.ReLU(),
    nn.MaxPool2d(2),
)

# 方式二：自定义 forward（灵活控制）
class FlexibleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = torch.relu(out)  # 也可以用函数式 API
        return out + x  # 残差连接 — Sequential 做不到！
```

### 3.4 动手练习

> 结合配套代码 `model.py`，阅读 CIFAR-10 分类 CNN 的实现，尝试修改网络结构（增减卷积层、改变通道数）。

---

## 四、训练流程三件套（20 min）

### 4.1 DataLoader 数据管线

```python
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616)),
])

train_dataset = datasets.CIFAR10(root='./data', train=True,
                                  download=True, transform=transform)
train_loader = DataLoader(train_dataset, batch_size=128,
                          shuffle=True, num_workers=2)
```

**DataLoader 关键参数：**
- `batch_size`：批大小，影响显存占用和收敛速度
- `shuffle`：训练集要打乱，验证集不需要
- `num_workers`：数据加载线程数，建议 2-4
- `pin_memory`：使用 GPU 时设为 True 可加速数据传输

### 4.2 损失函数与优化器

```python
# 损失函数
criterion = nn.CrossEntropyLoss()  # 分类任务
# criterion = nn.MSELoss()         # 回归任务

# 优化器
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
# optimizer = torch.optim.SGD(model.parameters(), lr=0.1,
#                              momentum=0.9, weight_decay=5e-4)
```

| 优化器 | 特点 | 适用场景 |
|--------|------|----------|
| SGD + Momentum | 稳定、泛化好 | 大规模训练、追求最优性能 |
| Adam | 自适应学习率、收敛快 | 快速实验、小数据集 |
| AdamW | Adam + 权重衰减解耦 | 当前最常用的默认选择 |

### 4.3 完整训练循环

```python
model.train()  # 切换到训练模式（启用 Dropout、BatchNorm 更新）
for epoch in range(num_epochs):
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        # 前向传播
        outputs = model(images)
        loss = criterion(outputs, labels)

        # 反向传播
        optimizer.zero_grad()  # 清零梯度！
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}")

# 评估
model.eval()  # 切换到评估模式
with torch.no_grad():
    correct, total = 0, 0
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    print(f"Accuracy: {100 * correct / total:.2f}%")
```

**⚠️ 常见错误：**
- 忘记 `optimizer.zero_grad()` → 梯度累积导致训练异常
- 忘记 `model.eval()` → 评估时 BatchNorm 和 Dropout 行为不正确
- 忘记 `torch.no_grad()` → 评估时浪费显存

---

## 五、实用技巧（10 min）

### 5.1 模型保存与加载

```python
# 推荐：只保存参数（灵活、跨版本兼容）
torch.save(model.state_dict(), 'model.pth')

# 加载
model = CIFAR10Model()
model.load_state_dict(torch.load('model.pth', map_location=device))
model.eval()
```

### 5.2 学习率调度器

```python
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

scheduler = CosineAnnealingLR(optimizer, T_max=200)
# 或 StepLR(optimizer, step_size=30, gamma=0.1)

for epoch in range(num_epochs):
    train_one_epoch(...)
    scheduler.step()  # 每个 epoch 更新学习率
```

### 5.3 混合精度训练简介

```python
from torch.amp import autocast, GradScaler

scaler = GradScaler()
for images, labels in train_loader:
    optimizer.zero_grad()
    with autocast(device_type='cuda'):
        outputs = model(images)
        loss = criterion(outputs, labels)
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
```

**优势：** 训练速度提升 1.5-3x，显存占用减少约 50%。

---

## 课堂小结

| 知识点 | 核心 API |
|--------|----------|
| Tensor 操作 | `torch.tensor`, `view`, `permute`, `to(device)` |
| 自动求导 | `requires_grad`, `backward()`, `torch.no_grad()` |
| 模型搭建 | `nn.Module`, `nn.Sequential`, `forward()` |
| 数据加载 | `Dataset`, `DataLoader`, `transforms` |
| 训练循环 | `zero_grad()` → `forward` → `loss` → `backward()` → `step()` |
| 模型保存 | `state_dict()`, `torch.save()`, `torch.load()` |

---

## 配套代码

请打开 `src/` 目录，按以下顺序阅读和运行：

1. **`dataset.py`** — 数据加载与增强
2. **`model.py`** — CNN 模型定义
3. **`train.py`** — 完整训练脚本（整合上述组件）
4. **`evaluate.py`** — 评估与可视化

```bash
# 运行训练
cd lesson1
pip install -r requirements.txt
python src/train.py

# 运行评估
python src/evaluate.py
```
