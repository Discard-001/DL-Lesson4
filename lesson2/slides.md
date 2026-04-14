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
    background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
    color: white;
  }
  section.lead h1 { color: white; }
  section.lead h2 { color: rgba(255,255,255,0.85); }
  section.lead p { color: rgba(255,255,255,0.75); }
  section.demo {
    background: #1e1e2e;
    color: #cdd6f4;
  }
  section.demo h1 { color: #89b4fa; }
  section.demo code { background: #313244; }
  h1 { color: #2d3748; font-size: 2.2em; }
  h2 { color: #4a5568; }
  code { background: #edf2f7; padding: 2px 6px; border-radius: 4px; }
  table { font-size: 0.85em; }
  blockquote { border-left: 4px solid #f093fb; background: #fdf0ff; padding: 12px; }
  kbd { background: #e2e8f0; border: 1px solid #cbd5e0; border-radius: 4px; padding: 2px 6px; font-size: 0.85em; }
---

<!-- _class: lead -->

# Cursor AI 辅助 PyTorch 开发
## 让 AI 成为你的编程搭档

**Lesson 2** · 约 1.5 小时
异常检测实战项目

---

# 今天的学习路线

```
 ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐    ┌─────────┐
 │ Cursor  │ ─→ │ AI 写   │ ─→ │ 调试与   │ ─→ │ 实验管理 │ ─→ │ 实战项目 │
 │ 上手     │    │ PyTorch │    │ 排  错   │    │ 可视化   │    │  演  示  │
 │ 15 min  │    │ 20 min  │    │ 20 min   │    │ 20 min  │    │ 15 min  │
 └─────────┘    └─────────┘    └─────────┘    └─────────┘    └─────────┘
```

**课程目标：** 掌握 Cursor 工作流，从零搭建异常检测项目

---

# 学完你将能够

1. ✅ 熟练使用 Cursor 的 Chat / Composer / Tab 补全
2. ✅ 用自然语言生成 PyTorch 模型和训练代码
3. ✅ 借助 AI 高效调试 Shape/Device 等常见错误
4. ✅ 搭建完整的 TensorBoard 训练监控

---

<!-- _class: lead -->

# Part 1
## Cursor 快速上手

---

# Cursor 是什么？

> 基于 VS Code 的 AI 原生编辑器
> 内置大语言模型，能理解你的代码并帮你写代码

**与 GitHub Copilot 的区别：**
- Cursor 有 **Chat**（对话） + **Composer**（多文件编辑）
- 支持选择不同 AI 模型（Claude / GPT / etc.）
- 支持 **@ 引用**上下文（文件、文件夹、网页、文档）
- 可自定义 **Rules** 控制 AI 行为

---

# 核心功能速查

| 功能 | 快捷键 | 一句话描述 |
|:----:|:------:|:--------:|
| **Chat** | <kbd>Cmd+L</kbd> | 和 AI 对话：提问、解释、生成方案 |
| **Composer** | <kbd>Cmd+I</kbd> | AI 直接帮你改代码（支持多文件） |
| **Tab 补全** | <kbd>Tab</kbd> | 智能代码补全，支持整段补全 |
| **内联编辑** | <kbd>Cmd+K</kbd> | 选中代码 → 用自然语言修改 |

> 🔑 **记住这四个快捷键就够了**

---

# AI 模型选择

| 模型 | 特点 | 推荐场景 |
|:----:|:----:|:--------:|
| **Claude Sonnet 4** | 速度与质量平衡 | 日常开发（默认选择） |
| **Claude Opus 4** | 最强推理 | 复杂架构设计、难题 |
| **GPT-4o** | 多模态 | 分析报错截图 |

> 💡 日常用 Sonnet，遇到难题切 Opus

---

# @ 引用上下文

```
@model.py     → 引用文件
@src/         → 引用整个文件夹
@web          → 搜索网页
@docs         → 引用文档
@codebase     → 搜索整个项目
```

**示例：**
> `@model.py 解释这个模型的架构，指出可以改进的地方`

> 🎯 **给 AI 越多上下文，生成的代码越准确**

---

# 项目 Rules 配置

在 `.cursor/rules/` 下创建规则文件：

```markdown
# .cursor/rules/pytorch.mdc
---
description: PyTorch project conventions
globs: "**/*.py"
---

- Use type hints for all function parameters
- Always manage device placement explicitly
- Use torch.no_grad() for inference
- Follow PEP 8 naming conventions
```

> 📏 Rules = 让 AI 始终遵循你的编码规范

---

# 🔧 动手：用 Chat 解释代码

> 打开 Lesson 1 的 `model.py`
> 按 <kbd>Cmd+L</kbd> 打开 Chat
> 输入：`@model.py 用中文解释这个模型的架构`

---

<!-- _class: lead -->

# Part 2
## 用 Cursor 写 PyTorch 代码

---

<!-- _class: demo -->

# 🎬 现场演示：自然语言 → 模型代码

在 Composer (<kbd>Cmd+I</kbd>) 中输入：

> "创建一个用于异常检测的卷积自编码器，
> 输入 3×256×256 图片，编码器 4 层卷积逐步缩小到 16×16，
> 解码器用转置卷积恢复到原始尺寸，加上跳跃连接。"

**观察：**
- AI 自动计算通道数和特征图尺寸
- 生成包含类型注解和文档的完整代码
- 代码风格符合 PyTorch 最佳实践

---

# 内联编辑：修改网络结构

选中编码器代码 → <kbd>Cmd+K</kbd>

> "把通道数改为 [64, 128, 256, 512]，每层卷积后加 BatchNorm"

**效果：**
- AI 精确修改选中区域
- 自动处理维度匹配
- 保持代码风格一致

---

# Tab 补全：写模板代码

在空文件中输入注释，等待 Tab 补全：

```python
# Create a custom PyTorch Dataset for loading images
# from a folder with train/test split and augmentation
```

按 <kbd>Tab</kbd>… AI 自动生成完整的 Dataset 类！

> ⚡ **技巧：注释写得越具体，补全越准确**

---

# 🔧 动手：用 Composer 生成 DataLoader

> 按 <kbd>Cmd+I</kbd> 打开 Composer
> 输入：
> "创建一个 PyTorch DataLoader，从文件夹加载图片，
> 支持 train/test 分割，训练集随机裁剪+翻转+色彩抖动，
> 测试集只做 resize 和标准化"

---

<!-- _class: lead -->

# Part 3
## 调试与问题排解

---

# 常见错误 1：Shape Mismatch

```
RuntimeError: mat1 and mat2 shapes cannot be multiplied
              (128x512 and 256x10)
```

**用 Cursor 分析：**
1. 选中报错信息
2. <kbd>Cmd+L</kbd> 打开 Chat
3. 粘贴报错 + `@model.py 帮我找出维度不匹配的位置`

> AI 会定位到具体哪一层的输入输出维度不对

---

# 常见错误 2：Device Mismatch

```
RuntimeError: Expected all tensors to be on the same device,
              but found at least two devices, cuda:0 and cpu!
```

**用 Cursor 修复：**
> "分析这个报错，找出哪些 tensor 不在同一个设备上，给出修复方案"

**常见原因：**
- 新建 tensor 时忘记 `.to(device)`
- 模型在 GPU，数据还在 CPU

---

# AI 代码审查

选中训练代码 → <kbd>Cmd+L</kbd>：
> "审查这段训练代码，找出潜在的 bug 和性能问题"

**Cursor 能发现的问题：**

| 问题 | 严重性 | 修复建议 |
|:-----|:------:|:---------|
| 忘记 `zero_grad()` | 🔴 高 | 添加 `optimizer.zero_grad()` |
| 评估时没有 `model.eval()` | 🔴 高 | 加 `model.eval()` |
| 循环中收集 tensor 未 detach | 🟡 中 | 加 `.detach()` 或 `.item()` |
| `num_workers` 设置为 0 | 🟢 低 | 改为 2-4 |

---

# 自动添加类型注解与文档

选中函数 → <kbd>Cmd+K</kbd>：
> "添加完整的类型注解和 Google 风格文档字符串"

**Before:**
```python
def train_one_epoch(model, loader, criterion, optimizer, device):
    ...
```

**After:**
```python
def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """Train the model for one epoch.

    Args:
        model: The neural network model.
        ...
    Returns:
        Average training loss for the epoch.
    """
```

---

# 🔧 动手：AI 代码审查

> 打开 `lesson2/src/model.py`
> 选中 `SimpleAutoEncoder` 类
> 用 Chat 让 AI 找出可改进的地方并优化

---

<!-- _class: lead -->

# Part 4
## 实验管理与可视化

---

# TensorBoard 集成

**用 Chat 生成监控代码：**
> "给训练脚本添加 TensorBoard 日志：
> 训练/验证损失、学习率曲线、重建图片对比"

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('runs/experiment_1')

writer.add_scalar('Loss/train', train_loss, epoch)
writer.add_scalar('Loss/val', val_loss, epoch)
writer.add_scalar('LR', current_lr, epoch)
writer.add_images('Reconstruction', recon_images, epoch)

writer.close()
```

---

# 启动 TensorBoard

```bash
tensorboard --logdir=runs
```

然后在浏览器打开 `http://localhost:6006`

**你将看到：**
- 📉 训练/验证损失曲线
- 📈 学习率变化曲线
- 🖼️ 重建图片对比（原图 vs 重建）
- 🔥 误差热力图

---

# WandB 集成（简介）

```python
import wandb

wandb.init(project="anomaly-detection", config={
    "model": "AutoEncoder",
    "lr": 1e-3,
    "epochs": 50,
})

# 训练循环中
wandb.log({"train_loss": loss, "val_loss": val_loss, "epoch": epoch})

wandb.finish()
```

> 🌐 WandB = 云端实验管理，支持团队协作和实验对比

---

# 🔧 动手：添加 TensorBoard

> 用 Chat 给 `lesson2/src/train.py` 添加
> TensorBoard 日志记录（提示：已经写好了，运行看看效果）

```bash
cd lesson2
python src/train.py --epochs 10
tensorboard --logdir=runs
```

---

<!-- _class: lead -->

# Part 5
## 实战项目：异常检测

---

# 项目概览

| 项目 | 说明 |
|:----:|:----:|
| **任务** | 工业缺陷检测（MVTec AD 思路） |
| **方法** | AutoEncoder 重建正常样本 |
| **原理** | 异常区域 → 重建误差大 → 异常得分高 |
| **数据** | 合成数据（棋盘格纹理 + 人工缺陷） |

```
 正常图片 → [Encoder] → [Decoder] → 重建图片 ≈ 原图  ✅
 异常图片 → [Encoder] → [Decoder] → 重建图片 ≠ 原图  ❌ → 异常！
```

---

# AutoEncoder 架构

```
输入 (3×256×256)
  ↓ Conv 64 → 128×128
  ↓ Conv 128 → 64×64
  ↓ Conv 256 → 32×32      ←── 跳跃连接 ──→
  ↓ Conv 512 → 16×16                        ↓
  ↓ 瓶颈层                                   ↓
  ↑ DeConv 256 → 32×32    ←── cat ──────────┘
  ↑ DeConv 128 → 64×64
  ↑ DeConv 64 → 128×128
  ↑ Conv 3 → 256×256
输出 (3×256×256)
```

> 📁 完整代码见 `src/model.py`

---

<!-- _class: demo -->

# 🎬 现场演示：从零搭建

**用 Cursor 的四步工作流：**

| 步骤 | Cursor 功能 | 文件 |
|:----:|:-----------:|:----:|
| 1. 生成模型 | Composer | `model.py` |
| 2. 生成数据加载 | Chat | `dataset.py` |
| 3. 写训练循环 | Tab 补全 | `train.py` |
| 4. 生成可视化 | Chat | `visualize.py` |

---

# 可视化结果

运行评估：
```bash
python src/visualize.py
```

**输出四张图：**
- `reconstruction_grid.png` — 原图 vs 重建 vs 误差
- `score_distribution.png` — 正常 vs 异常分数分布
- `roc_curve.png` — ROC 曲线 + AUROC
- `error_heatmap.png` — 异常区域热力图叠加

---

# Cursor 工作流最佳实践

| 阶段 | 用什么 | 怎么用 |
|:----:|:------:|:------:|
| 🧠 需求分析 | Chat | 让 AI 给出架构方案 |
| ⌨️ 代码生成 | Composer | 一次生成多个文件 |
| 🔄 快速迭代 | Tab / Cmd+K | 局部修改和补全 |
| 🐛 调试排错 | Chat + 报错 | 粘贴报错，获取修复 |
| 🔍 代码审查 | Chat | 选中代码，请求优化 |

---

# 课堂小结

| 技能 | 检查 |
|:-----|:----:|
| Cursor Chat | 能用自然语言让 AI 解释和生成代码？ |
| Composer | 能用 Composer 一次修改多个文件？ |
| 调试 | Shape/Device 报错能快速定位？ |
| 可视化 | 能用 TensorBoard 监控训练？ |
| 完整工作流 | 能从零用 Cursor 搭建 DL 项目？ |

> 📄 更多技巧请参考 `cursor_tips.md`

---

# 延伸资源

- 📖 [Cursor 官方文档](https://docs.cursor.com/)
- 📖 [PyTorch 官方教程](https://pytorch.org/tutorials/)
- 📊 [MVTec AD 数据集](https://www.mvtec.com/company/research/datasets/mvtec-ad)
- 🔬 相关论文：Dinomaly、PatchCore、DRAEM …

---

<!-- _class: lead -->

# 课程结束
## AI 不会取代程序员
## 但会用 AI 的程序员会取代不会的

> 感谢参与！🎉
