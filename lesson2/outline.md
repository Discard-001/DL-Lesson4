# Lesson 2: Cursor AI 辅助 PyTorch 开发

> 时长约 1.5 小时 | 实战项目：基于 AutoEncoder 的异常检测

---

## 课程目标

完成本节课后，你将能够：
1. 熟练使用 Cursor 的核心 AI 功能（Chat / Composer / Tab 补全）
2. 用自然语言描述快速生成 PyTorch 代码
3. 借助 AI 高效调试和重构深度学习代码
4. 搭建完整的训练监控和可视化流程

---

## 一、Cursor 快速上手（15 min）

### 1.1 Cursor 核心功能介绍

| 功能 | 快捷键 | 用途 |
|------|--------|------|
| **Chat** | `Cmd/Ctrl + L` | 与 AI 对话，提问、解释代码、生成方案 |
| **Composer** | `Cmd/Ctrl + I` | AI 直接编辑代码，支持多文件修改 |
| **Tab 补全** | `Tab` | 智能代码补全，支持多行补全 |
| **内联编辑** | `Cmd/Ctrl + K` | 选中代码后直接让 AI 修改 |

### 1.2 AI 模型选择与配置

- **Claude Sonnet 4**: 平衡速度与质量，日常开发首选
- **Claude Opus 4**: 最强推理能力，复杂架构设计
- **GPT-4o**: 多模态理解，适合分析报错截图

> **建议：** 日常写代码用 Sonnet，遇到复杂问题切换 Opus。

### 1.3 项目 Rules 设置

在项目根目录创建 `.cursor/rules/` 文件夹，添加自定义规则：

```markdown
# .cursor/rules/pytorch.mdc
---
description: PyTorch project conventions
globs: "**/*.py"
---

- Use type hints for all function parameters and return values
- Always manage device placement explicitly
- Use torch.no_grad() for inference
- Follow PEP 8 naming conventions
```

### 1.4 动手练习

> 打开 Cursor，尝试用 Chat 解释 Lesson 1 中 `model.py` 的代码结构。

---

## 二、用 Cursor 写 PyTorch 代码（20 min）

### 2.1 自然语言生成模型代码

**实时演示：** 在 Composer 中输入以下 prompt：

> "创建一个用于异常检测的卷积自编码器（AutoEncoder），输入是 3x256x256 的图片，编码器使用 4 层卷积逐步将特征图缩小到 16x16，解码器使用转置卷积恢复到原始尺寸。加上跳跃连接。"

**演示要点：**
- 观察 Cursor 如何将自然语言转化为合理的网络结构
- AI 会自动计算每层的通道数和特征图尺寸
- 生成的代码默认包含类型注解和文档字符串

### 2.2 代码补全与重构

**场景 1: 修改网络结构**

选中模型代码，按 `Cmd+K`，输入：
> "把编码器的通道数改为 [64, 128, 256, 512]，并在每层卷积后添加 BatchNorm"

**场景 2: 快速生成模板**

在空文件中输入注释，利用 Tab 补全：
```python
# Create a custom PyTorch Dataset for loading images from folder
# with train/test split and data augmentation
```

### 2.3 动手练习

> 用 Composer 生成一个 DataLoader，要求：从文件夹加载图片，支持 train/test 分割，训练集有数据增强。

---

## 三、调试与问题排解（20 min）

### 3.1 用 Cursor 分析报错信息

**常见 PyTorch 错误演示：**

**Shape Mismatch:**
```
RuntimeError: mat1 and mat2 shapes cannot be multiplied (128x512 and 256x10)
```
→ 选中报错，按 `Cmd+L`，粘贴报错信息让 AI 分析。

**Device Mismatch:**
```
RuntimeError: Expected all tensors to be on the same device
```
→ AI 会指出哪些 tensor 在不同设备上，并给出 `.to(device)` 的修复方案。

### 3.2 代码审查与优化

选中一段训练代码，在 Chat 中输入：
> "审查这段训练代码，找出潜在的 bug 和性能问题"

**Cursor 可以发现的问题：**
- 忘记 `optimizer.zero_grad()`
- 评估时忘记 `model.eval()`
- DataLoader 的 `num_workers` 设置不合理
- 内存泄漏（如在循环中收集 tensor 而没有 `.detach()`）

### 3.3 添加类型注解与文档

选中函数，`Cmd+K` 输入：
> "添加完整的类型注解和 Google 风格文档字符串"

### 3.4 动手练习

> 配套代码 `model.py` 中故意留了一些可优化的地方，用 Cursor Chat 找出并改进。

---

## 四、实验管理与可视化（20 min）

### 4.1 TensorBoard 集成

**用 Cursor 生成 TensorBoard 监控代码：**

在 Chat 中输入：
> "给我的训练脚本添加 TensorBoard 日志记录，包括：训练/验证损失、准确率、学习率曲线、模型结构图"

```python
from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('runs/experiment_1')

# 记录标量
writer.add_scalar('Loss/train', train_loss, epoch)
writer.add_scalar('Loss/val', val_loss, epoch)
writer.add_scalar('Accuracy/val', val_acc, epoch)

# 记录图片
writer.add_images('Predictions', pred_images, epoch)

writer.close()
```

### 4.2 WandB 集成（简介）

```python
import wandb

wandb.init(project="anomaly-detection", config={...})
wandb.log({"loss": loss, "accuracy": acc})
wandb.finish()
```

### 4.3 结果分析与对比

**用 Cursor 生成对比分析代码：**
> "生成代码，读取 TensorBoard 日志，将多个实验的训练曲线绘制在同一张图上"

### 4.4 动手练习

> 给 Lesson 2 的训练脚本添加 TensorBoard 日志记录，启动 TensorBoard 查看训练曲线。

---

## 五、实战项目演示 — 异常检测（15 min）

### 5.1 项目背景

- **任务：** 工业缺陷检测（基于 MVTec AD 数据集思路）
- **方法：** 使用 AutoEncoder 学习正常样本的重建，异常样本重建误差大
- **评估：** 像素级重建误差 → 异常得分

### 5.2 从零搭建工作流（Cursor 现场演示）

1. **用 Composer 生成 AutoEncoder 模型** → `model.py`
2. **用 Chat 生成数据加载器** → `dataset.py`
3. **用 Tab 补全写训练循环** → `train.py`
4. **用 Chat 生成可视化代码** → `visualize.py`

### 5.3 Cursor 工作流最佳实践

| 步骤 | Cursor 功能 | 说明 |
|------|-------------|------|
| 需求分析 | Chat | 讨论方案，让 AI 给出架构建议 |
| 代码生成 | Composer | 批量生成多文件代码 |
| 快速迭代 | Tab / Cmd+K | 局部修改和补全 |
| 调试排错 | Chat + 报错 | 粘贴报错信息，获取修复方案 |
| 代码审查 | Chat | 选中代码，请求审查和优化 |

---

## 课堂小结

| 技能 | 掌握程度检查 |
|------|-------------|
| Cursor Chat | 能否用自然语言让 AI 解释和生成代码？ |
| Composer | 能否用 Composer 一次修改多个文件？ |
| 调试 | 遇到 Shape/Device 报错能否快速定位？ |
| 可视化 | 能否用 TensorBoard 监控训练过程？ |
| 完整工作流 | 能否从零用 Cursor 搭建一个 DL 项目？ |

---

## 配套代码

请打开 `src/` 目录，配套代码说明：

1. **`model.py`** — AutoEncoder 模型（有待优化部分）
2. **`dataset.py`** — MVTec 风格数据加载器
3. **`train.py`** — 训练脚本（含 TensorBoard 日志）
4. **`visualize.py`** — 重建结果可视化

```bash
cd lesson2
pip install -r requirements.txt
python src/train.py
tensorboard --logdir=runs
python src/visualize.py
```

## 延伸阅读

- [Cursor 官方文档](https://docs.cursor.com/)
- [PyTorch 官方教程](https://pytorch.org/tutorials/)
- [MVTec AD 数据集](https://www.mvtec.com/company/research/datasets/mvtec-ad)
- 参考 `cursor_tips.md` 获取更多 Cursor 使用技巧
