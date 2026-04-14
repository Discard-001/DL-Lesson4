# Cursor AI 编辑器技巧速查表

> 适用于 PyTorch 深度学习开发场景

---

## 快捷键速查

| 快捷键 | 功能 | 说明 |
|--------|------|------|
| `Cmd/Ctrl + L` | Chat | 打开 AI 对话面板 |
| `Cmd/Ctrl + I` | Composer | 多文件 AI 编辑 |
| `Cmd/Ctrl + K` | Inline Edit | 选中代码后内联编辑 |
| `Tab` | Accept Completion | 接受 AI 代码补全 |
| `Esc` | Reject Completion | 拒绝补全建议 |
| `Cmd/Ctrl + Shift + L` | Add to Chat | 将选中代码发送到 Chat |
| `@` | Context Reference | 在 Chat 中引用文件/函数/文档 |

---

## 常用 Prompt 模板

### 模型相关

```
创建一个 [模型类型] 网络，输入尺寸为 [H x W x C]，
输出 [描述]，使用 [BatchNorm / Dropout / 残差连接等]。
```

**示例：**
> "创建一个 U-Net 语义分割模型，输入 3x512x512，输出 1x512x512 的分割掩码，编码器用 ResNet18 预训练权重"

### 数据加载

```
为 [数据集描述] 创建 PyTorch Dataset 和 DataLoader，
包含 [数据增强需求]，支持 train/val/test 分割。
```

**示例：**
> "创建一个图像文件夹数据集，支持按子文件夹分类，训练集使用随机裁剪和水平翻转，测试集只做 resize 和标准化"

### 训练脚本

```
写一个 PyTorch 训练脚本，包含：
- [优化器] 和 [学习率调度器]
- TensorBoard 日志
- 模型保存（保存最佳模型）
- 早停机制
```

### 调试与优化

```
分析以下报错信息，给出原因和修复方案：
[粘贴错误信息]
```

```
审查以下代码，找出潜在的 bug 和性能问题：
[选中代码]
```

---

## Chat 高级用法

### @ 引用上下文

| 引用方式 | 说明 | 示例 |
|----------|------|------|
| `@filename` | 引用文件 | `@model.py 解释这个模型` |
| `@folder` | 引用整个文件夹 | `@src/ 分析代码结构` |
| `@web` | 搜索网络 | `@web PyTorch 2.0 新特性` |
| `@docs` | 引用文档 | `@docs PyTorch nn.Module` |
| `@codebase` | 搜索整个代码库 | `@codebase 哪里定义了训练循环？` |

### 多轮对话技巧

1. **先让 AI 分析，再让它生成代码**
   > "分析 @model.py 的架构，有什么可以改进的？"
   > "好的，按你的建议重构 encoder 部分"

2. **逐步细化**
   > "写一个基础的 CNN 分类器"
   > "给它加上 BatchNorm 和 Dropout"
   > "把最后的全连接层换成全局平均池化"

3. **提供约束条件**
   > "重写训练循环，要求：使用混合精度训练，支持多 GPU，每 5 个 epoch 保存一次 checkpoint"

---

## Composer 最佳实践

### 多文件编辑

Composer 可以同时修改多个文件。适合以下场景：

- **重构 import 路径**：修改模块名后更新所有引用
- **添加新功能**：同时创建模型文件、数据集文件和训练脚本
- **统一代码风格**：批量添加类型注解和文档

### 有效的 Composer Prompt

```
在 src/ 下创建以下文件：
1. model.py - 定义一个 ResNet18 分类模型
2. dataset.py - CIFAR-10 数据加载（含数据增强）
3. train.py - 训练脚本（含 TensorBoard、早停、模型保存）

要求：
- 所有函数都有类型注解
- 使用 argparse 处理命令行参数
- 设备管理兼容 cuda/mps/cpu
```

---

## PyTorch 开发常见场景

### 场景 1: Shape Mismatch 调试

报错信息：
```
RuntimeError: mat1 and mat2 shapes cannot be multiplied (128x512 and 256x10)
```

Chat prompt：
> "这个 shape mismatch 报错，mat1 是 128x512，mat2 是 256x10，帮我找到哪里的维度不匹配，并给出修复方案"

### 场景 2: 显存不足

报错信息：
```
CUDA out of memory. Tried to allocate 2.00 GiB
```

Chat prompt：
> "训练时 CUDA OOM，当前 batch_size=64，图像尺寸 512x512，模型有 50M 参数。帮我分析显存占用并给出减少显存的方案"

**常见解决方案（AI 会给出这些建议）：**
- 减小 batch_size
- 使用混合精度训练 (`torch.amp`)
- 使用梯度累积
- 使用 `torch.utils.checkpoint` 梯度检查点

### 场景 3: 训练不收敛

Chat prompt：
> "我的模型训练了 50 个 epoch，loss 一直在 2.3 左右不下降（10 分类任务），帮我分析可能的原因"

### 场景 4: 性能优化

选中训练循环代码后 `Cmd+K`：
> "优化这段训练代码的性能，添加混合精度训练和梯度累积"

---

## Rules 配置参考

在项目根目录创建 `.cursor/rules/` 文件夹：

### PyTorch 开发规则

```markdown
# .cursor/rules/pytorch.mdc
---
description: PyTorch 项目规范
globs: "**/*.py"
---

## 代码风格
- 使用 type hints
- 函数文档使用 Google 风格
- 变量命名遵循 PEP 8

## PyTorch 规范
- 所有模型继承 nn.Module
- forward() 方法明确标注输入输出类型
- 推理时使用 @torch.no_grad() 装饰器
- 使用 device 参数管理设备，不硬编码 "cuda"
- DataLoader 使用 pin_memory=True（GPU 训练时）

## 训练脚本
- 使用 argparse 管理超参数
- 包含 TensorBoard 日志记录
- 实现模型保存和早停
```

---

## 效率提升技巧

| 技巧 | 说明 |
|------|------|
| **先读再改** | 让 AI 先解释代码再修改，减少误改 |
| **给上下文** | 用 @ 引用相关文件，AI 能更好理解项目 |
| **迭代式开发** | 先生成骨架，再逐步完善细节 |
| **用 Tab 补全写循环** | 写完 `for` 行后等待 AI 补全循环体 |
| **报错直接粘贴** | 完整的报错信息比口头描述更有效 |
| **保存常用 prompt** | 将常用的 prompt 模板保存在 `.cursor/rules/` 中 |
| **善用 @ 引用** | `@codebase` 搜索项目、`@web` 查最新文档 |

---

## 学习资源

- [Cursor 官方文档](https://docs.cursor.com/)
- [Cursor 快捷键一览](https://docs.cursor.com/get-started/keybindings)
- [PyTorch 官方文档](https://pytorch.org/docs/stable/)
- [PyTorch Cheat Sheet](https://pytorch.org/tutorials/beginner/ptcheat.html)
