# PyTorch + Cursor 深度学习实战课程

## 课程简介

本课程面向有深度学习基础的学习者，帮助你系统掌握 PyTorch 框架并学会使用 Cursor AI 编辑器加速开发。课程共两节，每节约 1.5 小时。

## 课程结构

| 课次 | 主题 | 核心内容 | 实战项目 |
|------|------|----------|----------|
| Lesson 1 | PyTorch 核心技能 | Tensor、自动求导、nn.Module、训练循环 | CIFAR-10 图像分类 |
| Lesson 2 | Cursor AI 辅助开发 | AI 代码生成、调试、可视化、实验管理 | 异常检测实战 |

## 环境配置

### 1. Python 环境

推荐使用 Python 3.9+，建议通过 conda 或 venv 创建虚拟环境：

```bash
# conda
conda create -n dl-course python=3.10 -y
conda activate dl-course

# 或 venv
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows
```

### 2. 安装依赖

```bash
# Lesson 1
pip install -r lesson1/requirements.txt

# Lesson 2
pip install -r lesson2/requirements.txt
```

### 3. GPU 支持（可选）

如果你有 NVIDIA GPU，安装对应 CUDA 版本的 PyTorch：

```bash
# CUDA 11.8
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

CPU 版本也可以完成所有练习，只是训练速度较慢。

### 4. Cursor 编辑器

Lesson 2 需要使用 Cursor 编辑器，请前往 [cursor.com](https://www.cursor.com/) 下载安装。

## 目录结构

```
DL-Lesson4/
  README.md                # 本文件 - 课程总览与环境配置
  lesson1/
    outline.md             # Lesson1 课件大纲
    requirements.txt       # Lesson1 依赖
    src/
      model.py             # CNN 模型定义
      dataset.py           # 数据加载与增强
      train.py             # 完整训练脚本
      evaluate.py          # 评估与可视化
  lesson2/
    outline.md             # Lesson2 课件大纲
    cursor_tips.md         # Cursor 技巧速查表
    requirements.txt       # Lesson2 依赖
    src/
      model.py             # 异常检测模型 (AutoEncoder)
      dataset.py           # MVTec 风格数据加载
      train.py             # 训练脚本
      visualize.py         # 结果可视化
```

## 如何使用

1. 按照上述步骤配置环境
2. 每节课先阅读 `outline.md` 了解知识点
3. 跟随代码文件逐步实践
4. Lesson 2 的代码中留有待优化部分，用于现场演示 Cursor 的 AI 辅助功能

## 前置知识

- Python 编程基础
- 深度学习基本概念（反向传播、CNN、损失函数等）
- 基本的命令行操作
