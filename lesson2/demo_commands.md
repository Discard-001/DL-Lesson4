# Lesson 2 课堂演示命令

> PCB 缺陷自动标注系统 — 现场演示用
> 所有命令从 `lesson2/Defect-autolabel/` 目录执行

---

## 📍 0. 准备工作（课前执行）

```bash
# 进入项目目录
cd lesson2/Defect-autolabel

# 安装依赖
pip install -r requirements.txt
pip install torch torchvision

# ⚠️ 修复 numpy / scikit-learn 兼容性（numpy 2.x 与旧版 sklearn 不兼容）
# 方案 A（推荐）：降级 numpy
pip install "numpy==1.26.4"

# 方案 B：升级 scikit-learn 到最新
pip install --upgrade scikit-learn

# 验证环境
python -c "import torch; import cv2; import sklearn; import numpy; print('All OK ✅')"

# 预跑一遍确认无报错（首次运行会下载 DINO ViT 模型并缓存特征，约 2-3 分钟）
python scripts/run_single.py --batch_id 1 --data_root ../data

# 也预跑批次 2（生成特征缓存，课上演示会快很多）
python scripts/run_single.py --batch_id 2 --data_root ../data
```

---

## 🎬 1. 演示：逐步调试流程（推荐按顺序演示）

### Step 1️⃣ 图像对齐调试

> **讲解点：** 同一批次的 PCB 图片位置会有微小偏移，对齐后才能做差异检测

```bash
python scripts/debug_alignment.py --batch_id 1 --data_root ../data --methods orb sift ecc
```

```bash
# 查看对齐结果
open debug_outputs/alignment/1/
```

---

### Step 2️⃣ 黄金模板调试

> **讲解点：** 用多张正常图片合成一张"黄金模板"，代表理想的 PCB 外观

```bash
python scripts/debug_template.py --batch_id 1 --data_root ../data
```

```bash
# 查看生成的模板
open debug_outputs/template/1/
```

---

### Step 3️⃣ 缺陷检测调试

> **讲解点：** 对比每张图和黄金模板的差异，差异大的区域就是可能的缺陷

```bash
python scripts/debug_detection.py --batch_id 1 --data_root ../data
```

```bash
# 查看检测结果
open debug_outputs/detection/1/
```

---

### Step 4️⃣ 完整流程 — 单批次处理

> **讲解点：** 整合对齐→模板→检测→标注的完整流水线

```bash
python scripts/run_single.py --batch_id 1 --data_root ../data
```

```bash
# 查看可视化结果（含 bbox 标注的图片）
open outputs/1/visualizations/

# 查看伪标签 JSON
cat outputs/1/pseudo_labels.json | python -m json.tool | head -60
```

---

## ⚡ 2. 快速演示命令（如果时间紧张，直接用这几条）

```bash
# 进入目录
cd lesson2/Defect-autolabel

# 处理批次 1（13 张 PCB 图）
python scripts/run_single.py --batch_id 1 --data_root ../data

# 处理批次 2（8 张 PCB 图）
python scripts/run_single.py --batch_id 2 --data_root ../data

# 批量处理所有批次
python scripts/run_batch.py --data_root ../data

# 打开结果
open outputs/1/visualizations/
open outputs/2/visualizations/
```

---

## 🔍 3. 结果查看命令

```bash
# 查看带缺陷标注的可视化图片
open outputs/1/visualizations/

# 查看异常热力图
open outputs/1/heatmaps/

# 查看缺陷 mask
open outputs/1/masks/

# 查看黄金模板
open outputs/1/golden_template.png

# 查看伪标签（JSON 格式）
cat outputs/1/pseudo_labels.json | python -m json.tool | head -60

# 查看处理日志
tail -30 outputs/defect_mining.log

# 统计检测到的缺陷数量
python -c "import json; d=json.load(open('outputs/1/pseudo_labels.json')); print(f'批次1: {len(d.get(\"defects\", d.get(\"images\", [])))} 条记录')"
```

---

## 🎯 4. 配合 Cursor 演示的场景

### 场景 A：用 Cursor Chat 解释项目架构

> 在 Cursor 中打开 `Defect-autolabel/` 文件夹，按 Cmd+L：
> `@scripts/run_single.py 解释这个缺陷检测流水线的 6 个步骤`

### 场景 B：用 Cursor 理解核心算法

> `@models/spatial_patchcore_v2.py 用中文解释 PatchCore 的异常检测原理，特别是 memory bank 的工作方式`

### 场景 C：用 Cursor 解读配置文件

> `@configs/default_config.yaml 解释每个关键配置项的作用，哪些参数对检测效果影响最大？`

### 场景 D：用 Cursor 修改检测参数

> 选中 `default_config.yaml` 的缺陷挖掘部分，Cmd+K：
> "把阈值方法从 percentile 改为 otsu，并降低最小面积到 10 像素"

### 场景 E：用 Cursor 添加新功能

> Cmd+I 打开 Composer：
> "在 `visualize.py` 中添加一个函数，生成所有检测结果的统计报告图表，包括：每张图的缺陷数量柱状图、缺陷面积分布直方图、置信度分布。保存为 `report.png`"

---

## 🔄 5. 现场调参演示

### 演示"检测灵敏度"调节

```bash
# 默认参数运行
python scripts/run_single.py --batch_id 1 --data_root ../data
open outputs/1/visualizations/

# 修改配置：降低阈值（更灵敏，检测更多缺陷）
# 在 Cursor 中打开 configs/default_config.yaml
# 将 percentile: 99.9 改为 percentile: 99.0
python scripts/run_single.py --batch_id 1 --data_root ../data
open outputs/1/visualizations/

# 对比两次结果的区别
```

### 演示"切换对齐方法"

```bash
# 对比三种对齐方法的效果
python scripts/debug_alignment.py --batch_id 1 --data_root ../data --methods orb sift ecc
open debug_outputs/alignment/1/
```

---

## ⏱ 6. 演示时间估算

| 步骤 | 预计耗时 | 备注 |
|:-----|:--------:|:-----|
| debug_alignment（批次1） | ~15s | 对齐 13 张图 |
| debug_template（批次1） | ~5s | 生成黄金模板 |
| debug_detection（批次1） | ~30s | 含特征提取 |
| run_single（批次1，首次） | ~2-3min | 需下载 DINO 模型+提取特征 |
| run_single（批次1，有缓存） | ~30s | 使用特征缓存 |
| run_single（批次2） | ~1-2min | 新批次需重新提取 |

> 💡 **建议：** 课前预跑一遍批次 1 和 2，让特征缓存生效。课上演示时会快很多。

---

## 🧹 7. 清理命令（课后）

```bash
# 清理所有输出
rm -rf outputs/* debug_outputs/*

# 只清理特定批次
rm -rf outputs/1/ debug_outputs/*/1/

# 清理特征缓存（下次需重新提取）
rm -rf outputs/*/features_cache/
```
