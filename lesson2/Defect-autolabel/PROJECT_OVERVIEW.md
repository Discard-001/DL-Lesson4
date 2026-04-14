# PCB缺陷自动标注系统 - 项目全貌

本文档提供整个项目的功能概览，帮助您快速了解系统的各个组成部分。

---

## 🎯 项目目标

构建一套**无监督PCB缺陷检测和自动伪标签生成系统**，支持多个PCB批次的自动处理。

**核心能力**：
1. ✅ 无监督缺陷挖掘（不需要人工标注）
2. ✅ 自动生成伪标签（bbox、mask、confidence）
3. ✅ 支持多批次独立处理
4. ✅ 铜线区域自动分割

---

## 📦 系统组成

### 1. 缺陷检测系统（主功能）

#### 功能模块

```
PCB图像 → 预处理 → 对齐 → 正常模式学习 → 缺陷挖掘 → 伪标签生成
```

**详细流程**：

1. **预处理与对齐**（`preprocess/`）
   - CLAHE增强
   - SIFT/ORB特征匹配
   - 单应变换对齐
   - 输出：对齐后的图像

2. **正常模式学习**（`models/`）
   - 方法1：黄金模板（中值/平均板）
   - 方法2：ViT特征提取 + PatchCore
   - 支持特征缓存，加速后续运行
   - 输出：正常模式表示

3. **缺陷挖掘**（`mining/`）
   - 异常热力图生成
   - 阈值分割（Otsu/百分位/固定）
   - 形态学操作（开闭运算）
   - 连通域分析
   - 输出：缺陷候选区域

4. **伪标签生成**（`mining/`）
   - Bounding box计算
   - Mask生成
   - 置信度评分
   - JSON格式输出

#### 运行脚本

| 脚本 | 功能 | 用法 |
|------|------|------|
| `run_single.py` | 处理单个批次 | `python scripts/run_single.py --batch_id 1` |
| `run_batch.py` | 处理所有批次 | `python scripts/run_batch.py` |

#### 调试工具

| 工具 | 功能 | 用法 |
|------|------|------|
| `debug_alignment.py` | 测试对齐算法 | `python scripts/debug_alignment.py --batch_id 1` |
| `debug_template.py` | 测试黄金模板生成 | `python scripts/debug_template.py --batch_id 1` |
| `debug_detection.py` | 测试缺陷检测 | `python scripts/debug_detection.py --batch_id 1` |
| `debug_start.sh` | 交互式调试向导 | `./debug_start.sh 1` |

#### 配置文件

- `configs/default_config.yaml` - 主配置文件
  - 预处理参数
  - 对齐参数
  - PatchCore参数（**推荐：use_tiling=true**）
  - 缺陷检测参数

---

### 2. 铜线掩码生成系统（新增）

#### 功能模块

```
多张PCB图像 → 模板生成 → K-means聚类 → 一致性精炼 → 后处理 → 铜线掩码
```

**详细流程**：

1. **模板生成**（`copper_segmentation/mean_template.py`）
   - 计算中值/平均板
   - 高斯平滑
   - 颜色空间转换（Lab/HSV）

2. **K-means粗分割**（`copper_segmentation/rough_mask.py`）
   - 聚类数：2-3
   - 自动选择铜线类别
   - 生成粗略掩码

3. **多板一致性精炼**（`copper_segmentation/refine_with_consistency.py`）
   - 计算参考铜线特征
   - 逐像素一致性评分
   - 保留稳定区域

4. **形态学后处理**（`copper_segmentation/postprocess.py`）
   - 开闭运算
   - 去除小区域
   - 填充孔洞

#### 运行脚本

| 脚本 | 功能 | 用法 |
|------|------|------|
| `run_copper_mask_batch.py` | 批量生成铜线掩码 | `python scripts/run_copper_mask_batch.py` |
| `test_copper_module.py` | 模块自检测试 | `python scripts/test_copper_module.py` |

#### 配置文件

- `configs/copper_config.yaml` - 铜线掩码配置
  - 模板生成参数
  - K-means参数
  - 一致性阈值（**关键参数**）
  - 后处理参数

---

## 📁 目录结构

```
Defect-autolabel/
├── configs/                      # 配置文件
│   ├── default_config.yaml      # 缺陷检测配置
│   └── copper_config.yaml       # 铜线掩码配置
│
├── data/                         # 数据目录
│   ├── 1/                       # 批次1
│   ├── 2/                       # 批次2
│   └── ...
│
├── pcb_data/                     # 数据加载模块
│   ├── batch_loader.py          # 批次加载器
│   └── dataset.py               # 数据集类
│
├── preprocess/                   # 预处理模块
│   ├── preprocessor.py          # 主预处理器
│   └── aligner.py               # 图像对齐
│
├── models/                       # 正常模式学习模块
│   ├── normal_model.py          # 正常模型（统一接口）
│   ├── golden_template.py       # 黄金模板方法
│   └── spatial_patchcore_v2.py  # PatchCore方法
│
├── mining/                       # 缺陷挖掘模块
│   ├── defect_detector.py       # 缺陷检测器
│   ├── heatmap_generator.py     # 热力图生成
│   └── pseudo_labeler.py        # 伪标签生成
│
├── copper_segmentation/          # 铜线掩码模块（新增）
│   ├── mean_template.py         # 模板生成
│   ├── rough_mask.py            # K-means粗分割
│   ├── refine_with_consistency.py  # 一致性精炼
│   ├── postprocess.py           # 后处理
│   └── visualize.py             # 可视化
│
├── viz/                          # 可视化工具
│   └── visualizer.py
│
├── scripts/                      # 运行脚本
│   ├── run_single.py            # 单批次缺陷检测
│   ├── run_batch.py             # 批量缺陷检测
│   ├── run_copper_mask_batch.py # 批量铜线掩码生成
│   ├── debug_*.py               # 调试脚本
│   └── test_copper_module.py    # 测试脚本
│
├── outputs/                      # 输出目录
│   ├── 1/                       # 批次1的缺陷检测结果
│   │   ├── heatmaps/
│   │   ├── masks/
│   │   ├── pseudo_labels.json
│   │   ├── visualizations/
│   │   └── features_cache/      # 特征缓存
│   └── copper_masks/            # 铜线掩码结果
│       ├── 1/
│       │   ├── copper_mask.npy
│       │   ├── copper_mask.png
│       │   ├── statistics.yaml
│       │   └── visualizations/
│       └── ...
│
└── docs/                         # 文档
    ├── START_HERE.md            # 快速开始
    ├── COPPER_MASK_GUIDE.md     # 铜线掩码指南
    ├── COPPER_QUICK_START.md    # 铜线掩码快速开始
    └── ...
```

---

## 🚀 快速使用

### 场景1：缺陷检测（单批次）

```bash
# 1. 处理批次1
python scripts/run_single.py --batch_id 1

# 2. 查看结果
open outputs/1/visualizations/
cat outputs/1/pseudo_labels.json
```

### 场景2：缺陷检测（所有批次）

```bash
# 处理所有批次
python scripts/run_batch.py
```

### 场景3：铜线掩码生成

```bash
# 1. 生成铜线掩码
python scripts/run_copper_mask_batch.py --batch_id 1

# 2. 查看结果
open outputs/copper_masks/1/visualizations/copper_overlay.png
cat outputs/copper_masks/1/statistics.yaml
```

### 场景4：调试对齐问题

```bash
# 测试对齐算法
python scripts/debug_alignment.py --batch_id 1

# 查看对齐结果
open debug_outputs/1/alignment/
```

---

## ⚙️ 关键配置

### 缺陷检测（`configs/default_config.yaml`）

#### 推荐配置（当前最佳）

```yaml
patchcore:
  use_tiling: true        # ✅ 启用分块处理
  tile_size: 448          # 块大小
  tile_overlap: 64        # 重叠区域
  use_cache: true         # ✅ 启用特征缓存
  max_image_size: null    # 不限制尺寸（使用tiling）

defect_mining:
  thresholding:
    method: "percentile"  # 百分位阈值
    percentile: 99.5      # 保留top 0.5%异常
  heatmap:
    normalize: false      # 不归一化（保留原始分数）
```

### 铜线掩码（`configs/copper_config.yaml`）

#### 关键参数

```yaml
consistency:
  threshold: 0.85         # 一致性阈值（最重要）
                          # 0.75=宽松, 0.85=标准, 0.90=严格

rough_segmentation:
  copper_class_selection: "brightest"  # 铜线类别选择
                                       # brightest/darkest/middle

postprocessing:
  opening_kernel: 3       # 去噪点
  closing_kernel: 5       # 填孔洞
  min_area: 100           # 最小区域面积
```

---

## 📊 输出格式

### 缺陷检测输出

#### 伪标签JSON格式

```json
{
  "image_path": "data/1/Pic_20250928172227346.png",
  "defects": [
    {
      "bbox": [x, y, w, h],
      "mask": "outputs/1/masks/0_defect_0.png",
      "score": 0.85,
      "area": 123
    }
  ]
}
```

#### 目录结构

```
outputs/1/
├── heatmaps/
│   └── 0_heatmap.png
├── masks/
│   └── 0_defect_0.png
├── visualizations/
│   └── 0_viz.png
├── pseudo_labels.json
└── features_cache/       # 特征缓存（加速）
```

### 铜线掩码输出

```
outputs/copper_masks/1/
├── copper_mask.npy       # numpy数组 (H, W), bool
├── copper_mask.png       # PNG图像, 255=铜线
├── statistics.yaml       # 统计信息
└── visualizations/
    ├── copper_mask.png
    ├── copper_overlay.png
    └── copper_comparison.png
```

---

## 🔍 性能优化

### 1. 特征缓存（强烈推荐）

**作用**：第一次运行后，特征会被缓存，后续运行直接加载，速度提升10倍+

**配置**：
```yaml
patchcore:
  use_cache: true  # ✅ 启用
```

**缓存位置**：`outputs/{batch_id}/features_cache/`

### 2. 分块处理（推荐）

**作用**：避免GPU OOM，保持原始分辨率，提高检测精度

**配置**：
```yaml
patchcore:
  use_tiling: true
  tile_size: 448
  tile_overlap: 64
```

### 3. 图像尺寸限制（备选）

**作用**：如果GPU内存极小，可以限制图像尺寸（但会损失精度）

**配置**：
```yaml
patchcore:
  max_image_size: 1024  # 限制长边≤1024
```

---

## 📚 文档索引

### 入门文档

- **[START_HERE.md](START_HERE.md)** - 项目入口，快速开始
- **[COPPER_QUICK_START.md](COPPER_QUICK_START.md)** - 铜线掩码快速开始

### 详细指南

- **[COPPER_MASK_GUIDE.md](COPPER_MASK_GUIDE.md)** - 铜线掩码完整指南
- **[COPPER_IMPLEMENTATION_SUMMARY.md](COPPER_IMPLEMENTATION_SUMMARY.md)** - 铜线掩码实施总结
- **[DEBUG_GUIDE.md](DEBUG_GUIDE.md)** - 调试指南（如果存在）

### 配置文件

- **[configs/default_config.yaml](configs/default_config.yaml)** - 缺陷检测配置
- **[configs/copper_config.yaml](configs/copper_config.yaml)** - 铜线掩码配置

---

## 🛠️ 依赖环境

### Python版本
- Python 3.10+

### 核心依赖
```bash
pip install torch torchvision  # PyTorch
pip install numpy opencv-python scikit-learn scikit-image
pip install pyyaml
```

### 可选依赖（用于ViT/DINO）
```bash
pip install timm  # Vision Transformer
```

---

## 💡 最佳实践

### 1. 缺陷检测工作流

```bash
# Step 1: 首次运行（会生成特征缓存）
python scripts/run_single.py --batch_id 1

# Step 2: 查看结果
open outputs/1/visualizations/

# Step 3: 如果不满意，调整配置
vim configs/default_config.yaml

# Step 4: 重新运行（使用缓存，速度快）
python scripts/run_single.py --batch_id 1

# Step 5: 满意后，处理所有批次
python scripts/run_batch.py
```

### 2. 铜线掩码工作流

```bash
# Step 1: 生成铜线掩码
python scripts/run_copper_mask_batch.py --batch_id 1

# Step 2: 验证结果
open outputs/copper_masks/1/visualizations/copper_overlay.png
cat outputs/copper_masks/1/statistics.yaml

# Step 3: 调整参数（如果需要）
vim configs/copper_config.yaml

# Step 4: 重新生成
python scripts/run_copper_mask_batch.py --batch_id 1
```

### 3. 调试流程

```bash
# 如果对齐有问题
python scripts/debug_alignment.py --batch_id 1

# 如果缺陷检测有问题
python scripts/debug_detection.py --batch_id 1
```

---

## 🎉 总结

本项目提供了：

✅ **完整的缺陷检测流程**：从图像到伪标签  
✅ **铜线区域分割**：约束检测区域  
✅ **丰富的调试工具**：逐步验证每个阶段  
✅ **灵活的配置系统**：所有参数可调  
✅ **性能优化**：特征缓存、分块处理  
✅ **详细的文档**：从快速开始到深度调优  

**项目状态**：✅ 生产就绪（Production Ready）

---

**文档版本**：2.0.0  
**更新日期**：2025-11-17  
**包含功能**：缺陷检测 + 铜线掩码生成

