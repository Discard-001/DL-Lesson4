# Cursor Rules 课堂演示脚本

> 演示目标：让 Cursor 按照 Rules 从一个空文件重写完整的缺陷检测脚本，然后现场跑通
> 预计时间：8-10 分钟
> 核心亮点：**空文件 → AI 生成 → 直接运行 → 检测出缺陷**

---

## 演示前准备

已在项目中准备好：

```
.cursor/rules/
├── pytorch-dev.mdc        # PyTorch 通用开发规范
├── defect-detection.mdc   # PCB 缺陷检测项目专用规范（含项目结构说明）
└── code-review.mdc        # 代码审查检查清单

scripts/run_single_v2.py   # ← 空骨架文件，只有一段 TODO 注释
scripts/run_single.py      # ← 原版（用于对比）
```

确保原版可以跑通：
```bash
cd lesson2/Defect-autolabel
python scripts/run_single.py --batch_id 1 --data_root ../data
```

---

## 🎬 演示流程

### Step 1：展示 Rules 和空文件（1 min）

**操作：**
1. 在 Cursor 中打开 `.cursor/rules/defect-detection.mdc`，快速展示内容
2. 打开 `scripts/run_single_v2.py`，展示给学生看——**只有一段注释，没有任何代码**

**讲解：**

> 大家看，这个文件是空的，只有一段 TODO 注释描述了需求。
> 然后这边是我们的 Rule 文件，告诉 AI：这个项目用 PatchCore 做缺陷检测，用 logging 不用 print，用 pathlib 管路径。
> 现在我要让 Cursor 按照这些 Rules，**从零帮我把这个脚本写出来**。

---

### Step 2：让 Cursor 按 Rules 重写代码（3 min）

**操作：** 在 `run_single_v2.py` 文件中，按 `Cmd+I` 打开 Composer，输入以下 prompt：

```
@run_single_v2.py @defect-detection.mdc @run_single.py
按照 TODO 注释中的要求，参考 run_single.py 的实现，
完整重写 run_single_v2.py。
要求遵循 defect-detection.mdc 中的项目规范。
```

**讲解（等 AI 生成过程中说）：**

> 注意看我做了什么——我用 @ 引用了三个东西：
> 1. `@run_single_v2.py` — 告诉 AI 要改哪个文件
> 2. `@defect-detection.mdc` — 告诉 AI 遵循什么规范
> 3. `@run_single.py` — 给 AI 参考原版的实现
>
> AI 正在生成代码……大家注意观察它是不是遵守了 Rules：
> - 用 `logging` 不用 `print` ✅
> - 用 `pathlib.Path` 不用字符串拼接 ✅
> - 有 type hints ✅
> - 有 docstring ✅

**生成完成后，点击 Accept 接受所有修改。**

---

### Step 3：现场运行，验证跑通（2 min）

**操作：** 打开终端，执行：

```bash
cd lesson2/Defect-autolabel

# 运行 AI 生成的新版本
python scripts/run_single_v2.py --batch_id 1 --data_root ../data
```

**讲解（等运行结果出来）：**

> 代码完全是 Cursor 刚刚按照 Rules 生成的。
> 看终端输出——6 步流水线全部跑通：加载数据 → 对齐 → 正常模式学习 → 缺陷检测 → 伪标签 → 可视化。
> 检测到了缺陷，结果保存在 outputs 目录。
>
> **从一个空文件到跑通完整的缺陷检测流水线，全程 AI 生成，我只写了一段需求描述。**

---

### Step 4：对比原版和 AI 版（2 min）

**操作：** 在 Cursor 中同时打开 `run_single.py` 和 `run_single_v2.py`，左右对比。

也可以在 Chat 中输入：

```
对比 @run_single.py 和 @run_single_v2.py，列出主要差异
```

**讲解：**

> 大家可以看到，AI 生成的版本和我手写的原版结构基本一致，
> 但可能在某些细节上有差异——比如日志格式、错误处理方式。
> 这就是 Rules 的价值：**它保证了核心规范一致，同时 AI 可以自由发挥一些实现细节。**

---

### Step 5（可选加分）：现场查看检测结果（1 min）

```bash
# 打开 AI 版本生成的检测结果
open outputs/1/visualizations/
```

> 看，缺陷被成功标注出来了——这一切都是 AI 生成的代码做到的。

---

## 📝 Rules 语法速讲（1 min）

展示 `defect-detection.mdc`，指出三个关键字段：

```markdown
---
description: PCB 缺陷检测项目专用规范    ← AI 据此判断何时应用
globs: "lesson2/Defect-autolabel/**/*.py" ← 只在项目 py 文件上生效
alwaysApply: false                        ← 按需应用，不是全局生效
---

规则正文（Markdown 格式，想写什么写什么）
```

---

## 一句话总结给学生

> **Rules = 你写一次规范，AI 永远遵守。空文件 + Rules + 一行 Prompt = 完整可运行的项目代码。**

---

## 💡 给学生的课后练习

> 为你自己的项目创建一个 Cursor Rule：
> 1. 在项目根目录创建 `.cursor/rules/` 文件夹
> 2. 创建一个 `.mdc` 文件，写上你的编码规范和项目背景
> 3. 新建一个空 Python 文件，只写需求注释
> 4. 用 Composer（Cmd+I）引用 Rule 文件生成代码
> 5. 运行代码验证是否能跑通
