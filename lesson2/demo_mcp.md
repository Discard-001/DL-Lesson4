# MCP 演示：让 Cursor 读懂你的检测结果

> **演示时长**：约 10 分钟
> **目标**：展示如何用 MCP 让 AI 直接查询项目数据，体会"从翻文件到直接问"的效率提升

---

## 一、什么是 MCP？（2 分钟讲解）

### 讲稿

> 同学们，刚才我们用 Cursor 写代码、读代码、改代码，但有一个问题——
> **Cursor 不知道我们的检测跑出了什么结果**。
>
> 如果我想问"批次 2 一共检出了多少个缺陷"，现在只能自己打开 JSON 文件去数。
>
> MCP (Model Context Protocol) 解决的就是这个问题。它是一个**标准协议**，让 AI 可以调用外部工具，
> 就像给 ChatGPT 装插件一样，但这次是给 Cursor 装的。
>
> 原理很简单：我们写一个小型 Python 服务，暴露几个"工具函数"，Cursor 通过 MCP 协议调用它们。
> 整个过程是本地运行的，不需要外部 API Key。

### 画个图帮助理解

```
┌──────────┐     MCP (stdio)     ┌───────────────────────┐
│  Cursor   │ ◄════════════════► │  pcb_defect_server.py │
│  AI Chat  │   JSON-RPC 协议    │  - list_batches()     │
│           │                    │  - get_batch_summary() │
│  "批次2   │   ← 结构化结果 ←   │  - get_image_defects()│
│   有多少  │                    │  - compare_batches()   │
│   缺陷?"  │                    │                       │
└──────────┘                    └──────────┬────────────┘
                                           │ 读取
                                    ┌──────▼──────┐
                                    │ outputs/     │
                                    │  1/pseudo_   │
                                    │    labels.json│
                                    │  2/pseudo_   │
                                    │    labels.json│
                                    └─────────────┘
```

---

## 二、课前准备（提前完成）

### 1. 安装 MCP SDK

```bash
# 在 selfAD 环境中
conda activate selfAD
pip install "mcp[cli]"
```

### 2. 验证 Server 可以工作

```bash
cd /Users/yangguanglei/Desktop/project/DL-Lesson4/lesson2/mcp_server

# 直接运行测试（不启动服务，只验证逻辑）
python -c "
import pcb_defect_server as s
print(s.list_batches())
print(s.get_batch_summary('2'))
"
```

应该看到类似输出：

```
已处理的批次:
批次 1: 13 张图片, 371 个缺陷
批次 2: 8 张图片, 141 个缺陷

═══ 批次 2 检测报告 ═══
图片总数:       8
缺陷总数:       141
...
```

### 3. 确认 Cursor MCP 配置

文件 `.cursor/mcp.json` 已创建，内容：

```json
{
  "mcpServers": {
    "pcb-defect-inspector": {
      "command": "/Users/yangguanglei/anaconda3/envs/selfAD/bin/python",
      "args": [
        ".../lesson2/mcp_server/pcb_defect_server.py"
      ]
    }
  }
}
```

### 4. 在 Cursor 中启用 MCP

1. 打开 Cursor Settings → MCP
2. 应该能看到 `pcb-defect-inspector` 服务器
3. 确认状态显示为绿色（已连接）
4. 如果是红色，点击刷新按钮重试

---

## 三、课堂演示流程

### 演示 1：先展示"没有 MCP 的痛苦"（1 分钟）

> 讲稿：我想知道批次 2 哪张图的缺陷最多，来，我们手动看一下……

**操作**：打开 `outputs/2/pseudo_labels.json`，让学生看到 2000+ 行 JSON

> 讲稿：这个文件有 2400 行，我需要自己写脚本或者肉眼扫描来统计。
> 每次换批次还要再来一遍。这太痛苦了。

---

### 演示 2：用 MCP 直接问 Cursor（5 分钟）

> 讲稿：现在我配了一个 MCP Server，让 Cursor 能直接读这些数据。我来问它几个问题。

**打开 Cursor Chat (Cmd+L)，依次输入：**

#### 问题 1：总览

```
我们的 PCB 缺陷检测一共处理了哪些批次？每个批次的情况如何？
```

> 💡 讲解：Cursor 会自动调用 `list_batches` 工具，返回结构化的结果。
> 注意看 Chat 里显示的 "Called tool: list_batches" 提示。

#### 问题 2：深入某个批次

```
请详细分析批次 2 的检测结果，哪张图缺陷最多，哪张最少？
```

> 💡 讲解：这次调用了 `get_batch_summary`。AI 不仅返回数据，还会做分析。
> 注意它会指出 Pic_20250928170033120 缺陷最多（29 个），
> 而 Pic_20250928170002170 缺陷最少（7 个）。

#### 问题 3：聚焦单张图片

```
看看 Pic_20250928170002170.png 在批次 2 中的具体缺陷，有哪些？
```

> 💡 讲解：调用 `get_image_defects`，列出每个缺陷的位置、面积、置信度。
> 可以引导学生思考：这张图缺陷最少，但我们知道它其实漏检了 CE6……

#### 问题 4：跨批次对比

```
对比批次 1 和批次 2 的检测效果，有什么差异？
```

> 💡 讲解：调用 `compare_batches`。AI 会做对比分析，指出两个批次的差异趋势。

---

### 演示 3：看看背后的代码（2 分钟）

> 讲稿：这个 MCP Server 只有约 100 行 Python 代码，我们快速看一下它的结构。

**打开 `lesson2/mcp_server/pcb_defect_server.py`**

讲解核心结构：

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("PCB Defect Inspector")

# 用装饰器定义工具函数，AI 会根据 docstring 理解工具用途
@mcp.tool()
def list_batches() -> str:
    """列出所有已处理的 PCB 检测批次及其基本统计信息。"""
    # 读取 JSON 文件，返回格式化文本
    ...

@mcp.tool()
def get_batch_summary(batch_id: str) -> str:
    """获取指定批次的详细检测统计信息。"""
    ...
```

> 关键点：
> 1. `@mcp.tool()` 装饰器 — 把普通函数变成 AI 可调用的工具
> 2. **docstring 很重要** — AI 根据它决定什么时候调用哪个工具
> 3. **参数有类型标注** — AI 知道该传什么参数
> 4. 返回值是**字符串** — AI 拿到后会进一步理解和总结

---

## 四、MCP 配置说明

### Cursor 配置文件

位置：项目根目录 `.cursor/mcp.json`

```json
{
  "mcpServers": {
    "pcb-defect-inspector": {
      "command": "python路径",
      "args": ["server脚本路径"]
    }
  }
}
```

| 字段 | 说明 |
|------|------|
| `mcpServers` | MCP 服务器列表 |
| `pcb-defect-inspector` | 服务器名称（自定义） |
| `command` | Python 解释器路径 |
| `args` | 启动脚本路径 |

### 通信方式

- **stdio**（默认）：Cursor 通过标准输入/输出与 Server 通信，最简单
- **HTTP**：可选，适合调试（`python pcb_defect_server.py --http`）

---

## 五、延伸思考（布置给学生）

> 讲稿：MCP 不仅可以查数据，你可以把任何 Python 函数暴露给 AI。想想看，还能做什么？

**举例**：

| MCP Server 创意 | 描述 |
|-----------------|------|
| GPU 监控 | 让 AI 实时查看 GPU 使用率和显存 |
| 训练日志分析 | 让 AI 读 TensorBoard 日志，分析训练趋势 |
| 模型注册表 | 让 AI 查询和对比不同版本模型的指标 |
| 数据集质检 | 让 AI 检查图片分辨率、损坏文件、类别分布 |
| 论文检索 | 让 AI 搜索 arxiv 论文辅助选型 |

---

## 六、Server 代码完整路径

```
DL-Lesson4/
├── .cursor/
│   └── mcp.json                  ← Cursor MCP 配置
└── lesson2/
    └── mcp_server/
        └── pcb_defect_server.py  ← MCP Server（~100 行）
```

---

## 七、故障排查

| 问题 | 解决方案 |
|------|---------|
| Cursor 中看不到 MCP 服务 | 检查 `.cursor/mcp.json` 路径是否正确，重启 Cursor |
| 连接状态为红色 | 检查 Python 路径是否指向装了 mcp 的环境 |
| 工具调用没返回结果 | 检查 outputs 目录下有没有 pseudo_labels.json |
| `ModuleNotFoundError: mcp` | 运行 `pip install "mcp[cli]"` |
