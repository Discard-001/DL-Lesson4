"""PCB 缺陷检测结果查询 MCP Server

让 Cursor 直接读懂 Defect-autolabel 的检测结果，
支持自然语言问答：批次统计、缺陷详情、跨批次对比。

启动方式:
    python pcb_defect_server.py              # stdio 模式（Cursor 直连）
    python pcb_defect_server.py --http       # HTTP 模式（浏览器调试）
"""

import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

OUTPUTS_DIR = Path(__file__).resolve().parent.parent / "outputs"

mcp = FastMCP(
    "PCB Defect Inspector",
    instructions=(
        "你是 PCB 缺陷检测结果分析助手。"
        "可以查询批次统计、单张图片的缺陷详情、跨批次对比。"
        "回答请使用中文。"
    ),
)


def _load_labels(batch_id: str) -> dict[str, Any] | None:
    """加载指定批次的 pseudo_labels.json"""
    path = OUTPUTS_DIR / str(batch_id) / "pseudo_labels.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ── Tool 1: 列出所有批次 ──────────────────────────────────────────

@mcp.tool()
def list_batches() -> str:
    """列出所有已处理的 PCB 检测批次及其基本统计信息。

    返回每个批次的 ID、图片数、缺陷总数。
    """
    if not OUTPUTS_DIR.exists():
        return "❌ 未找到 outputs 目录，请先运行检测流程。"

    batches = []
    for d in sorted(OUTPUTS_DIR.iterdir()):
        label_file = d / "pseudo_labels.json"
        if d.is_dir() and label_file.exists():
            data = _load_labels(d.name)
            if data:
                batches.append(
                    f"批次 {data['batch_id']}: "
                    f"{data['num_images']} 张图片, "
                    f"{data['num_defects']} 个缺陷"
                )

    if not batches:
        return "⚠️ 没有找到已处理的批次数据。"

    return "已处理的批次:\n" + "\n".join(batches)


# ── Tool 2: 获取批次摘要 ──────────────────────────────────────────

@mcp.tool()
def get_batch_summary(batch_id: str) -> str:
    """获取指定批次的详细检测统计信息。

    包括: 每张图的缺陷数、平均缺陷面积、置信度分布、
    缺陷最多/最少的图片等。

    Args:
        batch_id: 批次 ID（如 "1" 或 "2"）
    """
    data = _load_labels(batch_id)
    if data is None:
        return f"❌ 未找到批次 {batch_id} 的数据。"

    labels = data["labels"]

    per_image: dict[str, list] = defaultdict(list)
    for lbl in labels:
        per_image[lbl["image_id"]].append(lbl)

    all_scores = [lbl["score"] for lbl in labels]
    all_areas = [lbl["area"] for lbl in labels]

    img_defect_counts = {img: len(defs) for img, defs in per_image.items()}
    max_img = max(img_defect_counts, key=img_defect_counts.get)
    min_img = min(img_defect_counts, key=img_defect_counts.get)

    lines = [
        f"═══ 批次 {batch_id} 检测报告 ═══",
        f"图片总数:       {data['num_images']}",
        f"缺陷总数:       {data['num_defects']}",
        f"平均缺陷/张:    {data['num_defects'] / max(data['num_images'], 1):.1f}",
        "",
        "── 置信度 ──",
        f"  最高: {max(all_scores):.4f}" if all_scores else "  无数据",
        f"  最低: {min(all_scores):.4f}" if all_scores else "",
        f"  均值: {sum(all_scores) / len(all_scores):.4f}" if all_scores else "",
        "",
        "── 面积（像素）──",
        f"  最大: {max(all_areas)}" if all_areas else "  无数据",
        f"  最小: {min(all_areas)}" if all_areas else "",
        f"  均值: {sum(all_areas) / len(all_areas):.0f}" if all_areas else "",
        "",
        "── 逐图统计 ──",
    ]
    for img_name in sorted(per_image):
        cnt = img_defect_counts[img_name]
        lines.append(f"  {img_name}: {cnt} 个缺陷")

    lines += [
        "",
        f"⬆ 缺陷最多: {max_img} ({img_defect_counts[max_img]} 个)",
        f"⬇ 缺陷最少: {min_img} ({img_defect_counts[min_img]} 个)",
    ]

    return "\n".join(lines)


# ── Tool 3: 查看单张图片的缺陷 ────────────────────────────────────

@mcp.tool()
def get_image_defects(batch_id: str, image_name: str) -> str:
    """查看指定批次中某张图片的全部缺陷详情。

    返回每个缺陷的 ID、位置 (bbox)、面积、置信度分数。

    Args:
        batch_id: 批次 ID（如 "1" 或 "2"）
        image_name: 图片文件名（如 "Pic_20250928170002170.png"）
    """
    data = _load_labels(batch_id)
    if data is None:
        return f"❌ 未找到批次 {batch_id} 的数据。"

    defects = [lbl for lbl in data["labels"] if lbl["image_id"] == image_name]

    if not defects:
        all_images = sorted(set(lbl["image_id"] for lbl in data["labels"]))
        return (
            f"⚠️ 在批次 {batch_id} 中未找到图片 '{image_name}'。\n"
            f"可用图片: {', '.join(all_images)}"
        )

    lines = [f"═══ {image_name} (批次 {batch_id}) ═══", f"缺陷数: {len(defects)}", ""]

    for d in defects:
        x, y, w, h = d["bbox"]
        lines.append(
            f"  [{d['defect_id']:02d}] "
            f"位置=({x},{y}) 尺寸={w}×{h} "
            f"面积={d['area']}px "
            f"置信度={d['score']:.4f}"
        )

    total_area = sum(d["area"] for d in defects)
    avg_score = sum(d["score"] for d in defects) / len(defects)
    lines += [
        "",
        f"总缺陷面积: {total_area} px",
        f"平均置信度: {avg_score:.4f}",
    ]

    return "\n".join(lines)


# ── Tool 4: 对比两个批次 ──────────────────────────────────────────

@mcp.tool()
def compare_batches(batch_id_a: str, batch_id_b: str) -> str:
    """对比两个批次的检测结果差异。

    从图片数、缺陷数、平均面积、置信度等维度进行比较。

    Args:
        batch_id_a: 第一个批次 ID
        batch_id_b: 第二个批次 ID
    """
    data_a = _load_labels(batch_id_a)
    data_b = _load_labels(batch_id_b)

    if data_a is None:
        return f"❌ 未找到批次 {batch_id_a} 的数据。"
    if data_b is None:
        return f"❌ 未找到批次 {batch_id_b} 的数据。"

    def _stats(data: dict) -> dict:
        labels = data["labels"]
        scores = [l["score"] for l in labels]
        areas = [l["area"] for l in labels]
        per_image: dict[str, int] = defaultdict(int)
        for l in labels:
            per_image[l["image_id"]] += 1
        return {
            "num_images": data["num_images"],
            "num_defects": data["num_defects"],
            "avg_defects": data["num_defects"] / max(data["num_images"], 1),
            "avg_score": sum(scores) / len(scores) if scores else 0,
            "avg_area": sum(areas) / len(areas) if areas else 0,
            "max_defects_img": max(per_image, key=per_image.get) if per_image else "N/A",
            "max_defects_cnt": max(per_image.values()) if per_image else 0,
        }

    sa, sb = _stats(data_a), _stats(data_b)

    def _arrow(va: float, vb: float) -> str:
        if vb > va:
            return "↑"
        elif vb < va:
            return "↓"
        return "="

    lines = [
        f"═══ 批次对比: {batch_id_a} vs {batch_id_b} ═══",
        "",
        f"{'指标':<16} {'批次'+batch_id_a:>12} {'批次'+batch_id_b:>12}  趋势",
        f"{'─'*50}",
        f"{'图片数':<14} {sa['num_images']:>12} {sb['num_images']:>12}  {_arrow(sa['num_images'], sb['num_images'])}",
        f"{'缺陷总数':<13} {sa['num_defects']:>12} {sb['num_defects']:>12}  {_arrow(sa['num_defects'], sb['num_defects'])}",
        f"{'平均缺陷/张':<12} {sa['avg_defects']:>12.1f} {sb['avg_defects']:>12.1f}  {_arrow(sa['avg_defects'], sb['avg_defects'])}",
        f"{'平均置信度':<12} {sa['avg_score']:>12.4f} {sb['avg_score']:>12.4f}  {_arrow(sa['avg_score'], sb['avg_score'])}",
        f"{'平均面积':<13} {sa['avg_area']:>12.0f} {sb['avg_area']:>12.0f}  {_arrow(sa['avg_area'], sb['avg_area'])}",
        "",
        f"批次 {batch_id_a} 缺陷最多的图: {sa['max_defects_img']} ({sa['max_defects_cnt']} 个)",
        f"批次 {batch_id_b} 缺陷最多的图: {sb['max_defects_img']} ({sb['max_defects_cnt']} 个)",
    ]

    return "\n".join(lines)


# ── 入口 ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if "--http" in sys.argv:
        mcp.run(transport="streamable-http")
    else:
        mcp.run(transport="stdio")
