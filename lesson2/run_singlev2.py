"""PCB 缺陷自动标注 — 单批次处理脚本 (v2)

基于无监督异常检测的 PCB 缺陷自标注流水线。
核心流程：图像对齐 → 正常模式学习（PatchCore）→ 缺陷检测 → 伪标签生成 → 可视化

遵循 defect-detection.mdc 项目规范：
- 日志使用 logging 模块
- 路径使用 pathlib.Path
- 配置通过 YAML 文件管理
- 图像处理使用 OpenCV (cv2)
"""

import sys
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import yaml

# 将 Defect-autolabel 项目根目录加入搜索路径
_project_root = Path(__file__).parent / "Defect-autolabel"
sys.path.insert(0, str(_project_root))

from pcb_data import BatchLoader
from pcb_data.dataset import PCBDataset
from preprocess import ImagePreprocessor
from models import NormalModel
from mining import DefectDetector, PseudoLabelGenerator
from viz import Visualizer


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def setup_logging(log_level: str, log_file: str) -> None:
    """初始化日志系统，同时输出到文件和终端。

    Args:
        log_level: 日志级别（DEBUG / INFO / WARNING / ERROR）
        log_file: 日志文件路径
    """
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=getattr(logging, log_level, logging.INFO),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def load_config(config_path: Path) -> Dict:
    """加载 YAML 配置文件。

    Args:
        config_path: 配置文件路径

    Returns:
        解析后的配置字典

    Raises:
        SystemExit: 配置文件不存在时退出
    """
    if not config_path.exists():
        logger.error("配置文件不存在: %s", config_path)
        sys.exit(1)

    with open(config_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def save_image(image, save_path: Path) -> None:
    """将图像保存为 PNG，自动处理 float→uint8 转换。

    Args:
        image: numpy 数组（float [0,1] 或 uint8 [0,255]）
        save_path: 保存路径
    """
    img_uint8 = image if image.dtype == "uint8" else (image * 255).astype("uint8")
    cv2.imwrite(str(save_path), img_uint8)


# ---------------------------------------------------------------------------
# 命令行参数
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    """解析命令行参数。

    Returns:
        解析后的参数命名空间
    """
    parser = argparse.ArgumentParser(
        description="PCB 缺陷自动标注 — 单批次处理 (v2)"
    )
    parser.add_argument(
        "--config", type=str,
        default=str(_project_root / "configs" / "default_config.yaml"),
        help="YAML 配置文件路径",
    )
    parser.add_argument(
        "--batch_id", type=str, required=True,
        help="要处理的批次 ID（对应 data 目录下的子文件夹名）",
    )
    parser.add_argument(
        "--data_root", type=str, default=None,
        help="数据根目录（覆盖配置文件中的 data.root_dir）",
    )
    parser.add_argument(
        "--output_root", type=str, default=None,
        help="输出根目录（覆盖配置文件中的 data.output_dir）",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# 六步流水线
# ---------------------------------------------------------------------------

def step1_load_data(batch, config: Dict) -> Tuple:
    """步骤 1/6：加载 PCB 图像数据。

    Args:
        batch: BatchLoader 返回的批次对象
        config: 全局配置字典

    Returns:
        (images, image_names) 图像列表与文件名列表
    """
    logger.info("步骤 1/6: 加载数据")
    dataset = PCBDataset(
        image_paths=batch.image_paths,
        convert_to_gray=config.get("preprocessing", {}).get("convert_to_gray", True),
        target_size=config.get("preprocessing", {}).get("target_size"),
    )
    images = dataset.get_all_images()
    image_names = dataset.get_all_image_names()

    if not images:
        logger.error("未找到有效图像")
        sys.exit(1)

    logger.info("成功加载 %d 张图像", len(images))
    return images, image_names


def step2_preprocess(images: List, config: Dict, output_dir: Path):
    """步骤 2/6：预处理与图像对齐。

    Args:
        images: 原始图像列表
        config: 全局配置字典
        output_dir: 批次输出目录

    Returns:
        (aligned_images, reference, preprocess_info)
    """
    logger.info("步骤 2/6: 预处理和对齐（方法: %s）",
                config.get("alignment", {}).get("method", "none"))

    preprocessor = ImagePreprocessor(config)
    aligned_images, reference, preprocess_info = preprocessor.process(images)

    if reference is not None:
        ref_path = output_dir / "reference_template.png"
        save_image(reference, ref_path)
        logger.info("参考图像已保存: %s", ref_path)

    return aligned_images, reference, preprocess_info


def step3_learn_normal(aligned_images: List, batch, config: Dict) -> NormalModel:
    """步骤 3/6：学习正常模式（PatchCore memory bank）。

    Args:
        aligned_images: 对齐后的图像列表
        batch: 批次对象
        config: 全局配置字典

    Returns:
        训练好的 NormalModel
    """
    logger.info("步骤 3/6: 学习正常模式（%s）",
                config.get("normal_model", {}).get("method", "unknown"))

    patchcore_cfg = config.get("normal_model", {}).get("patchcore", {})
    if patchcore_cfg.get("cache_dir"):
        cache_dir = batch.output_dir / patchcore_cfg["cache_dir"]
        patchcore_cfg["cache_dir"] = str(cache_dir)
        logger.info("特征缓存目录: %s", cache_dir)

    normal_model = NormalModel(config)
    normal_model.fit(aligned_images, image_paths=batch.image_paths)

    template = normal_model.get_template()
    if template is not None:
        template_path = batch.output_dir / "golden_template.png"
        save_image(template, template_path)
        logger.info("黄金模板已保存: %s", template_path)

    return normal_model


def step4_detect(aligned_images: List, normal_model: NormalModel,
                 config: Dict) -> Tuple[List, List]:
    """步骤 4/6：逐张图像进行缺陷检测。

    Args:
        aligned_images: 对齐后的图像列表
        normal_model: 训练好的正常模式模型
        config: 全局配置字典

    Returns:
        (heatmaps, detection_results) 热力图列表与检测结果列表
    """
    logger.info("步骤 4/6: 缺陷检测")
    detector = DefectDetector(config)

    heatmaps: List = []
    detection_results: List = []

    for idx, img in enumerate(aligned_images):
        heatmap, _ = normal_model.predict(img)
        heatmaps.append(heatmap)

        defects, binary_mask = detector.detect(heatmap, img)
        detection_results.append((defects, binary_mask))

        if (idx + 1) % 10 == 0:
            logger.info("已处理 %d/%d 张图像", idx + 1, len(aligned_images))

    total_defects = sum(len(r[0]) for r in detection_results)
    logger.info("检测完成，共发现 %d 个缺陷区域", total_defects)
    return heatmaps, detection_results


def step5_generate_labels(batch, image_names: List, detection_results: List,
                          heatmaps: List, config: Dict) -> Dict:
    """步骤 5/6：生成伪标签（JSON / COCO / YOLO）。

    Args:
        batch: 批次对象
        image_names: 图像文件名列表
        detection_results: 检测结果列表
        heatmaps: 热力图列表
        config: 全局配置字典

    Returns:
        统计信息字典
    """
    logger.info("步骤 5/6: 生成伪标签")
    label_generator = PseudoLabelGenerator(config)
    stats = label_generator.generate(
        batch_id=batch.batch_id,
        image_names=image_names,
        detection_results=detection_results,
        heatmaps=heatmaps,
        output_dir=batch.output_dir,
    )
    logger.info("伪标签已保存到: %s", batch.output_dir)
    return stats


def step6_visualize(aligned_images: List, heatmaps: List,
                    detection_results: List, image_names: List,
                    output_dir: Path, config: Dict) -> None:
    """步骤 6/6：生成可视化结果。

    Args:
        aligned_images: 对齐后的图像列表
        heatmaps: 热力图列表
        detection_results: 检测结果列表
        image_names: 图像文件名列表
        output_dir: 批次输出目录
        config: 全局配置字典
    """
    if not config.get("visualization", {}).get("enabled", True):
        logger.info("步骤 6/6: 可视化已禁用，跳过")
        return

    logger.info("步骤 6/6: 生成可视化")
    visualizer = Visualizer(config)
    viz_dir = output_dir / "visualizations"
    viz_dir.mkdir(exist_ok=True)

    defects_list = [r[0] for r in detection_results]
    binary_masks = [r[1] for r in detection_results]

    visualizations = visualizer.visualize_batch(
        images=aligned_images,
        defects_list=defects_list,
        heatmaps=heatmaps,
        output_dir=viz_dir,
        image_names=image_names,
    )

    visualizer.save_comparison_grids(
        images=aligned_images,
        heatmaps=heatmaps,
        visualizations=visualizations,
        binary_masks=binary_masks,
        output_dir=viz_dir,
        image_names=image_names,
    )
    logger.info("可视化结果已保存: %s", viz_dir)


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

def main() -> None:
    """PCB 缺陷自动标注主流程。"""
    args = parse_args()

    config = load_config(Path(args.config))

    if args.data_root:
        config["data"]["root_dir"] = args.data_root
    if args.output_root:
        config["data"]["output_dir"] = args.output_root

    setup_logging(
        log_level=config.get("system", {}).get("log_level", "INFO"),
        log_file=config.get("system", {}).get("log_file", "outputs/defect_mining.log"),
    )

    logger.info("=" * 70)
    logger.info("PCB 缺陷自动标注系统 v2 — 单批次处理")
    logger.info("目标批次: %s", args.batch_id)
    logger.info("=" * 70)

    batch_loader = BatchLoader(
        data_root=config["data"]["root_dir"],
        output_root=config["data"]["output_dir"],
        image_extensions=config["data"].get("image_extensions"),
    )

    batch = batch_loader.get_batch(args.batch_id)
    if batch is None:
        available = [b.batch_id for b in batch_loader.get_all_batches()]
        logger.error("未找到批次 '%s'，可用批次: %s", args.batch_id, available)
        sys.exit(1)

    logger.info("批次: %s | 图像数: %d | 输出: %s",
                batch.batch_id, batch.num_images, batch.output_dir)

    # 六步流水线
    images, image_names = step1_load_data(batch, config)
    aligned_images, _, _ = step2_preprocess(images, config, batch.output_dir)
    normal_model = step3_learn_normal(aligned_images, batch, config)
    heatmaps, detection_results = step4_detect(aligned_images, normal_model, config)
    stats = step5_generate_labels(batch, image_names, detection_results, heatmaps, config)
    step6_visualize(aligned_images, heatmaps, detection_results, image_names,
                    batch.output_dir, config)

    logger.info("=" * 70)
    logger.info("处理完成!")
    logger.info("  批次 ID:          %s", batch.batch_id)
    logger.info("  处理图像数:       %d", stats["num_images"])
    logger.info("  检测缺陷数:       %d", stats["num_defects"])
    logger.info("  平均缺陷/张:      %.2f", stats["avg_defects_per_image"])
    logger.info("  输出目录:         %s", batch.output_dir)
    logger.info("=" * 70)


if __name__ == "__main__":
    main()
