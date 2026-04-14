#!/usr/bin/env python3
"""批量生成铜线掩码

遍历data目录下的所有批次，为每个批次生成铜线掩码。
"""

import argparse
import sys
from pathlib import Path
import yaml
import cv2
import numpy as np
import logging

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from copper_segmentation import (
    compute_template_image,
    compute_rough_copper_mask,
    refine_mask_with_consistency,
    postprocess_binary_mask,
    visualize_copper_mask,
)
from copper_segmentation.visualize import save_mask_visualization
from copper_segmentation.postprocess import compute_mask_statistics
from preprocess.aligner import ImageAligner

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_images_from_batch(batch_dir: Path) -> list:
    """从批次目录加载所有图像
    
    Args:
        batch_dir: 批次目录路径
        
    Returns:
        图像列表
    """
    # 支持的图像格式
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
    
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(batch_dir.glob(f'*{ext}'))
        image_paths.extend(batch_dir.glob(f'*{ext.upper()}'))
    
    image_paths = sorted(image_paths)
    
    if len(image_paths) == 0:
        logger.warning(f"未找到图像文件: {batch_dir}")
        return []
    
    logger.info(f"找到 {len(image_paths)} 张图像")
    
    images = []
    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is not None:
            images.append(img)
        else:
            logger.warning(f"无法读取图像: {img_path}")
    
    logger.info(f"成功加载 {len(images)} 张图像")
    
    return images


def process_single_batch(
    batch_dir: Path,
    output_dir: Path,
    config: dict
) -> bool:
    """处理单个批次
    
    Args:
        batch_dir: 批次目录
        output_dir: 输出目录
        config: 配置字典
        
    Returns:
        是否成功
    """
    batch_id = batch_dir.name
    logger.info(f"\n{'='*80}")
    logger.info(f"处理批次: {batch_id}")
    logger.info(f"{'='*80}")
    
    # 1. 加载图像
    logger.info("\n[1/7] 加载图像...")
    images = load_images_from_batch(batch_dir)
    if len(images) == 0:
        logger.error("没有可用图像，跳过该批次")
        return False
    
    # 2. 图像对齐
    logger.info("\n[2/7] 图像对齐...")
    align_config = config.get('alignment', {})
    if align_config.get('enable', True):
        # 应用CLAHE增强（如果配置）
        if align_config.get('apply_clahe', True):
            logger.info("  应用CLAHE增强...")
            clahe = cv2.createCLAHE(
                clipLimit=align_config.get('clahe_clip_limit', 2.0),
                tileGridSize=(align_config.get('clahe_tile_size', 8), 
                             align_config.get('clahe_tile_size', 8))
            )
            enhanced_images = []
            for img in images:
                if len(img.shape) == 3:
                    # 彩色图：转为灰度后增强
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    enhanced = clahe.apply(gray)
                    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
                else:
                    enhanced = clahe.apply(img)
                    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
                enhanced_images.append(enhanced)
            images_to_align = enhanced_images
        else:
            images_to_align = images
        
        # 创建对齐器
        aligner = ImageAligner(
            method=align_config.get('method', 'sift'),
            max_features=align_config.get('feature_detector', {}).get('max_features', 500),
            match_threshold=align_config.get('feature_detector', {}).get('match_threshold', 0.7),
            ransac_threshold=align_config.get('feature_detector', {}).get('ransac_threshold', 5.0)
        )
        
        # 选择参考图像
        if align_config.get('use_first_as_reference', True):
            reference_idx = 0
            logger.info(f"  使用第 {reference_idx} 张图像作为参考")
        else:
            reference_idx = len(images_to_align) // 2
            logger.info(f"  使用第 {reference_idx} 张图像（中间）作为参考")
        
        # 执行对齐
        aligned_images, reference_image = aligner.align_images(images_to_align, reference_index=reference_idx)
        
        # 保存对齐后的参考图像
        batch_output_dir = output_dir / batch_id
        batch_output_dir.mkdir(parents=True, exist_ok=True)
        reference_path = batch_output_dir / "reference_image.png"
        cv2.imwrite(str(reference_path), reference_image)
        logger.info(f"  参考图像已保存: {reference_path}")
        
        # 使用原始未增强的图像，但应用相同的对齐变换
        # 重新对齐原始图像
        aligned_images_original, _ = aligner.align_images(images, reference_index=reference_idx)
        images = aligned_images_original
    else:
        logger.info("  对齐已禁用，跳过")
    
    # 3. 生成模板图像（平均或中值板）
    logger.info("\n[3/7] 生成模板图像...")
    template_config = config['template']
    template_image = compute_template_image(
        images,
        method=template_config['method'],
        color_space=config['preprocessing']['color_space'],
        smooth=template_config['smooth'],
        gaussian_kernel=template_config['gaussian_kernel'],
        gaussian_sigma=template_config['gaussian_sigma']
    )
    
    # 4. 粗分割
    logger.info("\n[4/7] K-means粗分割...")
    rough_config = config['rough_segmentation']
    rough_mask = compute_rough_copper_mask(
        template_image,
        n_clusters=rough_config['n_clusters'],
        max_iter=rough_config['max_iter'],
        random_state=rough_config['random_state'],
        copper_class_selection=rough_config['copper_class_selection'],
        manual_class_index=rough_config['manual_class_index']
    )
    
    # 5. 一致性精炼
    logger.info("\n[5/7] 多板一致性精炼...")
    consistency_config = config['consistency']
    refined_mask = refine_mask_with_consistency(
        images,
        rough_mask,
        threshold=consistency_config['threshold'],
        method=consistency_config['method'],
        color_tolerance=consistency_config['color_tolerance'],
        brightness_tolerance=consistency_config['brightness_tolerance']
    )
    
    # 6. 形态学后处理
    logger.info("\n[6/7] 形态学后处理...")
    postproc_config = config['postprocessing']
    if postproc_config['enable']:
        final_mask = postprocess_binary_mask(
            refined_mask,
            opening_kernel=postproc_config['opening_kernel'],
            closing_kernel=postproc_config['closing_kernel'],
            min_area=postproc_config['min_area'],
            max_hole_area=postproc_config['max_hole_area']
        )
    else:
        final_mask = refined_mask
    
    # 7. 保存结果
    logger.info("\n[7/7] 保存结果...")
    batch_output_dir = output_dir / batch_id
    batch_output_dir.mkdir(parents=True, exist_ok=True)
    
    # 保存numpy数组
    mask_npy_path = batch_output_dir / "copper_mask.npy"
    np.save(mask_npy_path, final_mask)
    logger.info(f"  保存numpy: {mask_npy_path}")
    
    # 保存PNG
    mask_png_path = batch_output_dir / "copper_mask.png"
    cv2.imwrite(str(mask_png_path), final_mask.astype(np.uint8) * 255)
    logger.info(f"  保存PNG: {mask_png_path}")
    
    # 保存统计信息
    stats = compute_mask_statistics(final_mask)
    stats_path = batch_output_dir / "statistics.yaml"
    with open(stats_path, 'w') as f:
        yaml.dump(stats, f, default_flow_style=False)
    logger.info(f"  保存统计: {stats_path}")
    
    # 可视化
    if config['visualization']['enable']:
        logger.info("  生成可视化...")
        vis_dir = batch_output_dir / "visualizations"
        vis_dir.mkdir(exist_ok=True)
        
        # 使用第一张图作为参考
        reference_image = images[0]
        vis_config = config['visualization']
        
        save_mask_visualization(
            str(vis_dir / "copper"),
            reference_image,
            final_mask,
            save_comparison=True,
            alpha=vis_config['alpha'],
            copper_color=tuple(vis_config['copper_color'])
        )
        
        logger.info(f"  可视化保存在: {vis_dir}")
    
    logger.info(f"\n✅ 批次 {batch_id} 处理完成!")
    logger.info(f"  铜线占比: {stats['copper_ratio']:.2f}%")
    logger.info(f"  连通区域数: {stats['n_regions']}")
    
    return True


def main():
    parser = argparse.ArgumentParser(description="批量生成PCB铜线掩码")
    parser.add_argument(
        '--data_root',
        type=str,
        default='data',
        help='数据根目录'
    )
    parser.add_argument(
        '--output_root',
        type=str,
        default='outputs/copper_masks',
        help='输出根目录'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/copper_config.yaml',
        help='配置文件路径'
    )
    parser.add_argument(
        '--batch_id',
        type=str,
        default=None,
        help='指定批次ID（仅处理该批次），不指定则处理所有批次'
    )
    
    args = parser.parse_args()
    
    # 转换为Path对象
    data_root = Path(args.data_root)
    output_root = Path(args.output_root)
    config_path = Path(args.config)
    
    # 加载配置
    logger.info(f"加载配置: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 获取要处理的批次目录
    if args.batch_id:
        # 只处理指定批次
        batch_dirs = [data_root / args.batch_id]
        if not batch_dirs[0].exists():
            logger.error(f"批次目录不存在: {batch_dirs[0]}")
            return
    else:
        # 处理所有数字命名的子目录
        batch_dirs = [d for d in data_root.iterdir() if d.is_dir() and d.name.isdigit()]
        batch_dirs = sorted(batch_dirs, key=lambda x: int(x.name))
    
    if len(batch_dirs) == 0:
        logger.error(f"未找到批次目录: {data_root}")
        return
    
    logger.info(f"\n找到 {len(batch_dirs)} 个批次: {[d.name for d in batch_dirs]}")
    
    # 处理每个批次
    success_count = 0
    for batch_dir in batch_dirs:
        try:
            success = process_single_batch(batch_dir, output_root, config)
            if success:
                success_count += 1
        except Exception as e:
            logger.error(f"处理批次 {batch_dir.name} 时出错: {e}", exc_info=True)
            continue
    
    # 总结
    logger.info(f"\n{'='*80}")
    logger.info(f"批量处理完成!")
    logger.info(f"  成功: {success_count}/{len(batch_dirs)}")
    logger.info(f"  输出目录: {output_root}")
    logger.info(f"{'='*80}")


if __name__ == "__main__":
    main()

