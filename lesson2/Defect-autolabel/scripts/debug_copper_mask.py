#!/usr/bin/env python3
"""调试铜线掩码生成

逐步显示每个阶段的中间结果，帮助调试和优化参数。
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
)
from copper_segmentation.rough_mask import visualize_clusters
from copper_segmentation.visualize import (
    visualize_copper_mask,
    create_comparison_visualization,
    create_side_by_side_visualization
)
from preprocess.aligner import ImageAligner

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_images_from_batch(batch_dir: Path):
    """加载批次图像"""
    image_extensions = ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']
    
    image_paths = []
    for ext in image_extensions:
        image_paths.extend(batch_dir.glob(f'*{ext}'))
        image_paths.extend(batch_dir.glob(f'*{ext.upper()}'))
    
    image_paths = sorted(image_paths)
    
    if len(image_paths) == 0:
        logger.error(f"未找到图像文件: {batch_dir}")
        return [], []
    
    logger.info(f"找到 {len(image_paths)} 张图像")
    
    images = []
    valid_paths = []
    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        if img is not None:
            images.append(img)
            valid_paths.append(img_path)
        else:
            logger.warning(f"无法读取图像: {img_path}")
    
    logger.info(f"成功加载 {len(images)} 张图像")
    
    return images, valid_paths


def debug_alignment(images, config, debug_dir):
    """调试对齐步骤"""
    logger.info("\n" + "="*80)
    logger.info("步骤1: 图像对齐")
    logger.info("="*80)
    
    align_config = config.get('alignment', {})
    
    if not align_config.get('enable', True):
        logger.info("对齐已禁用，跳过")
        return images
    
    # 应用CLAHE增强
    if align_config.get('apply_clahe', True):
        logger.info("应用CLAHE增强...")
        clahe = cv2.createCLAHE(
            clipLimit=align_config.get('clahe_clip_limit', 2.0),
            tileGridSize=(align_config.get('clahe_tile_size', 8), 
                         align_config.get('clahe_tile_size', 8))
        )
        enhanced_images = []
        for img in images:
            if len(img.shape) == 3:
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
    
    # 执行对齐
    reference_idx = 0 if align_config.get('use_first_as_reference', True) else None
    aligned_images, reference_image = aligner.align_images(images_to_align, reference_index=reference_idx)
    
    # 保存参考图像
    ref_path = debug_dir / "01_reference_image.png"
    cv2.imwrite(str(ref_path), reference_image)
    logger.info(f"✅ 参考图像已保存: {ref_path}")
    
    # 保存对齐后的图像（前3张）
    for i in range(min(3, len(aligned_images))):
        aligned_path = debug_dir / f"01_aligned_{i}.png"
        cv2.imwrite(str(aligned_path), aligned_images[i])
    logger.info(f"✅ 对齐后的图像已保存（前3张）")
    
    # 重新对齐原始图像
    aligned_images_original, _ = aligner.align_images(images, reference_index=reference_idx)
    
    return aligned_images_original


def debug_template(images, config, debug_dir):
    """调试模板生成步骤"""
    logger.info("\n" + "="*80)
    logger.info("步骤2: 生成模板图像（中值/平均板）")
    logger.info("="*80)
    
    template_config = config['template']
    
    template_image = compute_template_image(
        images,
        method=template_config['method'],
        color_space=config['preprocessing']['color_space'],
        smooth=template_config['smooth'],
        gaussian_kernel=template_config['gaussian_kernel'],
        gaussian_sigma=template_config['gaussian_sigma']
    )
    
    # 保存模板图像
    template_path = debug_dir / "02_template_image.png"
    
    # 转换回uint8用于保存
    if template_image.dtype == np.float32:
        if template_image.max() <= 1.0:
            template_save = (template_image * 255).astype(np.uint8)
        else:
            template_save = template_image.astype(np.uint8)
    else:
        template_save = template_image
    
    # 如果是Lab空间，转回BGR
    if config['preprocessing']['color_space'] == 'lab':
        template_save_bgr = cv2.cvtColor(template_save, cv2.COLOR_LAB2BGR)
        cv2.imwrite(str(template_path), template_save_bgr)
    else:
        cv2.imwrite(str(template_path), template_save)
    
    logger.info(f"✅ 模板图像已保存: {template_path}")
    logger.info(f"   方法: {template_config['method']}")
    logger.info(f"   颜色空间: {config['preprocessing']['color_space']}")
    logger.info(f"   Shape: {template_image.shape}")
    
    return template_image


def debug_rough_segmentation(template_image, config, debug_dir):
    """调试K-means粗分割步骤"""
    logger.info("\n" + "="*80)
    logger.info("步骤3: K-means粗分割")
    logger.info("="*80)
    
    rough_config = config['rough_segmentation']
    
    # 执行K-means
    rough_mask = compute_rough_copper_mask(
        template_image,
        n_clusters=rough_config['n_clusters'],
        max_iter=rough_config['max_iter'],
        random_state=rough_config['random_state'],
        copper_class_selection=rough_config['copper_class_selection'],
        manual_class_index=rough_config['manual_class_index']
    )
    
    # 保存粗略掩码
    rough_mask_path = debug_dir / "03_rough_mask.png"
    cv2.imwrite(str(rough_mask_path), rough_mask.astype(np.uint8) * 255)
    logger.info(f"✅ 粗略掩码已保存: {rough_mask_path}")
    
    # 计算并显示统计
    rough_ratio = np.sum(rough_mask) / rough_mask.size * 100
    logger.info(f"   粗略铜线占比: {rough_ratio:.2f}%")
    logger.info(f"   聚类数: {rough_config['n_clusters']}")
    logger.info(f"   铜线类别选择: {rough_config['copper_class_selection']}")
    
    return rough_mask


def debug_consistency_refinement(images, rough_mask, config, debug_dir):
    """调试一致性精炼步骤"""
    logger.info("\n" + "="*80)
    logger.info("步骤4: 多板一致性精炼")
    logger.info("="*80)
    
    consistency_config = config['consistency']
    
    refined_mask = refine_mask_with_consistency(
        images,
        rough_mask,
        threshold=consistency_config['threshold'],
        method=consistency_config['method'],
        color_tolerance=consistency_config['color_tolerance'],
        brightness_tolerance=consistency_config['brightness_tolerance']
    )
    
    # 保存精炼掩码
    refined_mask_path = debug_dir / "04_refined_mask.png"
    cv2.imwrite(str(refined_mask_path), refined_mask.astype(np.uint8) * 255)
    logger.info(f"✅ 精炼掩码已保存: {refined_mask_path}")
    
    # 统计
    rough_ratio = np.sum(rough_mask) / rough_mask.size * 100
    refined_ratio = np.sum(refined_mask) / refined_mask.size * 100
    reduction = (1 - refined_ratio / rough_ratio) * 100 if rough_ratio > 0 else 0
    
    logger.info(f"   粗略铜线占比: {rough_ratio:.2f}%")
    logger.info(f"   精炼后占比: {refined_ratio:.2f}%")
    logger.info(f"   减少了: {reduction:.1f}%")
    logger.info(f"   一致性阈值: {consistency_config['threshold']}")
    
    return refined_mask


def debug_postprocessing(refined_mask, config, debug_dir):
    """调试形态学后处理步骤"""
    logger.info("\n" + "="*80)
    logger.info("步骤5: 形态学后处理")
    logger.info("="*80)
    
    postproc_config = config['postprocessing']
    
    if not postproc_config['enable']:
        logger.info("后处理已禁用，跳过")
        return refined_mask
    
    final_mask = postprocess_binary_mask(
        refined_mask,
        opening_kernel=postproc_config['opening_kernel'],
        closing_kernel=postproc_config['closing_kernel'],
        min_area=postproc_config['min_area'],
        max_hole_area=postproc_config['max_hole_area']
    )
    
    # 保存最终掩码
    final_mask_path = debug_dir / "05_final_mask.png"
    cv2.imwrite(str(final_mask_path), final_mask.astype(np.uint8) * 255)
    logger.info(f"✅ 最终掩码已保存: {final_mask_path}")
    
    # 统计
    refined_ratio = np.sum(refined_mask) / refined_mask.size * 100
    final_ratio = np.sum(final_mask) / final_mask.size * 100
    
    logger.info(f"   精炼后占比: {refined_ratio:.2f}%")
    logger.info(f"   最终占比: {final_ratio:.2f}%")
    
    return final_mask


def create_comparison(reference_image, rough_mask, refined_mask, final_mask, debug_dir):
    """创建对比可视化"""
    logger.info("\n" + "="*80)
    logger.info("步骤6: 生成对比可视化")
    logger.info("="*80)
    
    # 4阶段对比图
    comparison = create_comparison_visualization(
        reference_image,
        rough_mask,
        refined_mask,
        final_mask
    )
    
    comparison_path = debug_dir / "06_comparison_4stages.png"
    cv2.imwrite(str(comparison_path), comparison)
    logger.info(f"✅ 4阶段对比图已保存: {comparison_path}")
    
    # 最终结果并排图
    side_by_side = create_side_by_side_visualization(
        reference_image,
        final_mask,
        alpha=0.5
    )
    
    side_by_side_path = debug_dir / "06_final_side_by_side.png"
    cv2.imwrite(str(side_by_side_path), side_by_side)
    logger.info(f"✅ 最终并排图已保存: {side_by_side_path}")
    
    # 最终叠加图
    overlay = visualize_copper_mask(
        reference_image,
        final_mask,
        alpha=0.5,
        copper_color=(0, 255, 255)  # 黄色
    )
    
    overlay_path = debug_dir / "06_final_overlay.png"
    cv2.imwrite(str(overlay_path), overlay)
    logger.info(f"✅ 最终叠加图已保存: {overlay_path}")


def main():
    parser = argparse.ArgumentParser(description="调试铜线掩码生成")
    parser.add_argument(
        '--batch_id',
        type=str,
        required=True,
        help='批次ID'
    )
    parser.add_argument(
        '--data_root',
        type=str,
        default='data',
        help='数据根目录'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/copper_config.yaml',
        help='配置文件路径'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='debug_outputs/copper_mask',
        help='调试输出目录'
    )
    
    args = parser.parse_args()
    
    # 转换为Path对象
    data_root = Path(args.data_root)
    batch_dir = data_root / args.batch_id
    config_path = Path(args.config)
    debug_dir = Path(args.output_dir) / args.batch_id
    
    # 创建调试目录
    debug_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info("\n" + "="*80)
    logger.info(f"铜线掩码生成 - 调试模式")
    logger.info(f"批次: {args.batch_id}")
    logger.info(f"输出目录: {debug_dir}")
    logger.info("="*80)
    
    # 加载配置
    logger.info(f"\n加载配置: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 1. 加载图像
    logger.info("\n" + "="*80)
    logger.info("步骤0: 加载图像")
    logger.info("="*80)
    images, image_paths = load_images_from_batch(batch_dir)
    
    if len(images) == 0:
        logger.error("没有可用图像，退出")
        return
    
    logger.info(f"✅ 成功加载 {len(images)} 张图像")
    
    # 2. 调试对齐
    aligned_images = debug_alignment(images, config, debug_dir)
    
    # 3. 调试模板生成
    template_image = debug_template(aligned_images, config, debug_dir)
    
    # 4. 调试粗分割
    rough_mask = debug_rough_segmentation(template_image, config, debug_dir)
    
    # 5. 调试一致性精炼
    refined_mask = debug_consistency_refinement(
        aligned_images, rough_mask, config, debug_dir
    )
    
    # 6. 调试后处理
    final_mask = debug_postprocessing(refined_mask, config, debug_dir)
    
    # 7. 生成对比可视化
    create_comparison(
        aligned_images[0],  # 使用第一张（参考图）
        rough_mask,
        refined_mask,
        final_mask,
        debug_dir
    )
    
    # 总结
    logger.info("\n" + "="*80)
    logger.info("✅ 调试完成！")
    logger.info("="*80)
    logger.info(f"\n调试结果保存在: {debug_dir}")
    logger.info("\n文件列表:")
    logger.info("  01_reference_image.png     - 对齐参考图像")
    logger.info("  01_aligned_*.png           - 对齐后的图像（前3张）")
    logger.info("  02_template_image.png      - 模板图像（中值/平均板）")
    logger.info("  03_rough_mask.png          - K-means粗分割掩码")
    logger.info("  04_refined_mask.png        - 一致性精炼后掩码")
    logger.info("  05_final_mask.png          - 最终掩码（后处理后）")
    logger.info("  06_comparison_4stages.png  - 4阶段对比图")
    logger.info("  06_final_side_by_side.png  - 最终结果并排图")
    logger.info("  06_final_overlay.png       - 最终结果叠加图（黄色=铜线）")
    
    logger.info("\n💡 查看结果:")
    logger.info(f"  open {debug_dir}/06_final_overlay.png")
    logger.info(f"  open {debug_dir}/06_comparison_4stages.png")
    
    # 统计信息
    final_ratio = np.sum(final_mask) / final_mask.size * 100
    logger.info(f"\n📊 最终统计:")
    logger.info(f"  铜线占比: {final_ratio:.2f}%")
    logger.info(f"  图像尺寸: {final_mask.shape}")
    logger.info(f"  铜线像素数: {np.sum(final_mask)}")


if __name__ == "__main__":
    main()

