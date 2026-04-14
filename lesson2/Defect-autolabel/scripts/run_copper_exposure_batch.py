#!/usr/bin/env python3
"""批量生成铜线掩码 - 曝光式滤波法

基于"多板叠加 + 背景扣除 + 高频显影 + 阈值定影"的算法思想。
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

from copper_segmentation_exposure import (
    load_batch_images,
    compute_median_image,
    estimate_background,
    compute_highfreq_image,
    threshold_highfreq,
    refine_mask_with_consistency,
    postprocess_binary_mask,
)
from preprocess.aligner import ImageAligner

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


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
    logger.info(f"算法: 曝光式滤波法")
    logger.info(f"{'='*80}")
    
    # Step 0: 加载图像
    logger.info("\n[Step 0] 加载图像...")
    images, image_paths = load_batch_images(batch_dir)
    if len(images) == 0:
        logger.error("没有可用图像，跳过该批次")
        return False
    
    # 对齐（如果启用）
    align_config = config.get('alignment', {})
    if align_config.get('enable', True):
        logger.info("\n[对齐] 图像对齐...")
        aligned_images = _align_images(images, align_config, output_dir, batch_id)
        images = aligned_images
    
    # Step 1: 多板叠加（长曝光）
    logger.info("\n[Step 1] 多板叠加（长曝光）...")
    median_config = config['median_exposure']
    median_image = compute_median_image(
        images,
        method=median_config['method']
    )
    
    # Step 2: 大尺度背景估计（曝光补偿底片）
    logger.info("\n[Step 2] 大尺度背景估计（曝光补偿底片）...")
    bg_config = config['background_estimation']
    background = estimate_background(
        median_image,
        method=bg_config['method'],
        sigma=bg_config.get('gaussian', {}).get('sigma', 50),
        kernel_size=bg_config.get('gaussian', {}).get('kernel_size', 0),
        morph_kernel_size=bg_config.get('morphological', {}).get('kernel_size', 51),
        morph_kernel_shape=bg_config.get('morphological', {}).get('kernel_shape', 'ellipse')
    )
    
    # Step 3: 高频结构显影
    logger.info("\n[Step 3] 高频结构显影...")
    hf_config = config['highfreq_develop']
    highfreq = compute_highfreq_image(
        median_image,
        background,
        enable_contrast_stretch=hf_config['enable_contrast_stretch'],
        contrast_method=hf_config['contrast_method'],
        **hf_config.get(hf_config['contrast_method'], {})
    )
    
    # Step 4: 阈值定影
    logger.info("\n[Step 4] 阈值定影...")
    thresh_config = config['thresholding']
    rough_mask = threshold_highfreq(
        highfreq,
        method=thresh_config['method'],
        **thresh_config.get(thresh_config['method'], {})
    )
    
    # Step 5: 多板一致性增强
    consistency_config = config['consistency_refinement']
    if consistency_config['enable']:
        logger.info("\n[Step 5] 多板一致性增强（多次曝光抑噪）...")
        refined_mask = refine_mask_with_consistency(
            images,
            rough_mask,
            threshold=consistency_config['threshold'],
            method=consistency_config['method'],
            **consistency_config.get(consistency_config['method'], {})
        )
    else:
        logger.info("\n[Step 5] 多板一致性增强（已禁用）...")
        refined_mask = rough_mask
    
    # Step 6: 定影后处理
    postproc_config = config['postprocessing']
    if postproc_config['enable']:
        logger.info("\n[Step 6] 定影后处理...")
        final_mask = postprocess_binary_mask(
            refined_mask,
            opening_kernel=postproc_config['morphology']['opening_kernel'],
            closing_kernel=postproc_config['morphology']['closing_kernel'],
            min_area=postproc_config['connected_components']['min_area'],
            max_hole_area=postproc_config['connected_components']['max_hole_area'],
            enable_edge_smoothing=postproc_config['edge_smoothing']['enable'],
            smooth_kernel_size=postproc_config['edge_smoothing']['kernel_size']
        )
    else:
        logger.info("\n[Step 6] 定影后处理（已禁用）...")
        final_mask = refined_mask
    
    # 保存结果
    logger.info("\n[保存] 保存结果...")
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
    stats = {
        'total_pixels': int(final_mask.size),
        'copper_pixels': int(np.sum(final_mask)),
        'copper_ratio': float(np.sum(final_mask) / final_mask.size * 100),
    }
    stats_path = batch_output_dir / "statistics.yaml"
    with open(stats_path, 'w') as f:
        yaml.dump(stats, f, default_flow_style=False)
    logger.info(f"  保存统计: {stats_path}")
    
    # 可视化
    vis_config = config['visualization']
    if vis_config['enable']:
        logger.info("  生成可视化...")
        _save_visualizations(
            images[0],
            final_mask,
            batch_output_dir,
            vis_config
        )
    
    logger.info(f"\n✅ 批次 {batch_id} 处理完成!")
    logger.info(f"  铜线占比: {stats['copper_ratio']:.2f}%")
    
    return True


def _align_images(images, align_config, output_dir, batch_id):
    """对齐图像"""
    # 应用CLAHE增强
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
    
    # 重新对齐原始图像
    aligned_images_original, _ = aligner.align_images(images, reference_index=reference_idx)
    
    return aligned_images_original


def _save_visualizations(image, mask, output_dir, vis_config):
    """保存可视化结果"""
    vis_dir = output_dir / "visualizations"
    vis_dir.mkdir(exist_ok=True)
    
    # 纯掩码
    mask_path = vis_dir / "copper_mask.png"
    cv2.imwrite(str(mask_path), mask.astype(np.uint8) * 255)
    
    # 叠加图
    overlay = _visualize_copper_mask(
        image,
        mask,
        alpha=vis_config['alpha'],
        copper_color=tuple(vis_config['copper_color'])
    )
    overlay_path = vis_dir / "copper_overlay.png"
    cv2.imwrite(str(overlay_path), overlay)
    
    logger.info(f"  可视化保存在: {vis_dir}")


def _visualize_copper_mask(image, mask, alpha=0.5, copper_color=(0, 255, 255)):
    """可视化铜线掩码"""
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.dtype != np.uint8:
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = image.astype(np.uint8)
    
    overlay = image.copy()
    overlay[mask] = copper_color
    
    result = cv2.addWeighted(image, 1 - alpha, overlay, alpha, 0)
    
    return result


def main():
    parser = argparse.ArgumentParser(description="批量生成PCB铜线掩码 - 曝光式滤波法")
    parser.add_argument(
        '--data_root',
        type=str,
        default='data',
        help='数据根目录'
    )
    parser.add_argument(
        '--output_root',
        type=str,
        default='outputs/copper_masks_exposure',
        help='输出根目录'
    )
    parser.add_argument(
        '--config',
        type=str,
        default='configs/copper_exposure_config.yaml',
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
    logger.info(f"  算法: 曝光式滤波法")
    logger.info(f"{'='*80}")


if __name__ == "__main__":
    main()

