#!/usr/bin/env python3
"""调试铜线掩码生成 - 曝光式滤波法

逐步可视化每个曝光阶段的结果，帮助理解算法和调优参数。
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
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def save_image(image, path, label=""):
    """保存图像（自动处理类型转换）"""
    # 转换为uint8
    if image.dtype == np.float32:
        if image.max() <= 1.0:
            img_save = (image * 255).astype(np.uint8)
        else:
            img_save = image.astype(np.uint8)
    elif image.dtype == bool:
        img_save = image.astype(np.uint8) * 255
    else:
        img_save = image
    
    cv2.imwrite(str(path), img_save)
    logger.info(f"  ✅ {label}: {path}")


def main():
    parser = argparse.ArgumentParser(description="调试铜线掩码生成 - 曝光式滤波法")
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
        default='configs/copper_exposure_config.yaml',
        help='配置文件路径'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='debug_outputs/copper_exposure',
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
    logger.info(f"铜线掩码生成 - 曝光式滤波法 - 调试模式")
    logger.info(f"批次: {args.batch_id}")
    logger.info(f"输出目录: {debug_dir}")
    logger.info("="*80)
    
    # 加载配置
    logger.info(f"\n加载配置: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Step 0: 加载图像
    logger.info("\n" + "="*80)
    logger.info("[Step 0] 加载图像")
    logger.info("="*80)
    images, image_paths = load_batch_images(batch_dir)
    
    if len(images) == 0:
        logger.error("没有可用图像，退出")
        return
    
    # 对齐（如果启用）
    align_config = config.get('alignment', {})
    if align_config.get('enable', True):
        logger.info("\n" + "="*80)
        logger.info("[对齐] 图像对齐")
        logger.info("="*80)
        
        # 创建对齐器
        aligner = ImageAligner(
            method=align_config.get('method', 'sift'),
            max_features=align_config.get('feature_detector', {}).get('max_features', 500),
            match_threshold=align_config.get('feature_detector', {}).get('match_threshold', 0.7),
            ransac_threshold=align_config.get('feature_detector', {}).get('ransac_threshold', 5.0)
        )
        
        reference_idx = 0 if align_config.get('use_first_as_reference', True) else None
        aligned_images, reference_image = aligner.align_images(images, reference_index=reference_idx)
        
        save_image(reference_image, debug_dir / "00_reference_image.png", "对齐参考图")
        images = aligned_images
    
    # Step 1: 多板叠加（长曝光）
    logger.info("\n" + "="*80)
    logger.info("[Step 1] 多板叠加（长曝光）")
    logger.info("="*80)
    median_config = config['median_exposure']
    median_image = compute_median_image(
        images,
        method=median_config['method']
    )
    save_image(median_image, debug_dir / "01_median_exposure.png", "中值叠加图（长曝光）")
    
    # Step 2: 大尺度背景估计（曝光补偿底片）
    logger.info("\n" + "="*80)
    logger.info("[Step 2] 大尺度背景估计（曝光补偿底片）")
    logger.info("="*80)
    bg_config = config['background_estimation']
    background = estimate_background(
        median_image,
        method=bg_config['method'],
        sigma=bg_config.get('gaussian', {}).get('sigma', 50),
        kernel_size=bg_config.get('gaussian', {}).get('kernel_size', 0),
        morph_kernel_size=bg_config.get('morphological', {}).get('kernel_size', 51),
        morph_kernel_shape=bg_config.get('morphological', {}).get('kernel_shape', 'ellipse')
    )
    save_image(background, debug_dir / "02_background.png", "背景图（曝光补偿底片）")
    
    # Step 3: 高频结构显影
    logger.info("\n" + "="*80)
    logger.info("[Step 3] 高频结构显影")
    logger.info("="*80)
    hf_config = config['highfreq_develop']
    highfreq = compute_highfreq_image(
        median_image,
        background,
        enable_contrast_stretch=hf_config['enable_contrast_stretch'],
        contrast_method=hf_config['contrast_method'],
        **hf_config.get(hf_config['contrast_method'], {})
    )
    save_image(highfreq, debug_dir / "03_highfreq_develop.png", "高频图（显影）")
    
    # Step 4: 阈值定影
    logger.info("\n" + "="*80)
    logger.info("[Step 4] 阈值定影")
    logger.info("="*80)
    thresh_config = config['thresholding']
    rough_mask = threshold_highfreq(
        highfreq,
        method=thresh_config['method'],
        **thresh_config.get(thresh_config['method'], {})
    )
    save_image(rough_mask, debug_dir / "04_threshold_fixed.png", "粗略掩码（定影）")
    
    # Step 5: 多板一致性增强
    consistency_config = config['consistency_refinement']
    if consistency_config['enable']:
        logger.info("\n" + "="*80)
        logger.info("[Step 5] 多板一致性增强（多次曝光抑噪）")
        logger.info("="*80)
        refined_mask = refine_mask_with_consistency(
            images,
            rough_mask,
            threshold=consistency_config['threshold'],
            method=consistency_config['method'],
            **consistency_config.get(consistency_config['method'], {})
        )
        save_image(refined_mask, debug_dir / "05_consistency_refined.png", "精炼掩码（多次曝光抑噪）")
    else:
        logger.info("\n[Step 5] 多板一致性增强（已禁用）")
        refined_mask = rough_mask
    
    # Step 6: 定影后处理
    postproc_config = config['postprocessing']
    if postproc_config['enable']:
        logger.info("\n" + "="*80)
        logger.info("[Step 6] 定影后处理")
        logger.info("="*80)
        final_mask = postprocess_binary_mask(
            refined_mask,
            opening_kernel=postproc_config['morphology']['opening_kernel'],
            closing_kernel=postproc_config['morphology']['closing_kernel'],
            min_area=postproc_config['connected_components']['min_area'],
            max_hole_area=postproc_config['connected_components']['max_hole_area'],
            enable_edge_smoothing=postproc_config['edge_smoothing']['enable'],
            smooth_kernel_size=postproc_config['edge_smoothing']['kernel_size']
        )
        save_image(final_mask, debug_dir / "06_postprocessed.png", "最终掩码（后处理）")
    else:
        logger.info("\n[Step 6] 定影后处理（已禁用）")
        final_mask = refined_mask
    
    # 生成叠加可视化
    logger.info("\n" + "="*80)
    logger.info("[可视化] 生成叠加图")
    logger.info("="*80)
    
    # 转换参考图像
    reference_for_vis = images[0]
    if reference_for_vis.dtype != np.uint8:
        if reference_for_vis.max() <= 1.0:
            reference_for_vis = (reference_for_vis * 255).astype(np.uint8)
        else:
            reference_for_vis = reference_for_vis.astype(np.uint8)
    
    # 创建叠加图
    overlay = reference_for_vis.copy()
    overlay[final_mask] = [0, 255, 255]  # 黄色
    
    alpha = config['visualization']['alpha']
    result = cv2.addWeighted(reference_for_vis, 1 - alpha, overlay, alpha, 0)
    save_image(result, debug_dir / "07_final_overlay.png", "最终叠加图（黄色=铜线）")
    
    # 并排对比
    mask_vis = np.stack([final_mask.astype(np.uint8) * 255] * 3, axis=-1)
    side_by_side = np.hstack([reference_for_vis, mask_vis, result])
    save_image(side_by_side, debug_dir / "07_comparison.png", "并排对比（原图|掩码|叠加）")
    
    # 总结
    copper_ratio = np.sum(final_mask) / final_mask.size * 100
    logger.info("\n" + "="*80)
    logger.info("✅ 调试完成！")
    logger.info("="*80)
    logger.info(f"\n调试结果保存在: {debug_dir}")
    logger.info("\n📁 文件列表:")
    logger.info("  00_reference_image.png       - 对齐参考图")
    logger.info("  01_median_exposure.png       - 中值叠加（长曝光）")
    logger.info("  02_background.png            - 背景估计（曝光补偿底片）")
    logger.info("  03_highfreq_develop.png      - 高频显影（median - bg）")
    logger.info("  04_threshold_fixed.png       - 阈值定影")
    logger.info("  05_consistency_refined.png   - 一致性增强（多次曝光抑噪）")
    logger.info("  06_postprocessed.png         - 后处理")
    logger.info("  07_final_overlay.png         - 最终叠加图 ⭐⭐")
    logger.info("  07_comparison.png            - 并排对比")
    
    logger.info(f"\n📊 最终统计:")
    logger.info(f"  铜线占比: {copper_ratio:.2f}%")
    logger.info(f"  图像尺寸: {final_mask.shape}")
    
    logger.info("\n💡 查看结果:")
    logger.info(f"  open {debug_dir}/07_final_overlay.png")
    logger.info(f"  open {debug_dir}/03_highfreq_develop.png")


if __name__ == "__main__":
    main()

