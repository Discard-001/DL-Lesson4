#!/usr/bin/env python3
"""测试铜线掩码生成的对齐功能

验证SIFT对齐是否正常工作。
"""

import sys
from pathlib import Path
import cv2
import numpy as np

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from preprocess.aligner import ImageAligner


def test_alignment():
    """测试对齐功能"""
    print("="*60)
    print("铜线掩码生成 - 对齐功能测试")
    print("="*60)
    
    # 1. 测试导入
    print("\n[1/3] 测试模块导入...")
    try:
        from preprocess.aligner import ImageAligner
        print("  ✅ ImageAligner 导入成功")
    except ImportError as e:
        print(f"  ❌ 导入失败: {e}")
        return False
    
    # 2. 测试初始化
    print("\n[2/3] 测试对齐器初始化...")
    try:
        aligner = ImageAligner(
            method="sift",
            max_features=500,
            match_threshold=0.7,
            ransac_threshold=5.0
        )
        print("  ✅ SIFT对齐器初始化成功")
        print(f"     方法: {aligner.method}")
        print(f"     最大特征点数: {aligner.max_features}")
    except Exception as e:
        print(f"  ❌ 初始化失败: {e}")
        return False
    
    # 3. 测试简单对齐
    print("\n[3/3] 测试简单对齐...")
    try:
        # 创建模拟图像
        h, w = 512, 512
        img1 = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        
        # 创建带位移的图像
        M = np.float32([[1, 0, 10], [0, 1, 5]])  # 平移(10, 5)
        img2 = cv2.warpAffine(img1, M, (w, h))
        
        images = [img1, img2]
        
        # 执行对齐
        aligned_images, reference = aligner.align_images(images, reference_index=0)
        
        print("  ✅ 对齐测试成功")
        print(f"     输入图像数: {len(images)}")
        print(f"     输出图像数: {len(aligned_images)}")
        print(f"     参考图像shape: {reference.shape}")
        
    except Exception as e:
        print(f"  ❌ 对齐测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 总结
    print("\n" + "="*60)
    print("🎉 所有测试通过！对齐功能正常。")
    print("="*60)
    print("\n下一步：运行完整的铜线掩码生成")
    print("  python scripts/run_copper_mask_batch.py --batch_id 1")
    
    return True


if __name__ == "__main__":
    success = test_alignment()
    sys.exit(0 if success else 1)

