#!/usr/bin/env python3
"""测试铜线掩码生成模块

验证所有模块是否可以正常导入和使用。
"""

import sys
from pathlib import Path

# 添加项目路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def test_imports():
    """测试模块导入"""
    print("测试模块导入...")
    
    try:
        from copper_segmentation import (
            compute_mean_image,
            compute_median_image,
            compute_rough_copper_mask,
            refine_mask_with_consistency,
            postprocess_binary_mask,
            visualize_copper_mask,
        )
        print("✅ 所有模块导入成功")
        return True
    except Exception as e:
        print(f"❌ 导入失败: {e}")
        return False


def test_config():
    """测试配置文件"""
    print("\n测试配置文件...")
    
    try:
        import yaml
        config_path = project_root / "configs" / "copper_config.yaml"
        
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # 检查关键配置项
        assert 'template' in config
        assert 'rough_segmentation' in config
        assert 'consistency' in config
        assert 'postprocessing' in config
        
        print(f"✅ 配置文件加载成功")
        print(f"   - 模板方法: {config['template']['method']}")
        print(f"   - 聚类数量: {config['rough_segmentation']['n_clusters']}")
        print(f"   - 一致性阈值: {config['consistency']['threshold']}")
        
        return True
    except Exception as e:
        print(f"❌ 配置文件错误: {e}")
        return False


def test_dependencies():
    """测试依赖库"""
    print("\n测试依赖库...")
    
    required_libs = [
        'numpy',
        'cv2',
        'sklearn',
        'yaml',
    ]
    
    missing_libs = []
    for lib in required_libs:
        try:
            if lib == 'cv2':
                import cv2
            elif lib == 'sklearn':
                import sklearn
            elif lib == 'yaml':
                import yaml
            else:
                __import__(lib)
            print(f"✅ {lib}")
        except ImportError:
            print(f"❌ {lib} (未安装)")
            missing_libs.append(lib)
    
    if missing_libs:
        print(f"\n缺少以下依赖库: {', '.join(missing_libs)}")
        print("请安装: pip install numpy opencv-python scikit-learn pyyaml")
        return False
    
    return True


def test_simple_pipeline():
    """测试简单流程"""
    print("\n测试简单流程...")
    
    try:
        import numpy as np
        from copper_segmentation import (
            compute_median_image,
            compute_rough_copper_mask,
            postprocess_binary_mask,
        )
        
        # 创建模拟数据
        h, w = 100, 100
        images = [np.random.randint(0, 255, (h, w, 3), dtype=np.uint8) for _ in range(3)]
        
        print("  1. 生成模板图像...")
        template = compute_median_image(images, color_space="lab", smooth=False)
        assert template.shape[:2] == (h, w)
        print("     ✅ 模板生成成功")
        
        print("  2. K-means粗分割...")
        rough_mask = compute_rough_copper_mask(template, n_clusters=2)
        assert rough_mask.shape == (h, w)
        assert rough_mask.dtype == bool
        print("     ✅ 粗分割成功")
        
        print("  3. 形态学后处理...")
        final_mask = postprocess_binary_mask(rough_mask, opening_kernel=3, closing_kernel=3)
        assert final_mask.shape == (h, w)
        assert final_mask.dtype == bool
        print("     ✅ 后处理成功")
        
        print("✅ 简单流程测试通过")
        return True
        
    except Exception as e:
        print(f"❌ 流程测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("="*60)
    print("铜线掩码生成模块 - 自检测试")
    print("="*60)
    
    results = []
    
    # 测试1: 导入
    results.append(("模块导入", test_imports()))
    
    # 测试2: 配置
    results.append(("配置文件", test_config()))
    
    # 测试3: 依赖
    results.append(("依赖库", test_dependencies()))
    
    # 测试4: 简单流程
    results.append(("简单流程", test_simple_pipeline()))
    
    # 总结
    print("\n" + "="*60)
    print("测试总结")
    print("="*60)
    
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{name}: {status}")
    
    all_passed = all(result for _, result in results)
    
    if all_passed:
        print("\n🎉 所有测试通过！模块可以正常使用。")
        print("\n下一步：运行批量处理脚本")
        print("  python scripts/run_copper_mask_batch.py --batch_id 1")
    else:
        print("\n⚠️  部分测试失败，请检查上述错误信息。")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

