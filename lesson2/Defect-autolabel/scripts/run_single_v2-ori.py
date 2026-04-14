"""
TODO: 用 Cursor 重写这个脚本

这是一个 PCB 缺陷自动标注的单批次处理脚本。
请根据项目中已有的模块，重新实现完整的处理流水线。

要求：
1. 使用 argparse 接收命令行参数: --config, --batch_id, --data_root, --output_root
2. 加载 YAML 配置文件
3. 实现完整的 6 步流水线:
   - 加载数据 (使用 pcb_data.BatchLoader 和 PCBDataset)
   - 预处理和对齐 (使用 preprocess.ImagePreprocessor)
   - 学习正常模式 (使用 models.NormalModel)
   - 缺陷检测 (使用 mining.DefectDetector)
   - 生成伪标签 (使用 mining.PseudoLabelGenerator)
   - 可视化 (使用 viz.Visualizer)
4. 保存参考图像和黄金模板
5. 输出处理统计信息

可用模块:
- pcb_data: BatchLoader, PCBDataset
- preprocess: ImagePreprocessor
- models: NormalModel (有 fit/predict/get_template 方法)
- mining: DefectDetector (有 detect 方法), PseudoLabelGenerator (有 generate 方法)
- viz: Visualizer (有 visualize_batch/save_comparison_grids 方法)

测试命令:
  python scripts/run_single_v2.py --batch_id 1 --data_root ../data
"""
