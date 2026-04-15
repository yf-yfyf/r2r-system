"""
基于 DsPCBSD+ 数据集训练 YOLOv8 缺陷检测模型
"""

import argparse
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.models.defect_detector import DefectDetector, generate_data_yaml


def main():
    parser = argparse.ArgumentParser(description='训练 DsPCBSD+ 缺陷检测模型')
    parser.add_argument('--data_root', type=str, default=r'G:\r2r-system\DsPCBSD+',
                        help='DsPCBSD+ 数据集根目录')
    parser.add_argument('--model_size', type=str, default='s', choices=['n', 's', 'm', 'l', 'x'],
                        help='YOLOv8 模型大小')
    parser.add_argument('--epochs', type=int, default=100,
                        help='训练轮数')
    parser.add_argument('--batch', type=int, default=16,
                        help='批次大小')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='输入图像尺寸')
    parser.add_argument('--lr', type=float, default=0.01,
                        help='初始学习率')
    parser.add_argument('--device', type=str, default='auto',
                        help='计算设备')
    parser.add_argument('--project', type=str, default='runs/detect',
                        help='项目保存目录')
    parser.add_argument('--name', type=str, default='DsPCBSD_train',
                        help='实验名称')

    args = parser.parse_args()

    # 生成数据集配置文件
    yaml_path = generate_data_yaml(args.data_root, 'ds_pcbsd_temp.yaml')

    # 初始化检测器
    detector = DefectDetector(model_size=args.model_size, device=args.device)

    # 开始训练
    print(f"开始训练 YOLOv8{args.model_size} 模型...")
    print(f"数据集: {args.data_root}")
    print(f"训练轮数: {args.epochs}, 批次大小: {args.batch}")

    results = detector.train(
        data_yaml=yaml_path,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        lr0=args.lr,
        project=args.project,
        name=args.name,
        # 额外推荐参数
        patience=20,  # 早停轮数
        save_period=10,  # 每 10 轮保存一次
        plots=True,  # 生成训练曲线图
        exist_ok=True  # 覆盖已有实验
    )

    print("训练完成！")

    # 在验证集上评估
    metrics = detector.evaluate(yaml_path)
    print("\n验证集评估结果:")
    print(f"  mAP@0.5:   {metrics['mAP50']:.4f}")
    print(f"  mAP@0.5:0.95: {metrics['mAP50-95']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")

    # 导出 ONNX
    detector.export_onnx(f"{args.name}_best.onnx", imgsz=args.imgsz)


if __name__ == "__main__":
    main()