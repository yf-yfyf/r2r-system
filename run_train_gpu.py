"""
使用 GPU 训练 YOLOv8 缺陷检测模型（自动检测设备）
针对 Windows 多进程问题已做适配
"""

import torch
from ultralytics import YOLO


def main():
    # 自动选择最佳设备
    device = 0 if torch.cuda.is_available() else 'cpu'
    device_name = 'GPU' if device == 0 else 'CPU'
    print(f"✅ 使用设备: {device_name}")

    # 加载预训练模型
    model = YOLO('yolov8s.pt')

    # 开始训练
    model.train(
        data='ds_pcbsd.yaml',       # 数据集配置文件
        epochs=100,                 # 训练轮数
        imgsz=640,                  # 输入图像尺寸
        batch=4 if device == 0 else 2,  # GPU 用 4，CPU 用 2
        device=device,              # 设备
        project='runs/detect',      # 保存目录
        name='DsPCBSD_train',       # 实验名称
        exist_ok=True,              # 覆盖同名目录
        workers=0,                  # Windows 下建议设为 0（禁用多进程），避免 spawn 错误
        verbose=True,               # 显示详细日志
        plots=True,                 # 生成结果曲线图
        save=True,                  # 保存模型权重
        save_period=10,             # 每 10 轮保存一次
        patience=20,                # 早停轮数（若 20 轮无提升则停止）
        amp=True if device == 0 else False,  # GPU 启用混合精度加速
        lr0=0.01,                   # 初始学习率
        lrf=0.01,                   # 最终学习率因子
        momentum=0.937,             # 动量
        weight_decay=0.0005,        # 权重衰减
        warmup_epochs=3,            # 预热轮数
        warmup_momentum=0.8,        # 预热动量
        box=7.5,                    # 边界框损失权重
        cls=0.5,                    # 分类损失权重
        dfl=1.5,                    # 分布焦点损失权重
        hsv_h=0.015,                # HSV 色调增强
        hsv_s=0.7,                  # HSV 饱和度增强
        hsv_v=0.4,                  # HSV 明度增强
        degrees=0.0,                # 旋转角度（PCB 图像方向固定，禁用）
        translate=0.1,              # 平移增强
        scale=0.5,                  # 缩放增强
        shear=0.0,                  # 剪切增强
        perspective=0.0,            # 透视增强
        flipud=0.0,                 # 上下翻转（PCB 有方向性，禁用）
        fliplr=0.5,                 # 左右翻转
        mosaic=1.0,                 # 马赛克增强
        mixup=0.0,                  # MixUp 增强（检测任务通常关闭）
        copy_paste=0.0,             # 复制粘贴增强
    )

    print("\n✅ 训练完成！最佳模型保存在 runs/detect/DsPCBSD_train/weights/best.pt")


if __name__ == '__main__':
    main()