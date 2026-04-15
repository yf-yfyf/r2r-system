from ultralytics import YOLO

# 使用本地已有的 yolov8s.pt（稍大但更快收敛）
model = YOLO('yolov8s.pt')  # 或者 'yolo26n.pt'

model.train(
    data='ds_pcbsd.yaml',
    epochs=5,
    imgsz=320,
    batch=8,
    device=0,
    workers=0
)