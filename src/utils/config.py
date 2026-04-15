"""
全局配置文件
"""

import os
from pathlib import Path
from typing import Optional

# ==================== 路径配置 ====================
# 项目根目录（src/utils/config.py -> src -> 项目根目录）
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

# 数据集根目录
DATASET_ROOT = PROJECT_ROOT / "DsPCBSD+"

# 模型保存目录
MODEL_DIR = PROJECT_ROOT / "models_checkpoints"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# 具体模型文件路径
PRESSURE_MODEL_PATH = MODEL_DIR / "pressure_predictor.pth"
DEFECT_MODEL_PATH = Path(r'G:\r2r-system\runs\detect\train\weights\best.pt')
QUALITY_MODEL_PATH = MODEL_DIR / "quality_evaluator.pth"

# ==================== 服务配置 ====================
API_HOST = "127.0.0.1"
API_PORT = 8000

# ==================== 设备配置 ====================
# 自动检测 CUDA 可用性
DEVICE = "cuda" if os.system("nvidia-smi >nul 2>&1") == 0 else "cpu"

# ==================== 业务配置 ====================
# 材料类型映射（用于模型嵌入）
MATERIAL_MAP = {
    "PET": 0,
    "PI": 1,
    "PAPER": 2
}

# 缺陷类别名称（与 DsPCBSD+ 数据集一致）
DEFECT_CLASS_NAMES = [
    "SH",   # Short
    "SP",   # Spur
    "SC",   # Spurious copper
    "OP",   # Open
    "MB",   # Mouse bite
    "HB",   # Hole breakout
    "CS",   # Conductor scratch
    "CFO",  # Conductor foreign object
    "BMFO"  # Base material foreign object
]

# ==================== 兼容性封装 ====================
# 为了与 main.py 中的 import 方式兼容，提供一个 Config 类实例
class Config:
    def __init__(self):
        self.PROJECT_ROOT = PROJECT_ROOT
        self.DATASET_ROOT = DATASET_ROOT
        self.MODEL_DIR = MODEL_DIR
        self.PRESSURE_MODEL_PATH = PRESSURE_MODEL_PATH
        self.DEFECT_MODEL_PATH = DEFECT_MODEL_PATH
        self.QUALITY_MODEL_PATH = QUALITY_MODEL_PATH
        self.API_HOST = API_HOST
        self.API_PORT = API_PORT
        self.DEVICE = DEVICE
        self.MATERIAL_MAP = MATERIAL_MAP
        self.DEFECT_CLASS_NAMES = DEFECT_CLASS_NAMES

# 导出单例
config = Config()

# 打印关键路径（便于启动时确认）
if __name__ == "__main__":
    print(f"项目根目录: {PROJECT_ROOT}")
    print(f"数据集路径: {DATASET_ROOT}")
    print(f"模型目录: {MODEL_DIR}")
    print(f"运行设备: {DEVICE}")