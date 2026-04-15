"""
压力云图仿真生成器 - 精简版（用于 API 演示）
"""

import numpy as np
from scipy.ndimage import gaussian_filter
import cv2


class PressureSimulator:
    """简化的压力仿真器，用于 Phase 1 演示"""

    def __init__(self, base_pressure: float = 1.2):
        self.base_pressure = base_pressure
        self.material_db = {
            'PET': {'E': 2.8e3, 'nu': 0.37, 'thickness': 0.1},
            'PI': {'E': 3.2e3, 'nu': 0.34, 'thickness': 0.05},
            'PAPER': {'E': 1.5e3, 'nu': 0.25, 'thickness': 0.15}
        }

    def load_pattern(self, pattern_path: str, target_size=(128, 128)):
        img = cv2.imread(pattern_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"无法读取图案: {pattern_path}")
        _, binary = cv2.threshold(img, 127, 1, cv2.THRESH_BINARY)
        binary = cv2.resize(binary, target_size, interpolation=cv2.INTER_NEAREST)
        return binary.astype(np.float32)

    def compute_pressure_field(self, pattern: np.ndarray, material: str = 'PET',
                               noise_level: float = 0.03, random_seed=None):
        if random_seed:
            np.random.seed(random_seed)

        h, w = pattern.shape
        # 基础压力分布
        pressure = pattern.astype(np.float32) * self.base_pressure

        # 材料影响简化
        stiffness_factor = self.material_db[material]['E'] / self.material_db['PET']['E']
        pressure = pressure * (1 + 0.1 * (stiffness_factor - 1))

        # 高斯平滑模拟压力扩散
        pressure = gaussian_filter(pressure, sigma=1.0)

        # 添加噪声
        noise = np.random.normal(0, noise_level * self.base_pressure, (h, w))
        pressure += noise

        return np.maximum(pressure, 0)