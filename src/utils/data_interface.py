"""
标准化数据接口 - 为 Phase 2 真实传感器接入预留
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import Tuple, Optional
import cv2


class SensorReader(ABC):
    """传感器读取抽象基类"""

    @abstractmethod
    def read_pressure_map(self) -> np.ndarray:
        """读取压力分布矩阵 (128x128)"""
        pass

    @abstractmethod
    def read_camera_image(self) -> np.ndarray:
        """读取相机图像 (640x640 BGR)"""
        pass


class SimSensorReader(SensorReader):
    """
    Phase 1 仿真传感器读取器
    使用已生成的数据文件模拟真实传感器
    """

    def __init__(self, pressure_data_dir: Optional[str] = None, camera_image_dir: Optional[str] = None):
        self.pressure_data_dir = pressure_data_dir
        self.camera_image_dir = camera_image_dir
        self._pressure_counter = 0
        self._image_counter = 0

    def read_pressure_map(self) -> np.ndarray:
        """从仿真数据中读取压力云图"""
        # 如果没有指定目录，生成随机模拟数据
        if self.pressure_data_dir is None:
            return self._generate_mock_pressure()

        import os
        files = [f for f in os.listdir(self.pressure_data_dir) if f.endswith('_matrix.npy')]
        if not files:
            return self._generate_mock_pressure()

        idx = self._pressure_counter % len(files)
        self._pressure_counter += 1
        return np.load(os.path.join(self.pressure_data_dir, files[idx]))

    def read_camera_image(self) -> np.ndarray:
        """从仿真数据中读取图像"""
        if self.camera_image_dir is None:
            return self._generate_mock_image()

        import os
        files = [f for f in os.listdir(self.camera_image_dir)
                 if f.endswith(('.jpg', '.png'))]
        if not files:
            return self._generate_mock_image()

        idx = self._image_counter % len(files)
        self._image_counter += 1
        return cv2.imread(os.path.join(self.camera_image_dir, files[idx]))

    def _generate_mock_pressure(self) -> np.ndarray:
        """生成模拟压力云图"""
        # 简单的模拟图案：中心区域压力高
        x = np.linspace(-2, 2, 128)
        y = np.linspace(-2, 2, 128)
        X, Y = np.meshgrid(x, y)
        pressure = np.exp(-(X ** 2 + Y ** 2)) * 1.5 + np.random.randn(128, 128) * 0.05
        return np.maximum(pressure, 0).astype(np.float32)

    def _generate_mock_image(self) -> np.ndarray:
        """生成模拟印刷图像"""
        img = np.ones((640, 640, 3), dtype=np.uint8) * 255
        cv2.rectangle(img, (100, 100), (540, 540), (0, 0, 0), 2)
        cv2.line(img, (200, 200), (200, 500), (0, 0, 0), 2)
        return img


class RealSensorReader(SensorReader):
    """
    Phase 2 真实传感器读取器（预留接口）
    实际使用时替换为真实硬件驱动
    """

    def __init__(self, pressure_sensor_port: str, camera_id: int = 0):
        self.pressure_sensor_port = pressure_sensor_port
        self.camera_id = camera_id
        # 实际实现时需要初始化硬件
        # self.pressure_sensor = ThinFilmSensor(pressure_sensor_port)
        # self.camera = cv2.VideoCapture(camera_id)

    def read_pressure_map(self) -> np.ndarray:
        # TODO: 实现真实传感器读取
        raise NotImplementedError("Phase 2 实现")

    def read_camera_image(self) -> np.ndarray:
        # TODO: 实现真实相机读取
        raise NotImplementedError("Phase 2 实现")