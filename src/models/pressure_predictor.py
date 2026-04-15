"""
压力预测模型 - 轻量级 CNN
输入: 128x128 压力云图
输出: 目标压力值 (MPa)
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Optional


class PressurePredictor(nn.Module):
    """轻量级 CNN 压力预测器"""

    def __init__(self,
                 input_channels: int = 1,
                 num_materials: int = 3,
                 material_embed_dim: int = 8,
                 hidden_dim: int = 64):
        super().__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1)
        )

        self.material_embedding = nn.Embedding(num_materials, material_embed_dim)

        self.regressor = nn.Sequential(
            nn.Linear(128 + material_embed_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1)
        )

    def forward(self, x: torch.Tensor, material_id: Optional[torch.Tensor] = None) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)

        features = self.conv_layers(x)
        features = features.flatten(1)

        if material_id is not None:
            material_feat = self.material_embedding(material_id)
            features = torch.cat([features, material_feat], dim=1)
        else:
            material_feat = torch.zeros(x.size(0), self.material_embedding.embedding_dim, device=x.device)
            features = torch.cat([features, material_feat], dim=1)

        return self.regressor(features)

    def predict(self, pressure_map: np.ndarray, material: str = 'PET', device: str = 'cpu') -> float:
        self.eval()
        material_map = {'PET': 0, 'PI': 1, 'PAPER': 2}
        material_id = material_map.get(material, 0)

        x = torch.FloatTensor(pressure_map).unsqueeze(0).unsqueeze(0)
        material_tensor = torch.LongTensor([material_id])

        x = x.to(device)
        material_tensor = material_tensor.to(device)

        with torch.no_grad():
            pred = self.forward(x, material_tensor)

        return pred.cpu().item()