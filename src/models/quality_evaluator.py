"""
功能质量评估模型 - 基于 ResNet18
"""

import torch
import torch.nn as nn
import torchvision.models as models
import numpy as np
import cv2


class QualityEvaluator(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        backbone = models.resnet18(weights='IMAGENET1K_V1' if pretrained else None)
        self.features = nn.Sequential(*list(backbone.children())[:-1])
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        features = self.features(x)
        score = self.regressor(features)
        return score * 100.0

    def predict(self, image: np.ndarray, device: str = 'cpu') -> float:
        self.eval()
        img = cv2.resize(image, (224, 224))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
        img = img.to(device)
        with torch.no_grad():
            score = self.forward(img)
        return score.cpu().item()