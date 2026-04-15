"""
DsPCBSD+ 数据集加载器
支持 YOLO 和 COCO 格式，提供 PyTorch Dataset 接口
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Union
import json
import torch
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CLASS_NAMES = ['SH', 'SP', 'SC', 'OP', 'MB', 'HB', 'CS', 'CFO', 'BMFO']


class DsPCBSDDataset(Dataset):
    """
    DsPCBSD+ 数据集类，支持 YOLO 标注格式
    """

    def __init__(self,
                 root_dir: str,
                 split: str = 'train',
                 format: str = 'YOLO',
                 image_size: Tuple[int, int] = (640, 640),
                 transforms: Optional[A.Compose] = None,
                 augment: bool = False):
        """
        Args:
            root_dir: DsPCBSD+ 根目录
            split: 'train' 或 'val'
            format: 'YOLO' 或 'COCO'
            image_size: 输出图像尺寸
            transforms: 自定义 albumentations 变换
            augment: 是否使用数据增强
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.format = format
        self.image_size = image_size
        self.class_names = CLASS_NAMES

        if format.upper() == 'YOLO':
            self.images_dir = self.root_dir / 'Data_YOLO' / 'images' / split
            self.labels_dir = self.root_dir / 'Data_YOLO' / 'labels' / split
        elif format.upper() == 'COCO':
            self.images_dir = self.root_dir / 'Data_COCO' / f'{split}2017'
            self.annotations_file = self.root_dir / 'Data_COCO' / 'annotations' / f'instances_{split}2017.json'
            self._load_coco_annotations()
        else:
            raise ValueError(f"不支持的格式: {format}")

        # 获取所有图像文件
        self.image_paths = sorted(list(self.images_dir.glob('*.jpg')) +
                                  list(self.images_dir.glob('*.png')))

        if len(self.image_paths) == 0:
            logger.warning(f"未找到图像文件: {self.images_dir}")

        # 默认数据增强
        if transforms is None:
            if augment:
                self.transforms = A.Compose([
                    A.RandomResizedCrop(height=image_size[1], width=image_size[0], scale=(0.8, 1.0)),
                    A.HorizontalFlip(p=0.5),
                    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2()
                ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
            else:
                self.transforms = A.Compose([
                    A.Resize(height=image_size[1], width=image_size[0]),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ToTensorV2()
                ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
        else:
            self.transforms = transforms

    def _load_coco_annotations(self):
        """加载 COCO 格式标注"""
        with open(self.annotations_file, 'r') as f:
            self.coco_data = json.load(f)

        # 构建 image_id -> 标注列表的映射
        self.image_id_to_anns = {}
        for ann in self.coco_data['annotations']:
            img_id = ann['image_id']
            if img_id not in self.image_id_to_anns:
                self.image_id_to_anns[img_id] = []
            self.image_id_to_anns[img_id].append(ann)

        # 构建 image_id -> 文件名的映射
        self.image_id_to_info = {img['id']: img for img in self.coco_data['images']}

    def _load_yolo_labels(self, label_path: Path, img_shape: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
        """
        加载 YOLO 格式标注

        Returns:
            bboxes: (N, 4) 归一化坐标 [x_center, y_center, width, height]
            class_ids: (N,)
        """
        if not label_path.exists():
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.int64)

        bboxes = []
        class_ids = []

        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])

                    bboxes.append([x_center, y_center, width, height])
                    class_ids.append(class_id)

        return np.array(bboxes, dtype=np.float32), np.array(class_ids, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        img_path = self.image_paths[idx]

        # 加载图像
        image = cv2.imread(str(img_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]

        # 加载标注
        if self.format.upper() == 'YOLO':
            label_path = self.labels_dir / f"{img_path.stem}.txt"
            bboxes, class_ids = self._load_yolo_labels(label_path, (h, w))
        else:  # COCO
            # 根据文件名查找 image_id（简化处理）
            img_id = None
            for iid, info in self.image_id_to_info.items():
                if info['file_name'] == img_path.name:
                    img_id = iid
                    break

            if img_id is not None and img_id in self.image_id_to_anns:
                anns = self.image_id_to_anns[img_id]
                bboxes = []
                class_ids = []
                for ann in anns:
                    # COCO bbox: [x, y, width, height] 绝对坐标
                    x, y, bw, bh = ann['bbox']
                    # 转换为 YOLO 归一化格式
                    x_center = (x + bw / 2) / w
                    y_center = (y + bh / 2) / h
                    width = bw / w
                    height = bh / h
                    bboxes.append([x_center, y_center, width, height])
                    class_ids.append(ann['category_id'] - 1)  # COCO 类别 ID 从 1 开始
                bboxes = np.array(bboxes, dtype=np.float32)
                class_ids = np.array(class_ids, dtype=np.int64)
            else:
                bboxes = np.zeros((0, 4), dtype=np.float32)
                class_ids = np.zeros((0,), dtype=np.int64)

        # 应用数据增强
        if self.transforms:
            transformed = self.transforms(
                image=image,
                bboxes=bboxes.tolist() if len(bboxes) > 0 else [],
                class_labels=class_ids.tolist() if len(class_ids) > 0 else []
            )
            image_tensor = transformed['image']
            bboxes = torch.tensor(transformed['bboxes'], dtype=torch.float32) if len(
                transformed['bboxes']) > 0 else torch.zeros((0, 4))
            class_ids = torch.tensor(transformed['class_labels'], dtype=torch.long) if len(
                transformed['class_labels']) > 0 else torch.zeros((0,), dtype=torch.long)
        else:
            # 手动转换
            image = cv2.resize(image, self.image_size)
            image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            bboxes = torch.tensor(bboxes, dtype=torch.float32)
            class_ids = torch.tensor(class_ids, dtype=torch.long)

        return {
            'image': image_tensor,
            'bboxes': bboxes,
            'class_ids': class_ids,
            'image_path': str(img_path),
            'orig_size': (h, w)
        }


def create_dataloaders(root_dir: str,
                       batch_size: int = 16,
                       image_size: Tuple[int, int] = (640, 640),
                       format: str = 'YOLO',
                       num_workers: int = 4):
    """创建训练和验证 DataLoader"""
    from torch.utils.data import DataLoader

    train_dataset = DsPCBSDDataset(
        root_dir=root_dir,
        split='train',
        format=format,
        image_size=image_size,
        augment=True
    )

    val_dataset = DsPCBSDDataset(
        root_dir=root_dir,
        split='val',
        format=format,
        image_size=image_size,
        augment=False
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )

    return train_loader, val_loader


def collate_fn(batch):
    """自定义批次整理函数"""
    images = torch.stack([item['image'] for item in batch])

    # 由于每张图的检测框数量不同，保持为列表
    bboxes_list = [item['bboxes'] for item in batch]
    class_ids_list = [item['class_ids'] for item in batch]

    return {
        'images': images,
        'bboxes': bboxes_list,
        'class_ids': class_ids_list,
        'image_paths': [item['image_path'] for item in batch],
        'orig_sizes': [item['orig_size'] for item in batch]
    }


# 测试代码
if __name__ == "__main__":
    dataset = DsPCBSDDataset(
        root_dir=r'G:\r2r-system\DsPCBSD+',
        split='train',
        format='YOLO',
        augment=False
    )

    print(f"数据集大小: {len(dataset)}")

    sample = dataset[0]
    print(f"图像张量形状: {sample['image'].shape}")
    print(f"标注框数量: {len(sample['bboxes'])}")
    print(f"类别 IDs: {sample['class_ids']}")