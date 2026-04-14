"""
MVTec 风格异常检测数据加载器

支持两种模式：
1. 使用本地图片文件夹（MVTec AD 格式）
2. 使用合成数据（无需下载数据集，用于教学演示）

MVTec AD 数据集目录结构：
  category/
    train/
      good/          # 正常样本
    test/
      good/          # 正常测试样本
      defect_type/   # 异常样本
"""

import os
from typing import Optional, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np


class MVTecDataset(Dataset):
    """MVTec 风格异常检测数据集。"""

    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        img_size: int = 256,
        transform: Optional[transforms.Compose] = None,
    ):
        self.root_dir = root_dir
        self.split = split
        self.img_size = img_size
        self.transform = transform or self._default_transform()

        self.image_paths = []
        self.labels = []  # 0 = normal, 1 = anomaly
        self._load_file_list()

    def _default_transform(self) -> transforms.Compose:
        if self.split == "train":
            return transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(5),
                transforms.ColorJitter(brightness=0.1, contrast=0.1),
                transforms.ToTensor(),
            ])
        else:
            return transforms.Compose([
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
            ])

    def _load_file_list(self):
        split_dir = os.path.join(self.root_dir, self.split)
        if not os.path.exists(split_dir):
            print(f"Warning: {split_dir} not found. "
                  "Use SyntheticAnomalyDataset for demo.")
            return

        for defect_type in sorted(os.listdir(split_dir)):
            type_dir = os.path.join(split_dir, defect_type)
            if not os.path.isdir(type_dir):
                continue

            is_normal = defect_type == "good"
            for fname in sorted(os.listdir(type_dir)):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                    self.image_paths.append(os.path.join(type_dir, fname))
                    self.labels.append(0 if is_normal else 1)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        img = Image.open(self.image_paths[idx]).convert("RGB")
        img = self.transform(img)
        label = self.labels[idx]
        return img, label


class SyntheticAnomalyDataset(Dataset):
    """
    合成异常检测数据集（无需真实数据，用于教学演示）。

    生成带有简单纹理的正常图片和带有人工缺陷的异常图片。
    """

    def __init__(
        self,
        num_samples: int = 500,
        img_size: int = 256,
        split: str = "train",
        anomaly_ratio: float = 0.0,
        seed: int = 42,
    ):
        """
        Args:
            num_samples: 样本数
            img_size: 图像尺寸
            split: "train"（仅正常样本）或 "test"（含异常样本）
            anomaly_ratio: 测试集中异常样本比例
            seed: 随机种子
        """
        self.num_samples = num_samples
        self.img_size = img_size
        self.split = split
        self.anomaly_ratio = anomaly_ratio if split == "test" else 0.0
        self.rng = np.random.RandomState(seed)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        is_anomaly = (self.rng.random() < self.anomaly_ratio)

        img = self._generate_normal_texture()

        if is_anomaly:
            img = self._add_defect(img)

        img_tensor = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        label = 1 if is_anomaly else 0
        return img_tensor, label

    def _generate_normal_texture(self) -> np.ndarray:
        """生成棋盘格 + 噪声作为正常纹理。"""
        img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        block = 32
        for i in range(0, self.img_size, block):
            for j in range(0, self.img_size, block):
                if (i // block + j // block) % 2 == 0:
                    img[i:i + block, j:j + block] = [200, 200, 200]
                else:
                    img[i:i + block, j:j + block] = [160, 160, 160]

        noise = self.rng.randint(0, 15, img.shape, dtype=np.uint8)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return img

    def _add_defect(self, img: np.ndarray) -> np.ndarray:
        """在图像上添加人工缺陷（随机矩形区域）。"""
        h, w = img.shape[:2]
        cx = self.rng.randint(40, w - 40)
        cy = self.rng.randint(40, h - 40)
        rw = self.rng.randint(20, 60)
        rh = self.rng.randint(20, 60)

        x1 = max(0, cx - rw // 2)
        y1 = max(0, cy - rh // 2)
        x2 = min(w, cx + rw // 2)
        y2 = min(h, cy + rh // 2)

        defect_type = self.rng.choice(["scratch", "stain", "hole"])
        if defect_type == "scratch":
            img[y1:y2, x1:x1 + 3] = [50, 50, 50]
        elif defect_type == "stain":
            img[y1:y2, x1:x2] = np.clip(
                img[y1:y2, x1:x2].astype(np.int16) - 80, 0, 255
            ).astype(np.uint8)
        else:  # hole
            img[y1:y2, x1:x2] = [30, 30, 30]

        return img


def get_dataloaders(
    data_dir: Optional[str] = None,
    img_size: int = 256,
    batch_size: int = 16,
    num_workers: int = 2,
    use_synthetic: bool = True,
) -> Tuple[DataLoader, DataLoader]:
    """
    创建训练和测试 DataLoader。

    Args:
        data_dir: MVTec 数据集路径（use_synthetic=False 时需要）
        img_size: 图像尺寸
        batch_size: 批大小
        num_workers: 数据加载线程数
        use_synthetic: 是否使用合成数据集

    Returns:
        (train_loader, test_loader)
    """
    if use_synthetic:
        train_dataset = SyntheticAnomalyDataset(
            num_samples=500, img_size=img_size,
            split="train", seed=42,
        )
        test_dataset = SyntheticAnomalyDataset(
            num_samples=100, img_size=img_size,
            split="test", anomaly_ratio=0.3, seed=123,
        )
    else:
        assert data_dir is not None, "data_dir required for real dataset"
        train_dataset = MVTecDataset(data_dir, split="train", img_size=img_size)
        test_dataset = MVTecDataset(data_dir, split="test", img_size=img_size)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    return train_loader, test_loader


if __name__ == "__main__":
    train_loader, test_loader = get_dataloaders(use_synthetic=True)
    print(f"Training batches: {len(train_loader)}")
    print(f"Test batches:     {len(test_loader)}")

    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}")
    print(f"Labels: {labels.tolist()}")
    print(f"Value range: [{images.min():.3f}, {images.max():.3f}]")
