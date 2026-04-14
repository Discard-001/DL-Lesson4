"""
CIFAR-10 数据加载与增强

演示 torchvision 数据集、transforms 管线和 DataLoader 的使用。
"""

import os
from typing import Tuple

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# CIFAR-10 各通道的均值和标准差（预先计算）
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

CIFAR10_CLASSES = (
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck',
)


def get_transforms(train: bool = True) -> transforms.Compose:
    """
    获取数据增强与预处理管线。

    训练集：随机裁剪 + 水平翻转 + 标准化
    测试集：仅标准化
    """
    if train:
        return transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ])


def get_dataloaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    num_workers: int = 2,
) -> Tuple[DataLoader, DataLoader]:
    """
    创建训练和测试 DataLoader。

    Args:
        data_dir: 数据集存储路径
        batch_size: 批大小
        num_workers: 数据加载线程数

    Returns:
        (train_loader, test_loader)
    """
    os.makedirs(data_dir, exist_ok=True)

    train_dataset = datasets.CIFAR10(
        root=data_dir, train=True, download=True,
        transform=get_transforms(train=True),
    )
    test_dataset = datasets.CIFAR10(
        root=data_dir, train=False, download=True,
        transform=get_transforms(train=False),
    )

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


def inverse_normalize(tensor: torch.Tensor) -> torch.Tensor:
    """将标准化后的图像还原到 [0, 1] 范围，用于可视化。"""
    mean = torch.tensor(CIFAR10_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR10_STD).view(3, 1, 1)
    return (tensor * std + mean).clamp(0, 1)


if __name__ == "__main__":
    train_loader, test_loader = get_dataloaders()
    print(f"Training batches: {len(train_loader)}")
    print(f"Test batches:     {len(test_loader)}")

    images, labels = next(iter(train_loader))
    print(f"Batch shape: {images.shape}")
    print(f"Label examples: {[CIFAR10_CLASSES[l] for l in labels[:5]]}")
