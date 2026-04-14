"""
CIFAR-10 模型评估与可视化

功能：
- 加载训练好的模型并计算测试准确率
- 生成混淆矩阵
- 可视化预测结果（正确 & 错误样本）
- 逐类别准确率统计
"""

import argparse
import os

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from model import CIFAR10Model, SimpleCNN
from dataset import get_dataloaders, inverse_normalize, CIFAR10_CLASSES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CIFAR-10 model")
    parser.add_argument("--model", choices=["simple", "resnet"],
                        default="resnet")
    parser.add_argument("--checkpoint", default="./checkpoints/best_model.pth")
    parser.add_argument("--data-dir", default="./data")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output-dir", default="./results")
    return parser.parse_args()


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def get_predictions(model: nn.Module, loader, device: torch.device):
    """获取模型在整个数据集上的预测结果。"""
    model.eval()
    all_preds = []
    all_labels = []
    all_images = []

    for images, labels in loader:
        images = images.to(device)
        outputs = model(images)
        _, preds = outputs.max(1)

        all_preds.append(preds.cpu())
        all_labels.append(labels)
        all_images.append(images.cpu())

    return (
        torch.cat(all_preds),
        torch.cat(all_labels),
        torch.cat(all_images),
    )


def plot_confusion_matrix(
    labels: np.ndarray,
    preds: np.ndarray,
    save_path: str,
):
    """绘制并保存混淆矩阵。"""
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(cm, display_labels=CIFAR10_CLASSES)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=45)
    ax.set_title("CIFAR-10 Confusion Matrix", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Confusion matrix saved to {save_path}")


def plot_predictions(
    images: torch.Tensor,
    labels: torch.Tensor,
    preds: torch.Tensor,
    save_path: str,
    num_samples: int = 16,
    title: str = "Predictions",
):
    """绘制预测结果网格图。"""
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    fig.suptitle(title, fontsize=16)

    for i, ax in enumerate(axes.flat):
        if i >= num_samples or i >= len(images):
            ax.axis("off")
            continue

        img = inverse_normalize(images[i])
        img = img.permute(1, 2, 0).numpy()
        ax.imshow(img)

        true_label = CIFAR10_CLASSES[labels[i]]
        pred_label = CIFAR10_CLASSES[preds[i]]
        color = "green" if labels[i] == preds[i] else "red"
        ax.set_title(f"T: {true_label}\nP: {pred_label}",
                     color=color, fontsize=9)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Prediction plot saved to {save_path}")


def print_class_accuracy(labels: np.ndarray, preds: np.ndarray):
    """打印每个类别的准确率。"""
    print("\n" + "=" * 40)
    print("Per-class Accuracy:")
    print("=" * 40)
    for i, cls_name in enumerate(CIFAR10_CLASSES):
        mask = labels == i
        if mask.sum() == 0:
            continue
        acc = (preds[mask] == i).sum() / mask.sum() * 100
        print(f"  {cls_name:>12s}: {acc:.1f}%")

    overall_acc = (preds == labels).sum() / len(labels) * 100
    print("-" * 40)
    print(f"  {'Overall':>12s}: {overall_acc:.1f}%")


def main():
    args = parse_args()
    device = get_device()
    os.makedirs(args.output_dir, exist_ok=True)

    # 加载模型
    if args.model == "simple":
        model = SimpleCNN()
    else:
        model = CIFAR10Model()

    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded checkpoint: {args.checkpoint} "
              f"(epoch {ckpt['epoch']}, best acc {ckpt['best_acc']:.2f}%)")
    else:
        print(f"Warning: No checkpoint found at {args.checkpoint}, "
              "using random weights.")

    model = model.to(device)

    # 获取测试数据
    _, test_loader = get_dataloaders(
        data_dir=args.data_dir, batch_size=args.batch_size
    )

    # 获取预测结果
    preds, labels, images = get_predictions(model, test_loader, device)
    preds_np = preds.numpy()
    labels_np = labels.numpy()

    # 打印逐类别准确率
    print_class_accuracy(labels_np, preds_np)

    # 混淆矩阵
    plot_confusion_matrix(
        labels_np, preds_np,
        os.path.join(args.output_dir, "confusion_matrix.png"),
    )

    # 正确预测样本
    correct_mask = preds == labels
    correct_idx = correct_mask.nonzero(as_tuple=True)[0][:16]
    plot_predictions(
        images[correct_idx], labels[correct_idx], preds[correct_idx],
        os.path.join(args.output_dir, "correct_predictions.png"),
        title="Correct Predictions",
    )

    # 错误预测样本
    wrong_mask = ~correct_mask
    wrong_idx = wrong_mask.nonzero(as_tuple=True)[0][:16]
    if len(wrong_idx) > 0:
        plot_predictions(
            images[wrong_idx], labels[wrong_idx], preds[wrong_idx],
            os.path.join(args.output_dir, "wrong_predictions.png"),
            title="Wrong Predictions",
        )


if __name__ == "__main__":
    main()
