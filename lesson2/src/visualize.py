"""
异常检测结果可视化

功能：
- 加载训练好的模型
- 在测试集上进行推理
- 可视化原图、重建图、异常热力图
- 计算并展示异常检测性能（ROC 曲线、AUROC）
"""

import argparse
import os

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

from model import AnomalyAutoEncoder, SimpleAutoEncoder
from dataset import get_dataloaders


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Visualize anomaly detection results"
    )
    parser.add_argument("--model", choices=["full", "simple"], default="full")
    parser.add_argument("--checkpoint",
                        default="./checkpoints/best_autoencoder.pth")
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default="./results")
    parser.add_argument("--batch-size", type=int, default=16)
    return parser.parse_args()


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def collect_results(model: nn.Module, loader, device: torch.device):
    """收集所有测试样本的原图、重建图、异常分数和标签。"""
    model.eval()
    all_images = []
    all_recons = []
    all_scores = []
    all_labels = []

    for images, labels in loader:
        images = images.to(device)
        recon = model(images)

        error = (images - recon).pow(2).mean(dim=1)
        score = error.mean(dim=(1, 2))

        all_images.append(images.cpu())
        all_recons.append(recon.cpu())
        all_scores.append(score.cpu())
        all_labels.append(labels)

    return (
        torch.cat(all_images),
        torch.cat(all_recons),
        torch.cat(all_scores),
        torch.cat(all_labels),
    )


def plot_reconstruction_grid(
    images: torch.Tensor,
    recons: torch.Tensor,
    labels: torch.Tensor,
    save_path: str,
    num_samples: int = 8,
):
    """绘制原图 vs 重建图 vs 误差图的网格。"""
    fig, axes = plt.subplots(3, num_samples, figsize=(2.5 * num_samples, 8))

    for i in range(min(num_samples, len(images))):
        img = images[i].permute(1, 2, 0).numpy().clip(0, 1)
        rec = recons[i].permute(1, 2, 0).numpy().clip(0, 1)
        err = (images[i] - recons[i]).pow(2).mean(dim=0).numpy()

        axes[0, i].imshow(img)
        axes[0, i].set_title(
            f"{'Anomaly' if labels[i] == 1 else 'Normal'}",
            fontsize=9,
            color="red" if labels[i] == 1 else "green",
        )
        axes[0, i].axis("off")

        axes[1, i].imshow(rec)
        axes[1, i].set_title("Reconstruction", fontsize=9)
        axes[1, i].axis("off")

        axes[2, i].imshow(err, cmap="hot")
        axes[2, i].set_title("Error Map", fontsize=9)
        axes[2, i].axis("off")

    axes[0, 0].set_ylabel("Input", fontsize=12)
    axes[1, 0].set_ylabel("Recon", fontsize=12)
    axes[2, 0].set_ylabel("Error", fontsize=12)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Reconstruction grid saved to {save_path}")


def plot_anomaly_score_distribution(
    scores: np.ndarray,
    labels: np.ndarray,
    save_path: str,
):
    """绘制正常 vs 异常样本的分数分布。"""
    fig, ax = plt.subplots(figsize=(8, 5))

    normal_scores = scores[labels == 0]
    anomaly_scores = scores[labels == 1]

    ax.hist(normal_scores, bins=30, alpha=0.6, label="Normal",
            color="steelblue", density=True)
    if len(anomaly_scores) > 0:
        ax.hist(anomaly_scores, bins=30, alpha=0.6, label="Anomaly",
                color="coral", density=True)

    ax.set_xlabel("Anomaly Score (MSE)", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title("Anomaly Score Distribution", fontsize=14)
    ax.legend(fontsize=11)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Score distribution saved to {save_path}")


def plot_roc_curve(
    scores: np.ndarray,
    labels: np.ndarray,
    save_path: str,
):
    """绘制 ROC 曲线并计算 AUROC。"""
    if len(np.unique(labels)) < 2:
        print("Skip ROC: only one class in test data.")
        return

    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, color="steelblue", lw=2,
            label=f"ROC (AUROC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curve", fontsize=14)
    ax.legend(fontsize=11, loc="lower right")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"ROC curve saved to {save_path} (AUROC: {roc_auc:.3f})")


def plot_error_heatmap(
    images: torch.Tensor,
    recons: torch.Tensor,
    labels: torch.Tensor,
    save_path: str,
    num_samples: int = 4,
):
    """绘制异常样本的叠加热力图。"""
    anomaly_mask = labels == 1
    if anomaly_mask.sum() == 0:
        print("No anomaly samples to plot heatmap.")
        return

    anomaly_images = images[anomaly_mask][:num_samples]
    anomaly_recons = recons[anomaly_mask][:num_samples]

    fig, axes = plt.subplots(2, num_samples, figsize=(4 * num_samples, 8))
    if num_samples == 1:
        axes = axes.reshape(2, 1)

    for i in range(min(num_samples, len(anomaly_images))):
        img = anomaly_images[i].permute(1, 2, 0).numpy().clip(0, 1)
        err = (anomaly_images[i] - anomaly_recons[i]).pow(2).mean(dim=0).numpy()

        axes[0, i].imshow(img)
        axes[0, i].set_title("Anomaly Input", fontsize=10)
        axes[0, i].axis("off")

        axes[1, i].imshow(img)
        axes[1, i].imshow(err, cmap="jet", alpha=0.5)
        axes[1, i].set_title("Error Overlay", fontsize=10)
        axes[1, i].axis("off")

    plt.suptitle("Anomaly Localization", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Heatmap saved to {save_path}")


def main():
    args = parse_args()
    device = get_device()
    os.makedirs(args.output_dir, exist_ok=True)

    # 加载模型
    if args.model == "simple":
        model = SimpleAutoEncoder(in_channels=3)
    else:
        model = AnomalyAutoEncoder(in_channels=3, base_channels=64)

    if os.path.exists(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded checkpoint: {args.checkpoint} "
              f"(epoch {ckpt['epoch']}, loss {ckpt['best_loss']:.6f})")
    else:
        print(f"Warning: No checkpoint at {args.checkpoint}, "
              "using random weights for demo.")

    model = model.to(device)

    # 数据
    use_synthetic = args.data_dir is None
    _, test_loader = get_dataloaders(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        use_synthetic=use_synthetic,
    )

    # 收集结果
    images, recons, scores, labels = collect_results(
        model, test_loader, device
    )
    scores_np = scores.numpy()
    labels_np = labels.numpy()

    print(f"\nTotal test samples: {len(labels)}")
    print(f"Normal: {(labels == 0).sum().item()}, "
          f"Anomaly: {(labels == 1).sum().item()}")
    print(f"Score range: [{scores_np.min():.6f}, {scores_np.max():.6f}]")

    # 可视化
    plot_reconstruction_grid(
        images, recons, labels,
        os.path.join(args.output_dir, "reconstruction_grid.png"),
    )
    plot_anomaly_score_distribution(
        scores_np, labels_np,
        os.path.join(args.output_dir, "score_distribution.png"),
    )
    plot_roc_curve(
        scores_np, labels_np,
        os.path.join(args.output_dir, "roc_curve.png"),
    )
    plot_error_heatmap(
        images, recons, labels,
        os.path.join(args.output_dir, "error_heatmap.png"),
    )

    print(f"\nAll results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()
