"""
异常检测 AutoEncoder 训练脚本

功能：
- 使用合成数据或 MVTec AD 数据集训练自编码器
- TensorBoard 日志记录
- 模型保存与早停
"""

import argparse
import os
import time

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from model import AnomalyAutoEncoder, SimpleAutoEncoder
from dataset import get_dataloaders


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train anomaly detection AutoEncoder"
    )
    parser.add_argument("--model", choices=["full", "simple"],
                        default="full", help="Model type")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img-size", type=int, default=256)
    parser.add_argument("--data-dir", default=None,
                        help="MVTec data dir (None for synthetic)")
    parser.add_argument("--save-dir", default="./checkpoints")
    parser.add_argument("--log-dir", default="./runs")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=10,
                        help="Early stopping patience")
    return parser.parse_args()


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """训练一个 epoch，返回平均重建损失。"""
    model.train()
    total_loss = 0.0

    for images, _ in loader:
        images = images.to(device)

        recon = model(images)
        loss = criterion(recon, images)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """评估模型，返回平均重建损失。"""
    model.eval()
    total_loss = 0.0

    for images, _ in loader:
        images = images.to(device)
        recon = model(images)
        loss = criterion(recon, images)
        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def log_reconstruction(
    writer: SummaryWriter,
    model: nn.Module,
    loader,
    device: torch.device,
    epoch: int,
    num_images: int = 8,
):
    """将重建结果写入 TensorBoard。"""
    model.eval()
    images, _ = next(iter(loader))
    images = images[:num_images].to(device)
    recon = model(images)

    comparison = torch.cat([images, recon], dim=0)
    writer.add_images("Reconstruction/input_vs_output", comparison, epoch,
                      dataformats="NCHW")

    error_map = (images - recon).pow(2).mean(dim=1, keepdim=True)
    error_map = error_map / error_map.max()
    writer.add_images("Reconstruction/error_map", error_map, epoch,
                      dataformats="NCHW")


def main():
    args = parse_args()
    device = get_device()
    print(f"Using device: {device}")

    # 数据
    use_synthetic = args.data_dir is None
    train_loader, test_loader = get_dataloaders(
        data_dir=args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_synthetic=use_synthetic,
    )
    print(f"Dataset: {'synthetic' if use_synthetic else args.data_dir}")
    print(f"Training batches: {len(train_loader)}")

    # 模型
    if args.model == "simple":
        model = SimpleAutoEncoder(in_channels=3)
    else:
        model = AnomalyAutoEncoder(in_channels=3, base_channels=64)
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Model: {args.model} | Parameters: {total_params:,}")

    # 损失、优化器、调度器
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5, verbose=True,
    )

    # TensorBoard
    os.makedirs(args.log_dir, exist_ok=True)
    writer = SummaryWriter(args.log_dir)

    # 记录模型结构
    dummy_input = torch.randn(1, 3, args.img_size, args.img_size).to(device)
    try:
        writer.add_graph(model, dummy_input)
    except Exception:
        pass  # 某些模型结构可能不支持 add_graph

    # 训练循环
    best_loss = float("inf")
    patience_counter = 0
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()

        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss = evaluate(model, test_loader, criterion, device)
        scheduler.step(val_loss)

        elapsed = time.time() - start_time
        current_lr = optimizer.param_groups[0]["lr"]

        # TensorBoard 日志
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("LR", current_lr, epoch)

        if epoch % 5 == 0 or epoch == 1:
            log_reconstruction(writer, model, test_loader, device, epoch)

        print(
            f"Epoch [{epoch:3d}/{args.epochs}] "
            f"| Train Loss: {train_loss:.6f} "
            f"| Val Loss: {val_loss:.6f} "
            f"| LR: {current_lr:.6f} "
            f"| Time: {elapsed:.1f}s"
        )

        # 保存最佳模型
        if val_loss < best_loss:
            best_loss = val_loss
            patience_counter = 0
            save_path = os.path.join(args.save_dir, "best_autoencoder.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_loss": best_loss,
                "args": vars(args),
            }, save_path)
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping at epoch {epoch}")
                break

    writer.close()
    print(f"\nTraining complete! Best val loss: {best_loss:.6f}")
    print(f"Model saved to {os.path.join(args.save_dir, 'best_autoencoder.pth')}")
    print(f"TensorBoard logs: tensorboard --logdir={args.log_dir}")


if __name__ == "__main__":
    main()
