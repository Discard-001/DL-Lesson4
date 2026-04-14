"""
异常检测 AutoEncoder 模型

基于卷积自编码器，学习正常样本的重建。
异常样本的重建误差会显著高于正常样本，以此实现异常检测。

注意：此代码故意留有一些可优化的地方，用于课堂演示 Cursor 的代码审查功能。
"""

import torch
import torch.nn as nn


class Encoder(nn.Module):
    """编码器：逐步降低空间分辨率，提取特征。"""

    def __init__(self, in_channels: int = 3, base_channels: int = 64):
        super().__init__()
        # 4 层卷积，通道数逐步翻倍: 64 -> 128 -> 256 -> 512
        self.enc1 = self._make_block(in_channels, base_channels)
        self.enc2 = self._make_block(base_channels, base_channels * 2)
        self.enc3 = self._make_block(base_channels * 2, base_channels * 4)
        self.enc4 = self._make_block(base_channels * 4, base_channels * 8)
        self.pool = nn.MaxPool2d(2)

    def _make_block(self, in_c: int, out_c: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        return e4, [e1, e2, e3]


class Decoder(nn.Module):
    """解码器：逐步恢复空间分辨率，带跳跃连接。"""

    def __init__(self, out_channels: int = 3, base_channels: int = 64):
        super().__init__()
        self.up3 = nn.ConvTranspose2d(base_channels * 8, base_channels * 4,
                                       kernel_size=2, stride=2)
        self.dec3 = self._make_block(base_channels * 8, base_channels * 4)

        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2,
                                       kernel_size=2, stride=2)
        self.dec2 = self._make_block(base_channels * 4, base_channels * 2)

        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels,
                                       kernel_size=2, stride=2)
        self.dec1 = self._make_block(base_channels * 2, base_channels)

        self.final = nn.Conv2d(base_channels, out_channels, 1)

    def _make_block(self, in_c: int, out_c: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor, skips: list) -> torch.Tensor:
        e1, e2, e3 = skips

        d3 = self.up3(x)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)

        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)

        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)

        return torch.sigmoid(self.final(d1))


class AnomalyAutoEncoder(nn.Module):
    """
    异常检测自编码器。

    训练时仅使用正常样本，学习输入图像的重建。
    推理时，异常区域的重建误差较大，可作为异常得分。

    TODO (课堂优化练习):
    - 可以尝试添加 Dropout 防止过拟合
    - 可以尝试添加注意力机制提升重建质量
    - 可以在瓶颈层加入 latent space 约束
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 64):
        super().__init__()
        self.encoder = Encoder(in_channels, base_channels)
        self.decoder = Decoder(in_channels, base_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bottleneck, skips = self.encoder(x)
        reconstruction = self.decoder(bottleneck, skips)
        return reconstruction

    def get_anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """计算像素级异常得分（重建误差）。"""
        recon = self.forward(x)
        score = (x - recon).pow(2).mean(dim=1, keepdim=True)
        return score


# TODO: 以下是一个简化版本，用于快速演示
# Cursor 课堂上可以要求 AI 将它改为更高级的架构
class SimpleAutoEncoder(nn.Module):
    """简化版自编码器，没有跳跃连接。"""

    def __init__(self, in_channels: int = 3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, in_channels, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


if __name__ == "__main__":
    model = AnomalyAutoEncoder(in_channels=3, base_channels=64)
    x = torch.randn(2, 3, 256, 256)
    recon = model(x)
    score = model.get_anomaly_score(x)

    print(f"Input shape:          {x.shape}")
    print(f"Reconstruction shape: {recon.shape}")
    print(f"Anomaly score shape:  {score.shape}")

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters:     {total_params:,}")
