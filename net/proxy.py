from __future__ import annotations

import torch
from torch import nn


def default_conv(
    in_channels: int, out_channels: int, kernel_size: int, bias: bool = True
) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=bias)


class ChannelAttention(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, padding=0, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, padding=0, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.conv_du(self.avg_pool(x))


class ResidualAttentionBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, reduction: int = 16) -> None:
        super().__init__()
        self.body = nn.Sequential(
            default_conv(channels, channels, kernel_size),
            nn.ReLU(inplace=True),
            default_conv(channels, channels, kernel_size),
            ChannelAttention(channels, reduction=reduction),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class ResidualGroup(nn.Module):
    def __init__(
        self, channels: int, n_resblocks: int = 20, kernel_size: int = 3, reduction: int = 16
    ) -> None:
        super().__init__()
        blocks = [
            ResidualAttentionBlock(channels, kernel_size=kernel_size, reduction=reduction)
            for _ in range(n_resblocks)
        ]
        blocks.append(default_conv(channels, channels, kernel_size))
        self.body = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class AttentionTrunk(nn.Module):
    def __init__(self, n_resgroups: int = 2, n_resblocks: int = 20, n_feats: int = 64) -> None:
        super().__init__()
        groups = [ResidualGroup(n_feats, n_resblocks=n_resblocks) for _ in range(n_resgroups)]
        groups.append(default_conv(n_feats, n_feats, 3))
        self.body = nn.Sequential(*groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class ProxyBackbone(nn.Module):
    """Shared convolutional trunk for the frozen demosaicing proxy."""

    def __init__(
        self, depth: int = 2, n_resblocks: int = 20, n_feats: int = 64, out_channels: int = 3
    ) -> None:
        super().__init__()
        self.rcan = AttentionTrunk(n_resgroups=depth, n_resblocks=n_resblocks, n_feats=n_feats)
        self.final_conv = default_conv(n_feats, n_feats, 3)
        self.upsample = default_conv(n_feats, n_feats, 3)
        self.output_conv = default_conv(n_feats, out_channels, 3)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.rcan(x)
        features = self.relu(self.final_conv(features)) + x
        features = self.relu(self.upsample(features))
        return self.output_conv(features)


class JD3NetProxy(nn.Module):
    """Evaluate the shared proxy only on the active four planes of each sample."""

    def __init__(self):
        super().__init__()
        self.first_conv = default_conv(4, 64, 3)
        self.first_conv_upsample = default_conv(64, 64, 3)
        self.relu = nn.ReLU(inplace=True)
        self.backbone = ProxyBackbone()

    @torch.no_grad()
    def forward(self, sparse):
        # Unused pattern slots are zero before rescaling to the proxy input range.
        active = sparse[:, :4] + sparse[:, 4:8]
        features = self.relu(self.first_conv(active * 2 - 1))
        features = self.relu(self.first_conv_upsample(features))
        return self.backbone(features).clamp(0, 1)
