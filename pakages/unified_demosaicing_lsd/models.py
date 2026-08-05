from __future__ import annotations

import torch
from torch import nn


def default_conv(in_channels: int, out_channels: int, kernel_size: int, bias: bool = True) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=bias)


class CALayer(nn.Module):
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


class RCAB(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, reduction: int = 16) -> None:
        super().__init__()
        self.body = nn.Sequential(
            default_conv(channels, channels, kernel_size),
            nn.ReLU(inplace=True),
            default_conv(channels, channels, kernel_size),
            CALayer(channels, reduction=reduction),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class ResidualGroup(nn.Module):
    def __init__(self, channels: int, n_resblocks: int = 20, kernel_size: int = 3, reduction: int = 16) -> None:
        super().__init__()
        blocks = [RCAB(channels, kernel_size=kernel_size, reduction=reduction) for _ in range(n_resblocks)]
        blocks.append(default_conv(channels, channels, kernel_size))
        self.body = nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class RCAN(nn.Module):
    def __init__(self, n_resgroups: int = 2, n_resblocks: int = 20, n_feats: int = 64) -> None:
        super().__init__()
        groups = [ResidualGroup(n_feats, n_resblocks=n_resblocks) for _ in range(n_resgroups)]
        groups.append(default_conv(n_feats, n_feats, 3))
        self.body = nn.Sequential(*groups)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class JDNDMBackbone(nn.Module):
    """RCAN-based joint demosaicing/denoising backbone.

    This mirrors the public SamsungLabs unified-demosaicing backbone: a shared
    RCAN trunk, a long skip, and a shallow output head. It intentionally has no
    spatial upsampling because the pattern planes are represented at full image
    resolution.
    """

    def __init__(self, depth: int = 2, n_resblocks: int = 20, n_feats: int = 64, out_channels: int = 3) -> None:
        super().__init__()
        self.rcan = RCAN(n_resgroups=depth, n_resblocks=n_resblocks, n_feats=n_feats)
        self.final_conv = default_conv(n_feats, n_feats, 3)
        self.upsample = default_conv(n_feats, n_feats, 3)
        self.output_conv = default_conv(n_feats, out_channels, 3)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.rcan(x)
        features = self.relu(self.final_conv(features)) + x
        features = self.relu(self.upsample(features))
        return self.output_conv(features)


class SimpleMultiHeadJD(nn.Module):
    """Unified single/quad/nona Bayer demosaicing model.

    Input is [B, 12, H, W], grouped as three four-channel CFA tensors:
        0:4   single Bayer RGGB planes
        4:8   Quad Bayer planes
        8:12  Nona Bayer planes

    The original method processes the three pattern tensors with one shared
    first convolution and RCAN backbone by concatenating them along the batch
    dimension, then splits the three predictions back into separate heads.
    """

    def __init__(
        self,
        filters: int = 64,
        depth: int = 2,
        n_resblocks: int = 20,
        out_channels: int = 3,
    ) -> None:
        super().__init__()
        self.in_channels = 12
        self.out_channels = out_channels
        self.first_conv = default_conv(4, filters, 3)
        self.first_conv_upsample = default_conv(filters, filters, 3)
        self.relu = nn.ReLU(inplace=True)
        self.backbone = JDNDMBackbone(depth=depth, n_resblocks=n_resblocks, n_feats=filters, out_channels=out_channels)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim != 4 or x.shape[1] != 12:
            raise ValueError(f"SimpleMultiHeadJD expects [B,12,H,W], got {tuple(x.shape)}")
        bsz = x.shape[0]
        single = x[:, 0:4]
        quad = x[:, 4:8]
        nona = x[:, 8:12]
        combined = torch.cat([single, quad, nona], dim=0)
        features = self.relu(self.first_conv(combined))
        features = self.relu(self.first_conv_upsample(features))
        out = self.backbone(features).clamp(0.0, 1.0)
        return out[:bsz], out[bsz : 2 * bsz], out[2 * bsz : 3 * bsz]
