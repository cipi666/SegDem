import torch
import torch.nn as nn
import torch.nn.functional as F


class RawResidualCorrection(nn.Module):
    """Small residual corrector for packed RAW/CFA condition planes."""

    def __init__(self, channels=4, hidden_channels=64, residual_scale=0.25):
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, raw_condition):
        residual = torch.tanh(self.net(raw_condition.float())) * self.residual_scale
        return (raw_condition.float() + residual).clamp(0.0, 1.0)


class TaskAdapter(nn.Module):
    """FiLM-style task adapter for Restormer decoder features."""

    def __init__(self, channels, instruction_dim, bottleneck_ratio=4, init_scale=1e-3):
        super().__init__()
        channels = int(channels)
        hidden = max(16, channels // max(1, int(bottleneck_ratio)))
        groups = min(32, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        self.norm = nn.GroupNorm(groups, channels)
        self.film = nn.Sequential(
            nn.LayerNorm(int(instruction_dim)),
            nn.Linear(int(instruction_dim), channels * 2),
        )
        self.adapter = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
        )
        self.res_scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, x, instruction):
        if instruction.ndim == 1:
            instruction = instruction.unsqueeze(0)
        if instruction.shape[0] == 1 and x.shape[0] > 1:
            instruction = instruction.expand(x.shape[0], -1)
        dtype = x.dtype
        gamma, beta = (
            self.film(instruction.float()).to(device=x.device, dtype=dtype).chunk(2, dim=1)
        )
        gamma = torch.tanh(gamma).view(x.shape[0], x.shape[1], 1, 1)
        beta = beta.view(x.shape[0], x.shape[1], 1, 1)
        y = self.norm(x.float()).to(dtype=dtype)
        y = y * (1.0 + 0.1 * gamma) + beta
        return x + self.res_scale.to(dtype=dtype) * self.adapter(y)


class DecoderAlignmentHead(nn.Module):
    """Fuse three scales and predict patch tokens plus optional instance codes."""

    def __init__(self, in_channels, width=128, use_aux_rgb=False):
        super().__init__()
        self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in in_channels)
        self.smooth = nn.ModuleList(nn.Conv2d(width, width, 3, padding=1) for _ in in_channels[1:])
        self.token_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((16, 16)),
            nn.Conv2d(width, width, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(width, 768, 1),
        )
        self.instance_head = None
        if use_aux_rgb:
            self.instance_head = nn.Sequential(
                nn.Conv2d(width, width, 3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(width, 3, 3, padding=1),
                nn.Sigmoid(),
            )

    def forward(self, features, output_size):
        projected = [
            layer(feat.float()) for layer, feat in zip(self.lateral, features, strict=True)
        ]
        x = projected[0]
        for layer, lateral in zip(self.smooth, projected[1:], strict=True):
            x = F.interpolate(x, size=lateral.shape[-2:], mode="nearest")
            x = layer(x + lateral)
        out = {"tokens": self.token_head(x).flatten(2).transpose(1, 2).contiguous()}
        if self.instance_head is not None:
            out["codes"] = F.interpolate(
                self.instance_head(x), size=output_size, mode="bilinear", align_corners=False
            )
        return out
