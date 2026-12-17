from __future__ import annotations

import torch
import torch.nn.functional as F


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt((pred.float() - target.float()).pow(2) + eps**2).mean()


def edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Edge-preserving finite-difference, Sobel, and coarse-scale loss."""

    def finite_diff_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a_dx = a[..., :, 1:] - a[..., :, :-1]
        b_dx = b[..., :, 1:] - b[..., :, :-1]
        a_dy = a[..., 1:, :] - a[..., :-1, :]
        b_dy = b[..., 1:, :] - b[..., :-1, :]
        return F.l1_loss(a_dx, b_dx) + F.l1_loss(a_dy, b_dy)

    def sobel_mag(x: torch.Tensor) -> torch.Tensor:
        kernel_x = x.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(
            1, 1, 3, 3
        )
        kernel_y = x.new_tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(
            1, 1, 3, 3
        )
        channels = x.shape[1]
        gx = F.conv2d(x, kernel_x.repeat(channels, 1, 1, 1), padding=1, groups=channels)
        gy = F.conv2d(x, kernel_y.repeat(channels, 1, 1, 1), padding=1, groups=channels)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    pred = pred.float()
    target = target.float()
    loss = finite_diff_loss(pred, target)
    loss = loss + 0.5 * F.l1_loss(sobel_mag(pred), sobel_mag(target))
    if pred.shape[-1] >= 128 and pred.shape[-2] >= 128:
        pred_half = F.avg_pool2d(pred, kernel_size=2, stride=2)
        target_half = F.avg_pool2d(target, kernel_size=2, stride=2)
        loss = loss + 0.25 * finite_diff_loss(pred_half, target_half)
    return loss
