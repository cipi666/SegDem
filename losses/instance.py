from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from .image import edge_loss


def instance_color_table(
    num_instances: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    if int(num_instances) <= 0:
        return torch.empty(0, 3, device=device, dtype=dtype)
    idx = torch.arange(int(num_instances), device=device, dtype=dtype)
    hue = torch.frac(idx * 0.61803398875)
    tau = float(2.0 * math.pi)
    colors = torch.stack(
        [
            0.5 + 0.5 * torch.sin(tau * (hue + 0.00)),
            0.5 + 0.5 * torch.sin(tau * (hue + 0.33)),
            0.5 + 0.5 * torch.sin(tau * (hue + 0.67)),
        ],
        dim=1,
    )
    return colors.clamp(0.05, 1.0)


def encode_instance_masks(
    masks_list: list[torch.Tensor],
    image_size: tuple[int, int],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw larger masks first so that smaller instances remain visible."""
    height, width = image_size
    target = torch.zeros(len(masks_list), 3, height, width, device=device, dtype=dtype)
    foreground = torch.zeros_like(target[:, :1])
    for index, masks in enumerate(masks_list):
        if len(masks) == 0:
            continue
        masks = masks.to(device=device, dtype=torch.bool)
        colors = instance_color_table(len(masks), device=device, dtype=dtype)
        areas = masks.flatten(1).sum(dim=1)
        for obj in areas.argsort(descending=True, stable=True).tolist():
            target[index] = torch.where(masks[obj], colors[obj, :, None, None], target[index])
        foreground[index] = masks.any(dim=0)
    return target, foreground


def foreground_metrics(
    pred_rgb: torch.Tensor,
    target_rgb: torch.Tensor,
    foreground: torch.Tensor,
    threshold: float = 0.08,
) -> dict[str, torch.Tensor]:
    pred = pred_rgb.float().clamp(0.0, 1.0)
    target = target_rgb.float().clamp(0.0, 1.0)
    fg = foreground.float().clamp(0.0, 1.0)
    pred_fg = (pred.amax(dim=1, keepdim=True) > float(threshold)).float()
    target_fg = (fg > 0.5).float()
    inter = (pred_fg * target_fg).flatten(1).sum(dim=1)
    union = ((pred_fg + target_fg) > 0).float().flatten(1).sum(dim=1).clamp_min(1.0)
    fg_iou = (inter / union).mean()
    pred_area = pred_fg.flatten(1).sum(dim=1)
    target_area = target_fg.flatten(1).sum(dim=1)
    dice = ((2.0 * inter + 1.0) / (pred_area + target_area + 1.0)).mean()
    valid = fg.expand_as(pred).sum().clamp_min(1.0)
    fg_mae = ((pred - target).abs() * fg.expand_as(pred)).sum() / valid
    return {
        "inst_dice": dice.detach(),
        "inst_fg_iou": fg_iou.detach(),
        "inst_rgb_mae": fg_mae.detach(),
    }


def soft_boundary_map(x: torch.Tensor) -> torch.Tensor:
    grad_x = F.pad((x[..., :, 1:] - x[..., :, :-1]).abs(), (0, 1, 0, 0))
    grad_y = F.pad((x[..., 1:, :] - x[..., :-1, :]).abs(), (0, 0, 0, 1))
    return (grad_x + grad_y).clamp(0.0, 1.0)


def embedding_loss(codes, masks_list, max_instances=125, max_negatives=8192):
    """Group predicted codes within a mask and separate them from other pixels."""
    losses = []
    # Distances are measured in the 8-bit code space used for separation.
    for image, masks in zip(codes, masks_list):
        pixels = image.flatten(1).t() * 255
        areas = masks.flatten(1).float().sum(1)
        order = areas.argsort(descending=True)[:max_instances]
        active = masks[order[areas[order] > 0.5]].flatten(1).bool()
        background = pixels[~active.any(dim=0)]
        loss = pixels.new_zeros(())
        count = 0
        if len(background):
            loss = F.smooth_l1_loss(background, torch.zeros_like(background))
            count += 1
        centers = []
        for mask in active:
            inside = pixels[mask]
            center = inside.mean(0)
            centers.append(center)
            loss = loss + F.smooth_l1_loss(inside, center.expand_as(inside))
            count += 1
            outside = pixels[~mask]
            if len(outside) > max_negatives:
                indices = torch.randperm(len(outside), device=pixels.device)[:max_negatives]
                outside = outside[indices]
            if len(outside):
                distance = (outside - center).square().sum(1)
                loss = loss + (10 / math.sqrt(len(inside))) * (300 / (1 + distance)).mean()
        if len(centers) > 1:
            means = torch.stack(centers)
            i, j = torch.triu_indices(len(means), len(means), 1, device=means.device)
            distance = torch.cdist(means, means).square()[i, j]
            loss = loss + (300 / (1 + distance)).mean()
        losses.append(loss / max(count, 1))
    return torch.stack(losses).mean()


def foreground_losses(prob, target):
    prob = prob.clamp(1e-6, 1 - 1e-6)
    intersection = (prob * target).flatten(1).sum(1)
    area = prob.flatten(1).sum(1) + target.flatten(1).sum(1)
    dice = (1 - (2 * intersection + 1) / (area + 1)).mean()
    pt = torch.where(target.bool(), prob, 1 - prob).clamp(1e-6, 1 - 1e-6)
    alpha = 0.25 * target + 0.75 * (1 - target)
    focal = -(alpha * (1 - pt).square() * pt.log()).mean()
    boundary = F.l1_loss(soft_boundary_map(prob), soft_boundary_map(target))
    return dice, focal, boundary


class InstanceCodeLoss(nn.Module):
    """Stage 1. The RGB values here are instance IDs, not scene colors."""

    def forward(self, prediction, masks):
        codes = prediction.float().clamp(0, 1)
        if len(masks) != len(codes) or any(
            m.ndim != 3 or m.shape[-2:] != codes.shape[-2:] for m in masks
        ):
            raise ValueError("Expected a list of aligned N x H x W instance masks")
        masks = [m.to(device=codes.device, dtype=torch.bool) for m in masks]
        target, union = encode_instance_masks(masks, codes.shape[-2:], codes.device, codes.dtype)
        error = torch.sqrt((codes - target).square() + 1e-6)
        fg = union.expand_as(error)
        rgb = (error * fg).sum() / fg.sum().clamp_min(1)
        rgb = rgb + 0.2 * (error * (1 - fg)).sum() / (1 - fg).sum().clamp_min(1)
        embedding = embedding_loss(codes, masks)
        edge = edge_loss(codes, target)
        dice, focal, boundary = foreground_losses(codes.amax(1, keepdim=True), union)
        total = rgb + embedding + 0.25 * edge + dice + focal + 0.25 * boundary
        return dict(
            total=total,
            rgb=rgb,
            embedding=embedding,
            edge=edge,
            dice=dice,
            focal=focal,
            boundary=boundary,
            **foreground_metrics(codes.detach(), target, union),
        )
