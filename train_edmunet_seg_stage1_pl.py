from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image, ImageDraw
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from transformers import AutoModel

DEFAULT_MOBILE_CCM = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
DEFAULT_MOBILE_GAIN = [1.0, 1.0, 1.0]


def _missing_data_generation(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError(
        "On-the-fly RAW synthesis helpers are not bundled in SegDem. "
        "See data/README.md and use pre-generated RAW dataset roots."
    )


add_gaussian_raw_noise = _missing_data_generation
iptp = _missing_data_generation
mosaic_quad_bayer = _missing_data_generation
mosaic_rggb = _missing_data_generation

from train_edmunet_raw_linear_pl import (
    CTMSRLucidFluxLitModule,
    RawLinearDataModule,
    charbonnier_loss,
    dino_patch_jepa_loss,
    depth_gradient_loss,
    depth_to_preview,
    edge_loss,
    normalize_depth_target,
    ptp_from_meta,
    random_token_mask,
    patterns_from_batch,
    raw_preview_from_patterns,
    raw_to_bayer_preview,
    seg_to_preview,
    segmentation_dice_loss,
)


def load_lightning_module_flexible(
    module: nn.Module,
    path: str | Path,
    label: str = "module",
    cond_channel_offset: int = 0,
    include_prefixes: tuple[str, ...] = (),
) -> None:
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / "last.ckpt"
    if not path.exists():
        raise FileNotFoundError(path)
    state = torch.load(path, map_location="cpu")
    state = state.get("state_dict", state)
    current = module.state_dict()
    filtered: dict[str, torch.Tensor] = {}
    skipped: list[str] = []
    for key, value in state.items():
        key = str(key)
        if key.startswith("module."):
            key = key[len("module.") :]
        if include_prefixes and not any(key == prefix or key.startswith(prefix + ".") for prefix in include_prefixes):
            continue
        if key not in current and key.startswith("scene_heads."):
            routed_key = "scene_heads.instance_head." + key[len("scene_heads.") :]
            if routed_key in current:
                key = routed_key
        if key not in current:
            continue
        if tuple(current[key].shape) != tuple(value.shape):
            offset = int(cond_channel_offset)
            if (
                offset > 0
                and value.ndim == 4
                and current[key].ndim == 4
                and int(value.shape[0]) == int(current[key].shape[0])
                and tuple(value.shape[2:]) == tuple(current[key].shape[2:])
                and int(current[key].shape[1]) >= offset + int(value.shape[1])
            ):
                merged = current[key].clone()
                merged[:, offset : offset + int(value.shape[1])].copy_(value)
                filtered[key] = merged
                skipped.append(
                    f"{key}: offset_copy={offset}:{offset + int(value.shape[1])} "
                    f"ckpt={tuple(value.shape)} model={tuple(current[key].shape)}"
                )
                continue
            skipped.append(f"{key}: ckpt={tuple(value.shape)} model={tuple(current[key].shape)}")
            continue
        filtered[key] = value
    missing, unexpected = module.load_state_dict(filtered, strict=False)
    print(
        f"[load][{label}] {path} loaded={len(filtered)} "
        f"missing={len(missing)} unexpected={len(unexpected)} skipped_shape={len(skipped)} strict=False"
    )
    for item in skipped[:20]:
        print(f"[load][{label}][skip-shape] {item}")


def psnr_pt(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    pred = pred.float().clamp(0.0, 1.0)
    target = target.float().clamp(0.0, 1.0)
    mse = (pred - target).pow(2).flatten(1).mean(1)
    return -10.0 * torch.log10(mse + eps)


def vision_banana_depth_to_u(depth: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode metric depth to Vision-Banana-style scalar code.

    Uses the paper-style power transform with lambda=-3 and c=10/3:
        u = 1 - (1 + depth / 10)^(-2)
    This keeps near-depth detail while compressing far regions into [0, 1).
    """
    depth = depth.float()
    if depth.ndim == 3:
        depth = depth.unsqueeze(1)
    valid = torch.isfinite(depth) & (depth > 0.0)
    depth_safe = torch.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    u = 1.0 - torch.pow(1.0 + depth_safe / 10.0, -2.0)
    u = u.clamp(float(eps), 1.0 - float(eps))
    u = torch.where(valid, u, torch.zeros_like(u))
    return u, valid.float()


def vision_banana_u_to_depth(u: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    u = u.float().clamp(float(eps), 1.0 - float(eps))
    return 10.0 * (torch.rsqrt(1.0 - u) - 1.0)


def vision_banana_depth_to_rgb(depth: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Map metric depth to a reversible 3-channel RGB cube-edge code."""
    u, valid = vision_banana_depth_to_u(depth, eps=eps)
    vertices = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        device=depth.device,
        dtype=depth.dtype,
    )
    s_float = (u * 7.0).clamp(0.0, 7.0 - float(eps))
    seg = torch.floor(s_float).long().clamp(0, 6)
    t = (s_float - seg.float()).clamp(0.0, 1.0)
    v0 = vertices[seg.squeeze(1)].permute(0, 3, 1, 2)
    v1 = vertices[(seg.squeeze(1) + 1).clamp(0, 7)].permute(0, 3, 1, 2)
    rgb = (1.0 - t) * v0 + t * v1
    rgb = torch.where(valid.bool().expand_as(rgb), rgb, torch.zeros_like(rgb))
    return rgb.clamp(0.0, 1.0), u, valid


def vision_banana_rgb_to_u(rgb: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Project RGB prediction to the nearest cube edge and recover scalar u."""
    rgb = rgb.float().clamp(0.0, 1.0)
    vertices = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        device=rgb.device,
        dtype=rgb.dtype,
    )
    bsz, _, h, w = rgb.shape
    x = rgb.permute(0, 2, 3, 1).reshape(-1, 3)
    v0 = vertices[:-1]
    direction = vertices[1:] - v0
    diff = x[:, None, :] - v0[None, :, :]
    denom = direction.pow(2).sum(dim=1).clamp_min(float(eps))
    t = (diff * direction[None, :, :]).sum(dim=2) / denom[None, :]
    t = t.clamp(0.0, 1.0)
    proj = v0[None, :, :] + t[:, :, None] * direction[None, :, :]
    dist = (x[:, None, :] - proj).pow(2).sum(dim=2)
    seg = dist.argmin(dim=1)
    t_sel = t.gather(1, seg[:, None]).squeeze(1)
    u = (seg.float() + t_sel) / 7.0
    return u.view(bsz, 1, h, w).clamp(float(eps), 1.0 - float(eps))


def depth_metric_values(pred_depth: torch.Tensor, target_depth: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6) -> dict[str, torch.Tensor]:
    pred = torch.nan_to_num(pred_depth.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(float(eps))
    target = torch.nan_to_num(target_depth.float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(float(eps))
    valid = mask.float()
    denom = valid.sum().clamp_min(1.0)
    diff = (pred - target) * valid
    abs_rel = ((pred - target).abs() / target * valid).sum() / denom
    sq_rel = ((pred - target).pow(2) / target * valid).sum() / denom
    rmse = ((diff.pow(2).sum() / denom).clamp_min(0.0)).sqrt()
    rmse_log = (((torch.log(pred) - torch.log(target)) * valid).pow(2).sum() / denom).clamp_min(0.0).sqrt()
    ratio = torch.maximum(pred / target, target / pred)
    delta1 = ((ratio < 1.25).float() * valid).sum() / denom
    delta2 = ((ratio < 1.25**2).float() * valid).sum() / denom
    delta3 = ((ratio < 1.25**3).float() * valid).sum() / denom
    return {
        "depth_absrel": abs_rel.detach(),
        "depth_sqrel": sq_rel.detach(),
        "depth_rmse": rmse.detach(),
        "depth_rmse_log": rmse_log.detach(),
        "depth_delta1": delta1.detach(),
        "depth_delta2": delta2.detach(),
        "depth_delta3": delta3.detach(),
    }


def masked_l1_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask.float()
    return ((pred.float() - target.float()).abs() * valid).sum() / valid.sum().clamp_min(1.0)


def masked_berhu_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask.float()
    diff = (pred.float() - target.float()).abs()
    valid_diff = diff[valid.bool()]
    if int(valid_diff.numel()) == 0:
        return pred.sum() * 0.0
    c = (0.2 * valid_diff.detach().max()).clamp_min(1e-6)
    loss = torch.where(diff <= c, diff, (diff.pow(2) + c.pow(2)) / (2.0 * c))
    return (loss * valid).sum() / valid.sum().clamp_min(1.0)


def masked_silog_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, variance_focus: float = 0.85, eps: float = 1e-6) -> torch.Tensor:
    valid = mask.float()
    pred = pred.float().clamp_min(float(eps))
    target = target.float().clamp_min(float(eps))
    diff = (torch.log(pred) - torch.log(target)) * valid
    denom = valid.sum().clamp_min(1.0)
    mean_sq = diff.pow(2).sum() / denom
    mean = diff.sum() / denom
    return (mean_sq - float(variance_focus) * mean.pow(2)).clamp_min(0.0).sqrt()


def masked_depth_gradient_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    valid = mask.float()
    pred = pred.float()
    target = target.float()
    dx_mask = valid[..., :, 1:] * valid[..., :, :-1]
    dy_mask = valid[..., 1:, :] * valid[..., :-1, :]
    dx = ((pred[..., :, 1:] - pred[..., :, :-1]) - (target[..., :, 1:] - target[..., :, :-1])).abs()
    dy = ((pred[..., 1:, :] - pred[..., :-1, :]) - (target[..., 1:, :] - target[..., :-1, :])).abs()
    loss_x = (dx * dx_mask).sum() / dx_mask.sum().clamp_min(1.0)
    loss_y = (dy * dy_mask).sum() / dy_mask.sum().clamp_min(1.0)
    return loss_x + loss_y


def is_instance_rgb_mode(cfg: Any) -> bool:
    inst_cfg = getattr(cfg, "instance_seg", {})
    mode = str(getattr(inst_cfg, "output_mode", "")).lower()
    return mode in {"vision_banana_rgb", "rgb", "rgb_mask", "rgb_code", "colored_mask", "color_mask"}


def instance_color_table(num_instances: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Deterministic per-instance colors for Vision-Banana-style mask coding."""
    if int(num_instances) <= 0:
        return torch.empty(0, 3, device=device, dtype=dtype)
    idx = torch.arange(int(num_instances), device=device, dtype=dtype)
    # Golden-ratio hue spacing gives stable, visually separated colors without a lookup table.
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


def vision_banana_instance_masks_to_rgb(
    masks_list: list[torch.Tensor],
    image_size: tuple[int, int],
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode per-instance binary masks as one 3-channel RGB-coded target.

    Background is black. Each instance receives a deterministic color; later
    instances overwrite overlaps, matching COCO-style instance ordering enough
    for a dense image-to-image supervision target.
    """
    height, width = int(image_size[0]), int(image_size[1])
    bsz = len(masks_list)
    target = torch.zeros(bsz, 3, height, width, device=device, dtype=dtype)
    foreground = torch.zeros(bsz, 1, height, width, device=device, dtype=dtype)
    for batch_idx, masks in enumerate(masks_list):
        if not torch.is_tensor(masks) or int(masks.numel()) == 0 or int(masks.shape[0]) == 0:
            continue
        cur = masks.to(device=device, dtype=dtype)
        if cur.ndim == 2:
            cur = cur.unsqueeze(0)
        if cur.shape[-2:] != (height, width):
            cur = F.interpolate(cur.unsqueeze(1).float(), size=(height, width), mode="nearest").squeeze(1).to(dtype)
        cur = cur.clamp(0.0, 1.0)
        colors = instance_color_table(int(cur.shape[0]), device=device, dtype=dtype)
        # Draw larger instances first, smaller instances later so small objects are not hidden.
        areas = cur.flatten(1).sum(dim=1)
        order = torch.argsort(areas, descending=True)
        for inst_idx in order.tolist():
            mask = cur[inst_idx : inst_idx + 1]
            color = colors[inst_idx].view(3, 1, 1)
            target[batch_idx] = torch.where(mask.bool().expand_as(target[batch_idx]), color, target[batch_idx])
            foreground[batch_idx] = torch.maximum(foreground[batch_idx], mask)
    return target.clamp(0.0, 1.0), foreground.clamp(0.0, 1.0)


def instance_rgb_metrics(pred_rgb: torch.Tensor, target_rgb: torch.Tensor, foreground: torch.Tensor, threshold: float = 0.08) -> dict[str, torch.Tensor]:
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
    return {"inst_dice": dice.detach(), "inst_fg_iou": fg_iou.detach(), "inst_rgb_mae": fg_mae.detach()}


def soft_boundary_map(x: torch.Tensor) -> torch.Tensor:
    grad_x = F.pad((x[..., :, 1:] - x[..., :, :-1]).abs(), (0, 1, 0, 0))
    grad_y = F.pad((x[..., 1:, :] - x[..., :-1, :]).abs(), (0, 0, 0, 1))
    return (grad_x + grad_y).clamp(0.0, 1.0)


def instance_rgb_code_loss(
    pred_mask_rgb: torch.Tensor,
    masks_list: list[torch.Tensor],
    cfg: Any,
    zero: torch.Tensor,
) -> dict[str, torch.Tensor]:
    target_mask_rgb, target_mask_fg = vision_banana_instance_masks_to_rgb(
        masks_list,
        image_size=tuple(pred_mask_rgb.shape[-2:]),
        device=pred_mask_rgb.device,
        dtype=pred_mask_rgb.dtype,
    )
    pred_mask_rgb = pred_mask_rgb.float().clamp(0.0, 1.0)
    diff = torch.sqrt((pred_mask_rgb - target_mask_rgb.float()).pow(2) + 1e-6)
    fg = target_mask_fg.float().expand_as(diff)
    bg = 1.0 - fg
    fg_loss = (diff * fg).sum() / fg.sum().clamp_min(1.0)
    bg_loss = (diff * bg).sum() / bg.sum().clamp_min(1.0)
    bg_weight = float(getattr(getattr(cfg, "instance_seg", {}), "rgb_bg_weight", 0.2))
    loss_rgb = fg_loss + bg_weight * bg_loss
    edge_weight = float(getattr(getattr(cfg, "instance_seg", {}), "rgb_edge_weight", 0.25))
    loss_rgb_edge = edge_loss(pred_mask_rgb, target_mask_rgb.float()) if edge_weight > 0.0 else zero
    pred_fg_prob = pred_mask_rgb.amax(dim=1, keepdim=True).clamp(1e-6, 1.0 - 1e-6)
    target_fg_prob = target_mask_fg.float().clamp(0.0, 1.0)
    inter = (pred_fg_prob * target_fg_prob).flatten(1).sum(dim=1)
    denom = pred_fg_prob.flatten(1).sum(dim=1) + target_fg_prob.flatten(1).sum(dim=1)
    loss_mask_dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
    bce = -(
        target_fg_prob.float() * torch.log(pred_fg_prob.float())
        + (1.0 - target_fg_prob.float()) * torch.log(1.0 - pred_fg_prob.float())
    )
    pt = (pred_fg_prob * target_fg_prob + (1.0 - pred_fg_prob) * (1.0 - target_fg_prob)).clamp(1e-6, 1.0 - 1e-6)
    alpha = float(getattr(cfg.loss, "inst_focal_alpha", 0.25))
    gamma = float(getattr(cfg.loss, "inst_focal_gamma", 2.0))
    alpha_t = alpha * target_fg_prob + (1.0 - alpha) * (1.0 - target_fg_prob)
    loss_mask_focal = (alpha_t * (1.0 - pt).pow(gamma) * bce).mean()
    loss_mask_boundary = F.l1_loss(soft_boundary_map(pred_fg_prob), soft_boundary_map(target_fg_prob))
    loss_gen2seg_embed = gen2seg_instance_embedding_loss(pred_mask_rgb, masks_list, cfg, zero)
    metric = instance_rgb_metrics(
        pred_mask_rgb.detach(),
        target_mask_rgb.detach(),
        target_mask_fg.detach(),
        threshold=float(getattr(getattr(cfg, "instance_seg", {}), "rgb_fg_threshold", 0.08)),
    )
    total = (
        loss_rgb
        + edge_weight * loss_rgb_edge
        + float(getattr(cfg.loss, "lambda_inst_gen2seg_embed", 1.0)) * loss_gen2seg_embed
        + float(getattr(cfg.loss, "lambda_inst_mask_dice", 1.0)) * loss_mask_dice
        + float(getattr(cfg.loss, "lambda_inst_mask_focal", 1.0)) * loss_mask_focal
        + float(getattr(cfg.loss, "lambda_inst_mask_boundary", 0.25)) * loss_mask_boundary
    )
    return {
        "total": total,
        "rgb": loss_rgb,
        "gen2seg_embed": loss_gen2seg_embed,
        "rgb_edge": loss_rgb_edge,
        "rgb_mae": metric["inst_rgb_mae"],
        "dice_score": metric["inst_dice"],
        "fg_iou": metric["inst_fg_iou"],
        "mask_dice": loss_mask_dice,
        "mask_focal": loss_mask_focal,
        "mask_boundary": loss_mask_boundary,
        "pos": target_mask_fg.flatten(1).amax(dim=1).sum().detach(),
    }


def gen2seg_instance_embedding_loss(
    pred_mask_rgb: torch.Tensor,
    masks_list: list[torch.Tensor],
    cfg: Any,
    zero: torch.Tensor,
) -> torch.Tensor:
    """Gen2Seg-style discriminative loss on a 3-channel instance embedding map.

    The target colors only define which pixels belong to the same instance.
    The prediction is free to choose its own RGB code per object, but pixels
    from one instance should collapse to a compact mean, different instance
    means should repel each other, and background should stay near black.
    """
    inst_cfg = getattr(cfg, "instance_seg", {})
    pred = pred_mask_rgb.float().clamp(0.0, 1.0) * float(getattr(inst_cfg, "gen2seg_value_scale", 255.0))
    bg_weight = float(getattr(inst_cfg, "gen2seg_bg_weight", 1.0))
    lambda_sep = float(getattr(inst_cfg, "gen2seg_lambda_sep", 300.0))
    lambda_mean = float(getattr(inst_cfg, "gen2seg_lambda_mean", 300.0))
    eps = float(getattr(inst_cfg, "gen2seg_eps", 1.0))
    max_instances = int(getattr(inst_cfg, "gen2seg_max_instances", 125))
    max_non_instance_pixels = int(getattr(inst_cfg, "gen2seg_max_non_instance_pixels", 8192))
    losses: list[torch.Tensor] = []
    bsz, _, height, width = pred.shape
    for batch_idx in range(bsz):
        pred_i = pred[batch_idx].permute(1, 2, 0).reshape(-1, 3)
        masks = masks_list[batch_idx] if batch_idx < len(masks_list) else None
        if not torch.is_tensor(masks) or int(masks.numel()) == 0 or int(masks.shape[0]) == 0:
            losses.append(bg_weight * F.smooth_l1_loss(pred_i, torch.zeros_like(pred_i), reduction="mean"))
            continue
        cur = masks.to(device=pred.device).float()
        if cur.ndim == 2:
            cur = cur.unsqueeze(0)
        if cur.shape[-2:] != (height, width):
            cur = F.interpolate(cur.unsqueeze(1), size=(height, width), mode="nearest").squeeze(1)
        cur = cur.clamp(0.0, 1.0)
        areas = cur.flatten(1).sum(dim=1)
        keep = areas > 0.5
        if not bool(keep.any()):
            losses.append(bg_weight * F.smooth_l1_loss(pred_i, torch.zeros_like(pred_i), reduction="mean"))
            continue
        cur = cur[keep]
        areas = areas[keep]
        order = torch.argsort(areas, descending=True)[:max_instances]
        cur = cur[order]
        sample_loss = zero
        count = 0
        instance_means: list[torch.Tensor] = []
        union_fg = cur.amax(dim=0).bool().reshape(-1)
        bg_pred = pred_i[~union_fg]
        if int(bg_pred.numel()) > 0 and bg_weight > 0.0:
            sample_loss = sample_loss + bg_weight * F.smooth_l1_loss(bg_pred, torch.zeros_like(bg_pred), reduction="mean")
            count += 1
        for mask in cur:
            inst_mask = mask.bool().reshape(-1)
            if not bool(inst_mask.any()):
                continue
            instance_pred = pred_i[inst_mask]
            mean_inst = instance_pred.mean(dim=0)
            instance_means.append(mean_inst)
            sample_loss = sample_loss + F.smooth_l1_loss(instance_pred, mean_inst.unsqueeze(0).expand_as(instance_pred), reduction="mean")
            count += 1
            non_instance_pred = pred_i[~inst_mask]
            if int(non_instance_pred.shape[0]) > max_non_instance_pixels:
                perm = torch.randperm(int(non_instance_pred.shape[0]), device=pred.device)[:max_non_instance_pixels]
                non_instance_pred = non_instance_pred[perm]
            if int(non_instance_pred.numel()) > 0:
                size = inst_mask.float().sum().clamp_min(1.0)
                weight = 10.0 / torch.sqrt(size)
                distances = (non_instance_pred - mean_inst.unsqueeze(0)).pow(2).sum(dim=1)
                sample_loss = sample_loss + weight * (lambda_sep / (eps + distances)).mean()
        if len(instance_means) > 1:
            means = torch.stack(instance_means, dim=0)
            dist = torch.cdist(means, means, p=2).pow(2)
            tri = torch.triu_indices(dist.shape[0], dist.shape[1], offset=1, device=dist.device)
            sample_loss = sample_loss + (lambda_mean / (eps + dist[tri[0], tri[1]])).mean()
        losses.append(sample_loss / float(max(count, 1)))
    if not losses:
        return zero
    return torch.stack(losses).mean()


class FrozenOpenCLIPPrior(nn.Module):
    """Frozen CLIP semantic prior for linear-RGB scene tasks.

    For RAW/linear tasks, the safest default is a text prior: CLIP encodes the
    task/semantic prompt and the 512-D embedding is expanded as a spatial
    condition for EDMUNet. Image mode is kept for ablations, but text mode avoids
    feeding sRGB-domain image priors into a linear-RGB task.
    """

    def __init__(
        self,
        open_clip_root: str = "/home/newdisk/pingc/VLU-Net",
        model_name: str = "ViT-B-32",
        pretrained: str = "laion2b_s34b_b79k",
        prior_channels: int = 512,
        input_size: int = 224,
        embed_dim: int = 512,
        source: str = "image",
        text_prompt: str | None = None,
    ) -> None:
        super().__init__()
        open_clip_root = str(open_clip_root)
        if open_clip_root and open_clip_root not in sys.path:
            sys.path.insert(0, open_clip_root)
        try:
            import open_clip  # type: ignore
        except Exception as exc:
            raise ImportError(f"clip_prior.enable=true but open_clip cannot be imported from {open_clip_root}") from exc
        self.model, _, _ = open_clip.create_model_and_transforms(model_name, pretrained=pretrained)
        self.model.eval().requires_grad_(False)
        self.input_size = int(input_size)
        self.prior_channels = int(prior_channels)
        self.source = str(source).lower()
        self.text_prompt = str(text_prompt or "segment object instances in the linear RGB scene")
        embed_dim = int(getattr(self.model, "embed_dim", None) or embed_dim)
        self.embed_dim = int(embed_dim)
        self.tokenizer = open_clip.get_tokenizer(model_name) if hasattr(open_clip, "get_tokenizer") else open_clip.tokenize
        if self.prior_channels == self.embed_dim:
            self.prior_proj = nn.Identity()
        else:
            self.prior_proj = nn.Sequential(
                nn.LayerNorm(self.embed_dim),
                nn.Linear(self.embed_dim, max(self.embed_dim, self.prior_channels * 32)),
                nn.GELU(),
                nn.Linear(max(self.embed_dim, self.prior_channels * 32), self.prior_channels),
            )
        self.register_buffer("mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1), persistent=False)

    def encode_target(self, image: torch.Tensor) -> torch.Tensor:
        image = image.float().clamp(0.0, 1.0)
        if image.shape[-2:] != (self.input_size, self.input_size):
            image = F.interpolate(image, size=(self.input_size, self.input_size), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        image = (image - self.mean.to(image.device, image.dtype)) / self.std.to(image.device, image.dtype)
        with torch.no_grad():
            target = self.model.encode_image(image)
        return F.normalize(target.float(), dim=1, eps=1e-6)

    def encode_text_target(self, device: torch.device) -> torch.Tensor:
        tokens = self.tokenizer([self.text_prompt]).to(device)
        with torch.no_grad():
            target = self.model.encode_text(tokens)
        return F.normalize(target.float(), dim=1, eps=1e-6)

    def forward(self, image: torch.Tensor, cond_size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        if self.source in {"text", "language", "prompt"}:
            target = self.encode_text_target(image.device).expand(int(image.shape[0]), -1).contiguous()
        else:
            target = self.encode_target(image)
        prior = self.prior_proj(target)
        if self.prior_channels != self.embed_dim:
            prior = torch.tanh(prior)
        prior = prior.view(target.shape[0], self.prior_channels, 1, 1)
        prior = prior.expand(-1, -1, int(cond_size[0]), int(cond_size[1])).contiguous()
        return prior, target


class FrozenDINOv2Prior(nn.Module):
    """Dense DINOv2 prior for linear-RGB scene tasks.

    The default is frozen. For domain/task adaptation we can unfreeze only the
    last N transformer blocks, while the separate DINO loss teacher stays
    frozen in ``CTMSRLucidFluxLitModule``.
    """

    def __init__(
        self,
        model_path: str = "/home/newdisk/pingc/new_8T/modelscope/dinov2-base",
        input_size: int = 224,
        hidden_size: int = 768,
        token_grid: int = 16,
        finetune: bool = False,
        train_last_n_blocks: int = 0,
        train_norm: bool = True,
    ) -> None:
        super().__init__()
        self.model = AutoModel.from_pretrained(str(model_path), local_files_only=True)
        self.finetune = bool(finetune)
        self.train_last_n_blocks = int(train_last_n_blocks)
        self.train_norm = bool(train_norm)
        self.input_size = int(input_size)
        self.hidden_size = int(getattr(self.model.config, "hidden_size", hidden_size))
        self.token_grid = int(token_grid)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)
        self.configure_trainability()

    def configure_trainability(self) -> None:
        self.model.requires_grad_(False)
        if not self.finetune:
            self.model.eval()
            return
        self.model.train()
        layers = getattr(getattr(self.model, "encoder", None), "layer", None)
        if layers is not None and len(layers) > 0 and self.train_last_n_blocks > 0:
            for block in layers[-self.train_last_n_blocks :]:
                block.requires_grad_(True)
        else:
            # Fallback for custom DINO wrappers: if no standard HF layer list is
            # available, finetune the full DINO prior explicitly.
            self.model.requires_grad_(True)
        if self.train_norm:
            for name, module in self.model.named_modules():
                if "norm" in name.lower() or "layernorm" in name.lower():
                    module.requires_grad_(True)

    def set_train_mode(self) -> None:
        if self.finetune:
            self.model.train()
            self.configure_trainability()
        else:
            self.model.eval().requires_grad_(False)

    def encode_patch_tokens(self, image: torch.Tensor) -> torch.Tensor:
        image = image.float().clamp(0.0, 1.0)
        if image.shape[-2:] != (self.input_size, self.input_size):
            image = F.interpolate(image, size=(self.input_size, self.input_size), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        image = (image - self.mean.to(image.device, image.dtype)) / self.std.to(image.device, image.dtype)
        if self.finetune and self.training:
            output = self.model(pixel_values=image)
        else:
            with torch.no_grad():
                output = self.model(pixel_values=image)
        tokens = output.last_hidden_state[:, 1:, :].float()
        return F.normalize(tokens, dim=-1, eps=1e-6)

    def forward(self, image: torch.Tensor, cond_size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.encode_patch_tokens(image)
        bsz, num_tokens, channels = tokens.shape
        grid = int(round(num_tokens**0.5))
        if grid * grid != num_tokens:
            raise RuntimeError(f"DINO token count {num_tokens} is not a square grid.")
        prior = tokens.transpose(1, 2).reshape(bsz, channels, grid, grid)
        prior = F.interpolate(prior, size=(int(cond_size[0]), int(cond_size[1])), mode="bilinear", align_corners=False)
        return prior.contiguous(), tokens


class SceneLoRAConv2d(nn.Module):
    """Safe Conv2d LoRA wrapper for frozen EDMUNet adaptation.

    It only wraps standard groups=1 convolutions. The original convolution stays
    frozen and the low-rank residual starts at zero, so enabling LoRA preserves
    the pretrained demosaicing behavior at step 0.
    """

    def __init__(self, base: nn.Conv2d, rank: int = 4, alpha: float = 4.0) -> None:
        super().__init__()
        if int(base.groups) != 1:
            raise ValueError("SceneLoRAConv2d only supports groups=1 convolutions.")
        self.base = base
        self.rank = int(rank)
        self.scale = float(alpha) / max(1, self.rank)
        self.lora_down = nn.Conv2d(
            base.in_channels,
            self.rank,
            kernel_size=base.kernel_size,
            stride=base.stride,
            padding=base.padding,
            dilation=base.dilation,
            bias=False,
        )
        self.lora_up = nn.Conv2d(self.rank, base.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.lora_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_up.weight)
        self.base.requires_grad_(False)

    @property
    def weight(self) -> torch.nn.Parameter:
        return self.base.weight

    @property
    def bias(self) -> torch.nn.Parameter | None:
        return self.base.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.lora_up(self.lora_down(x)) * self.scale


def apply_scene_lora(
    module: nn.Module,
    target_keywords: tuple[str, ...],
    rank: int = 4,
    alpha: float = 4.0,
) -> list[str]:
    applied: list[str] = []

    def matches(name: str) -> bool:
        return any(keyword and keyword in name for keyword in target_keywords)

    def visit(parent: nn.Module, prefix: str = "") -> None:
        for child_name, child in list(parent.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, SceneLoRAConv2d):
                continue
            if isinstance(child, nn.Conv2d) and int(child.groups) == 1 and matches(full_name):
                setattr(parent, child_name, SceneLoRAConv2d(child, rank=rank, alpha=alpha))
                applied.append(full_name)
                continue
            visit(child, full_name)

    visit(module)
    return applied


def iter_lora_parameters(module: nn.Module) -> list[nn.Parameter]:
    return [param for name, param in module.named_parameters() if "lora_" in name and param.requires_grad]


class SAMStyleMaskDecoder(nn.Module):
    """Lightweight SAM-style mask decoder for semantic segmentation.

    It treats segmentation classes as mask tokens. The tokens attend to pooled
    image embeddings, then small hypernetworks turn each token into a dynamic
    mask kernel over dense pixel features.
    """

    def __init__(
        self,
        channels: int,
        num_classes: int,
        instruction_embedding: torch.Tensor | None = None,
        token_grid: int = 32,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.num_classes = int(num_classes)
        self.token_grid = int(token_grid)
        self.image_proj = nn.Sequential(
            nn.Conv2d(self.channels, self.channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.channels, self.channels, 1),
        )
        self.mask_feature = nn.Sequential(
            nn.Conv2d(self.channels, self.channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.channels, self.channels, 1),
        )
        self.mask_tokens = nn.Embedding(self.num_classes, self.channels)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.channels,
            num_heads=max(1, int(num_heads)),
            batch_first=True,
        )
        self.token_norm = nn.LayerNorm(self.channels)
        self.token_mlp = nn.Sequential(
            nn.Linear(self.channels, self.channels),
            nn.SiLU(inplace=True),
            nn.Linear(self.channels, self.channels),
        )
        if instruction_embedding is not None:
            instruction_embedding = instruction_embedding.float()
            if instruction_embedding.ndim == 1:
                instruction_embedding = instruction_embedding.unsqueeze(0)
            self.register_buffer("instruction_embed", instruction_embedding, persistent=True)
            self.instruction_proj = nn.Sequential(
                nn.LayerNorm(int(instruction_embedding.shape[-1])),
                nn.Linear(int(instruction_embedding.shape[-1]), self.channels),
            )
        else:
            self.instruction_embed = None
            self.instruction_proj = None

    def forward(self, x: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        bsz = int(x.shape[0])
        dense = self.mask_feature(x.float())
        pooled = F.adaptive_avg_pool2d(self.image_proj(x.float()), (self.token_grid, self.token_grid))
        image_tokens = pooled.flatten(2).transpose(1, 2)
        query = self.mask_tokens.weight.unsqueeze(0).expand(bsz, -1, -1)
        if self.instruction_embed is not None and self.instruction_proj is not None:
            instr = self.instruction_embed.to(device=x.device, dtype=x.dtype)
            if instr.shape[0] == 1:
                instr = instr.expand(bsz, -1)
            query = query + self.instruction_proj(instr.float()).unsqueeze(1).to(query.dtype)
        attended, _ = self.cross_attn(query.float(), image_tokens.float(), image_tokens.float(), need_weights=False)
        mask_tokens = self.token_norm(query.float() + attended)
        kernels = self.token_mlp(mask_tokens)
        logits = torch.einsum("bkc,bchw->bkhw", kernels, dense) / (self.channels**0.5)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


def _group_norm_2d(channels: int, max_groups: int = 32) -> nn.GroupNorm:
    groups = min(int(max_groups), int(channels))
    while groups > 1 and int(channels) % groups != 0:
        groups -= 1
    return nn.GroupNorm(groups, int(channels))


class ConvGNAct(nn.Module):
    """Small conv block used by task decoders."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        padding = int(kernel_size) // 2
        self.block = nn.Sequential(
            nn.Conv2d(int(in_channels), int(out_channels), int(kernel_size), padding=padding),
            _group_norm_2d(int(out_channels)),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x.float())


class DPTFusionBlock(nn.Module):
    """DepthAnything/DPT-style progressive fusion block.

    The previous depth decoder mostly added lateral features. This block keeps
    the DPT intuition: upsample the coarse geometric feature, concatenate with
    the current-resolution skip, then refine with residual convolutions.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        channels = int(channels)
        self.skip_fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            _group_norm_2d(channels),
            nn.SiLU(inplace=True),
        )
        self.refine = nn.Sequential(
            ConvGNAct(channels, channels, 3),
            nn.Conv2d(channels, channels, 3, padding=1),
            _group_norm_2d(channels),
        )
        self.out_act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = x.float()
        if skip is not None:
            skip = skip.float()
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = self.skip_fuse(torch.cat([x, skip], dim=1))
        y = self.refine(x)
        return self.out_act(x + y)


class Gen2SegRGBGenerator(nn.Module):
    """Dense image-conditioned 3-channel instance generator.

    Gen2Seg turns a pretrained image generator into an image-to-image predictor:
    condition on the input image representation, start from an empty/noisy target
    modality state, and generate a 3-channel instance embedding image. This is a
    compact analogue for the demosaicing UNet features.
    """

    def __init__(
        self,
        scene_channels: int,
        hidden_channels: int,
        state_noise_min: float = 0.0,
        state_noise_max: float = 0.25,
        teacher_prob: float = 0.5,
    ) -> None:
        super().__init__()
        self.state_noise_min = float(state_noise_min)
        self.state_noise_max = float(state_noise_max)
        self.teacher_prob = float(teacher_prob)
        in_channels = int(scene_channels) + 3 + 3
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            _group_norm_2d(hidden_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            _group_norm_2d(hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.res_blocks = nn.Sequential(
            ConvGNAct(hidden_channels, hidden_channels, 3),
            ConvGNAct(hidden_channels, hidden_channels, 3),
        )
        self.out = nn.Conv2d(hidden_channels, 3, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.constant_(self.out.bias, -4.0)

    def _target_state(
        self,
        masks_list: list[torch.Tensor] | None,
        output_size: tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
        is_training: bool,
    ) -> torch.Tensor:
        height, width = int(output_size[0]), int(output_size[1])
        if (
            masks_list is None
            or not is_training
            or self.teacher_prob <= 0.0
            or torch.rand((), device=device) > self.teacher_prob
        ):
            state = torch.zeros((len(masks_list) if masks_list is not None else 1, 3, height, width), device=device, dtype=dtype)
        else:
            state, _ = vision_banana_instance_masks_to_rgb(masks_list, output_size, device=device, dtype=dtype)
        if is_training and self.state_noise_max > 0.0:
            sigma_min = min(self.state_noise_min, self.state_noise_max)
            sigma_max = max(self.state_noise_min, self.state_noise_max)
            sigma = torch.empty((state.shape[0], 1, 1, 1), device=device, dtype=state.dtype).uniform_(sigma_min, sigma_max)
            state = (state + sigma * torch.randn_like(state)).clamp(0.0, 1.0)
        return state

    def forward(
        self,
        scene_feature: torch.Tensor,
        image_condition: torch.Tensor,
        output_size: tuple[int, int],
        masks_list: list[torch.Tensor] | None = None,
        is_training: bool = False,
    ) -> torch.Tensor:
        scene = F.interpolate(scene_feature.float(), size=output_size, mode="bilinear", align_corners=False)
        image = F.interpolate(image_condition.float().clamp(0.0, 1.0), size=output_size, mode="bilinear", align_corners=False)
        state = self._target_state(
            masks_list,
            output_size=output_size,
            device=scene.device,
            dtype=scene.dtype,
            is_training=bool(is_training),
        )
        if int(state.shape[0]) != int(scene.shape[0]):
            state = state.expand(int(scene.shape[0]), -1, -1, -1).contiguous()
        hidden = self.encoder(torch.cat([scene, image, state], dim=1))
        hidden = hidden + self.res_blocks(hidden)
        return torch.sigmoid(self.out(hidden)).clamp(0.0, 1.0)


class DepthSegFPNHeads(nn.Module):
    """Lightweight FPN heads / representation projectors on EDMUNet features."""

    def __init__(
        self,
        in_channels: list[int],
        fpn_channels: int = 128,
        num_seg_classes: int = 40,
        predict_depth: bool = True,
        predict_seg: bool = True,
        seg_head_type: str = "conv",
        instruction_embedding: torch.Tensor | None = None,
        sam_token_grid: int = 32,
        sam_num_heads: int = 4,
        dino_repr_dim: int = 0,
        dino_token_grid: int = 16,
        predict_depth_rgb_code: bool = False,
        predict_depth_rgb_residual: bool = False,
        depth_rgb_residual_scale: float = 0.25,
        predict_instance_rgb_code: bool = False,
        instance_state_noise_min: float = 0.0,
        instance_state_noise_max: float = 0.25,
        instance_teacher_prob: float = 0.5,
    ) -> None:
        super().__init__()
        self.predict_depth = bool(predict_depth)
        self.predict_seg = bool(predict_seg)
        self.num_seg_classes = int(num_seg_classes)
        self.seg_head_type = str(seg_head_type).lower()
        self.dino_repr_dim = int(dino_repr_dim)
        self.dino_token_grid = int(dino_token_grid)
        self.predict_depth_rgb_code = bool(predict_depth_rgb_code)
        self.predict_depth_rgb_residual = bool(predict_depth_rgb_residual)
        self.depth_rgb_residual_scale = float(depth_rgb_residual_scale)
        self.predict_instance_rgb_code = bool(predict_instance_rgb_code)
        self.lateral = nn.ModuleList([nn.Conv2d(ch, fpn_channels, 1) for ch in in_channels])
        self.smooth = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                )
                for _ in in_channels
            ]
        )
        self.depth_head = None
        if self.predict_depth:
            self.depth_fusion = nn.ModuleList([DPTFusionBlock(fpn_channels) for _ in in_channels])
            self.depth_neck = nn.Sequential(
                DPTFusionBlock(fpn_channels),
                ConvGNAct(fpn_channels, fpn_channels, 3),
            )
            self.depth_head = nn.Sequential(
                ConvGNAct(fpn_channels, fpn_channels, 3),
                ConvGNAct(fpn_channels, max(32, fpn_channels // 2), 3),
                nn.SiLU(inplace=True),
                nn.Conv2d(max(32, fpn_channels // 2), 1, 1),
            )
        self.seg_head = None
        if self.predict_seg and self.num_seg_classes > 0:
            if self.seg_head_type in {"sam", "sam_style", "mask_decoder"}:
                self.seg_head = SAMStyleMaskDecoder(
                    channels=fpn_channels,
                    num_classes=self.num_seg_classes,
                    instruction_embedding=instruction_embedding,
                    token_grid=int(sam_token_grid),
                    num_heads=int(sam_num_heads),
                )
            else:
                self.seg_head = nn.Sequential(
                    nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(fpn_channels, self.num_seg_classes, 1),
                )
        self.dino_repr_head = None
        if self.dino_repr_dim > 0:
            self.dino_repr_head = nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(fpn_channels, self.dino_repr_dim, 1),
            )
        self.depth_rgb_code_head = None
        if self.predict_depth_rgb_code:
            self.depth_rgb_code_head = nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                nn.GroupNorm(32, fpn_channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(fpn_channels, 3, 1),
            )
        self.depth_rgb_residual_head = None
        if self.predict_depth_rgb_residual:
            self.depth_rgb_residual_head = nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                nn.GroupNorm(32, fpn_channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(fpn_channels, 3, 1),
            )
        self.instance_rgb_code_head = None
        if self.predict_instance_rgb_code:
            self.instance_rgb_code_head = Gen2SegRGBGenerator(
                scene_channels=fpn_channels,
                hidden_channels=fpn_channels,
                state_noise_min=float(instance_state_noise_min),
                state_noise_max=float(instance_state_noise_max),
                teacher_prob=float(instance_teacher_prob),
            )

    def forward(
        self,
        features: list[torch.Tensor],
        output_size: tuple[int, int],
        image_condition: torch.Tensor | None = None,
        batch: dict[str, Any] | None = None,
        is_training: bool = False,
    ) -> dict[str, torch.Tensor]:
        if len(features) != len(self.lateral):
            raise RuntimeError(f"DepthSegFPNHeads expected {len(self.lateral)} features, got {len(features)}")
        laterals = [proj(feat.float()) for proj, feat in zip(self.lateral, features)]
        x = laterals[0]
        for idx in range(1, len(laterals)):
            x = F.interpolate(x, size=laterals[idx].shape[-2:], mode="nearest") + laterals[idx]
            x = self.smooth[idx](x)

        depth_scene = None
        out: dict[str, torch.Tensor] = {}
        if self.depth_head is not None:
            depth_feat = self.depth_fusion[0](laterals[0])
            for idx in range(1, len(laterals)):
                depth_feat = self.depth_fusion[idx](depth_feat, laterals[idx])
            depth_scene = self.depth_neck(depth_feat)
            depth = torch.sigmoid(self.depth_head(depth_scene))
            out["depth_pred"] = F.interpolate(depth, size=output_size, mode="bilinear", align_corners=False)
        if self.seg_head is not None:
            if isinstance(self.seg_head, SAMStyleMaskDecoder):
                out["seg_logits"] = self.seg_head(x, output_size)
            else:
                logits = self.seg_head(x)
                out["seg_logits"] = F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)
        if self.dino_repr_head is not None:
            repr_source = depth_scene if depth_scene is not None else x
            repr_feat = self.dino_repr_head(
                F.adaptive_avg_pool2d(repr_source.float(), output_size=(self.dino_token_grid, self.dino_token_grid))
            )
            repr_tokens = repr_feat.flatten(2).transpose(1, 2).contiguous()
            out["task_dino_tokens"] = repr_tokens
            if self.predict_depth_rgb_residual:
                out["depth_dino_tokens"] = repr_tokens
        if self.depth_rgb_code_head is not None:
            rgb_source = depth_scene if depth_scene is not None else x
            depth_rgb = torch.sigmoid(self.depth_rgb_code_head(rgb_source.float()))
            out["depth_rgb_code"] = F.interpolate(depth_rgb, size=output_size, mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        if self.depth_rgb_residual_head is not None:
            residual_source = depth_scene if depth_scene is not None else x
            residual = torch.tanh(self.depth_rgb_residual_head(residual_source.float())) * self.depth_rgb_residual_scale
            out["depth_rgb_residual"] = F.interpolate(residual, size=output_size, mode="bilinear", align_corners=False)
        if self.instance_rgb_code_head is not None:
            if image_condition is None:
                raise RuntimeError("Gen2Seg instance RGB generator requires image_condition.")
            out["inst_rgb_code"] = self.instance_rgb_code_head(
                x.float(),
                image_condition=image_condition,
                output_size=output_size,
                masks_list=batch.get("masks", None) if batch is not None else None,
                is_training=bool(is_training),
            )
        return out


class JointSceneTaskHeads(nn.Module):
    """Task-dispatched heads for joint instruction/proxy routed training."""

    def __init__(self, instance_head: nn.Module | None = None, depth_head: nn.Module | None = None) -> None:
        super().__init__()
        self.instance_head = instance_head
        self.depth_head = depth_head

    def forward(
        self,
        features: list[torch.Tensor],
        output_size: tuple[int, int],
        task: str,
        batch: dict[str, Any] | None = None,
        is_training: bool = False,
    ) -> dict[str, torch.Tensor]:
        task = str(task).lower()
        if task in {"instance_seg", "instance_segmentation", "sam_instance", "sam_seg"}:
            if self.instance_head is None:
                return {}
            if isinstance(self.instance_head, SAMInstanceSegFPNHead):
                return self.instance_head(features, output_size=output_size, batch=batch, is_training=is_training)
            return self.instance_head(features, output_size=output_size)
        if task in {"depth", "depth_seg"}:
            if self.depth_head is None:
                return {}
            return self.depth_head(features, output_size=output_size)
        return {}


class Mask2FormerSAMDecoderLayer(nn.Module):
    """Small two-way query decoder block for SAM-style mask prediction.

    SAM's mask decoder is not a plain U-Net head: mask tokens and image tokens
    exchange information. This lightweight version keeps that inductive bias
    without importing the full SAM stack.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        ffn_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        channels = int(channels)
        hidden = max(channels, int(round(channels * float(ffn_ratio))))
        self.self_attn = nn.MultiheadAttention(channels, max(1, int(num_heads)), dropout=float(dropout), batch_first=True)
        self.cross_attn = nn.MultiheadAttention(channels, max(1, int(num_heads)), dropout=float(dropout), batch_first=True)
        self.image_attn = nn.MultiheadAttention(channels, max(1, int(num_heads)), dropout=float(dropout), batch_first=True)
        self.norm_self = nn.LayerNorm(channels)
        self.norm_cross = nn.LayerNorm(channels)
        self.norm_ffn = nn.LayerNorm(channels)
        self.norm_image = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden, channels),
            nn.Dropout(float(dropout)),
        )

    def forward(self, query: torch.Tensor, image_tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual = query
        attended, _ = self.self_attn(query, query, query, need_weights=False)
        query = self.norm_self(residual + attended)
        residual = query
        attended, _ = self.cross_attn(query, image_tokens, image_tokens, need_weights=False)
        query = self.norm_cross(residual + attended)
        query = self.norm_ffn(query + self.ffn(query))
        residual = image_tokens
        attended, _ = self.image_attn(image_tokens, query, query, need_weights=False)
        image_tokens = self.norm_image(residual + attended)
        return query, image_tokens


class SAMInstanceSegFPNHead(nn.Module):
    """Mask2Former/SAM hybrid instance mask decoder.

    This branch intentionally does not use a YOLO detection head. A fixed set of
    Qwen-instruction-conditioned mask queries repeatedly attends to multi-scale
    FPN tokens, then predicts class-agnostic instance masks with SAM-style
    dynamic mask kernels.
    """

    def __init__(
        self,
        in_channels: list[int],
        fpn_channels: int = 128,
        num_queries: int = 64,
        instruction_embedding: torch.Tensor | None = None,
        token_grid: int = 32,
        num_heads: int = 4,
        decoder_layers: int = 3,
        mask_feature_channels: int | None = None,
        ffn_ratio: float = 4.0,
        dropout: float = 0.0,
        use_mask_diffusion: bool = True,
        mask_noise_min: float = 0.15,
        mask_noise_max: float = 0.65,
        mask_teacher_prob: float = 0.5,
        clip_repr_dim: int = 0,
        dino_repr_dim: int = 0,
        dino_token_grid: int = 16,
        rgb_aux_enable: bool = False,
    ) -> None:
        super().__init__()
        self.fpn_channels = int(fpn_channels)
        self.mask_feature_channels = int(mask_feature_channels or fpn_channels)
        self.num_queries = int(num_queries)
        self.token_grid = int(token_grid)
        self.use_mask_diffusion = bool(use_mask_diffusion)
        self.mask_noise_min = float(mask_noise_min)
        self.mask_noise_max = float(mask_noise_max)
        self.mask_teacher_prob = float(mask_teacher_prob)
        self.clip_repr_dim = int(clip_repr_dim)
        self.dino_repr_dim = int(dino_repr_dim)
        self.dino_token_grid = int(dino_token_grid)
        self.rgb_aux_enable = bool(rgb_aux_enable)
        self.lateral = nn.ModuleList([nn.Conv2d(ch, fpn_channels, 1) for ch in in_channels])
        self.smooth = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                )
                for _ in in_channels
            ]
        )
        self.image_proj = nn.Sequential(
            nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(fpn_channels, fpn_channels, 1),
        )
        self.mask_feature = nn.Sequential(
            nn.Conv2d(fpn_channels, self.mask_feature_channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.mask_feature_channels, self.mask_feature_channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.mask_feature_channels, self.mask_feature_channels, 1),
        )
        self.region_feature = nn.Sequential(
            nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
            nn.GroupNorm(32, fpn_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(fpn_channels, fpn_channels, 1),
        )
        self.clip_repr_head = None
        if self.clip_repr_dim > 0:
            self.clip_repr_head = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.LayerNorm(fpn_channels),
                nn.Linear(fpn_channels, fpn_channels),
                nn.GELU(),
                nn.Linear(fpn_channels, self.clip_repr_dim),
            )
        self.dino_repr_head = None
        if self.dino_repr_dim > 0:
            self.dino_repr_head = nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(fpn_channels, self.dino_repr_dim, 1),
            )
        self.rgb_aux_head = None
        if self.rgb_aux_enable:
            self.rgb_aux_head = nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                nn.GroupNorm(32, fpn_channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(fpn_channels, 3, 1),
            )
        self.mask_queries = nn.Embedding(self.num_queries, fpn_channels)
        self.mask_state_encoder = nn.Sequential(
            nn.Conv2d(1, fpn_channels, 3, padding=1),
            nn.GroupNorm(32, fpn_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
            nn.SiLU(inplace=True),
        )
        self.decoder = nn.ModuleList(
            [
                Mask2FormerSAMDecoderLayer(
                    channels=fpn_channels,
                    num_heads=int(num_heads),
                    ffn_ratio=float(ffn_ratio),
                    dropout=float(dropout),
                )
                for _ in range(max(1, int(decoder_layers)))
            ]
        )
        self.query_norm = nn.LayerNorm(fpn_channels)
        self.query_mlp = nn.Sequential(
            nn.Linear(fpn_channels, fpn_channels),
            nn.GELU(),
            nn.Linear(fpn_channels, self.mask_feature_channels),
        )
        self.obj_head = nn.Sequential(
            nn.LayerNorm(fpn_channels),
            nn.Linear(fpn_channels, fpn_channels),
            nn.GELU(),
            nn.Linear(fpn_channels, 1),
        )
        self.iou_head = nn.Sequential(
            nn.LayerNorm(fpn_channels),
            nn.Linear(fpn_channels, fpn_channels),
            nn.GELU(),
            nn.Linear(fpn_channels, fpn_channels),
            nn.GELU(),
            nn.Linear(fpn_channels, 1),
        )
        if instruction_embedding is not None:
            instruction_embedding = instruction_embedding.float()
            if instruction_embedding.ndim == 1:
                instruction_embedding = instruction_embedding.unsqueeze(0)
            self.register_buffer("instruction_embed", instruction_embedding, persistent=True)
            self.instruction_proj = nn.Sequential(
                nn.LayerNorm(int(instruction_embedding.shape[-1])),
                nn.Linear(int(instruction_embedding.shape[-1]), fpn_channels),
            )
        else:
            self.instruction_embed = None
            self.instruction_proj = None

    def _build_noisy_mask_state(
        self,
        batch: dict[str, Any] | None,
        bsz: int,
        output_size: tuple[int, int],
        device: torch.device,
        dtype: torch.dtype,
        is_training: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h, w = int(output_size[0]), int(output_size[1])
        mask_prob = torch.full((bsz, self.num_queries, h, w), 0.5, device=device, dtype=torch.float32)
        valid = torch.zeros((bsz, self.num_queries), device=device, dtype=torch.bool)
        if batch is not None and is_training and "masks" in batch:
            sigma_min = min(self.mask_noise_min, self.mask_noise_max)
            sigma_max = max(self.mask_noise_min, self.mask_noise_max)
            for b in range(bsz):
                if torch.rand((), device=device) > float(self.mask_teacher_prob):
                    continue
                gt_masks = batch["masks"][b].to(device).float()
                if gt_masks.numel() == 0 or int(gt_masks.shape[0]) == 0:
                    continue
                if gt_masks.shape[-2:] != (h, w):
                    gt_masks = F.interpolate(gt_masks.unsqueeze(1), size=(h, w), mode="nearest").squeeze(1)
                num = min(int(gt_masks.shape[0]), self.num_queries)
                perm = torch.randperm(int(gt_masks.shape[0]), device=device)[:num]
                gt_sel = gt_masks[perm].clamp(0.0, 1.0)
                sigma = torch.empty((num, 1, 1), device=device).uniform_(sigma_min, sigma_max)
                noisy = (gt_sel + sigma * torch.randn_like(gt_sel)).clamp(1e-4, 1.0 - 1e-4)
                mask_prob[b, :num] = noisy
                valid[b, :num] = True
        mask_logits = torch.logit(mask_prob.clamp(1e-4, 1.0 - 1e-4)).to(dtype=dtype)
        return mask_logits, valid

    def forward(
        self,
        features: list[torch.Tensor],
        output_size: tuple[int, int],
        batch: dict[str, Any] | None = None,
        is_training: bool = False,
    ) -> dict[str, torch.Tensor]:
        if len(features) != len(self.lateral):
            raise RuntimeError(f"SAMInstanceSegFPNHead expected {len(self.lateral)} features, got {len(features)}")
        laterals = [proj(feat.float()) for proj, feat in zip(self.lateral, features)]
        fused_features: list[torch.Tensor] = []
        x = self.smooth[0](laterals[0])
        fused_features.append(x)
        for idx in range(1, len(laterals)):
            x = F.interpolate(x, size=laterals[idx].shape[-2:], mode="nearest") + laterals[idx]
            x = self.smooth[idx](x)
            fused_features.append(x)

        bsz = int(x.shape[0])
        dense = self.mask_feature(x.float())
        region_feature = self.region_feature(x.float())
        image_tokens_per_scale: list[torch.Tensor] = []
        for idx, feat in enumerate(fused_features):
            scale_grid = max(4, self.token_grid // (2 ** max(0, len(fused_features) - idx - 1)))
            tokens = F.adaptive_avg_pool2d(self.image_proj(feat.float()), (scale_grid, scale_grid))
            image_tokens_per_scale.append(tokens.flatten(2).transpose(1, 2))
        query = self.mask_queries.weight.unsqueeze(0).expand(bsz, -1, -1)
        noisy_mask_logits: torch.Tensor | None = None
        noisy_valid: torch.Tensor | None = None
        if self.use_mask_diffusion:
            noisy_mask_logits, noisy_valid = self._build_noisy_mask_state(
                batch=batch,
                bsz=bsz,
                output_size=output_size,
                device=x.device,
                dtype=query.dtype,
                is_training=bool(is_training),
            )
            noisy_low = F.interpolate(
                torch.sigmoid(noisy_mask_logits).flatten(0, 1).unsqueeze(1).float(),
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            mask_state = self.mask_state_encoder(noisy_low).flatten(2).mean(dim=2).view(bsz, self.num_queries, -1)
            query = query + mask_state.to(query.dtype)
        if self.instruction_embed is not None and self.instruction_proj is not None:
            instr = self.instruction_embed.to(device=x.device, dtype=x.dtype)
            if instr.shape[0] == 1:
                instr = instr.expand(bsz, -1)
            query = query + self.instruction_proj(instr.float()).unsqueeze(1).to(query.dtype)
        query_tokens = query.float()
        for layer_idx, layer in enumerate(self.decoder):
            scale_idx = layer_idx % len(image_tokens_per_scale)
            image_tokens = image_tokens_per_scale[scale_idx].float()
            query_tokens, image_tokens = layer(query_tokens, image_tokens)
            image_tokens_per_scale[scale_idx] = image_tokens
        query_tokens = self.query_norm(query_tokens)
        kernels = self.query_mlp(query_tokens)
        lowres_mask_logits = torch.einsum("bqc,bchw->bqhw", kernels, dense) / (self.mask_feature_channels**0.5)
        mask_delta_logits = F.interpolate(lowres_mask_logits, size=output_size, mode="bilinear", align_corners=False)
        mask_logits = mask_delta_logits
        if noisy_mask_logits is not None:
            mask_logits = noisy_mask_logits.float() + mask_delta_logits.float()
        out = {
            "inst_mask_logits": mask_logits,
            "inst_mask_delta_logits": mask_delta_logits,
            "inst_obj_logits": self.obj_head(query_tokens).squeeze(-1),
            "inst_iou_logits": self.iou_head(query_tokens).squeeze(-1),
            "inst_tokens": query_tokens,
            "inst_region_feature": region_feature,
            "inst_noisy_mask_logits": noisy_mask_logits if noisy_mask_logits is not None else mask_delta_logits.new_zeros(mask_delta_logits.shape),
            "inst_noisy_mask_valid": noisy_valid if noisy_valid is not None else torch.zeros((bsz, self.num_queries), device=x.device, dtype=torch.bool),
            **({"inst_clip_repr": self.clip_repr_head(region_feature.float())} if self.clip_repr_head is not None else {}),
            **(
                {
                    "inst_dino_tokens": self.dino_repr_head(
                        F.adaptive_avg_pool2d(region_feature.float(), output_size=(self.dino_token_grid, self.dino_token_grid))
                    )
                    .flatten(2)
                    .transpose(1, 2)
                    .contiguous()
                }
                if self.dino_repr_head is not None
                else {}
            ),
        }
        if self.rgb_aux_head is not None:
            rgb_aux = torch.sigmoid(self.rgb_aux_head(x.float()))
            out["inst_rgb_aux"] = F.interpolate(rgb_aux, size=output_size, mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        return out


class InstructionFeatureAdapter(nn.Module):
    """Lightweight instruction adapter inserted into frozen decoder features."""

    def __init__(
        self,
        channels: int,
        instruction_embedding: torch.Tensor,
        bottleneck_ratio: int = 4,
        init_scale: float = 1e-3,
    ) -> None:
        super().__init__()
        channels = int(channels)
        hidden = max(16, channels // max(1, int(bottleneck_ratio)))
        instruction_embedding = instruction_embedding.float()
        if instruction_embedding.ndim == 1:
            instruction_embedding = instruction_embedding.unsqueeze(0)
        self.register_buffer("instruction_embed", instruction_embedding, persistent=True)
        instr_dim = int(instruction_embedding.shape[-1])
        groups = min(32, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        self.norm = nn.GroupNorm(groups, channels)
        self.film = nn.Sequential(
            nn.LayerNorm(instr_dim),
            nn.Linear(instr_dim, channels * 2),
        )
        self.adapter = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
        )
        self.res_scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        instr = self.instruction_embed.to(device=x.device, dtype=x.dtype)
        if instr.shape[0] == 1:
            instr = instr.expand(x.shape[0], -1)
        gamma, beta = self.film(instr.float()).to(dtype=dtype).chunk(2, dim=1)
        gamma = torch.tanh(gamma).view(x.shape[0], x.shape[1], 1, 1)
        beta = beta.view(x.shape[0], x.shape[1], 1, 1)
        y = self.norm(x.float()).to(dtype=dtype)
        y = y * (1.0 + 0.1 * gamma) + beta
        return x + self.res_scale.to(dtype=dtype) * self.adapter(y)


class YoloWorldRawDetectionDataset(Dataset):
    """COCO-style RGB detection dataset with on-the-fly RAW Bayer synthesis."""

    def __init__(
        self,
        image_root: str | Path,
        annotation_file: str | Path,
        image_size: int = 512,
        split: str = "train",
        val_ratio: float = 0.01,
        seed: int = 123,
        max_images: int = 0,
        pattern: str = "mixed",
        gaussian_sigma_range: tuple[float, float] = (0.0, 0.01),
    ) -> None:
        super().__init__()
        self.image_root = Path(image_root)
        self.annotation_file = Path(annotation_file)
        self.image_size = int(image_size)
        self.pattern = str(pattern).upper()
        self.gaussian_sigma_range = tuple(float(v) for v in gaussian_sigma_range)
        self.is_prepared_raw = False
        with open(self.annotation_file, "r", encoding="utf-8") as f:
            coco = json.load(f)
        categories = sorted(coco.get("categories", []), key=lambda item: int(item["id"]))
        self.category_ids = [int(cat["id"]) for cat in categories]
        self.cat_id_to_idx = {cat_id: idx for idx, cat_id in enumerate(self.category_ids)}
        self.class_names = [str(cat.get("name", cat["id"])) for cat in categories]
        ann_by_image: dict[int, list[dict[str, Any]]] = {}
        for ann in coco.get("annotations", []):
            if int(ann.get("iscrowd", 0)) == 1:
                continue
            bbox = ann.get("bbox", [0, 0, 0, 0])
            if len(bbox) != 4 or float(bbox[2]) <= 1 or float(bbox[3]) <= 1:
                continue
            ann_by_image.setdefault(int(ann["image_id"]), []).append(ann)
        images = [img for img in coco.get("images", []) if int(img["id"]) in ann_by_image]
        rng = np.random.default_rng(int(seed))
        order = np.arange(len(images))
        rng.shuffle(order)
        images = [images[int(i)] for i in order]
        val_count = max(1, int(round(len(images) * float(val_ratio)))) if images else 0
        if split == "val":
            images = images[:val_count]
        else:
            images = images[val_count:]
        if int(max_images) > 0:
            images = images[: int(max_images)]
        self.images = images
        self.ann_by_image = ann_by_image
        self.seed = int(seed)
        if self.images:
            first_name = str(self.images[0].get("file_name", ""))
            self.is_prepared_raw = first_name.endswith(".npy")
        self.meta_by_stem = {}
        meta_path = self.image_root.parent / "meta.jsonl" if self.is_prepared_raw and self.image_root.name == "raw_lq" else self.image_root / "meta.jsonl"
        if self.is_prepared_raw and meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    self.meta_by_stem[str(rec.get("name", Path(str(rec.get("raw_path", ""))).stem))] = rec

    def __len__(self) -> int:
        return len(self.images)

    def _load_instance_masks(self, info: dict[str, Any]) -> np.ndarray | None:
        mask_name = str(info.get("mask_file_name", ""))
        if not mask_name:
            return None
        mask_path = self.image_root / mask_name
        if not mask_path.exists() and self.is_prepared_raw:
            mask_path = self.image_root.parent / mask_name
        if not mask_path.exists():
            return None
        payload = np.load(mask_path)
        masks = payload["masks"].astype(np.float32)
        if masks.ndim != 3:
            return None
        return masks

    def _choose_pattern(self, idx: int) -> str:
        if self.pattern in {"RGGB", "QUAD_BAYER"}:
            return self.pattern
        return "QUAD_BAYER" if idx % 2 else "RGGB"

    def __getitem__(self, idx: int) -> dict[str, Any]:
        info = self.images[idx]
        path = self.image_root / str(info["file_name"])
        if self.is_prepared_raw:
            raw = np.load(path).astype(np.float32)
            if raw.ndim == 2:
                raw = raw[..., None]
            lin_path = path.parent.parent / str(info.get("lin_file_name", "") or f"lin_hq/{path.name}")
            lin = np.load(lin_path).astype(np.float32)
            stem = path.stem
            rec = self.meta_by_stem.get(stem, {})
            pattern = str(info.get("pattern", rec.get("pattern", self._choose_pattern(idx)))).upper()
            noise_meta = {"gaussian_sigma": float(rec.get("gaussian_sigma", 0.0))}
            orig_w, orig_h = int(info.get("width", raw.shape[1])), int(info.get("height", raw.shape[0]))
        else:
            image = Image.open(path).convert("RGB")
            orig_w, orig_h = image.size
            image = image.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
            srgb = np.asarray(image, dtype=np.float32) / 255.0
            lin = iptp(srgb, ccm=DEFAULT_MOBILE_CCM, gain=DEFAULT_MOBILE_GAIN, gamma=2.2, eps=1e-8)
            pattern = self._choose_pattern(idx)
            clean_raw = mosaic_quad_bayer(lin) if pattern == "QUAD_BAYER" else mosaic_rggb(lin)
            raw, noise_meta = add_gaussian_raw_noise(
                clean_raw,
                np.random.default_rng(self.seed + idx),
                sigma_range=self.gaussian_sigma_range,
            )
        boxes: list[list[float]] = []
        labels: list[int] = []
        masks: list[np.ndarray] = []
        mask_bank = self._load_instance_masks(info)
        sx = raw.shape[1] / max(float(orig_w), 1.0)
        sy = raw.shape[0] / max(float(orig_h), 1.0)
        for ann in self.ann_by_image.get(int(info["id"]), []):
            x, y, w, h = [float(v) for v in ann["bbox"]]
            x1 = max(0.0, min(self.image_size, x * sx))
            y1 = max(0.0, min(self.image_size, y * sy))
            x2 = max(0.0, min(self.image_size, (x + w) * sx))
            y2 = max(0.0, min(self.image_size, (y + h) * sy))
            if x2 <= x1 + 1 or y2 <= y1 + 1:
                continue
            cat_idx = self.cat_id_to_idx.get(int(ann["category_id"]))
            if cat_idx is None:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(cat_idx)
            if mask_bank is not None:
                mask_idx = int(ann.get("mask_index", len(masks)))
                if 0 <= mask_idx < int(mask_bank.shape[0]):
                    mask = mask_bank[mask_idx]
                    if mask.shape != raw.shape[:2]:
                        mask_t = torch.from_numpy(mask[None, None]).float()
                        mask_t = F.interpolate(mask_t, size=raw.shape[:2], mode="nearest")
                        mask = mask_t.squeeze(0).squeeze(0).numpy()
                    masks.append((mask > 0.5).astype(np.float32))
        return {
            "raw": torch.from_numpy(raw).permute(2, 0, 1).float(),
            "lin_gt": torch.from_numpy(lin).permute(2, 0, 1).float(),
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.long),
            "masks": torch.from_numpy(np.stack(masks, axis=0)).float()
            if len(masks) == len(boxes) and masks
            else torch.zeros((0, raw.shape[0], raw.shape[1]), dtype=torch.float32),
            "meta": {
                "name": str(Path(info["file_name"]).stem),
                "pattern": pattern,
                "ccm": torch.tensor(DEFAULT_MOBILE_CCM, dtype=torch.float32),
                "gain": torch.tensor(DEFAULT_MOBILE_GAIN, dtype=torch.float32),
                "gamma": torch.tensor(2.2, dtype=torch.float32),
                "eps": torch.tensor(1e-8, dtype=torch.float32),
                "gaussian_sigma": torch.tensor(float(noise_meta["gaussian_sigma"]), dtype=torch.float32),
            },
        }


def detection_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    raw = torch.stack([item["raw"] for item in batch], dim=0)
    lin_gt = torch.stack([item["lin_gt"] for item in batch], dim=0)
    meta: dict[str, Any] = {}
    for key in batch[0]["meta"]:
        values = [item["meta"][key] for item in batch]
        meta[key] = torch.stack(values, dim=0) if torch.is_tensor(values[0]) else values
    return {
        "raw": raw,
        "lin_gt": lin_gt,
        "boxes": [item["boxes"] for item in batch],
        "labels": [item["labels"] for item in batch],
        "masks": [item["masks"] for item in batch],
        "meta": meta,
    }


class LinearDepthDataset(Dataset):
    """Linear RGB + metric depth dataset without RAW Bayer input."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        crop_size: int = 512,
        val_ratio: float = 0.01,
        max_images: int = 0,
        seed: int = 123,
    ) -> None:
        super().__init__()
        self.data_root = Path(data_root)
        self.lin_dir = self.data_root / "lin_hq"
        self.depth_dir = self.data_root / "depth"
        self.crop_size = int(crop_size)
        self.split = str(split)
        self.seed = int(seed)
        if not self.lin_dir.exists():
            raise FileNotFoundError(f"Missing lin_hq directory: {self.lin_dir}")
        if not self.depth_dir.exists():
            raise FileNotFoundError(f"Missing depth directory: {self.depth_dir}")
        self.meta = {}
        meta_path = self.data_root / "meta.jsonl"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    self.meta[str(rec.get("name", ""))] = rec
        pairs = []
        for lin_path in sorted(self.lin_dir.glob("*.npy")):
            depth_path = self.depth_dir / lin_path.name
            if depth_path.exists():
                pairs.append((lin_path, depth_path))
        if not pairs:
            raise ValueError(f"No matched lin_hq/depth pairs found in {self.data_root}")
        rng = np.random.default_rng(self.seed)
        order = np.arange(len(pairs))
        rng.shuffle(order)
        pairs = [pairs[int(i)] for i in order]
        val_count = max(1, int(round(len(pairs) * float(val_ratio)))) if len(pairs) > 1 else 1
        if split == "val":
            pairs = pairs[:val_count]
        else:
            pairs = pairs[val_count:]
        if int(max_images) > 0:
            pairs = pairs[: int(max_images)]
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def _crop_pair(self, lin: np.ndarray, depth: np.ndarray, index: int) -> tuple[np.ndarray, np.ndarray]:
        h = min(int(lin.shape[0]), int(depth.shape[0]))
        w = min(int(lin.shape[1]), int(depth.shape[1]))
        h -= h % 2
        w -= w % 2
        lin = lin[:h, :w]
        depth = depth[:h, :w]
        crop = int(self.crop_size)
        if crop <= 0:
            return lin, depth
        if h < crop or w < crop:
            lin_t = torch.from_numpy(lin).permute(2, 0, 1).unsqueeze(0).float()
            depth_t = torch.from_numpy(depth[None, None]).float()
            lin = F.interpolate(lin_t, size=(crop, crop), mode="bicubic", align_corners=False).squeeze(0).permute(1, 2, 0).clamp(0, 1).numpy()
            depth = F.interpolate(depth_t, size=(crop, crop), mode="nearest").squeeze(0).squeeze(0).numpy()
            return lin, depth
        if self.split == "train":
            rng = np.random.default_rng(self.seed + index * 1009)
            y = int(rng.integers(0, h - crop + 1))
            x = int(rng.integers(0, w - crop + 1))
        else:
            y = (h - crop) // 2
            x = (w - crop) // 2
        y -= y % 2
        x -= x % 2
        return lin[y : y + crop, x : x + crop], depth[y : y + crop, x : x + crop]

    def __getitem__(self, index: int) -> dict[str, Any]:
        lin_path, depth_path = self.pairs[index]
        name = lin_path.stem
        lin = np.load(lin_path).astype(np.float32)
        depth = np.load(depth_path).astype(np.float32)
        if lin.ndim != 3 or lin.shape[-1] != 3:
            raise ValueError(f"Expected lin_hq [H,W,3], got {lin.shape} from {lin_path}")
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[..., 0]
        if depth.ndim != 2:
            raise ValueError(f"Expected depth [H,W], got {depth.shape} from {depth_path}")
        lin, depth = self._crop_pair(lin, depth, index)
        lin_t = torch.from_numpy(lin).permute(2, 0, 1).float().clamp(0.0, 1.0)
        depth_t = torch.from_numpy(depth).unsqueeze(0).float()
        rec = self.meta.get(name, {})
        meta = {
            "name": name,
            "pattern": "LINEAR_RGB",
            "ccm": torch.tensor(rec.get("ccm", DEFAULT_MOBILE_CCM), dtype=torch.float32),
            "gain": torch.tensor(rec.get("gain", DEFAULT_MOBILE_GAIN), dtype=torch.float32),
            "gamma": torch.tensor(float(rec.get("gamma", 2.2)), dtype=torch.float32),
            "eps": torch.tensor(float(rec.get("eps", 1e-8)), dtype=torch.float32),
        }
        return {
            "raw": lin_t.clone(),
            "lin_gt": lin_t,
            "depth": depth_t,
            "has_depth": torch.tensor(True),
            "meta": meta,
            "name": name,
        }


class LinearDepthDataModule(pl.LightningDataModule):
    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.cfg = cfg

    def setup(self, stage: str | None = None) -> None:
        roots = getattr(self.cfg.data, "roots", None)
        if isinstance(roots, str):
            roots = [item.strip() for item in roots.split(",") if item.strip()]
        if not roots:
            roots = [self.cfg.data.root]

        def build_split(split: str) -> Dataset:
            datasets = [
                LinearDepthDataset(
                    data_root=root,
                    split=split,
                    crop_size=int(self.cfg.data.crop_size),
                    val_ratio=float(self.cfg.data.val_ratio),
                    max_images=int(self.cfg.data.max_train_images if split == "train" else self.cfg.data.max_val_images),
                    seed=int(self.cfg.seed),
                )
                for root in roots
            ]
            return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)

        self.train_dataset = build_split("train")
        self.val_dataset = build_split("val")
        if int(os.environ.get("LOCAL_RANK", "0")) == 0:
            print(f"[data][linear-depth] roots={len(roots)} train={len(self.train_dataset)} val={len(self.val_dataset)}")

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=int(self.cfg.train.batch_size),
            shuffle=True,
            num_workers=int(self.cfg.train.num_workers),
            pin_memory=True,
            drop_last=True,
            persistent_workers=int(self.cfg.train.num_workers) > 0,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=int(self.cfg.train.val_batch_size),
            shuffle=False,
            num_workers=int(self.cfg.train.num_workers),
            pin_memory=True,
            drop_last=False,
            persistent_workers=int(self.cfg.train.num_workers) > 0,
        )


class YoloWorldRawDataModule(pl.LightningDataModule):
    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.cfg = cfg

    def setup(self, stage: str | None = None) -> None:
        det = self.cfg.detection_data
        sigma = tuple(float(v) for v in getattr(det, "gaussian_sigma_range", [0.0, 0.01]))
        roots = getattr(det, "roots", None)
        if roots is None:
            roots = [getattr(det, "image_root")]
        elif isinstance(roots, str):
            roots = [item.strip() for item in roots.split(",") if item.strip()]

        def build_split(split: str) -> Dataset:
            datasets: list[YoloWorldRawDetectionDataset] = []
            max_images = int(getattr(det, "max_train_images" if split == "train" else "max_val_images", 0))
            for root in roots:
                root_path = Path(str(root)).expanduser()
                annotation_name = str(getattr(det, "annotation_name", "instances_raw512.json"))
                annotation_file = root_path / "annotations" / annotation_name
                if not annotation_file.exists() and len(roots) == 1:
                    annotation_file = Path(str(getattr(det, "annotation_file", annotation_file))).expanduser()
                datasets.append(
                    YoloWorldRawDetectionDataset(
                        image_root=root_path,
                        annotation_file=annotation_file,
                        image_size=int(getattr(det, "image_size", 512)),
                        split=split,
                        val_ratio=float(getattr(det, "val_ratio", 0.01)),
                        seed=int(self.cfg.seed),
                        max_images=max_images,
                        pattern=str(getattr(det, "pattern", "mixed")),
                        gaussian_sigma_range=sigma,
                    )
                )
            return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)

        self.train_dataset = build_split("train")
        self.val_dataset = build_split("val")
        if int(torch.distributed.get_rank()) == 0 if torch.distributed.is_available() and torch.distributed.is_initialized() else True:
            first_dataset = self.train_dataset.datasets[0] if isinstance(self.train_dataset, ConcatDataset) else self.train_dataset
            task_tag = "instance" if "inst" in str(getattr(det, "annotation_name", "")).lower() else "det"
            print(f"[data][{task_tag}] roots={len(roots)} train={len(self.train_dataset)} val={len(self.val_dataset)} classes={len(first_dataset.class_names)}")

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=int(self.cfg.train.batch_size),
            shuffle=True,
            num_workers=int(self.cfg.train.num_workers),
            pin_memory=True,
            drop_last=True,
            persistent_workers=int(self.cfg.train.num_workers) > 0,
            collate_fn=detection_collate,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=int(self.cfg.train.val_batch_size),
            shuffle=False,
            num_workers=int(self.cfg.train.num_workers),
            pin_memory=True,
            drop_last=False,
            persistent_workers=int(self.cfg.train.num_workers) > 0,
            collate_fn=detection_collate,
        )


def tag_task_batch(batch: dict[str, Any], task: str) -> dict[str, Any]:
    batch["_task"] = str(task)
    return batch


def clone_cfg_with_data(cfg: Any, section_name: str) -> Any:
    cloned = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    section = getattr(cfg, section_name, None)
    if section is None:
        raise ValueError(f"Missing config section: {section_name}")
    cloned.data = OmegaConf.create(OmegaConf.to_container(section, resolve=True))
    return cloned


class JointDemosaicInstanceDataModule(pl.LightningDataModule):
    """Two-loader joint task batches for instruction/proxy routed training."""

    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.cfg = cfg
        self.demosaic_dm = RawLinearDataModule(cfg)
        self.instance_dm = YoloWorldRawDataModule(cfg)
        self.depth_dm = LinearDepthDataModule(clone_cfg_with_data(cfg, "depth_data")) if hasattr(cfg, "depth_data") else None

    def setup(self, stage: str | None = None) -> None:
        self.demosaic_dm.setup(stage)
        self.instance_dm.setup(stage)
        if self.depth_dm is not None:
            self.depth_dm.setup(stage)

    def train_dataloader(self):
        demo_loader = self.demosaic_dm.train_dataloader()
        inst_loader = self.instance_dm.train_dataloader()
        loaders = {"demosaic": demo_loader, "instance_seg": inst_loader}
        if self.depth_dm is not None:
            loaders["depth"] = self.depth_dm.train_dataloader()
        return loaders

    def val_dataloader(self):
        demo_loader = self.demosaic_dm.val_dataloader()
        inst_loader = self.instance_dm.val_dataloader()
        loaders = [demo_loader, inst_loader]
        if self.depth_dm is not None:
            loaders.append(self.depth_dm.val_dataloader())
        return loaders


class YoloWorldFPNHead(nn.Module):
    """Instruction-conditioned closed-set YOLO-style detection head.

    The CTMSR/EDMUNet trunk provides a RAW scene state. A Qwen instruction
    embedding modulates the features, but category prediction is a standard
    closed-set YOLO classifier instead of text-embedding similarity.
    """

    def __init__(
        self,
        in_channels: list[int],
        fpn_channels: int = 128,
        embed_dim: int = 256,
        num_classes: int = 80,
        temperature: float = 0.07,
        text_embeddings: torch.Tensor | None = None,
        instruction_embedding: torch.Tensor | None = None,
        freeze_text_embeddings: bool = True,
        dino_token_dim: int = 0,
        dino_token_grid: int = 16,
        num_scales: int = 3,
        predict_masks: bool = False,
        mask_dim: int = 32,
        mask_proto_channels: int = 128,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.temperature = float(temperature)
        self.fpn_channels = int(fpn_channels)
        self.dino_token_dim = int(dino_token_dim)
        self.dino_token_grid = int(dino_token_grid)
        self.num_scales = max(1, min(int(num_scales), len(in_channels)))
        self.predict_masks = bool(predict_masks)
        self.mask_dim = int(mask_dim)
        self.lateral = nn.ModuleList([nn.Conv2d(ch, fpn_channels, 1) for ch in in_channels])
        self.smooth = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                )
                for _ in in_channels
            ]
        )
        self.obj_heads = nn.ModuleList([nn.Conv2d(fpn_channels, 1, 1) for _ in range(self.num_scales)])
        self.box_heads = nn.ModuleList([nn.Conv2d(fpn_channels, 4, 1) for _ in range(self.num_scales)])
        self.cls_heads = nn.ModuleList([nn.Conv2d(fpn_channels, self.num_classes, 1) for _ in range(self.num_scales)])
        if self.predict_masks:
            proto_channels = int(mask_proto_channels)
            self.mask_proto = nn.Sequential(
                nn.Conv2d(fpn_channels, proto_channels, 3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(proto_channels, proto_channels, 3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(proto_channels, self.mask_dim, 1),
            )
            self.mask_coeff_heads = nn.ModuleList([nn.Conv2d(fpn_channels, self.mask_dim, 1) for _ in range(self.num_scales)])
        else:
            self.mask_proto = None
            self.mask_coeff_heads = nn.ModuleList()
        if instruction_embedding is None:
            instruction_embedding = torch.randn(1, embed_dim) * 0.02
        instruction_embedding = instruction_embedding.float()
        if instruction_embedding.ndim == 1:
            instruction_embedding = instruction_embedding.unsqueeze(0)
        self.register_buffer("instruction_embed", instruction_embedding, persistent=True)
        instr_dim = int(instruction_embedding.shape[-1])
        self.instruction_film = nn.Sequential(
            nn.LayerNorm(instr_dim),
            nn.Linear(instr_dim, fpn_channels * 2),
        )
        self.det_repr_head = None
        if self.dino_token_dim > 0:
            self.det_repr_head = nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(fpn_channels, self.dino_token_dim, 1),
            )
        # Kept for API compatibility with older detection-style configs.
        del text_embeddings, freeze_text_embeddings, embed_dim, temperature

    def text_projection_geometry_loss(self) -> torch.Tensor:
        return next(self.parameters()).sum() * 0.0

    def forward(self, features: list[torch.Tensor], output_size: tuple[int, int]) -> dict[str, torch.Tensor]:
        del output_size
        laterals = [proj(feat.float()) for proj, feat in zip(self.lateral, features)]
        x = self.smooth[0](laterals[0])
        fused = [x]
        for idx in range(1, len(laterals)):
            x = F.interpolate(x, size=laterals[idx].shape[-2:], mode="nearest") + laterals[idx]
            x = self.smooth[idx](x)
            fused.append(x)
        instr = self.instruction_embed.to(device=x.device, dtype=x.dtype)
        if instr.shape[0] == 1:
            instr = instr.expand(x.shape[0], -1)
        gamma, beta = self.instruction_film(instr.float()).to(dtype=x.dtype).chunk(2, dim=1)
        gamma = torch.tanh(gamma).view(x.shape[0], self.fpn_channels, 1, 1)
        beta = beta.view(x.shape[0], self.fpn_channels, 1, 1)
        pred_features = fused[-self.num_scales :]
        obj_logits_ms: list[torch.Tensor] = []
        box_pred_ms: list[torch.Tensor] = []
        cls_logits_ms: list[torch.Tensor] = []
        mask_coeff_ms: list[torch.Tensor] = []
        for idx, feat in enumerate(pred_features):
            feat = feat * (1.0 + 0.1 * gamma) + beta
            obj_logits = self.obj_heads[idx](feat)
            box_pred = torch.sigmoid(self.box_heads[idx](feat))
            cls_logits = self.cls_heads[idx](feat)
            obj_logits_ms.append(obj_logits)
            box_pred_ms.append(box_pred)
            cls_logits_ms.append(cls_logits)
            if self.predict_masks:
                mask_coeff_ms.append(self.mask_coeff_heads[idx](feat))

        # Keep legacy single-scale keys pointing to the finest output so preview
        # and logging code remains simple, while training uses *_ms.
        obj_logits = obj_logits_ms[-1]
        box_pred = box_pred_ms[-1]
        cls_logits = cls_logits_ms[-1]
        out = {
            "det_obj_logits": obj_logits,
            "det_box": box_pred,
            "det_cls_logits": cls_logits,
            "det_text_align_loss": self.text_projection_geometry_loss(),
            "det_obj_logits_ms": obj_logits_ms,
            "det_box_ms": box_pred_ms,
            "det_cls_logits_ms": cls_logits_ms,
        }
        if self.predict_masks and self.mask_proto is not None:
            out["det_mask_proto"] = self.mask_proto(fused[-1])
            out["det_mask_coeff"] = mask_coeff_ms[-1]
            out["det_mask_coeff_ms"] = mask_coeff_ms
        if self.det_repr_head is not None:
            token_feat = F.adaptive_avg_pool2d(x, output_size=(self.dino_token_grid, self.dino_token_grid))
            out["det_repr_tokens"] = self.det_repr_head(token_feat).flatten(2).transpose(1, 2).contiguous()
        return out


def tensor_to_uint8(x: torch.Tensor) -> np.ndarray:
    x = torch.nan_to_num(x.detach().float(), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0).cpu()
    if x.ndim == 3:
        x = x.permute(1, 2, 0)
    arr = (x.numpy() * 255.0).round().astype(np.uint8)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return arr


def save_grid(path: Path, panels: list[tuple[str, torch.Tensor]], title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [(label, Image.fromarray(tensor_to_uint8(t)).convert("RGB")) for label, t in panels]
    width, height = images[0][1].size
    label_h = 28
    title_h = 28
    canvas = Image.new("RGB", (width * len(images), height + label_h + title_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), title, fill=(0, 0, 0))
    for idx, (label, image) in enumerate(images):
        x0 = idx * width
        draw.text((x0 + 6, title_h + 6), label, fill=(0, 0, 0))
        canvas.paste(image, (x0, title_h + label_h))
    canvas.save(path)


def first_masked_preview_index(batch: dict[str, Any], default: int = 0) -> int:
    """Pick a preview sample that actually has instance masks when available."""
    masks = batch.get("masks", None)
    if not isinstance(masks, (list, tuple)):
        return int(default)
    for idx, item in enumerate(masks):
        if torch.is_tensor(item) and item.ndim >= 3 and int(item.shape[0]) > 0:
            return int(idx)
    return int(default)


def draw_boxes_on_tensor(image: torch.Tensor, boxes: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
    arr = tensor_to_uint8(image)
    pil = Image.fromarray(arr).convert("RGB")
    draw = ImageDraw.Draw(pil)
    for idx, box in enumerate(boxes.detach().float().cpu()):
        x1, y1, x2, y2 = [float(v) for v in box.tolist()]
        draw.rectangle((x1, y1, x2, y2), outline=(255, 0, 0), width=2)
        if labels is not None and idx < int(labels.numel()):
            draw.text((x1 + 2, y1 + 2), str(int(labels[idx])), fill=(255, 255, 0))
    return torch.from_numpy(np.asarray(pil, dtype=np.float32) / 255.0).permute(2, 0, 1)


def box_iou_xyxy(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return boxes1.new_zeros((boxes1.shape[0], boxes2.shape[0]))
    lt = torch.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = torch.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = (rb - lt).clamp_min(0)
    inter = wh[..., 0] * wh[..., 1]
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp_min(0) * (boxes1[:, 3] - boxes1[:, 1]).clamp_min(0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp_min(0) * (boxes2[:, 3] - boxes2[:, 1]).clamp_min(0)
    return inter / (area1[:, None] + area2[None, :] - inter).clamp_min(1e-6)


def pairwise_ciou_xyxy(boxes1: torch.Tensor, boxes2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """CIoU for aligned xyxy boxes, returned per pair."""
    boxes1 = boxes1.float()
    boxes2 = boxes2.float()
    lt = torch.maximum(boxes1[:, :2], boxes2[:, :2])
    rb = torch.minimum(boxes1[:, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp_min(0.0)
    inter = wh[:, 0] * wh[:, 1]

    w1 = (boxes1[:, 2] - boxes1[:, 0]).clamp_min(eps)
    h1 = (boxes1[:, 3] - boxes1[:, 1]).clamp_min(eps)
    w2 = (boxes2[:, 2] - boxes2[:, 0]).clamp_min(eps)
    h2 = (boxes2[:, 3] - boxes2[:, 1]).clamp_min(eps)
    area1 = w1 * h1
    area2 = w2 * h2
    union = (area1 + area2 - inter).clamp_min(eps)
    iou = inter / union

    c1x = (boxes1[:, 0] + boxes1[:, 2]) * 0.5
    c1y = (boxes1[:, 1] + boxes1[:, 3]) * 0.5
    c2x = (boxes2[:, 0] + boxes2[:, 2]) * 0.5
    c2y = (boxes2[:, 1] + boxes2[:, 3]) * 0.5
    rho2 = (c1x - c2x).pow(2) + (c1y - c2y).pow(2)

    enc_lt = torch.minimum(boxes1[:, :2], boxes2[:, :2])
    enc_rb = torch.maximum(boxes1[:, 2:], boxes2[:, 2:])
    enc_wh = (enc_rb - enc_lt).clamp_min(eps)
    c2 = enc_wh[:, 0].pow(2) + enc_wh[:, 1].pow(2) + eps

    v = (4.0 / (math.pi**2)) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)).pow(2)
    with torch.no_grad():
        alpha = v / (1.0 - iou + v + eps)
    return iou - rho2 / c2 - alpha * v


def det_box_to_xyxy(box_pred: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
    """Convert per-cell l/t/r/b distance predictions to image xyxy boxes.

    The detection branch uses a YOLO-style dense assignment. A single GT can
    supervise multiple cells, so l/t/r/b distances from each cell center are a
    better fit than center-offset boxes.
    """
    bsz, _, gh, gw = box_pred.shape
    h, w = image_size
    yy, xx = torch.meshgrid(
        torch.arange(gh, device=box_pred.device, dtype=box_pred.dtype),
        torch.arange(gw, device=box_pred.device, dtype=box_pred.dtype),
        indexing="ij",
    )
    cx = (xx[None] + 0.5) / float(gw) * float(w)
    cy = (yy[None] + 0.5) / float(gh) * float(h)
    left = box_pred[:, 0].pow(2) * float(w)
    top = box_pred[:, 1].pow(2) * float(h)
    right = box_pred[:, 2].pow(2) * float(w)
    bottom = box_pred[:, 3].pow(2) * float(h)
    return torch.stack([cx - left, cy - top, cx + right, cy + bottom], dim=1)


def flatten_det_outputs(
    out: dict[str, Any],
    image_size: tuple[int, int],
) -> dict[str, torch.Tensor]:
    obj_list = out.get("det_obj_logits_ms", None)
    box_list = out.get("det_box_ms", None)
    cls_list = out.get("det_cls_logits_ms", None)
    coeff_list = out.get("det_mask_coeff_ms", None)
    if obj_list is None or box_list is None or cls_list is None:
        obj_list = [out["det_obj_logits"]]
        box_list = [out["det_box"]]
        cls_list = [out["det_cls_logits"]]
        coeff_list = [out["det_mask_coeff"]] if "det_mask_coeff" in out else None
    img_h, img_w = int(image_size[0]), int(image_size[1])
    obj_flat: list[torch.Tensor] = []
    box_flat: list[torch.Tensor] = []
    cls_flat: list[torch.Tensor] = []
    coeff_flat: list[torch.Tensor] = []
    xyxy_flat: list[torch.Tensor] = []
    cx_flat: list[torch.Tensor] = []
    cy_flat: list[torch.Tensor] = []
    for scale_idx, (obj_logits, box_pred, cls_logits) in enumerate(zip(obj_list, box_list, cls_list)):
        bsz, _, gh, gw = obj_logits.shape
        device = obj_logits.device
        dtype = box_pred.dtype
        yy, xx = torch.meshgrid(
            torch.arange(gh, device=device, dtype=dtype),
            torch.arange(gw, device=device, dtype=dtype),
            indexing="ij",
        )
        cell_cx = ((xx + 0.5) / float(gw) * float(img_w)).reshape(-1)
        cell_cy = ((yy + 0.5) / float(gh) * float(img_h)).reshape(-1)
        num_cells = gh * gw
        obj_flat.append(obj_logits[:, 0].reshape(bsz, num_cells))
        box_flat.append(box_pred.permute(0, 2, 3, 1).reshape(bsz, num_cells, 4))
        cls_flat.append(cls_logits.permute(0, 2, 3, 1).reshape(bsz, num_cells, cls_logits.shape[1]))
        if coeff_list is not None:
            coeff = coeff_list[scale_idx]
            coeff_flat.append(coeff.permute(0, 2, 3, 1).reshape(bsz, num_cells, coeff.shape[1]))
        xyxy_flat.append(det_box_to_xyxy(box_pred, image_size).permute(0, 2, 3, 1).reshape(bsz, num_cells, 4))
        cx_flat.append(cell_cx)
        cy_flat.append(cell_cy)
    flat = {
        "obj_logits": torch.cat(obj_flat, dim=1),
        "box_pred": torch.cat(box_flat, dim=1),
        "cls_logits": torch.cat(cls_flat, dim=1),
        "pred_xyxy": torch.cat(xyxy_flat, dim=1),
        "cell_cx": torch.cat(cx_flat, dim=0),
        "cell_cy": torch.cat(cy_flat, dim=0),
    }
    if coeff_flat:
        flat["mask_coeff"] = torch.cat(coeff_flat, dim=1)
    return flat


def multiclass_nms(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    iou_threshold: float = 0.6,
    max_detections: int = 100,
) -> torch.Tensor:
    if boxes.numel() == 0:
        return torch.empty((0,), device=boxes.device, dtype=torch.long)
    keep_all: list[torch.Tensor] = []
    for label in labels.unique():
        idxs = torch.nonzero(labels == label, as_tuple=False).flatten()
        order = scores[idxs].argsort(descending=True)
        idxs = idxs[order]
        keep: list[torch.Tensor] = []
        while int(idxs.numel()) > 0:
            cur = idxs[0]
            keep.append(cur)
            if int(idxs.numel()) == 1:
                break
            iou = box_iou_xyxy(boxes[cur : cur + 1], boxes[idxs[1:]]).squeeze(0)
            idxs = idxs[1:][iou <= float(iou_threshold)]
        if keep:
            keep_all.append(torch.stack(keep))
    if not keep_all:
        return torch.empty((0,), device=boxes.device, dtype=torch.long)
    keep_idx = torch.cat(keep_all, dim=0)
    keep_idx = keep_idx[scores[keep_idx].argsort(descending=True)]
    return keep_idx[: int(max_detections)]


def decode_yoloworld_predictions(
    out: dict[str, Any],
    image_size: tuple[int, int],
    score_threshold: float = 0.05,
    iou_threshold: float = 0.6,
    max_detections: int = 100,
) -> list[dict[str, torch.Tensor]]:
    flat = flatten_det_outputs(out, image_size)
    obj_prob = flat["obj_logits"].sigmoid()
    cls_prob = flat["cls_logits"].softmax(dim=-1)
    cls_score, labels = cls_prob.max(dim=-1)
    scores = obj_prob * cls_score
    boxes = flat["pred_xyxy"]
    h, w = int(image_size[0]), int(image_size[1])
    boxes = boxes.clone()
    boxes[..., 0::2] = boxes[..., 0::2].clamp(0.0, float(w))
    boxes[..., 1::2] = boxes[..., 1::2].clamp(0.0, float(h))
    results: list[dict[str, torch.Tensor]] = []
    for b in range(boxes.shape[0]):
        valid = scores[b] >= float(score_threshold)
        if not bool(valid.any()):
            topk = scores[b].topk(k=min(int(max_detections), int(scores.shape[1]))).indices
            valid = torch.zeros_like(scores[b], dtype=torch.bool)
            valid[topk] = True
        cand_boxes = boxes[b, valid]
        cand_scores = scores[b, valid]
        cand_labels = labels[b, valid]
        keep = multiclass_nms(
            cand_boxes,
            cand_scores,
            cand_labels,
            iou_threshold=float(iou_threshold),
            max_detections=int(max_detections),
        )
        results.append(
            {
                "boxes": cand_boxes[keep],
                "scores": cand_scores[keep],
                "labels": cand_labels[keep],
            }
        )
    return results


def detection_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, Any],
    lambda_box: float = 5.0,
    lambda_obj: float = 1.0,
    lambda_cls: float = 1.0,
    lambda_mask: float = 0.0,
    obj_neg_weight: float = 0.25,
    assign_topk: int = 10,
    assign_alpha: float = 0.5,
    assign_beta: float = 6.0,
    mask_max_pos: int = 64,
) -> dict[str, torch.Tensor]:
    img_h, img_w = int(batch["raw"].shape[-2]), int(batch["raw"].shape[-1])
    flat = flatten_det_outputs(out, (img_h, img_w))
    obj_logits_flat = flat["obj_logits"].float()
    box_pred_flat = flat["box_pred"].float()
    cls_logits_flat = flat["cls_logits"].float()
    pred_xyxy = flat["pred_xyxy"].float()
    cell_cx = flat["cell_cx"].float()
    cell_cy = flat["cell_cy"].float()
    bsz, num_cells = obj_logits_flat.shape
    device = obj_logits_flat.device
    obj_target = obj_logits_flat.new_zeros((bsz, num_cells))
    box_target = box_pred_flat.new_zeros((bsz, num_cells, 4))
    gt_xyxy_target = pred_xyxy.new_zeros((bsz, num_cells, 4))
    cls_target = torch.full((bsz, num_cells), -1, device=device, dtype=torch.long)
    mask_target_idx = torch.full((bsz, num_cells), -1, device=device, dtype=torch.long)
    assign_metric = obj_logits_flat.new_full((bsz, num_cells), -1.0)

    obj_prob = obj_logits_flat.sigmoid()
    cls_prob = cls_logits_flat.softmax(dim=-1)

    assign_topk = max(int(assign_topk), 1)
    for b in range(bsz):
        boxes = batch["boxes"][b].to(device).float()
        labels = batch["labels"][b].to(device).long()
        for gt_idx, (box, label) in enumerate(zip(boxes, labels)):
            x1, y1, x2, y2 = box
            valid = (x2 > x1) & (y2 > y1)
            if not bool(valid):
                continue
            label = label.clamp(0, cls_logits_flat.shape[-1] - 1)
            inside = (cell_cx >= x1) & (cell_cx <= x2) & (cell_cy >= y1) & (cell_cy <= y2)
            cand_idx = torch.nonzero(inside, as_tuple=False).flatten()
            if cand_idx.numel() == 0:
                cand_idx = torch.arange(num_cells, device=device)

            gt = box[None]
            iou = box_iou_xyxy(pred_xyxy[b, cand_idx], gt).squeeze(1).clamp_min(0.0)
            cls_score = cls_prob[b, cand_idx, label]
            obj_score = obj_prob[b, cand_idx]
            metric = (cls_score * obj_score).clamp_min(1e-6).pow(float(assign_alpha)) * iou.clamp_min(1e-6).pow(float(assign_beta))
            if metric.numel() == 0:
                continue
            topk = min(assign_topk, int(metric.numel()))
            top_local = torch.topk(metric, k=topk, largest=True).indices

            for local_idx in top_local:
                idx = cand_idx[local_idx]
                score = metric[local_idx].detach()
                if bool(score > assign_metric[b, idx]):
                    cx = cell_cx[idx]
                    cy = cell_cy[idx]
                    left = ((cx - x1) / max(float(img_w), 1.0)).clamp(1e-4, 1.0)
                    top = ((cy - y1) / max(float(img_h), 1.0)).clamp(1e-4, 1.0)
                    right = ((x2 - cx) / max(float(img_w), 1.0)).clamp(1e-4, 1.0)
                    bottom = ((y2 - cy) / max(float(img_h), 1.0)).clamp(1e-4, 1.0)
                    assign_metric[b, idx] = score
                    obj_target[b, idx] = iou[local_idx].detach().clamp(0.05, 1.0)
                    box_target[b, idx, 0] = torch.sqrt(left)
                    box_target[b, idx, 1] = torch.sqrt(top)
                    box_target[b, idx, 2] = torch.sqrt(right)
                    box_target[b, idx, 3] = torch.sqrt(bottom)
                    gt_xyxy_target[b, idx] = box
                    cls_target[b, idx] = label
                    mask_target_idx[b, idx] = int(gt_idx)

    pos = cls_target >= 0
    neg = ~pos
    obj_target_flat = obj_target
    if bool(pos.any()):
        loss_obj_pos = F.binary_cross_entropy_with_logits(obj_logits_flat[pos], obj_target_flat[pos])
    else:
        loss_obj_pos = obj_logits_flat.sum() * 0.0
    if bool(neg.any()):
        loss_obj_neg = F.binary_cross_entropy_with_logits(obj_logits_flat[neg], obj_target_flat[neg])
    else:
        loss_obj_neg = obj_logits_flat.sum() * 0.0
    loss_obj = loss_obj_pos + float(obj_neg_weight) * loss_obj_neg
    if bool(pos.any()):
        pred_pos_xyxy = pred_xyxy[pos]
        target_pos_xyxy = gt_xyxy_target[pos]
        pos_weight = obj_target_flat[pos].detach().clamp_min(0.05)
        ciou = pairwise_ciou_xyxy(pred_pos_xyxy, target_pos_xyxy)
        loss_box_each = 1.0 - ciou.clamp(min=-1.0, max=1.0)
        loss_box = (loss_box_each * pos_weight).sum() / pos_weight.sum().clamp_min(1e-6)
        cls_pos = cls_logits_flat[pos]
        label_pos = cls_target[pos]
        loss_cls_each = F.cross_entropy(cls_pos, label_pos, reduction="none")
        loss_cls = (loss_cls_each * pos_weight).sum() / pos_weight.sum().clamp_min(1e-6)
        pred_label = cls_pos.argmax(dim=1)
        cls_acc = (pred_label == label_pos).float().mean().detach()
    else:
        loss_box = obj_logits_flat.sum() * 0.0
        loss_cls = obj_logits_flat.sum() * 0.0
        cls_acc = obj_logits_flat.new_zeros(())
    loss_mask = obj_logits_flat.sum() * 0.0
    if (
        float(lambda_mask) > 0.0
        and "masks" in batch
        and "det_mask_proto" in out
        and "mask_coeff" in flat
        and bool(pos.any())
    ):
        proto = out["det_mask_proto"].float()
        coeff_flat = flat["mask_coeff"].float()
        mask_losses: list[torch.Tensor] = []
        for b in range(bsz):
            masks_b = batch["masks"][b].to(device).float()
            if masks_b.numel() == 0:
                continue
            pos_idx = torch.nonzero((cls_target[b] >= 0) & (mask_target_idx[b] >= 0), as_tuple=False).flatten()
            if pos_idx.numel() == 0:
                continue
            if int(mask_max_pos) > 0 and int(pos_idx.numel()) > int(mask_max_pos):
                score = assign_metric[b, pos_idx]
                keep = torch.topk(score, k=int(mask_max_pos), largest=True).indices
                pos_idx = pos_idx[keep]
            target_idx = mask_target_idx[b, pos_idx].clamp(0, masks_b.shape[0] - 1)
            target_masks = masks_b[target_idx].unsqueeze(1)
            pred_logits = torch.einsum("pd,dhw->phw", coeff_flat[b, pos_idx], proto[b]).unsqueeze(1)
            if pred_logits.shape[-2:] != target_masks.shape[-2:]:
                pred_logits = F.interpolate(pred_logits, size=target_masks.shape[-2:], mode="bilinear", align_corners=False)
            bce = F.binary_cross_entropy_with_logits(pred_logits, target_masks, reduction="none").flatten(1).mean(dim=1)
            pred_prob = pred_logits.sigmoid()
            inter = (pred_prob * target_masks).flatten(1).sum(dim=1)
            union = pred_prob.flatten(1).sum(dim=1) + target_masks.flatten(1).sum(dim=1)
            dice = 1.0 - (2.0 * inter + 1.0) / (union + 1.0)
            mask_losses.append((bce + dice).mean())
        if mask_losses:
            loss_mask = torch.stack(mask_losses).mean()
    total = (
        lambda_obj * loss_obj
        + lambda_box * loss_box
        + lambda_cls * loss_cls
        + float(lambda_mask) * loss_mask
    )
    return {
        "det": total,
        "det_obj": loss_obj.detach(),
        "det_box": loss_box.detach(),
        "det_cls": loss_cls.detach(),
        "det_mask": loss_mask.detach(),
        "det_acc": cls_acc,
        "det_pos": obj_logits_flat.new_tensor(float(pos.sum().item())),
    }


def instance_seg_loss(
    out: dict[str, torch.Tensor],
    batch: dict[str, Any],
    lambda_mask: float = 1.0,
    lambda_obj: float = 1.0,
    lambda_iou: float = 0.5,
    lambda_residual: float = 0.25,
    lambda_region_proto: float = 0.0,
    lambda_dice: float = 1.0,
    lambda_focal: float = 1.0,
    lambda_boundary: float = 0.25,
    focal_alpha: float = 0.25,
    focal_gamma: float = 2.0,
    match_size: int = 128,
    mask_aug_prob: float = 0.0,
    mask_aug_keep: float = 0.85,
) -> dict[str, torch.Tensor]:
    mask_logits = out["inst_mask_logits"].float()
    mask_delta_logits = out.get("inst_mask_delta_logits", None)
    if mask_delta_logits is not None:
        mask_delta_logits = mask_delta_logits.float()
    noisy_mask_logits = out.get("inst_noisy_mask_logits", None)
    if noisy_mask_logits is not None:
        noisy_mask_logits = noisy_mask_logits.float()
    region_feature = out.get("inst_region_feature", None)
    if region_feature is not None:
        region_feature = region_feature.float()
    query_tokens = out.get("inst_tokens", None)
    if query_tokens is not None:
        query_tokens = query_tokens.float()
    obj_logits = out["inst_obj_logits"].float()
    iou_logits = out.get("inst_iou_logits", None)
    if iou_logits is not None:
        iou_logits = iou_logits.float()
    bsz, num_queries = obj_logits.shape
    device = obj_logits.device
    obj_target = obj_logits.new_zeros((bsz, num_queries))
    iou_target = obj_logits.new_zeros((bsz, num_queries))
    loss_mask = obj_logits.sum() * 0.0
    loss_mask_dice = obj_logits.sum() * 0.0
    loss_mask_focal = obj_logits.sum() * 0.0
    loss_mask_boundary = obj_logits.sum() * 0.0
    loss_residual = obj_logits.sum() * 0.0
    loss_region_proto = obj_logits.sum() * 0.0
    metric_dice_sum = obj_logits.sum() * 0.0
    metric_iou_sum = obj_logits.sum() * 0.0
    metric_count = 0
    match_count = 0

    def boundary_map(x: torch.Tensor) -> torch.Tensor:
        return soft_boundary_map(x)

    for b in range(bsz):
        gt_masks = batch.get("masks", [])[b].to(device).float() if "masks" in batch else obj_logits.new_zeros((0, *mask_logits.shape[-2:]))
        if gt_masks.numel() == 0 or int(gt_masks.shape[0]) == 0:
            continue
        if gt_masks.shape[-2:] != mask_logits.shape[-2:]:
            gt_masks = F.interpolate(gt_masks.unsqueeze(1), size=mask_logits.shape[-2:], mode="nearest").squeeze(1)
        pred_for_match = mask_logits[b].detach()
        gt_for_match = gt_masks.detach()
        if int(match_size) > 0 and (pred_for_match.shape[-1] != int(match_size) or pred_for_match.shape[-2] != int(match_size)):
            pred_for_match = F.interpolate(pred_for_match.unsqueeze(1), size=(int(match_size), int(match_size)), mode="bilinear", align_corners=False).squeeze(1)
            gt_for_match = F.interpolate(gt_for_match.unsqueeze(1), size=(int(match_size), int(match_size)), mode="nearest").squeeze(1)
        pred_prob = pred_for_match.sigmoid().flatten(1)
        gt_flat = gt_for_match.flatten(1)
        inter = pred_prob @ gt_flat.T
        union = pred_prob.sum(dim=1, keepdim=True) + gt_flat.sum(dim=1).unsqueeze(0)
        dice_score = (2.0 * inter + 1.0) / (union + 1.0)
        num_gt = min(int(gt_masks.shape[0]), num_queries)
        matched_pred: list[int] = []
        matched_gt: list[int] = []
        score = dice_score.clone()
        for _ in range(num_gt):
            flat_idx = int(score.argmax().item())
            q = flat_idx // int(score.shape[1])
            g = flat_idx % int(score.shape[1])
            if not torch.isfinite(score[q, g]) or float(score[q, g]) < 0:
                break
            matched_pred.append(q)
            matched_gt.append(g)
            score[q, :] = -1.0
            score[:, g] = -1.0
        if not matched_pred:
            continue
        pred_idx = torch.tensor(matched_pred, device=device, dtype=torch.long)
        gt_idx = torch.tensor(matched_gt, device=device, dtype=torch.long)
        obj_target[b, pred_idx] = 1.0
        pred_logits = mask_logits[b, pred_idx].unsqueeze(1)
        target = gt_masks[gt_idx].unsqueeze(1)
        if mask_delta_logits is not None and noisy_mask_logits is not None:
            pred_delta = mask_delta_logits[b, pred_idx].unsqueeze(1)
            noisy_logits = noisy_mask_logits[b, pred_idx].unsqueeze(1)
            target_logits = torch.logit(target.clamp(1e-4, 1.0 - 1e-4))
            target_delta = (target_logits - noisy_logits).clamp(-20.0, 20.0)
            loss_residual = loss_residual + F.smooth_l1_loss(pred_delta, target_delta, reduction="mean")
        prob = pred_logits.sigmoid()
        inter_full = (prob * target).flatten(1).sum(dim=1)
        union_full = prob.flatten(1).sum(dim=1) + target.flatten(1).sum(dim=1)
        iou_full = inter_full / (union_full - inter_full).clamp_min(1.0)
        iou_target[b, pred_idx] = iou_full.detach().clamp(0.0, 1.0)
        dice = 1.0 - (2.0 * inter_full + 1.0) / (union_full + 1.0)
        dice_score_full = 1.0 - dice.detach()
        pred_hard = (prob.detach() > 0.5).float()
        target_hard = (target.detach() > 0.5).float()
        hard_inter = (pred_hard * target_hard).flatten(1).sum(dim=1)
        hard_union = (pred_hard + target_hard).clamp_max(1.0).flatten(1).sum(dim=1).clamp_min(1.0)
        metric_dice_sum = metric_dice_sum + dice_score_full.sum()
        metric_iou_sum = metric_iou_sum + (hard_inter / hard_union).sum()
        metric_count += int(dice_score_full.numel())
        bce = F.binary_cross_entropy_with_logits(pred_logits, target, reduction="none")
        pt = (prob * target + (1.0 - prob) * (1.0 - target)).clamp(1e-6, 1.0 - 1e-6)
        alpha_t = float(focal_alpha) * target + (1.0 - float(focal_alpha)) * (1.0 - target)
        focal = (alpha_t * (1.0 - pt).pow(float(focal_gamma)) * bce).flatten(1).mean(dim=1)
        boundary = F.l1_loss(boundary_map(prob), boundary_map(target), reduction="none").flatten(1).mean(dim=1)
        dice_loss = dice.mean()
        focal_loss = focal.mean()
        boundary_loss = boundary.mean()
        loss_mask_dice = loss_mask_dice + dice_loss
        loss_mask_focal = loss_mask_focal + focal_loss
        loss_mask_boundary = loss_mask_boundary + boundary_loss
        loss_mask = loss_mask + (
            float(lambda_dice) * dice_loss
            + float(lambda_focal) * focal_loss
            + float(lambda_boundary) * boundary_loss
        )
        if float(lambda_region_proto) > 0.0 and region_feature is not None and query_tokens is not None:
            feat = region_feature[b]
            proto_mask = F.interpolate(target, size=feat.shape[-2:], mode="nearest").squeeze(1)
            if float(mask_aug_prob) > 0.0 and float(mask_aug_keep) < 1.0:
                aug_gate = torch.rand((int(proto_mask.shape[0]), 1, 1), device=device) < float(mask_aug_prob)
                keep = torch.rand_like(proto_mask) < float(mask_aug_keep)
                proto_mask = torch.where(aug_gate, proto_mask * keep.float(), proto_mask)
            weight = proto_mask.unsqueeze(1)
            denom = weight.flatten(1).sum(dim=1).clamp_min(1.0).view(-1, 1)
            region_proto = (feat.unsqueeze(0) * weight).flatten(2).sum(dim=2) / denom
            query_proto = query_tokens[b, pred_idx]
            region_proto = F.normalize(region_proto, dim=1, eps=1e-6)
            query_proto = F.normalize(query_proto, dim=1, eps=1e-6)
            loss_region_proto = loss_region_proto + (1.0 - (query_proto * region_proto).sum(dim=1)).mean()
        match_count += 1
    if match_count > 0:
        loss_mask = loss_mask / float(match_count)
        loss_mask_dice = loss_mask_dice / float(match_count)
        loss_mask_focal = loss_mask_focal / float(match_count)
        loss_mask_boundary = loss_mask_boundary / float(match_count)
        loss_residual = loss_residual / float(match_count)
        loss_region_proto = loss_region_proto / float(match_count)
    loss_obj = F.binary_cross_entropy_with_logits(obj_logits, obj_target)
    loss_iou = obj_logits.sum() * 0.0
    if iou_logits is not None:
        loss_iou = F.smooth_l1_loss(torch.sigmoid(iou_logits), iou_target, reduction="mean")
    metric_dice = metric_dice_sum.detach() / float(max(1, metric_count))
    metric_fg_iou = metric_iou_sum.detach() / float(max(1, metric_count))
    total = (
        float(lambda_mask) * loss_mask
        + float(lambda_obj) * loss_obj
        + float(lambda_iou) * loss_iou
        + float(lambda_residual) * loss_residual
        + float(lambda_region_proto) * loss_region_proto
    )
    return {
        "inst": total,
        "inst_mask": loss_mask.detach(),
        "inst_mask_dice": loss_mask_dice.detach(),
        "inst_mask_focal": loss_mask_focal.detach(),
        "inst_mask_boundary": loss_mask_boundary.detach(),
        "inst_dice": metric_dice,
        "inst_fg_iou": metric_fg_iou,
        "inst_residual": loss_residual.detach(),
        "inst_region_proto": loss_region_proto.detach(),
        "inst_obj": loss_obj.detach(),
        "inst_iou": loss_iou.detach(),
        "inst_pos": obj_logits.new_tensor(float(obj_target.sum().item())),
    }


def load_class_prompts(path: str | Path, num_classes: int, prompt_format: str = "{}") -> list[str]:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    names: list[str] = []
    if isinstance(data, list):
        for item in data[:num_classes]:
            if isinstance(item, str):
                names.append(item)
            elif isinstance(item, (list, tuple)) and item:
                names.append(str(item[0]))
            elif isinstance(item, dict):
                names.append(str(item.get("name", item.get("caption", len(names)))))
    elif isinstance(data, dict):
        for key in sorted(data.keys())[:num_classes]:
            value = data[key]
            if isinstance(value, str):
                names.append(value)
            elif isinstance(value, (list, tuple)) and value:
                names.append(str(value[0]))
            else:
                names.append(str(key))
    if len(names) < num_classes:
        names.extend([f"class {idx}" for idx in range(len(names), num_classes)])
    return [str(prompt_format).format(name) for name in names[:num_classes]]


def _mean_pool_hidden(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(-1)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


def build_qwen_text_embeddings(
    prompts: list[str],
    model_path: str | Path,
    cache_path: str | Path | None,
    batch_size: int = 8,
    max_length: int = 64,
) -> torch.Tensor:
    """Encode category prompts once with local Qwen2.5-VL and cache the tensor."""
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer  # type: ignore

    model_path = str(model_path)
    cache_path = Path(cache_path) if cache_path is not None else None
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
    try:
        model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=dtype,
            device_map=None,
        )
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype=dtype,
            device_map=None,
        )
    model = model.to(device).eval()
    embeddings: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, len(prompts), int(batch_size)):
            chunk = prompts[start : start + int(batch_size)]
            tokens = tokenizer(
                chunk,
                padding=True,
                truncation=True,
                max_length=int(max_length),
                return_tensors="pt",
            )
            tokens = {key: value.to(device) for key, value in tokens.items()}
            output = model(**tokens, output_hidden_states=True, return_dict=True)
            hidden = getattr(output, "last_hidden_state", None)
            if hidden is None:
                hidden = output.hidden_states[-1]
            pooled = _mean_pool_hidden(hidden.float(), tokens["attention_mask"])
            embeddings.append(F.normalize(pooled.cpu(), dim=1, eps=1e-6))
    text_embeddings = torch.cat(embeddings, dim=0).float()
    if cache_path is not None:
        torch.save({"prompts": prompts, "text_embeddings": text_embeddings}, cache_path)
        print(f"[qwen-text] saved {tuple(text_embeddings.shape)} -> {cache_path}")
    return text_embeddings


def load_or_build_qwen_text_embeddings(cfg: Any) -> torch.Tensor | None:
    det_cfg = getattr(cfg, "detection", {})
    use_qwen = bool(getattr(det_cfg, "use_qwen_text_embeddings", False))
    if not use_qwen:
        return None
    cache_path = Path(str(getattr(det_cfg, "text_embedding_cache", "")))
    num_classes = int(getattr(det_cfg, "num_classes", 80))
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu")
        tensor = payload.get("text_embeddings", payload) if isinstance(payload, dict) else payload
        print(f"[qwen-text] loaded {tuple(tensor.shape)} from {cache_path}")
        return tensor.float()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank != 0:
        for _ in range(1800):
            if cache_path.exists():
                payload = torch.load(cache_path, map_location="cpu")
                tensor = payload.get("text_embeddings", payload) if isinstance(payload, dict) else payload
                print(f"[qwen-text] loaded {tuple(tensor.shape)} from {cache_path}")
                return tensor.float()
            time.sleep(1.0)
        raise TimeoutError(f"Timed out waiting for Qwen text embedding cache: {cache_path}")

    prompts = load_class_prompts(
        getattr(det_cfg, "class_texts_json", "/path/to/coco_class_texts.json"),
        num_classes=num_classes,
        prompt_format=str(getattr(det_cfg, "text_prompt_format", "{}")),
    )
    return build_qwen_text_embeddings(
        prompts=prompts,
        model_path=getattr(det_cfg, "qwen_model_path", "/home/newdisk/pingc/new_8T/AgentIG/package/Qwen2.5-VL"),
        cache_path=cache_path,
        batch_size=int(getattr(det_cfg, "text_batch_size", 8)),
        max_length=int(getattr(det_cfg, "text_max_length", 64)),
    )


def load_or_build_qwen_instruction_embedding(cfg: Any, task: str) -> torch.Tensor | None:
    inst_cfg = getattr(cfg, "instruction", {})
    use_qwen = bool(getattr(inst_cfg, "use_qwen", True))
    if not use_qwen:
        return None
    task = str(getattr(inst_cfg, "task", task)).lower()
    prompt_map = {
        "detection": "Detect all visible objects from the RAW Bayer scene state.",
        "det": "Detect all visible objects from the RAW Bayer scene state.",
        "yolo_world": "Detect all visible objects from the RAW Bayer scene state.",
        "yoloworld": "Detect all visible objects from the RAW Bayer scene state.",
        "instance_seg": "Segment all visible object instances from the RAW Bayer scene state.",
        "instance_segmentation": "Segment all visible object instances from the RAW Bayer scene state.",
        "yolo_world_seg": "Segment all visible object instances from the RAW Bayer scene state.",
        "yoloworld_seg": "Segment all visible object instances from the RAW Bayer scene state.",
        "demosaic": "Recover clean linear RGB from the noisy Bayer RAW observation.",
        "depth": "Estimate scene depth from the RAW Bayer scene state.",
        "segmentation": "Segment semantic regions from the RAW Bayer scene state.",
    }
    prompt = str(getattr(inst_cfg, "prompt", prompt_map.get(task, f"Perform {task} from the RAW Bayer scene state.")))
    cache_path = Path(str(getattr(inst_cfg, "embedding_cache", "")))
    if not str(cache_path):
        cache_path = Path(str(cfg.output_dir)) / f"qwen_instruction_{task}.pt"
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu")
        tensor = payload.get("text_embeddings", payload.get("instruction_embedding", payload)) if isinstance(payload, dict) else payload
        print(f"[qwen-instruction] loaded {tuple(tensor.shape)} from {cache_path}")
        return tensor.float()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank != 0:
        for _ in range(1800):
            if cache_path.exists():
                payload = torch.load(cache_path, map_location="cpu")
                tensor = payload.get("text_embeddings", payload.get("instruction_embedding", payload)) if isinstance(payload, dict) else payload
                print(f"[qwen-instruction] loaded {tuple(tensor.shape)} from {cache_path}")
                return tensor.float()
            time.sleep(1.0)
        raise TimeoutError(f"Timed out waiting for Qwen instruction embedding cache: {cache_path}")

    det_cfg = getattr(cfg, "detection", {})
    model_path = getattr(inst_cfg, "qwen_model_path", getattr(det_cfg, "qwen_model_path", "/home/newdisk/pingc/new_8T/AgentIG/package/Qwen2.5-VL"))
    embedding = build_qwen_text_embeddings(
        prompts=[prompt],
        model_path=model_path,
        cache_path=cache_path,
        batch_size=1,
        max_length=int(getattr(inst_cfg, "max_length", getattr(det_cfg, "text_max_length", 64))),
    )
    print(f"[qwen-instruction] task={task} prompt={prompt!r}")
    return embedding.float()


class CTMSRSceneHeadsLitModule(CTMSRLucidFluxLitModule):
    """Train depth/semantic heads on top of a pretrained demosaicing CTMSR."""

    def build_clip_prior(self) -> FrozenOpenCLIPPrior | None:
        clip_cfg = getattr(self.cfg, "clip_prior", {})
        if not bool(getattr(clip_cfg, "enable", False)):
            return None
        prior = FrozenOpenCLIPPrior(
            open_clip_root=str(getattr(clip_cfg, "open_clip_root", "/home/newdisk/pingc/VLU-Net")),
            model_name=str(getattr(clip_cfg, "model_name", "ViT-B-32")),
            pretrained=str(getattr(clip_cfg, "pretrained", "laion2b_s34b_b79k")),
            prior_channels=int(getattr(clip_cfg, "prior_channels", 4)),
            input_size=int(getattr(clip_cfg, "input_size", 224)),
            embed_dim=int(getattr(clip_cfg, "embed_dim", 512)),
            source=str(getattr(clip_cfg, "source", "image")),
            text_prompt=str(getattr(clip_cfg, "prompt", getattr(getattr(self.cfg, "instruction", {}), "prompt", ""))),
        )
        print(
            f"[load][clip-prior] {getattr(clip_cfg, 'model_name', 'ViT-B-32')} "
            f"source={str(getattr(clip_cfg, 'source', 'image'))} "
            f"prior_channels={int(getattr(clip_cfg, 'prior_channels', 4))}"
        )
        return prior

    def build_dino_prior(self) -> FrozenDINOv2Prior | None:
        dino_cfg = getattr(self.cfg, "dino_prior", {})
        if not bool(getattr(dino_cfg, "enable", False)):
            return None
        prior = FrozenDINOv2Prior(
            model_path=str(getattr(dino_cfg, "model_path", "/home/newdisk/pingc/new_8T/modelscope/dinov2-base")),
            input_size=int(getattr(dino_cfg, "input_size", 224)),
            hidden_size=int(getattr(dino_cfg, "hidden_size", 768)),
            token_grid=int(getattr(dino_cfg, "token_grid", 16)),
            finetune=bool(getattr(dino_cfg, "finetune", False)),
            train_last_n_blocks=int(getattr(dino_cfg, "train_last_n_blocks", 0)),
            train_norm=bool(getattr(dino_cfg, "train_norm", True)),
        )
        trainable = sum(param.numel() for param in prior.model.parameters() if param.requires_grad)
        print(
            f"[load][dino-prior] {getattr(dino_cfg, 'model_path', '/home/newdisk/pingc/new_8T/modelscope/dinov2-base')} "
            f"hidden={prior.hidden_size} grid={prior.token_grid} "
            f"finetune={prior.finetune} trainable={trainable / 1e6:.3f}M"
        )
        return prior

    def load_weights(self) -> None:
        super().load_weights()
        lora_cfg = getattr(self.cfg, "backbone_lora", {})
        if not bool(getattr(lora_cfg, "enable", False)):
            self.backbone_lora_names = []
        else:
            keywords_raw = getattr(lora_cfg, "target_keywords", ["dec", "mid"])
            if isinstance(keywords_raw, str):
                target_keywords = tuple(item.strip() for item in keywords_raw.split(",") if item.strip())
            else:
                target_keywords = tuple(str(item) for item in keywords_raw)
            self.backbone_lora_names = apply_scene_lora(
                self.model.model,
                target_keywords=target_keywords,
                rank=int(getattr(lora_cfg, "rank", 4)),
                alpha=float(getattr(lora_cfg, "alpha", 4.0)),
            )
            if int(os.environ.get("LOCAL_RANK", "0")) == 0:
                print(
                    f"[LoRA][scene] applied={len(self.backbone_lora_names)} "
                    f"rank={int(getattr(lora_cfg, 'rank', 4))} targets={target_keywords}"
                )
        scene_resume = str(getattr(getattr(self.cfg, "model", {}), "scene_resume", "")).strip()
        if scene_resume:
            prefixes_raw = getattr(getattr(self.cfg, "model", {}), "scene_resume_include_prefixes", [])
            if isinstance(prefixes_raw, str):
                include_prefixes = tuple(item.strip() for item in prefixes_raw.split(",") if item.strip())
            else:
                include_prefixes = tuple(str(item) for item in prefixes_raw)
            load_lightning_module_flexible(
                self,
                scene_resume,
                label="scene_resume",
                cond_channel_offset=int(getattr(getattr(self.cfg, "model", {}), "scene_resume_cond_offset", 0)),
                include_prefixes=include_prefixes,
            )

    def build_scene_heads(self) -> nn.Module:
        mt_cfg = getattr(self.cfg, "multitask", {})
        inst_cfg = getattr(self.cfg, "instruction", {})
        dec = self.model.model.dec
        in_channels: list[int] = []
        missing: list[str] = []
        for name in self.fpn_feature_names:
            if name not in dec:
                missing.append(name)
                continue
            channels = getattr(dec[name], "out_channels", None)
            if channels is None:
                raise ValueError(f"FPN feature block {name} has no out_channels attribute.")
            in_channels.append(int(channels))
        if missing:
            raise ValueError(f"FPN feature names not found in EDMUNet decoder: {missing}")
        task = str(getattr(mt_cfg, "task", "depth_seg")).lower()
        if task in {"demosaic", "demosaicing", "raw_demosaic", "restoration"}:
            # Keep the parent CTMSR demosaicing path intact: Qwen instruction
            # adapters are built before this method is called, and the parent
            # FPN head is used only for optional DINO/JEPA decoder tokens.
            return super().build_scene_heads()
        if task in {"joint_demosaic_instance_depth", "joint_demosaic_instseg_depth"}:
            inst_cfg2 = getattr(self.cfg, "instance_seg", {})
            clip_cfg = getattr(self.cfg, "clip_prior", {})
            dino_prior_cfg = getattr(self.cfg, "dino_prior", {})
            dino_cfg = getattr(self.cfg, "dino", {})
            if bool(getattr(dino_prior_cfg, "enable", False)) and getattr(self, "dino_prior", None) is None:
                self.dino_prior = self.build_dino_prior()
            if bool(getattr(clip_cfg, "enable", False)) and getattr(self, "clip_prior", None) is None:
                self.clip_prior = self.build_clip_prior()
            use_dino_repr_loss = bool(getattr(dino_cfg, "enable", False)) and float(getattr(self.cfg.loss, "lambda_dino", 0.0)) > 0
            instruction_embedding = load_or_build_qwen_instruction_embedding(self.cfg, task="instance_seg")
            self.instruction_adapters = nn.ModuleDict()
            if bool(getattr(inst_cfg, "inject_into_backbone", True)):
                if instruction_embedding is None:
                    raise RuntimeError("instruction.inject_into_backbone=true requires a Qwen instruction embedding.")
                for name, channels in zip(self.fpn_feature_names, in_channels):
                    self.instruction_adapters[name] = InstructionFeatureAdapter(
                        channels=channels,
                        instruction_embedding=instruction_embedding,
                        bottleneck_ratio=int(getattr(inst_cfg, "adapter_bottleneck_ratio", 4)),
                        init_scale=float(getattr(inst_cfg, "adapter_init_scale", 0.0)),
                    )
            instance_head = SAMInstanceSegFPNHead(
                in_channels=in_channels,
                fpn_channels=int(getattr(mt_cfg, "fpn_channels", 128)),
                num_queries=int(getattr(inst_cfg2, "num_queries", 64)),
                instruction_embedding=instruction_embedding,
                token_grid=int(getattr(inst_cfg2, "token_grid", 32)),
                num_heads=int(getattr(inst_cfg2, "num_heads", 4)),
                decoder_layers=int(getattr(inst_cfg2, "decoder_layers", 3)),
                mask_feature_channels=int(getattr(inst_cfg2, "mask_feature_channels", int(getattr(mt_cfg, "fpn_channels", 128)))),
                ffn_ratio=float(getattr(inst_cfg2, "ffn_ratio", 4.0)),
                dropout=float(getattr(inst_cfg2, "dropout", 0.0)),
                use_mask_diffusion=bool(getattr(inst_cfg2, "use_mask_diffusion", True)),
                mask_noise_min=float(getattr(inst_cfg2, "mask_noise_min", 0.15)),
                mask_noise_max=float(getattr(inst_cfg2, "mask_noise_max", 0.65)),
                mask_teacher_prob=float(getattr(inst_cfg2, "mask_teacher_prob", 0.5)),
                clip_repr_dim=int(getattr(clip_cfg, "embed_dim", 512)) if bool(getattr(clip_cfg, "enable", False)) else 0,
                dino_repr_dim=int(getattr(dino_cfg, "hidden_size", 768)) if use_dino_repr_loss else 0,
                dino_token_grid=int(getattr(dino_cfg, "token_grid", 16)),
                rgb_aux_enable=bool(getattr(inst_cfg2, "rgb_aux_enable", False)),
            )
            depth_head = DepthSegFPNHeads(
                in_channels=in_channels,
                fpn_channels=int(getattr(mt_cfg, "fpn_channels", 128)),
                num_seg_classes=0,
                predict_depth=True,
                predict_seg=False,
                instruction_embedding=instruction_embedding,
                dino_repr_dim=(
                    int(getattr(dino_prior_cfg, "hidden_size", 768))
                    if float(getattr(self.cfg.loss, "lambda_dino_prior_repr", 0.0)) > 0.0
                    else 0
                ),
                dino_token_grid=int(getattr(dino_prior_cfg, "token_grid", 16)),
                predict_depth_rgb_code=bool(getattr(mt_cfg, "predict_depth_rgb_code", True)),
                predict_depth_rgb_residual=False,
            )
            return JointSceneTaskHeads(instance_head=instance_head, depth_head=depth_head)
        if task in {"instance_seg", "instance_segmentation", "sam_instance", "sam_seg", "joint_demosaic_instance", "joint_demosaic_instseg"}:
            inst_cfg2 = getattr(self.cfg, "instance_seg", {})
            clip_cfg = getattr(self.cfg, "clip_prior", {})
            dino_prior_cfg = getattr(self.cfg, "dino_prior", {})
            dino_cfg = getattr(self.cfg, "dino", {})
            if bool(getattr(dino_prior_cfg, "enable", False)) and getattr(self, "dino_prior", None) is None:
                self.dino_prior = self.build_dino_prior()
            if bool(getattr(clip_cfg, "enable", False)) and getattr(self, "clip_prior", None) is None:
                self.clip_prior = self.build_clip_prior()
            use_dino_repr_loss = bool(getattr(dino_cfg, "enable", False)) and float(getattr(self.cfg.loss, "lambda_dino", 0.0)) > 0
            instruction_task = "instance_seg" if task in {"joint_demosaic_instance", "joint_demosaic_instseg"} else task
            instruction_embedding = load_or_build_qwen_instruction_embedding(self.cfg, task=instruction_task)
            self.instruction_adapters = nn.ModuleDict()
            if bool(getattr(inst_cfg, "inject_into_backbone", True)):
                if instruction_embedding is None:
                    raise RuntimeError("instruction.inject_into_backbone=true requires a Qwen instruction embedding.")
                for name, channels in zip(self.fpn_feature_names, in_channels):
                    self.instruction_adapters[name] = InstructionFeatureAdapter(
                        channels=channels,
                        instruction_embedding=instruction_embedding,
                        bottleneck_ratio=int(getattr(inst_cfg, "adapter_bottleneck_ratio", 4)),
                        init_scale=float(getattr(inst_cfg, "adapter_init_scale", 0.0)),
                    )
            if is_instance_rgb_mode(self.cfg):
                return DepthSegFPNHeads(
                    in_channels=in_channels,
                    fpn_channels=int(getattr(mt_cfg, "fpn_channels", 128)),
                    num_seg_classes=0,
                    predict_depth=False,
                    predict_seg=False,
                    instruction_embedding=instruction_embedding,
                    dino_repr_dim=(
                        int(getattr(dino_prior_cfg, "hidden_size", 768))
                        if float(getattr(self.cfg.loss, "lambda_dino_prior_repr", 0.0)) > 0.0
                        else 0
                    ),
                    dino_token_grid=int(getattr(dino_prior_cfg, "token_grid", 16)),
                    predict_depth_rgb_residual=False,
                    predict_instance_rgb_code=(
                        bool(getattr(inst_cfg2, "predict_rgb_code", True))
                        and not bool(getattr(inst_cfg2, "use_main_pred_as_rgb_code", False))
                    ),
                    instance_state_noise_min=float(getattr(inst_cfg2, "gen2seg_state_noise_min", 0.0)),
                    instance_state_noise_max=float(getattr(inst_cfg2, "gen2seg_state_noise_max", 0.25)),
                    instance_teacher_prob=float(getattr(inst_cfg2, "gen2seg_teacher_prob", 0.5)),
                )
            return SAMInstanceSegFPNHead(
                in_channels=in_channels,
                fpn_channels=int(getattr(mt_cfg, "fpn_channels", 128)),
                num_queries=int(getattr(inst_cfg2, "num_queries", 64)),
                instruction_embedding=instruction_embedding,
                token_grid=int(getattr(inst_cfg2, "token_grid", 32)),
                num_heads=int(getattr(inst_cfg2, "num_heads", 4)),
                decoder_layers=int(getattr(inst_cfg2, "decoder_layers", 3)),
                mask_feature_channels=int(getattr(inst_cfg2, "mask_feature_channels", int(getattr(mt_cfg, "fpn_channels", 128)))),
                ffn_ratio=float(getattr(inst_cfg2, "ffn_ratio", 4.0)),
                dropout=float(getattr(inst_cfg2, "dropout", 0.0)),
                use_mask_diffusion=bool(getattr(inst_cfg2, "use_mask_diffusion", True)),
                mask_noise_min=float(getattr(inst_cfg2, "mask_noise_min", 0.15)),
                mask_noise_max=float(getattr(inst_cfg2, "mask_noise_max", 0.65)),
                mask_teacher_prob=float(getattr(inst_cfg2, "mask_teacher_prob", 0.5)),
                clip_repr_dim=int(getattr(clip_cfg, "embed_dim", 512)) if bool(getattr(clip_cfg, "enable", False)) else 0,
                dino_repr_dim=int(getattr(dino_cfg, "hidden_size", 768)) if use_dino_repr_loss else 0,
                dino_token_grid=int(getattr(dino_cfg, "token_grid", 16)),
                rgb_aux_enable=bool(getattr(inst_cfg2, "rgb_aux_enable", False)),
            )
        if task in {"detection", "det", "yolo_world", "yoloworld"}:
            det_cfg = getattr(self.cfg, "detection", {})
            dino_cfg = getattr(self.cfg, "dino", {})
            dino_prior_cfg = getattr(self.cfg, "dino_prior", {})
            clip_cfg = getattr(self.cfg, "clip_prior", {})
            if bool(getattr(dino_prior_cfg, "enable", False)) and getattr(self, "dino_prior", None) is None:
                self.dino_prior = self.build_dino_prior()
            if bool(getattr(clip_cfg, "enable", False)) and getattr(self, "clip_prior", None) is None:
                self.clip_prior = self.build_clip_prior()
            instruction_embedding = load_or_build_qwen_instruction_embedding(self.cfg, task=task)
            self.instruction_adapters = nn.ModuleDict()
            if bool(getattr(inst_cfg, "inject_into_backbone", True)):
                if instruction_embedding is None:
                    raise RuntimeError("instruction.inject_into_backbone=true requires a Qwen instruction embedding.")
                for name, channels in zip(self.fpn_feature_names, in_channels):
                    self.instruction_adapters[name] = InstructionFeatureAdapter(
                        channels=channels,
                        instruction_embedding=instruction_embedding,
                        bottleneck_ratio=int(getattr(inst_cfg, "adapter_bottleneck_ratio", 4)),
                        init_scale=float(getattr(inst_cfg, "adapter_init_scale", 0.0)),
                    )
            dino_token_dim = (
                int(getattr(dino_cfg, "hidden_size", 768))
                if bool(getattr(dino_cfg, "enable", False)) and float(getattr(self.cfg.loss, "lambda_dino", 0.0)) > 0
                else 0
            )
            return YoloWorldFPNHead(
                in_channels=in_channels,
                fpn_channels=int(getattr(mt_cfg, "fpn_channels", 128)),
                embed_dim=int(getattr(det_cfg, "embed_dim", 256)),
                num_classes=int(getattr(det_cfg, "num_classes", 80)),
                temperature=float(getattr(det_cfg, "temperature", 0.07)),
                text_embeddings=None,
                instruction_embedding=instruction_embedding,
                freeze_text_embeddings=bool(getattr(det_cfg, "freeze_text_embeddings", True)),
                dino_token_dim=dino_token_dim,
                dino_token_grid=int(getattr(dino_cfg, "token_grid", 16)),
                num_scales=int(getattr(det_cfg, "num_scales", 3)),
                predict_masks=bool(getattr(det_cfg, "predict_masks", False)),
                mask_dim=int(getattr(det_cfg, "mask_dim", 32)),
                mask_proto_channels=int(getattr(det_cfg, "mask_proto_channels", 128)),
            )
        self.instruction_adapters = nn.ModuleDict()
        instruction_embedding = None
        dino_prior_cfg = getattr(self.cfg, "dino_prior", {})
        clip_cfg = getattr(self.cfg, "clip_prior", {})
        if bool(getattr(dino_prior_cfg, "enable", False)) and getattr(self, "dino_prior", None) is None:
            self.dino_prior = self.build_dino_prior()
        if bool(getattr(clip_cfg, "enable", False)) and getattr(self, "clip_prior", None) is None:
            self.clip_prior = self.build_clip_prior()
        if bool(getattr(inst_cfg, "use_qwen", False)):
            instruction_embedding = load_or_build_qwen_instruction_embedding(self.cfg, task=str(getattr(inst_cfg, "task", task)))
        self.instruction_adapters = nn.ModuleDict()
        if bool(getattr(inst_cfg, "inject_into_backbone", False)):
            if instruction_embedding is None:
                raise RuntimeError("instruction.inject_into_backbone=true requires a Qwen instruction embedding.")
            for name, channels in zip(self.fpn_feature_names, in_channels):
                self.instruction_adapters[name] = InstructionFeatureAdapter(
                    channels=channels,
                    instruction_embedding=instruction_embedding,
                    bottleneck_ratio=int(getattr(inst_cfg, "adapter_bottleneck_ratio", 4)),
                    init_scale=float(getattr(inst_cfg, "adapter_init_scale", 0.0)),
                )
        return DepthSegFPNHeads(
            in_channels=in_channels,
            fpn_channels=int(getattr(mt_cfg, "fpn_channels", 128)),
            num_seg_classes=int(getattr(mt_cfg, "num_seg_classes", 40)),
            predict_depth=bool(getattr(mt_cfg, "predict_depth", True)),
            predict_seg=bool(getattr(mt_cfg, "predict_seg", True)),
            seg_head_type=str(getattr(mt_cfg, "seg_head_type", "conv")),
            instruction_embedding=instruction_embedding,
            sam_token_grid=int(getattr(mt_cfg, "sam_token_grid", 32)),
            sam_num_heads=int(getattr(mt_cfg, "sam_num_heads", 4)),
            dino_repr_dim=(
                int(getattr(dino_prior_cfg, "hidden_size", 768))
                if float(getattr(self.cfg.loss, "lambda_dino_prior_repr", 0.0)) > 0.0
                else 0
            ),
            dino_token_grid=int(getattr(dino_prior_cfg, "token_grid", 16)),
            predict_depth_rgb_code=bool(getattr(mt_cfg, "predict_depth_rgb_code", False)),
            predict_depth_rgb_residual=bool(getattr(mt_cfg, "predict_depth_rgb_residual", False)),
            depth_rgb_residual_scale=float(getattr(mt_cfg, "depth_rgb_residual_scale", 0.25)),
        )

    def _register_fpn_hooks(self) -> None:
        if self.scene_heads is None:
            return

        def make_hook(name: str):
            def hook(_module, _inputs, output):
                adapted = output
                adapters = getattr(self, "instruction_adapters", None)
                active_task = str(getattr(self, "_active_task", "")).lower()
                adapter_enabled = active_task not in {"demosaic", "demosaicing", "raw_demosaic", "restoration"}
                if adapter_enabled and adapters is not None and name in adapters:
                    adapted = adapters[name](output)
                self._fpn_feature_cache[name] = adapted
                inject_main = bool(getattr(getattr(self.cfg, "instruction", {}), "inject_into_main_path", False))
                # By default this remains a side branch so restoration output is
                # preserved. Task-specific finetuning can opt into returning the
                # adapted feature, which lets the instruction reshape the
                # downstream U-Net decoder representation itself.
                return adapted if inject_main else output

            return hook

        for name in self.fpn_feature_names:
            self.model.model.dec[name].register_forward_hook(make_hook(name))

    def freeze_modules(self) -> None:
        train_full_model = bool(getattr(getattr(self.cfg, "multitask", {}), "train_full_model", False))
        lora_enabled = bool(getattr(getattr(self.cfg, "backbone_lora", {}), "enable", False))
        unified_ft_cfg = getattr(getattr(self.cfg, "unified_base", {}), "finetune", {})
        finetune_unified_base = bool(getattr(unified_ft_cfg, "enable", False))
        if self.swinir is not None:
            self.swinir.eval().requires_grad_(False)
        if self.unified_base is not None:
            self.unified_base.eval().requires_grad_(False)
            if finetune_unified_base:
                prefixes = [str(item) for item in getattr(unified_ft_cfg, "trainable_prefixes", [])]
                if not prefixes:
                    prefixes = ["backbone.output_conv", "backbone.upsample", "backbone.final_conv"]
                self.unified_base.train()
                for name, param in self.unified_base.named_parameters():
                    if any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes):
                        param.requires_grad_(True)
                trainable = sum(param.numel() for param in self.unified_base.parameters() if param.requires_grad)
                print(f"[finetune][unified_base] trainable={trainable / 1e6:.3f}M prefixes={prefixes}", flush=True)
        if train_full_model:
            self.model.train().requires_grad_(True)
            if self.raw_condition_projector is not None:
                self.raw_condition_projector.train().requires_grad_(True)
        else:
            self.model.eval().requires_grad_(False)
            if self.raw_condition_projector is not None:
                self.raw_condition_projector.eval().requires_grad_(False)
        if lora_enabled:
            for name, param in self.model.named_parameters():
                if "lora_" in name:
                    param.requires_grad_(True)
        if getattr(self, "instruction_adapters", None) is not None:
            self.instruction_adapters.train().requires_grad_(True)
        if self.scene_heads is not None:
            self.scene_heads.train().requires_grad_(True)

    def on_train_epoch_start(self) -> None:
        train_full_model = bool(getattr(getattr(self.cfg, "multitask", {}), "train_full_model", False))
        unified_ft_cfg = getattr(getattr(self.cfg, "unified_base", {}), "finetune", {})
        finetune_unified_base = bool(getattr(unified_ft_cfg, "enable", False))
        if self.swinir is not None:
            self.swinir.eval()
        if self.unified_base is not None:
            self.unified_base.train(mode=finetune_unified_base)
        if getattr(self, "clip_prior", None) is not None:
            self.clip_prior.model.eval().requires_grad_(False)
        if getattr(self, "dino_prior", None) is not None:
            self.dino_prior.set_train_mode()
        self.model.train(mode=train_full_model)
        if self.raw_condition_projector is not None:
            self.raw_condition_projector.train(mode=train_full_model)
        if getattr(self, "instruction_adapters", None) is not None:
            self.instruction_adapters.train()
        if self.scene_heads is not None:
            self.scene_heads.train()

    def _task_from_batch(self, batch: dict[str, Any]) -> str:
        task = batch.get("_task", None)
        if isinstance(task, (list, tuple)) and task:
            task = task[0]
        if task is None:
            task = getattr(getattr(self.cfg, "multitask", {}), "task", "depth_seg")
        return str(task).lower()

    def _proxy_route_condition(self, cond_low: torch.Tensor, task: str) -> torch.Tensor:
        router_cfg = getattr(self.cfg, "proxy_router", {})
        if not bool(getattr(router_cfg, "enable", False)):
            return cond_low
        raw_channels = int(getattr(router_cfg, "raw_proxy_channels", 52))
        semantic_channels = int(getattr(router_cfg, "semantic_proxy_channels", 768))
        total_channels = int(getattr(router_cfg, "total_channels", raw_channels + semantic_channels))
        demosaic_tasks = {"demosaic", "demosaicing", "raw_demosaic", "restoration"}
        semantic_tasks = {"instance_seg", "instance_segmentation", "sam_instance", "sam_seg", "segmentation", "depth"}
        task = str(task).lower()
        if cond_low.shape[1] == total_channels:
            return cond_low
        if task in demosaic_tasks:
            if int(cond_low.shape[1]) != raw_channels:
                raise RuntimeError(f"Demosaic proxy has {cond_low.shape[1]} channels, expected {raw_channels}")
            pad = cond_low.new_zeros((cond_low.shape[0], semantic_channels, *cond_low.shape[-2:]))
            return torch.cat([cond_low, pad], dim=1)
        if task in semantic_tasks:
            if int(cond_low.shape[1]) != semantic_channels:
                raise RuntimeError(f"Semantic proxy has {cond_low.shape[1]} channels, expected {semantic_channels}")
            pad = cond_low.new_zeros((cond_low.shape[0], raw_channels, *cond_low.shape[-2:]))
            return torch.cat([pad, cond_low], dim=1)
        raise RuntimeError(f"Unsupported proxy-routed task: {task}")

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        active_task = self._task_from_batch(batch)
        self._active_task = active_task
        input_mode = str(getattr(getattr(self.cfg, "input", {}), "mode", "raw")).lower()
        if bool(getattr(getattr(self.cfg, "proxy_router", {}), "enable", False)):
            if active_task in {"demosaic", "demosaicing", "raw_demosaic", "restoration"}:
                input_mode = "raw"
            elif active_task in {"instance_seg", "instance_segmentation", "sam_instance", "sam_seg", "segmentation", "depth"}:
                input_mode = "linear_gt"
        use_linear_input = input_mode in {"linear", "linear_gt", "lin_gt", "rgb_linear"}
        raw = batch["raw"].float().clamp(0.0, 1.0)
        if use_linear_input:
            image = batch["lin_gt"].float().clamp(0.0, 1.0)
            raw_preview = image
            image_base = image
        else:
            patterns = patterns_from_batch(batch, int(raw.shape[0]))
            raw_preview = raw_preview_from_patterns(raw, patterns)
            image_base = self.get_image_base(raw, patterns)
        scale = int(self.cfg.model.scale)
        if raw_preview.shape[-2] % scale != 0 or raw_preview.shape[-1] % scale != 0:
            raise RuntimeError(f"Input spatial size {tuple(raw_preview.shape[-2:])} must be divisible by model.scale={scale}")
        cond_size = (raw_preview.shape[-2] // scale, raw_preview.shape[-1] // scale)
        if use_linear_input:
            input_cfg = getattr(self.cfg, "input", {})
            use_pixel_cond = bool(getattr(input_cfg, "use_pixel_unshuffle_condition", True))
            cond_parts = []
            if use_pixel_cond:
                cond_parts.append(F.pixel_unshuffle(image_base, downscale_factor=scale) * 2.0 - 1.0)
            clip_target = None
            dino_target_tokens = None
            prior_image = None
            if getattr(self, "dino_prior", None) is not None:
                prior_image = ptp_from_meta(image_base, batch["meta"], input_range="0,1", output_range="0,1").clamp(0.0, 1.0)
                dino_prior, dino_target_tokens = self.dino_prior(prior_image, cond_size=cond_size)
                cond_parts.append(dino_prior.to(device=image_base.device, dtype=image_base.dtype))
            elif getattr(self, "clip_prior", None) is not None:
                clip_prior, clip_target = self.clip_prior(image_base, cond_size=cond_size)
                if str(getattr(self.clip_prior, "source", "image")).lower() not in {"text", "language", "prompt"}:
                    prior_image = image_base
                cond_parts.append(clip_prior.to(device=image_base.device, dtype=image_base.dtype))
            if not cond_parts:
                raise RuntimeError("Linear input mode requires at least one condition source. Enable input.use_pixel_unshuffle_condition or clip_prior/dino_prior.")
        else:
            patterns = patterns_from_batch(batch, int(raw.shape[0]))
            raw_low = self.build_raw_low_condition(raw, cond_size, patterns)
            cond_parts = [raw_low]
            if self.use_image_base:
                image_base_low = F.pixel_unshuffle(image_base, downscale_factor=scale)
                cond_parts.append(image_base_low)
            clip_target = None
            dino_target_tokens = None
        cond_low = torch.cat(cond_parts, dim=1)
        cond_low = self._proxy_route_condition(cond_low, active_task)
        expected_cond_channels = int(self.cfg.model.cond_channels)
        if cond_low.shape[1] != expected_cond_channels:
            raise RuntimeError(f"cond_low has {cond_low.shape[1]} channels, expected {expected_cond_channels}")
        x_m11 = raw_preview * 2.0 - 1.0
        lq_m11 = cond_low if use_linear_input else cond_low.clamp(0.0, 1.0) * 2.0 - 1.0
        sigma = torch.full((raw.shape[0],), float(self.cfg.model.sigma_train), device=raw.device, dtype=x_m11.dtype)
        self._fpn_feature_cache.clear()
        pred_m11 = self.model(x_m11, sigma=sigma, lq=lq_m11)
        pred = ((pred_m11 + 1.0) * 0.5).clamp(0.0, 1.0)
        if pred.shape != batch["lin_gt"].shape:
            raise RuntimeError(f"pred shape {tuple(pred.shape)} must match lin_gt {tuple(batch['lin_gt'].shape)}")
        result = {
            "pred": pred,
            "raw_preview": raw_preview,
            "image_base": image_base,
            "swinir_base": image_base,
            "cond_low": cond_low,
        }
        if use_linear_input and prior_image is not None:
            result["prior_image_srgb"] = prior_image
        if clip_target is not None:
            result["clip_target"] = clip_target
        if dino_target_tokens is not None:
            result["dino_target_tokens"] = dino_target_tokens
        if self.scene_heads is not None:
            missing = [name for name in self.fpn_feature_names if name not in self._fpn_feature_cache]
            if missing:
                raise RuntimeError(f"Missing FPN features from EDMUNet hooks: {missing}")
            features = [self._fpn_feature_cache[name] for name in self.fpn_feature_names]
            if isinstance(self.scene_heads, JointSceneTaskHeads):
                result.update(self.scene_heads(features, output_size=raw.shape[-2:], task=active_task, batch=batch, is_training=self.training))
            elif isinstance(self.scene_heads, SAMInstanceSegFPNHead):
                result.update(self.scene_heads(features, output_size=raw.shape[-2:], batch=batch, is_training=self.training))
            elif isinstance(self.scene_heads, DepthSegFPNHeads):
                result.update(
                    self.scene_heads(
                        features,
                        output_size=raw.shape[-2:],
                        image_condition=result["image_base"],
                        batch=batch,
                        is_training=self.training,
                    )
                )
            else:
                result.update(self.scene_heads(features, output_size=raw.shape[-2:]))
            if active_task in {"instance_seg", "instance_segmentation", "sam_instance", "sam_seg"} and is_instance_rgb_mode(self.cfg) and "inst_rgb_code" in result:
                if not bool(getattr(getattr(self.cfg, "instance_seg", {}), "use_main_pred_as_rgb_code", False)):
                    result["pred_base"] = result["pred"]
                    result["demosaic_pred"] = result["pred"]
                    result["gen2seg_image_condition"] = result["image_base"]
                    result["pred"] = result["inst_rgb_code"].to(result["pred"].dtype).clamp(0.0, 1.0)
            if "depth_rgb_residual" in result:
                result["pred_base"] = result["pred"]
                result["pred"] = (result["pred"] + result["depth_rgb_residual"].to(result["pred"].dtype)).clamp(0.0, 1.0)
        return result

    def compute_losses(self, out: dict[str, torch.Tensor], batch: dict[str, Any], need_srgb: bool = False) -> dict[str, torch.Tensor]:
        del need_srgb
        base = out["pred"].float()
        zero = base.sum() * 0.0
        active_task = self._task_from_batch(batch)
        is_demosaic_task = active_task in {"demosaic", "demosaicing", "raw_demosaic", "restoration"}
        is_instance_task = active_task in {"instance_seg", "instance_segmentation", "sam_instance", "sam_seg"}
        use_image_losses = not bool(getattr(getattr(self.cfg, "proxy_router", {}), "enable", False)) or is_demosaic_task
        loss_lin = zero
        loss_srgb = zero
        loss_lpips = zero
        loss_edge = zero
        loss_dino = zero
        loss_depth = zero
        loss_depth_grad = zero
        loss_seg_ce = zero
        loss_seg_dice = zero
        loss_clip_repr = zero
        loss_dino_prior_repr = zero
        depth_mae = zero.detach()
        depth_metrics = {
            "depth_absrel": zero.detach(),
            "depth_sqrel": zero.detach(),
            "depth_rmse": zero.detach(),
            "depth_rmse_log": zero.detach(),
            "depth_delta1": zero.detach(),
            "depth_delta2": zero.detach(),
            "depth_delta3": zero.detach(),
        }
        seg_acc = zero.detach()
        det_losses = {
            "det": zero,
            "det_obj": zero.detach(),
            "det_box": zero.detach(),
            "det_cls": zero.detach(),
            "det_mask": zero.detach(),
            "det_acc": zero.detach(),
            "det_pos": zero.detach(),
            "det_text_align": zero.detach(),
        }
        inst_losses = {
            "inst": zero,
            "inst_mask": zero.detach(),
            "inst_rgb": zero.detach(),
            "inst_rgb_aux": zero.detach(),
            "inst_rgb_aux_edge": zero.detach(),
            "inst_rgb_aux_mae": zero.detach(),
            "inst_rgb_edge": zero.detach(),
            "inst_rgb_mae": zero.detach(),
            "inst_gen2seg_embed": zero.detach(),
            "inst_dice": zero.detach(),
            "inst_fg_iou": zero.detach(),
            "inst_mask_dice": zero.detach(),
            "inst_mask_focal": zero.detach(),
            "inst_mask_boundary": zero.detach(),
            "inst_residual": zero.detach(),
            "inst_region_proto": zero.detach(),
            "inst_obj": zero.detach(),
            "inst_iou": zero.detach(),
            "inst_pos": zero.detach(),
        }

        gt = batch["lin_gt"].float().clamp(0.0, 1.0)
        pred_rgb = base.clamp(0.0, 1.0)
        if use_image_losses and float(getattr(self.cfg.loss, "lambda_lin", 0.0)) > 0:
            if str(getattr(self.cfg.loss, "recon_type", "charbonnier")).lower() == "charbonnier":
                loss_lin = charbonnier_loss(pred_rgb, gt)
            else:
                loss_lin = F.l1_loss(pred_rgb, gt)
        if use_image_losses and float(getattr(self.cfg.loss, "lambda_edge", 0.0)) > 0:
            loss_edge = edge_loss(pred_rgb, gt)
        need_srgb = (
            (use_image_losses and float(getattr(self.cfg.loss, "lambda_srgb", 0.0)) > 0)
            or (use_image_losses and float(getattr(self.cfg.loss, "lambda_lpips", 0.0)) > 0)
            or float(getattr(self.cfg.loss, "lambda_dino", 0.0)) > 0
        )
        srgb_pred = None
        srgb_gt = None
        if need_srgb:
            srgb_pred = ptp_from_meta(pred_rgb, batch["meta"], input_range="0,1", output_range="0,1")
            srgb_gt = ptp_from_meta(gt, batch["meta"], input_range="0,1", output_range="0,1")
        if use_image_losses and float(getattr(self.cfg.loss, "lambda_srgb", 0.0)) > 0:
            assert srgb_pred is not None and srgb_gt is not None
            loss_srgb = F.l1_loss(srgb_pred, srgb_gt)
        if use_image_losses and float(getattr(self.cfg.loss, "lambda_lpips", 0.0)) > 0:
            if self.lpips_model is None:
                raise RuntimeError("lambda_lpips > 0 but LPIPS model is not initialized.")
            assert srgb_pred is not None and srgb_gt is not None
            loss_lpips = self.lpips_model(
                srgb_pred.float().clamp(0.0, 1.0) * 2.0 - 1.0,
                srgb_gt.float().clamp(0.0, 1.0) * 2.0 - 1.0,
            ).mean()
        if float(getattr(self.cfg.loss, "lambda_dino", 0.0)) > 0 and (use_image_losses or is_instance_task):
            if self.dino_model is None:
                raise RuntimeError("lambda_dino > 0 but DINO model is not initialized.")
            assert srgb_pred is not None and srgb_gt is not None
            if "det_repr_tokens" in out:
                with torch.no_grad():
                    target_tokens = self.dino_patch_tokens(srgb_gt.clamp(0.0, 1.0))
                pred_tokens = out["det_repr_tokens"].float()
                if pred_tokens.shape != target_tokens.shape:
                    raise RuntimeError(f"det_repr_tokens shape {tuple(pred_tokens.shape)} must match DINO target {tuple(target_tokens.shape)}")
                dino_cfg = getattr(self.cfg, "dino", {})
                mask = random_token_mask(
                    batch_size=int(pred_tokens.shape[0]),
                    num_tokens=int(pred_tokens.shape[1]),
                    mask_ratio=float(getattr(dino_cfg, "mask_ratio", 0.4)),
                    device=pred_tokens.device,
                )
                loss_dino = dino_patch_jepa_loss(
                    pred_tokens,
                    target_tokens,
                    mask=mask,
                    loss_type=str(getattr(dino_cfg, "loss_type", "smooth_l1")),
                )
            elif "inst_dino_tokens" in out:
                with torch.no_grad():
                    target_tokens = self.dino_patch_tokens(srgb_gt.clamp(0.0, 1.0))
                pred_tokens = out["inst_dino_tokens"].float()
                if pred_tokens.shape != target_tokens.shape:
                    raise RuntimeError(f"inst_dino_tokens shape {tuple(pred_tokens.shape)} must match DINO target {tuple(target_tokens.shape)}")
                dino_cfg = getattr(self.cfg, "dino", {})
                mask = random_token_mask(
                    batch_size=int(pred_tokens.shape[0]),
                    num_tokens=int(pred_tokens.shape[1]),
                    mask_ratio=float(getattr(dino_cfg, "mask_ratio", 0.4)),
                    device=pred_tokens.device,
                )
                loss_dino = dino_patch_jepa_loss(
                    pred_tokens,
                    target_tokens,
                    mask=mask,
                    loss_type=str(getattr(dino_cfg, "loss_type", "smooth_l1")),
                )
            else:
                # Fallback for non-detection heads. Detection uses det_repr_tokens so
                # DINO supervises only the task head while the scene backbone remains frozen.
                loss_dino = self.dino_repr_loss(srgb_pred.clamp(0.0, 1.0), srgb_gt.clamp(0.0, 1.0))

        if "depth" in batch and str(getattr(getattr(self.cfg, "multitask", {}), "task", "")).lower() in {"depth", "depth_seg"}:
            depth_rgb_pred = out.get("depth_rgb_code", out["pred"]).float().clamp(0.0, 1.0)
            depth_rgb_target, depth_target, depth_mask = vision_banana_depth_to_rgb(batch["depth"].float())
            if "has_depth" in batch:
                depth_mask = depth_mask * batch["has_depth"].to(depth_mask.device).float().view(-1, 1, 1, 1)
            if float(depth_mask.sum()) > 0:
                if "depth_pred" in out:
                    depth_pred_code = out["depth_pred"].float().clamp(1e-6, 1.0 - 1e-6)
                    depth_pred_metric_train = vision_banana_u_to_depth(depth_pred_code)
                    depth_metric_train = torch.nan_to_num(batch["depth"].float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(1e-6)
                    loss_depth = (
                        float(getattr(self.cfg.loss, "lambda_depth_silog", 1.0))
                        * masked_silog_loss(
                            depth_pred_metric_train,
                            depth_metric_train,
                            depth_mask,
                            variance_focus=float(getattr(self.cfg.loss, "depth_silog_variance_focus", 0.85)),
                        )
                    )
                    regression_type = str(getattr(self.cfg.loss, "depth_regression_type", "berhu")).lower()
                    if regression_type == "l1":
                        loss_depth_reg = masked_l1_loss(depth_pred_metric_train, depth_metric_train, depth_mask)
                    else:
                        loss_depth_reg = masked_berhu_loss(depth_pred_metric_train, depth_metric_train, depth_mask)
                    loss_depth = loss_depth + float(getattr(self.cfg.loss, "lambda_depth_regression", 0.5)) * loss_depth_reg
                else:
                    depth_pred_code = vision_banana_rgb_to_u(depth_rgb_pred)
                    depth_pred_metric_train = vision_banana_u_to_depth(depth_pred_code)
                    depth_metric_train = torch.nan_to_num(batch["depth"].float(), nan=0.0, posinf=0.0, neginf=0.0).clamp_min(1e-6)
                    loss_depth = masked_silog_loss(depth_pred_metric_train, depth_metric_train, depth_mask)
                if "depth_rgb_code" in out:
                    rgb_mask = depth_mask.expand_as(depth_rgb_pred)
                    rgb_diff = torch.sqrt((depth_rgb_pred - depth_rgb_target).pow(2) + 1e-6)
                    loss_depth_rgb_aux = (rgb_diff * rgb_mask).sum() / rgb_mask.sum().clamp_min(1.0)
                    loss_depth = loss_depth + float(getattr(self.cfg.loss, "lambda_depth_rgb_aux", 0.2)) * loss_depth_rgb_aux
                loss_depth_grad = masked_depth_gradient_loss(depth_pred_metric_train, depth_metric_train, depth_mask)
                depth_pred_metric = vision_banana_u_to_depth(depth_pred_code).detach()
                depth_metric = torch.nan_to_num(batch["depth"].float(), nan=0.0, posinf=0.0, neginf=0.0)
                depth_mae = ((depth_pred_metric - depth_metric).abs() * depth_mask).sum().detach() / depth_mask.sum().detach().clamp_min(1.0)
                depth_metrics = depth_metric_values(depth_pred_metric, depth_metric, depth_mask)

        if "seg_logits" in out and "seg" in batch:
            logits = out["seg_logits"].float()
            target = batch["seg"].long().to(logits.device)
            mt_cfg = getattr(self.cfg, "multitask", {})
            ignore_index = int(getattr(mt_cfg, "ignore_index", 255))
            label_offset = int(getattr(mt_cfg, "seg_label_offset", 0))
            if label_offset:
                valid_offset = target != ignore_index
                target = torch.where(valid_offset, target - label_offset, target)
            if "has_seg" in batch:
                has_seg = batch["has_seg"].to(logits.device).bool().view(-1, 1, 1)
                target = torch.where(has_seg, target, torch.full_like(target, ignore_index))
            valid = target != ignore_index
            if bool(valid.any()):
                loss_seg_ce = F.cross_entropy(logits, target.clamp_min(0), ignore_index=ignore_index)
                loss_seg_dice = segmentation_dice_loss(logits, target, ignore_index=ignore_index)
                pred_cls = logits.argmax(dim=1)
                seg_acc = (pred_cls[valid] == target[valid]).float().mean().detach()

        if "det_obj_logits" in out and "boxes" in batch and "labels" in batch:
            det_losses = detection_loss(
                out,
                batch,
                lambda_box=float(getattr(self.cfg.loss, "lambda_det_box", 5.0)),
                lambda_obj=float(getattr(self.cfg.loss, "lambda_det_obj", 1.0)),
                lambda_cls=float(getattr(self.cfg.loss, "lambda_det_cls", 1.0)),
                lambda_mask=float(getattr(self.cfg.loss, "lambda_det_mask", 0.0)),
                obj_neg_weight=float(getattr(self.cfg.loss, "det_obj_neg_weight", 0.25)),
                assign_topk=int(getattr(self.cfg.loss, "det_assign_topk", 10)),
                assign_alpha=float(getattr(self.cfg.loss, "det_assign_alpha", 0.5)),
                assign_beta=float(getattr(self.cfg.loss, "det_assign_beta", 6.0)),
                mask_max_pos=int(getattr(self.cfg.loss, "det_mask_max_pos", 64)),
            )
            if "det_text_align_loss" in out:
                det_losses["det_text_align"] = out["det_text_align_loss"].float()
        if is_instance_task and is_instance_rgb_mode(self.cfg) and "masks" in batch:
            inst_rgb_pred = out["pred"].float().clamp(0.0, 1.0)
            rgb_losses = instance_rgb_code_loss(inst_rgb_pred, batch["masks"], self.cfg, zero)
            inst_losses = {
                "inst": rgb_losses["total"],
                "inst_mask": rgb_losses["rgb"].detach(),
                "inst_rgb": rgb_losses["rgb"].detach(),
                "inst_rgb_aux": zero.detach(),
                "inst_rgb_aux_edge": zero.detach(),
                "inst_rgb_aux_mae": zero.detach(),
                "inst_rgb_edge": rgb_losses["rgb_edge"].detach(),
                "inst_rgb_mae": rgb_losses["rgb_mae"],
                "inst_gen2seg_embed": rgb_losses["gen2seg_embed"].detach(),
                "inst_dice": rgb_losses["dice_score"],
                "inst_fg_iou": rgb_losses["fg_iou"],
                "inst_mask_dice": rgb_losses["mask_dice"].detach(),
                "inst_mask_focal": rgb_losses["mask_focal"].detach(),
                "inst_mask_boundary": rgb_losses["mask_boundary"].detach(),
                "inst_residual": zero.detach(),
                "inst_region_proto": zero.detach(),
                "inst_obj": rgb_losses["fg_iou"],
                "inst_iou": rgb_losses["fg_iou"],
                "inst_pos": rgb_losses["pos"],
            }
        if is_instance_task and "inst_mask_logits" in out and "masks" in batch:
            inst_losses = instance_seg_loss(
                out,
                batch,
                lambda_mask=float(getattr(self.cfg.loss, "lambda_inst_mask", 1.0)),
                lambda_obj=float(getattr(self.cfg.loss, "lambda_inst_obj", 1.0)),
                lambda_iou=float(getattr(self.cfg.loss, "lambda_inst_iou", 0.5)),
                lambda_residual=float(getattr(self.cfg.loss, "lambda_inst_residual", 0.25)),
                lambda_region_proto=float(getattr(self.cfg.loss, "lambda_inst_region_proto", 0.0)),
                lambda_dice=float(getattr(self.cfg.loss, "lambda_inst_mask_dice", 1.0)),
                lambda_focal=float(getattr(self.cfg.loss, "lambda_inst_mask_focal", 1.0)),
                lambda_boundary=float(getattr(self.cfg.loss, "lambda_inst_mask_boundary", 0.25)),
                focal_alpha=float(getattr(self.cfg.loss, "inst_focal_alpha", 0.25)),
                focal_gamma=float(getattr(self.cfg.loss, "inst_focal_gamma", 2.0)),
                match_size=int(getattr(self.cfg.loss, "inst_match_size", 128)),
                mask_aug_prob=float(getattr(self.cfg.loss, "inst_region_mask_aug_prob", 0.0)) if self.training else 0.0,
                mask_aug_keep=float(getattr(self.cfg.loss, "inst_region_mask_aug_keep", 0.85)),
            )
        if is_instance_task and "inst_rgb_aux" in out and "masks" in batch:
            aux_losses = instance_rgb_code_loss(out["inst_rgb_aux"], batch["masks"], self.cfg, zero)
            aux_weight = float(getattr(self.cfg.loss, "lambda_inst_rgb_aux", 0.2))
            inst_losses["inst"] = inst_losses["inst"] + aux_weight * aux_losses["total"]
            inst_losses["inst_rgb_aux"] = aux_losses["rgb"].detach()
            inst_losses["inst_rgb_aux_edge"] = aux_losses["rgb_edge"].detach()
            inst_losses["inst_rgb_aux_mae"] = aux_losses["rgb_mae"]
        if "inst_clip_repr" in out and "clip_target" in out and float(getattr(self.cfg.loss, "lambda_clip_repr", 0.0)) > 0:
            pred_clip = F.normalize(out["inst_clip_repr"].float(), dim=1, eps=1e-6)
            target_clip = F.normalize(out["clip_target"].float().detach(), dim=1, eps=1e-6)
            loss_clip_repr = (1.0 - (pred_clip * target_clip).sum(dim=1)).mean()
        if (
            ("inst_dino_tokens" in out or "depth_dino_tokens" in out or "task_dino_tokens" in out)
            and "dino_target_tokens" in out
            and float(getattr(self.cfg.loss, "lambda_dino_prior_repr", 0.0)) > 0
        ):
            if "inst_dino_tokens" in out:
                token_key = "inst_dino_tokens"
            elif "depth_dino_tokens" in out:
                token_key = "depth_dino_tokens"
            else:
                token_key = "task_dino_tokens"
            pred_tokens = F.normalize(out[token_key].float(), dim=-1, eps=1e-6)
            target_tokens = F.normalize(out["dino_target_tokens"].float().detach(), dim=-1, eps=1e-6)
            if pred_tokens.shape != target_tokens.shape:
                raise RuntimeError(f"{token_key} shape {tuple(pred_tokens.shape)} != DINO target {tuple(target_tokens.shape)}")
            loss_dino_prior_repr = F.smooth_l1_loss(pred_tokens, target_tokens, reduction="mean")

        total = (
            float(getattr(self.cfg.loss, "lambda_lin", 0.0)) * loss_lin
            + float(getattr(self.cfg.loss, "lambda_srgb", 0.0)) * loss_srgb
            + float(getattr(self.cfg.loss, "lambda_lpips", 0.0)) * loss_lpips
            + float(getattr(self.cfg.loss, "lambda_edge", 0.0)) * loss_edge
            + float(getattr(self.cfg.loss, "lambda_dino", 0.0)) * loss_dino
            + float(getattr(self.cfg.loss, "lambda_depth", 1.0)) * loss_depth
            + float(getattr(self.cfg.loss, "lambda_depth_grad", 0.5)) * loss_depth_grad
            + float(getattr(self.cfg.loss, "lambda_seg", 1.0)) * loss_seg_ce
            + float(getattr(self.cfg.loss, "lambda_seg_dice", 0.5)) * loss_seg_dice
            + float(getattr(self.cfg.loss, "lambda_det", 1.0)) * det_losses["det"]
            + float(getattr(self.cfg.loss, "lambda_det_text_align", 0.05)) * det_losses["det_text_align"]
            + float(getattr(self.cfg.loss, "lambda_inst", 1.0)) * inst_losses["inst"]
            + float(getattr(self.cfg.loss, "lambda_clip_repr", 0.0)) * loss_clip_repr
            + float(getattr(self.cfg.loss, "lambda_dino_prior_repr", 0.0)) * loss_dino_prior_repr
        )
        return {
            "loss": total,
            "lin": loss_lin.detach(),
            "srgb": loss_srgb.detach(),
            "lpips": loss_lpips.detach(),
            "edge": loss_edge.detach(),
            "dino": loss_dino.detach(),
            "depth": loss_depth.detach(),
            "depth_grad": loss_depth_grad.detach(),
            "depth_mae": depth_mae,
            **depth_metrics,
            "seg": loss_seg_ce.detach(),
            "seg_dice": loss_seg_dice.detach(),
            "seg_acc": seg_acc,
            "clip_repr": loss_clip_repr.detach(),
            "dino_prior_repr": loss_dino_prior_repr.detach(),
            **{key: value.detach() if torch.is_tensor(value) else value for key, value in det_losses.items()},
            **{key: value.detach() if torch.is_tensor(value) else value for key, value in inst_losses.items()},
        }

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        if isinstance(batch, dict) and "demosaic" in batch and "instance_seg" in batch:
            joint_cfg = getattr(self.cfg, "joint", {})
            train_mode = str(getattr(joint_cfg, "train_mode", "all")).lower()
            if train_mode in {"alternate", "round_robin", "single"}:
                task_order = list(getattr(joint_cfg, "task_order", ["demosaic", "instance_seg", "depth"]))
                task_order = [str(t) for t in task_order if str(t) in batch]
                if not task_order:
                    task_order = ["demosaic", "instance_seg"] + (["depth"] if "depth" in batch else [])
                task_name = task_order[int(self.global_step) % len(task_order)]
                task_batch = tag_task_batch(batch[task_name], task_name)
                out = self(task_batch)
                losses = self.compute_losses(out, task_batch)
                task_weight = {
                    "demosaic": float(getattr(joint_cfg, "lambda_demosaic", 1.0)),
                    "instance_seg": float(getattr(joint_cfg, "lambda_instance", 1.0)),
                    "depth": float(getattr(joint_cfg, "lambda_depth", 1.0)),
                }.get(task_name, 1.0)
                total = task_weight * losses["loss"]
                batch_size = int(task_batch["raw"].shape[0])
                self.log("train/joint_loss", total.detach(), prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                if task_name == "demosaic":
                    psnr_lin = psnr_pt(out["pred"].float().clamp(0.0, 1.0), task_batch["lin_gt"].float().clamp(0.0, 1.0)).mean()
                    self.log("train/task_demosaic_loss", losses["loss"], prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_demosaic_psnr_lin", psnr_lin, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_demosaic_lin", losses["lin"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_demosaic_srgb", losses["srgb"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_demosaic_edge", losses["edge"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_demosaic_lpips", losses["lpips"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_demosaic_dino", losses["dino"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_demosaic_prior_repr", losses["dino_prior_repr"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                elif task_name == "instance_seg":
                    self.log("train/task_inst_loss", losses["inst"], prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_inst_dice", losses["inst_dice"], prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_inst_fg_iou", losses["inst_fg_iou"], prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_inst_mask_dice_loss", losses["inst_mask_dice"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_inst_mask_focal", losses["inst_mask_focal"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_inst_mask_boundary", losses["inst_mask_boundary"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_inst_rgb_aux", losses["inst_rgb_aux"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_inst_dino", losses["dino"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                elif task_name == "depth":
                    self.log("train/task_depth_loss", losses["depth"], prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_depth_grad", losses["depth_grad"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_depth_absrel", losses["depth_absrel"], prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_depth_rmse", losses["depth_rmse"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_depth_delta1", losses["depth_delta1"], prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                    self.log("train/task_depth_prior_repr", losses["dino_prior_repr"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
                step = int(self.global_step) + 1
                if self.trainer.is_global_zero and (step == 1 or step % int(self.cfg.train.log_every) == 0):
                    msg = (
                        f"[train][joint-alt][step={step}] "
                        f"task={task_name} "
                        f"weighted_loss={float(total.detach().cpu()):.4f} "
                        f"raw_loss={float(losses['loss'].detach().cpu()):.4f} "
                        f"w={task_weight:.3f}"
                    )
                    if task_name == "demosaic":
                        psnr_lin_value = float(psnr_lin.detach().cpu())
                        msg += (
                            f" lin={float(losses['lin'].detach().cpu()):.4f}"
                            f" psnr_lin={psnr_lin_value:.2f}"
                            f" srgb={float(losses['srgb'].detach().cpu()):.4f}"
                            f" edge={float(losses['edge'].detach().cpu()):.4f}"
                            f" lpips={float(losses['lpips'].detach().cpu()):.4f}"
                            f" dino={float(losses['dino'].detach().cpu()):.4f}"
                            f" prior={float(losses['dino_prior_repr'].detach().cpu()):.4f}"
                        )
                    elif task_name == "instance_seg":
                        msg += (
                            f" inst={float(losses['inst'].detach().cpu()):.4f}"
                            f" dice={float(losses['inst_dice'].detach().cpu()):.3f}"
                            f" fg_iou={float(losses['inst_fg_iou'].detach().cpu()):.3f}"
                            f" dice_loss={float(losses['inst_mask_dice'].detach().cpu()):.4f}"
                            f" focal={float(losses['inst_mask_focal'].detach().cpu()):.4f}"
                            f" boundary={float(losses['inst_mask_boundary'].detach().cpu()):.4f}"
                            f" rgb_aux={float(losses['inst_rgb_aux'].detach().cpu()):.4f}"
                            f" dino={float(losses['dino'].detach().cpu()):.4f}"
                        )
                    elif task_name == "depth":
                        msg += (
                            f" depth={float(losses['depth'].detach().cpu()):.4f}"
                            f" grad={float(losses['depth_grad'].detach().cpu()):.4f}"
                            f" absrel={float(losses['depth_absrel'].detach().cpu()):.3f}"
                            f" rmse={float(losses['depth_rmse'].detach().cpu()):.3f}"
                            f" delta1={float(losses['depth_delta1'].detach().cpu()):.3f}"
                            f" prior={float(losses['dino_prior_repr'].detach().cpu()):.4f}"
                        )
                    print(msg, flush=True)
                preview_every = int(getattr(self.cfg.train, "preview_steps", 0))
                if self.trainer.is_global_zero and preview_every > 0 and step % preview_every == 0:
                    self.save_scene_preview(task_batch, out, losses, step, f"train_{task_name}")
                return total

            demo_batch = tag_task_batch(batch["demosaic"], "demosaic")
            inst_batch = tag_task_batch(batch["instance_seg"], "instance_seg")
            demo_out = self(demo_batch)
            demo_losses = self.compute_losses(demo_out, demo_batch)
            inst_out = self(inst_batch)
            inst_losses = self.compute_losses(inst_out, inst_batch)
            depth_losses = None
            depth_bs = 0
            if "depth" in batch:
                depth_batch = tag_task_batch(batch["depth"], "depth")
                depth_out = self(depth_batch)
                depth_losses = self.compute_losses(depth_out, depth_batch)
                depth_bs = int(depth_batch["raw"].shape[0])
            demo_w = float(getattr(joint_cfg, "lambda_demosaic", 1.0))
            inst_w = float(getattr(joint_cfg, "lambda_instance", 1.0))
            depth_w = float(getattr(joint_cfg, "lambda_depth", 1.0))
            total = demo_w * demo_losses["loss"] + inst_w * inst_losses["loss"]
            if depth_losses is not None:
                total = total + depth_w * depth_losses["loss"]
            demo_bs = int(demo_batch["raw"].shape[0])
            inst_bs = int(inst_batch["raw"].shape[0])
            self.log("train/joint_loss", total.detach(), prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=demo_bs + inst_bs + depth_bs)
            self.log("train/demosaic_loss", demo_losses["loss"], prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=demo_bs)
            self.log("train/demosaic_lin", demo_losses["lin"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=demo_bs)
            self.log("train/demosaic_lpips", demo_losses["lpips"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=demo_bs)
            self.log("train/demosaic_dino", demo_losses["dino"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=demo_bs)
            self.log("train/inst_loss", inst_losses["inst"], prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=inst_bs)
            self.log("train/inst_dice", inst_losses["inst_dice"], prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=inst_bs)
            self.log("train/inst_fg_iou", inst_losses["inst_fg_iou"], prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=inst_bs)
            self.log("train/inst_mask_dice_loss", inst_losses["inst_mask_dice"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=inst_bs)
            self.log("train/inst_rgb_aux", inst_losses["inst_rgb_aux"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=inst_bs)
            if depth_losses is not None:
                self.log("train/depth_loss", depth_losses["depth"], prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=depth_bs)
                self.log("train/depth_absrel", depth_losses["depth_absrel"], prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=depth_bs)
                self.log("train/depth_rmse", depth_losses["depth_rmse"], prog_bar=False, on_step=True, on_epoch=True, sync_dist=True, batch_size=depth_bs)
                self.log("train/depth_delta1", depth_losses["depth_delta1"], prog_bar=True, on_step=True, on_epoch=True, sync_dist=True, batch_size=depth_bs)
            step = int(self.global_step) + 1
            if self.trainer.is_global_zero and (step == 1 or step % int(self.cfg.train.log_every) == 0):
                msg = (
                    f"[train][joint][step={step}] "
                    f"loss={float(total.detach().cpu()):.4f} "
                    f"demo={float(demo_losses['loss'].detach().cpu()):.4f} "
                    f"lin={float(demo_losses['lin'].detach().cpu()):.4f} "
                    f"lpips={float(demo_losses['lpips'].detach().cpu()):.4f} "
                    f"inst={float(inst_losses['inst'].detach().cpu()):.4f} "
                    f"dice={float(inst_losses['inst_dice'].detach().cpu()):.3f} "
                    f"fg_iou={float(inst_losses['inst_fg_iou'].detach().cpu()):.3f}"
                )
                if depth_losses is not None:
                    msg += (
                        f" depth={float(depth_losses['depth'].detach().cpu()):.4f} "
                        f"absrel={float(depth_losses['depth_absrel'].detach().cpu()):.3f} "
                        f"delta1={float(depth_losses['depth_delta1'].detach().cpu()):.3f}"
                    )
                print(msg, flush=True)
            preview_every = int(getattr(self.cfg.train, "preview_steps", 0))
            if self.trainer.is_global_zero and preview_every > 0 and step % preview_every == 0:
                self.save_scene_preview(demo_batch, demo_out, demo_losses, step, "train_demosaic")
                self.save_scene_preview(inst_batch, inst_out, inst_losses, step, "train_inst")
                if "depth" in batch and depth_losses is not None:
                    self.save_scene_preview(depth_batch, depth_out, depth_losses, step, "train_depth")
            return total

        out = self(batch)
        losses = self.compute_losses(out, batch)
        batch_size = int(batch["raw"].shape[0])
        task = str(getattr(getattr(self.cfg, "multitask", {}), "task", "depth_seg")).lower()
        inst_rgb_mode = task in {"instance_seg", "instance_segmentation", "sam_instance", "sam_seg"} and is_instance_rgb_mode(self.cfg)
        if inst_rgb_mode:
            prog_keys = {"loss", "inst", "inst_rgb", "inst_mask_dice", "inst_mask_focal", "inst_mask_boundary", "inst_dice", "inst_fg_iou", "dino_prior_repr"}
            log_keys = ("loss", "inst", "inst_rgb", "inst_gen2seg_embed", "inst_rgb_edge", "inst_rgb_mae", "inst_mask_dice", "inst_mask_focal", "inst_mask_boundary", "inst_dice", "inst_fg_iou", "inst_pos", "dino_prior_repr")
        elif task in {"instance_seg", "instance_segmentation", "sam_instance", "sam_seg"}:
            prog_keys = {"loss", "inst", "inst_mask", "inst_mask_dice", "inst_mask_focal", "inst_mask_boundary", "inst_dice", "inst_fg_iou", "inst_region_proto", "inst_obj", "inst_iou", "inst_rgb_aux", "dino"}
            log_keys = ("loss", "inst", "inst_mask", "inst_mask_dice", "inst_mask_focal", "inst_mask_boundary", "inst_dice", "inst_fg_iou", "inst_residual", "inst_region_proto", "inst_obj", "inst_iou", "inst_pos", "inst_rgb_aux", "inst_rgb_aux_edge", "inst_rgb_aux_mae", "dino")
        elif task in {"detection", "det", "yolo_world", "yoloworld"}:
            prog_keys = {"loss", "det", "det_obj", "det_box", "det_cls", "dino"}
            log_keys = ("loss", "det", "det_obj", "det_box", "det_cls", "det_mask", "det_text_align", "det_acc", "det_pos", "dino")
        elif task in {"demosaic", "demosaicing", "raw_demosaic", "restoration"}:
            prog_keys = {"loss", "lin", "srgb", "lpips", "edge", "dino"}
            log_keys = ("loss", "lin", "srgb", "lpips", "edge", "dino", "clip_repr")
        elif task in {"depth", "depth_seg"}:
            prog_keys = {"loss", "depth", "depth_grad", "depth_mae", "depth_absrel", "depth_rmse", "depth_delta1", "dino_prior_repr"}
            log_keys = ("loss", "depth", "depth_grad", "depth_mae", "depth_absrel", "depth_sqrel", "depth_rmse", "depth_rmse_log", "depth_delta1", "depth_delta2", "depth_delta3", "dino_prior_repr")
        else:
            prog_keys = {"loss", "lin", "srgb", "edge", "dino", "dino_prior_repr", "depth", "depth_grad", "depth_mae", "seg", "seg_dice", "seg_acc"}
            log_keys = ("loss", "lin", "srgb", "edge", "dino", "clip_repr", "dino_prior_repr", "depth", "depth_grad", "depth_mae", "seg", "seg_dice", "seg_acc", "det", "det_obj", "det_box", "det_cls", "det_mask", "det_text_align", "det_acc", "det_pos", "inst", "inst_mask", "inst_mask_dice", "inst_mask_focal", "inst_mask_boundary", "inst_residual", "inst_region_proto", "inst_obj", "inst_iou", "inst_pos")
        for key in log_keys:
            self.log(f"train/{key}", losses[key], prog_bar=key in prog_keys, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
        step = int(self.global_step) + 1
        if (
            task not in {"demosaic", "demosaicing", "raw_demosaic", "restoration"}
            and self.trainer.is_global_zero
            and (step == 1 or step % int(self.cfg.train.log_every) == 0)
        ):
            msg = f"[train][step={step}] loss={float(losses['loss'].detach().cpu()):.4f} "
            if inst_rgb_mode:
                msg += (
                    f"inst={float(losses['inst'].detach().cpu()):.4f} "
                    f"rgb={float(losses['inst_rgb'].detach().cpu()):.4f} "
                    f"embed={float(losses['inst_gen2seg_embed'].detach().cpu()):.4f} "
                    f"edge={float(losses['inst_rgb_edge'].detach().cpu()):.4f} "
                    f"mask_dice={float(losses['inst_mask_dice'].detach().cpu()):.4f} "
                    f"focal={float(losses['inst_mask_focal'].detach().cpu()):.4f} "
                    f"boundary={float(losses['inst_mask_boundary'].detach().cpu()):.4f} "
                    f"dice={float(losses['inst_dice'].detach().cpu()):.3f} "
                    f"fg_iou={float(losses['inst_fg_iou'].detach().cpu()):.3f} "
                    f"rgb_mae={float(losses['inst_rgb_mae'].detach().cpu()):.4f} "
                    f"repr={float(losses['dino_prior_repr'].detach().cpu()):.4f}"
                )
            elif task in {"instance_seg", "instance_segmentation", "sam_instance", "sam_seg"}:
                msg += (
                    f"inst={float(losses['inst'].detach().cpu()):.4f} "
                    f"mask={float(losses['inst_mask'].detach().cpu()):.4f} "
                    f"dice_loss={float(losses['inst_mask_dice'].detach().cpu()):.4f} "
                    f"dice_score={float(losses['inst_dice'].detach().cpu()):.3f} "
                    f"fg_iou={float(losses['inst_fg_iou'].detach().cpu()):.3f} "
                    f"focal={float(losses['inst_mask_focal'].detach().cpu()):.4f} "
                    f"boundary={float(losses['inst_mask_boundary'].detach().cpu()):.4f} "
                    f"residual={float(losses['inst_residual'].detach().cpu()):.4f} "
                    f"region={float(losses['inst_region_proto'].detach().cpu()):.4f} "
                    f"obj={float(losses['inst_obj'].detach().cpu()):.4f} "
                    f"iou={float(losses['inst_iou'].detach().cpu()):.4f} "
                    f"rgb_aux={float(losses['inst_rgb_aux'].detach().cpu()):.4f} "
                    f"rgb_aux_mae={float(losses['inst_rgb_aux_mae'].detach().cpu()):.4f} "
                    f"pos={float(losses['inst_pos'].detach().cpu()):.1f} "
                    f"dino={float(losses['dino'].detach().cpu()):.4f}"
                )
            elif task in {"detection", "det", "yolo_world", "yoloworld"}:
                msg += (
                    f"det={float(losses['det'].detach().cpu()):.4f} "
                    f"obj={float(losses['det_obj'].detach().cpu()):.4f} "
                    f"box={float(losses['det_box'].detach().cpu()):.4f} "
                    f"cls={float(losses['det_cls'].detach().cpu()):.4f} "
                    f"acc={float(losses['det_acc'].detach().cpu()):.3f} "
                    f"pos={float(losses['det_pos'].detach().cpu()):.1f} "
                    f"dino={float(losses['dino'].detach().cpu()):.4f}"
                )
            else:
                msg += (
                    f"depth={float(losses['depth'].detach().cpu()):.4f} "
                    f"depth_grad={float(losses['depth_grad'].detach().cpu()):.4f} "
                    f"depth_mae={float(losses['depth_mae'].detach().cpu()):.4f} "
                    f"absrel={float(losses['depth_absrel'].detach().cpu()):.4f} "
                    f"rmse={float(losses['depth_rmse'].detach().cpu()):.4f} "
                    f"d1={float(losses['depth_delta1'].detach().cpu()):.4f} "
                    f"repr={float(losses['dino_prior_repr'].detach().cpu()):.4f} "
                )
            if "det_obj_logits" in out:
                obj_list = out.get("det_obj_logits_ms", [out["det_obj_logits"]])
                top_score = torch.stack([torch.sigmoid(obj.detach()).amax() for obj in obj_list]).amax()
                msg += f" top_obj={float(top_score.cpu()):.3f}"
            if "inst_obj_logits" in out:
                msg += f" top_inst={float(torch.sigmoid(out['inst_obj_logits'].detach()).amax().cpu()):.3f}"
            print(msg, flush=True)
        preview_every = int(getattr(self.cfg.train, "preview_steps", 0))
        if self.trainer.is_global_zero and preview_every > 0 and step % preview_every == 0:
            self.save_scene_preview(batch, out, losses, step, "train")
        return losses["loss"]

    def validation_step(self, batch: dict[str, Any], batch_idx: int, dataloader_idx: int = 0) -> None:
        if isinstance(batch, dict) and "demosaic" in batch and "instance_seg" in batch:
            demo_batch = tag_task_batch(batch["demosaic"], "demosaic")
            inst_batch = tag_task_batch(batch["instance_seg"], "instance_seg")
            demo_out = self(demo_batch)
            demo_losses = self.compute_losses(demo_out, demo_batch)
            inst_out = self(inst_batch)
            inst_losses = self.compute_losses(inst_out, inst_batch)
            demo_bs = int(demo_batch["raw"].shape[0])
            inst_bs = int(inst_batch["raw"].shape[0])
            pred = demo_out["pred"].float().clamp(0.0, 1.0)
            gt = demo_batch["lin_gt"].float().clamp(0.0, 1.0)
            psnr_lin = psnr_pt(pred, gt).mean()
            self.log("val/demosaic_loss", demo_losses["loss"], prog_bar=False, on_step=False, on_epoch=True, sync_dist=True, batch_size=demo_bs)
            self.log("val/psnr_lin", psnr_lin, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=demo_bs)
            self.log("val_psnr_lin", psnr_lin, on_step=False, on_epoch=True, sync_dist=True, batch_size=demo_bs)
            self.log("val/inst", inst_losses["inst"], prog_bar=False, on_step=False, on_epoch=True, sync_dist=True, batch_size=inst_bs)
            self.log("val/inst_dice", inst_losses["inst_dice"], prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=inst_bs)
            self.log("val/inst_fg_iou", inst_losses["inst_fg_iou"], prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=inst_bs)
            self.log("val_inst", inst_losses["inst"], on_step=False, on_epoch=True, sync_dist=True, batch_size=inst_bs)
            self.log("val_inst_dice", inst_losses["inst_dice"], on_step=False, on_epoch=True, sync_dist=True, batch_size=inst_bs)
            self.log("val_inst_fg_iou", inst_losses["inst_fg_iou"], on_step=False, on_epoch=True, sync_dist=True, batch_size=inst_bs)
            self.log("val_loss", demo_losses["loss"] + inst_losses["loss"], on_step=False, on_epoch=True, sync_dist=True, batch_size=demo_bs + inst_bs)
            if self.trainer.is_global_zero and batch_idx == 0:
                self.save_scene_preview(demo_batch, demo_out, demo_losses, int(self.global_step), "val_demosaic")
                self.save_scene_preview(inst_batch, inst_out, inst_losses, int(self.global_step), "val_inst")
            return

        if str(getattr(getattr(self.cfg, "multitask", {}), "task", "")).lower() in {"joint_demosaic_instance", "joint_demosaic_instseg"}:
            task_name = "demosaic" if int(dataloader_idx) == 0 else "instance_seg"
            batch = tag_task_batch(batch, task_name)
            out = self(batch)
            losses = self.compute_losses(out, batch)
            batch_size = int(batch["raw"].shape[0])
            if task_name == "demosaic":
                pred = out["pred"].float().clamp(0.0, 1.0)
                gt = batch["lin_gt"].float().clamp(0.0, 1.0)
                psnr_lin = psnr_pt(pred, gt).mean()
                self.log("val/demosaic_loss", losses["loss"], prog_bar=False, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val/psnr_lin", psnr_lin, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val_psnr_lin", psnr_lin, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                if self.trainer.is_global_zero and batch_idx == 0:
                    self.save_scene_preview(batch, out, losses, int(self.global_step), "val_demosaic")
            else:
                self.log("val/inst", losses["inst"], prog_bar=False, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val/inst_dice", losses["inst_dice"], prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val/inst_fg_iou", losses["inst_fg_iou"], prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val_inst", losses["inst"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val_inst_dice", losses["inst_dice"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val_inst_fg_iou", losses["inst_fg_iou"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                if self.trainer.is_global_zero and batch_idx == 0:
                    self.save_scene_preview(batch, out, losses, int(self.global_step), "val_inst")
            self.log("val_loss", losses["loss"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
            return

        if str(getattr(getattr(self.cfg, "multitask", {}), "task", "")).lower() in {"joint_demosaic_instance_depth", "joint_demosaic_instseg_depth"}:
            if int(dataloader_idx) == 0:
                task_name = "demosaic"
            elif int(dataloader_idx) == 1:
                task_name = "instance_seg"
            else:
                task_name = "depth"
            batch = tag_task_batch(batch, task_name)
            out = self(batch)
            losses = self.compute_losses(out, batch)
            batch_size = int(batch["raw"].shape[0])
            if task_name == "demosaic":
                pred = out["pred"].float().clamp(0.0, 1.0)
                gt = batch["lin_gt"].float().clamp(0.0, 1.0)
                psnr_lin = psnr_pt(pred, gt).mean()
                self.log("val/demosaic_loss", losses["loss"], prog_bar=False, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val/psnr_lin", psnr_lin, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val_psnr_lin", psnr_lin, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                if self.trainer.is_global_zero and batch_idx == 0:
                    self.save_scene_preview(batch, out, losses, int(self.global_step), "val_demosaic")
            elif task_name == "instance_seg":
                self.log("val/inst", losses["inst"], prog_bar=False, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val/inst_dice", losses["inst_dice"], prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val/inst_fg_iou", losses["inst_fg_iou"], prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val_inst", losses["inst"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val_inst_dice", losses["inst_dice"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val_inst_fg_iou", losses["inst_fg_iou"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                if self.trainer.is_global_zero and batch_idx == 0:
                    self.save_scene_preview(batch, out, losses, int(self.global_step), "val_inst")
            else:
                self.log("val/depth_absrel", losses["depth_absrel"], prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val/depth_rmse", losses["depth_rmse"], prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val/depth_delta1", losses["depth_delta1"], prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val_depth_absrel", losses["depth_absrel"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val_depth_rmse", losses["depth_rmse"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                self.log("val_depth_delta1", losses["depth_delta1"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
                if self.trainer.is_global_zero and batch_idx == 0:
                    self.save_scene_preview(batch, out, losses, int(self.global_step), "val_depth")
            self.log("val_loss", losses["loss"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
            return

        out = self(batch)
        losses = self.compute_losses(out, batch)
        batch_size = int(batch["raw"].shape[0])
        task = str(getattr(getattr(self.cfg, "multitask", {}), "task", "depth_seg")).lower()
        inst_rgb_mode = task in {"instance_seg", "instance_segmentation", "sam_instance", "sam_seg"} and is_instance_rgb_mode(self.cfg)
        if inst_rgb_mode:
            val_prog_keys = {"inst_dice", "inst_fg_iou", "inst_mask_dice", "dino_prior_repr"}
            val_log_keys = ("loss", "inst", "inst_rgb", "inst_gen2seg_embed", "inst_rgb_edge", "inst_rgb_mae", "inst_mask_dice", "inst_mask_focal", "inst_mask_boundary", "inst_dice", "inst_fg_iou", "inst_pos", "dino_prior_repr")
        elif task in {"instance_seg", "instance_segmentation", "sam_instance", "sam_seg"}:
            val_prog_keys = {"inst_dice", "inst_fg_iou", "inst_mask_dice", "inst_region_proto", "inst_obj", "inst_iou", "inst_rgb_aux", "dino"}
            val_log_keys = ("loss", "inst", "inst_mask", "inst_mask_dice", "inst_mask_focal", "inst_mask_boundary", "inst_dice", "inst_fg_iou", "inst_residual", "inst_region_proto", "inst_obj", "inst_iou", "inst_pos", "inst_rgb_aux", "inst_rgb_aux_edge", "inst_rgb_aux_mae", "dino")
        elif task in {"detection", "det", "yolo_world", "yoloworld"}:
            val_prog_keys = {"loss", "det", "det_obj", "det_box", "det_cls", "dino"}
            val_log_keys = ("loss", "det", "det_obj", "det_box", "det_cls", "det_mask", "det_text_align", "det_acc", "det_pos", "dino")
        elif task in {"demosaic", "demosaicing", "raw_demosaic", "restoration"}:
            val_prog_keys = {"loss", "lin", "srgb", "lpips", "edge", "dino"}
            val_log_keys = ("loss", "lin", "srgb", "lpips", "edge", "dino", "clip_repr")
        elif task in {"depth", "depth_seg"}:
            val_prog_keys = {"depth_absrel", "depth_rmse", "depth_delta1", "depth_mae"}
            val_log_keys = ("loss", "depth", "depth_grad", "depth_mae", "depth_absrel", "depth_sqrel", "depth_rmse", "depth_rmse_log", "depth_delta1", "depth_delta2", "depth_delta3", "dino_prior_repr")
        else:
            val_prog_keys = {"loss", "lin", "srgb", "edge", "dino", "dino_prior_repr", "depth", "depth_grad", "depth_mae", "seg_acc"}
            val_log_keys = ("loss", "lin", "srgb", "edge", "dino", "clip_repr", "dino_prior_repr", "depth", "depth_grad", "depth_mae", "seg", "seg_dice", "seg_acc", "det", "det_obj", "det_box", "det_cls", "det_mask", "det_text_align", "det_acc", "det_pos", "inst", "inst_mask", "inst_mask_dice", "inst_mask_focal", "inst_mask_boundary", "inst_residual", "inst_region_proto", "inst_obj", "inst_iou", "inst_pos")
        for key in val_log_keys:
            self.log(f"val/{key}", losses[key], prog_bar=key in val_prog_keys, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        if task in {"detection", "det", "yolo_world", "yoloworld"}:
            self.log("val_det", losses["det"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        if task in {"instance_seg", "instance_segmentation", "sam_instance", "sam_seg"}:
            self.log("val_inst", losses["inst"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
            self.log("val_inst_dice", losses["inst_dice"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
            self.log("val_inst_fg_iou", losses["inst_fg_iou"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        if task not in {
            "depth",
            "depth_seg",
            "detection",
            "det",
            "yolo_world",
            "yoloworld",
            "instance_seg",
            "instance_segmentation",
            "sam_instance",
            "sam_seg",
            "demosaic",
            "demosaicing",
            "raw_demosaic",
            "restoration",
        }:
            self.log("val_seg", losses["seg"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        if task in {"depth", "depth_seg"}:
            self.log("val_depth_mae", losses["depth_mae"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
            self.log("val_depth_absrel", losses["depth_absrel"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
            self.log("val_depth_rmse", losses["depth_rmse"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
            self.log("val_depth_delta1", losses["depth_delta1"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        needs_image_metric = any(
            float(getattr(self.cfg.loss, key, 0.0)) > 0.0
            for key in ("lambda_lin", "lambda_srgb", "lambda_edge")
        )
        if needs_image_metric:
            pred = out["pred"].float().clamp(0.0, 1.0)
            gt = batch["lin_gt"].float().clamp(0.0, 1.0)
            psnr_lin = psnr_pt(pred, gt).mean()
            self.log("val/psnr_lin", psnr_lin, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
            self.log("val_psnr_lin", psnr_lin, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("val_loss", losses["loss"], on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        if self.trainer.is_global_zero and batch_idx == 0:
            self.save_scene_preview(batch, out, losses, int(self.global_step), "val")

    def save_scene_preview(
        self,
        batch: dict[str, Any],
        out: dict[str, torch.Tensor],
        losses: dict[str, torch.Tensor],
        step: int,
        split: str,
    ) -> None:
        del losses
        task = self._task_from_batch(batch)
        idx = first_masked_preview_index(batch, default=0) if task in {"instance_seg", "instance_segmentation", "sam_instance", "sam_seg"} else 0
        pattern = patterns_from_batch(batch, int(batch["raw"].shape[0]))[idx]
        input_mode = str(getattr(getattr(self.cfg, "input", {}), "mode", "raw")).lower()
        raw_is_bayer = torch.is_tensor(batch.get("raw")) and int(batch["raw"].shape[1]) == 1
        task_uses_linear_input = task in {
            "depth",
            "depth_seg",
            "instance_seg",
            "instance_segmentation",
            "sam_instance",
            "sam_seg",
        }
        if input_mode in {"linear", "linear_gt", "lin_gt", "rgb_linear"} or task_uses_linear_input or not raw_is_bayer:
            panels: list[tuple[str, torch.Tensor]] = [
                ("linear input", batch["lin_gt"][idx].detach().float().clamp(0, 1)),
            ]
            if "prior_image_srgb" in out:
                panels.append(("DINO view", out["prior_image_srgb"][idx].detach().float().clamp(0, 1)))
        else:
            panels = [
                ("raw preview", raw_to_bayer_preview(batch["raw"][idx : idx + 1], pattern=pattern).squeeze(0)),
            ]
        if task in {"depth", "depth_seg"}:
            pred_depth_rgb = out.get("depth_rgb_code", out["pred"])[idx].detach().float().clamp(0, 1)
            pred_depth_code = vision_banana_rgb_to_u(pred_depth_rgb.unsqueeze(0)).squeeze(0)
            panels.append(("pred depth RGB-code", pred_depth_rgb))
            panels.append(("pred RGB-code decoded", pred_depth_code.repeat(3, 1, 1)))
            if "depth_pred" in out:
                panels.append(("pred depth head", out["depth_pred"][idx].detach().repeat(3, 1, 1)))
            if "depth" in batch:
                gt_depth_rgb, _, _ = vision_banana_depth_to_rgb(batch["depth"][idx : idx + 1].float().to(out["pred"].device))
                panels.append(("gt depth RGB-code", gt_depth_rgb[0].detach().float().clamp(0, 1)))
        elif task in {"instance_seg", "instance_segmentation", "sam_instance", "sam_seg"} and is_instance_rgb_mode(self.cfg):
            pred_inst_rgb = out["pred"][idx].detach().float().clamp(0, 1)
            pred_inst_fg = (pred_inst_rgb.amax(dim=0, keepdim=True) > float(getattr(getattr(self.cfg, "instance_seg", {}), "rgb_fg_threshold", 0.08))).float()
            panels.append(("pred inst RGB-code", pred_inst_rgb))
            panels.append(("pred inst foreground", pred_inst_fg.repeat(3, 1, 1)))
            if "demosaic_pred" in out:
                panels.append(("base demosaic RGB", out["demosaic_pred"][idx].detach().float().clamp(0, 1)))
            if "gen2seg_image_condition" in out:
                panels.append(("linear RGB condition", out["gen2seg_image_condition"][idx].detach().float().clamp(0, 1)))
        else:
            panels.append(("frozen rgb", out["pred"][idx].detach().float().clamp(0, 1)))
        if "depth_pred" in out and task not in {"depth", "depth_seg"}:
            panels.append(("pred depth", out["depth_pred"][idx].detach().repeat(3, 1, 1)))
        if "depth" in batch:
            panels.append(("gt depth", depth_to_preview(batch["depth"][idx])))
        if "seg_logits" in out:
            num_classes = int(getattr(getattr(self.cfg, "multitask", {}), "num_seg_classes", 40))
            panels.append(("pred seg", seg_to_preview(out["seg_logits"][idx].argmax(dim=0), num_classes=num_classes)))
        if "seg" in batch:
            num_classes = int(getattr(getattr(self.cfg, "multitask", {}), "num_seg_classes", 40))
            panels.append(("gt seg", seg_to_preview(batch["seg"][idx], num_classes=num_classes)))
        if "boxes" in batch:
            panels.append(("gt boxes", draw_boxes_on_tensor(out["pred"][idx].detach().float().clamp(0, 1), batch["boxes"][idx], batch["labels"][idx])))
        if "masks" in batch and len(batch["masks"]) > idx and int(batch["masks"][idx].shape[0]) > 0:
            gt_mask = batch["masks"][idx].amax(dim=0, keepdim=True).repeat(3, 1, 1)
            panels.append(("gt inst mask", gt_mask.detach().float().clamp(0, 1)))
            if task in {"instance_seg", "instance_segmentation", "sam_instance", "sam_seg"} and is_instance_rgb_mode(self.cfg):
                gt_mask_rgb, _ = vision_banana_instance_masks_to_rgb(
                    [batch["masks"][idx]],
                    image_size=tuple(out["pred"].shape[-2:]),
                    device=out["pred"].device,
                    dtype=out["pred"].dtype,
                )
                panels.append(("gt inst RGB-code", gt_mask_rgb[0].detach().float().clamp(0, 1)))
        if "inst_mask_logits" in out and "inst_obj_logits" in out:
            inst_score = torch.sigmoid(out["inst_obj_logits"][idx].detach())
            if "inst_iou_logits" in out:
                inst_score = inst_score * torch.sigmoid(out["inst_iou_logits"][idx].detach())
            query_idx = int(inst_score.argmax().cpu().item())
            pred_mask = torch.sigmoid(out["inst_mask_logits"][idx, query_idx : query_idx + 1]).repeat(3, 1, 1)
            panels.append(("pred inst mask", pred_mask.detach().float().clamp(0, 1)))
        if "inst_rgb_aux" in out:
            panels.append(("pred inst RGB-aux", out["inst_rgb_aux"][idx].detach().float().clamp(0, 1)))
        if "det_obj_logits" in out:
            det_preview: dict[str, Any] = {}
            for key in ("det_obj_logits", "det_box", "det_cls_logits"):
                if key in out and torch.is_tensor(out[key]) and out[key].ndim > 0:
                    det_preview[key] = out[key][idx : idx + 1]
            for key in ("det_obj_logits_ms", "det_box_ms", "det_cls_logits_ms"):
                if key in out and isinstance(out[key], list):
                    det_preview[key] = [v[idx : idx + 1] for v in out[key]]
            det = decode_yoloworld_predictions(
                det_preview,
                image_size=tuple(batch["raw"].shape[-2:]),
                score_threshold=float(getattr(getattr(self.cfg, "detection", {}), "preview_score_threshold", 0.05)),
                iou_threshold=float(getattr(getattr(self.cfg, "detection", {}), "nms_iou_threshold", 0.6)),
                max_detections=int(getattr(getattr(self.cfg, "detection", {}), "preview_max_detections", 20)),
            )[0]
            pred_boxes = det["boxes"]
            pred_labels = det["labels"]
            panels.append(("pred boxes", draw_boxes_on_tensor(out["pred"][idx].detach().float().clamp(0, 1), pred_boxes, pred_labels)))
        save_grid(
            Path(self.cfg.output_dir) / "previews" / f"{split}_step_{step:07d}.png",
            panels,
            title=f"{split} step={step} pattern={pattern}",
        )

    def configure_optimizers(self):
        train_full_model = bool(getattr(getattr(self.cfg, "multitask", {}), "train_full_model", False))
        if train_full_model:
            params = [p for p in self.parameters() if p.requires_grad]
        else:
            params = []
            if getattr(self, "instruction_adapters", None) is not None:
                params.extend([p for p in self.instruction_adapters.parameters() if p.requires_grad])
            if self.scene_heads is not None:
                params.extend([p for p in self.scene_heads.parameters() if p.requires_grad])
        lora_params = iter_lora_parameters(self.model)
        if lora_params and not train_full_model:
            params.extend(lora_params)
        if not params:
            raise RuntimeError("No trainable parameters found.")
        dino_prior_params: list[nn.Parameter] = []
        if getattr(self, "dino_prior", None) is not None and bool(getattr(self.dino_prior, "finetune", False)):
            dino_prior_params = [p for p in self.dino_prior.model.parameters() if p.requires_grad]
        if dino_prior_params:
            dino_param_ids = {id(p) for p in dino_prior_params}
            base_params = [p for p in params if id(p) not in dino_param_ids]
            param_groups: list[dict[str, Any]] = []
            if base_params:
                param_groups.append({"params": base_params, "lr": float(self.cfg.train.lr)})
            param_groups.append(
                {
                    "params": dino_prior_params,
                    "lr": float(getattr(getattr(self.cfg, "dino_prior", {}), "lr", 1.0e-5)),
                    "weight_decay": float(getattr(getattr(self.cfg, "dino_prior", {}), "weight_decay", self.cfg.train.weight_decay)),
                }
            )
            return torch.optim.AdamW(
                param_groups,
                lr=float(self.cfg.train.lr),
                betas=(0.9, 0.999),
                weight_decay=float(self.cfg.train.weight_decay),
            )
        return torch.optim.AdamW(
            params,
            lr=float(self.cfg.train.lr),
            betas=(0.9, 0.999),
            weight_decay=float(self.cfg.train.weight_decay),
        )


def build_trainer(cfg: Any) -> pl.Trainer:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    task = str(getattr(getattr(cfg, "multitask", {}), "task", "depth_seg")).lower()
    if task in {"instance_seg", "instance_segmentation", "sam_instance", "sam_seg", "joint_demosaic_instance", "joint_demosaic_instseg", "joint_demosaic_instance_depth", "joint_demosaic_instseg_depth"}:
        checkpoint_monitor = "val_inst_dice"
        checkpoint_mode = "max"
        checkpoint_filename = "epoch_{epoch:04d}-dice_{val_inst_dice:.4f}-iou_{val_inst_fg_iou:.4f}"
    elif task in {"detection", "det", "yolo_world", "yoloworld"}:
        checkpoint_monitor = "val_det"
        checkpoint_mode = "min"
        checkpoint_filename = "epoch_{epoch:04d}-det_{val_det:.4f}-loss_{val_loss:.4f}"
    elif task in {"depth", "depth_seg"} and float(getattr(getattr(cfg, "loss", {}), "lambda_depth", 0.0)) > 0:
        checkpoint_monitor = "val_depth_absrel"
        checkpoint_mode = "min"
        checkpoint_filename = "epoch_{epoch:04d}-absrel_{val_depth_absrel:.4f}-rmse_{val_depth_rmse:.4f}"
    else:
        checkpoint_monitor = "val_psnr_lin"
        checkpoint_mode = "max"
        checkpoint_filename = "epoch_{epoch:04d}-psnr_lin_{val_psnr_lin:.3f}-loss_{val_loss:.4f}"
    callbacks = [
        ModelCheckpoint(
            dirpath=out_dir / "checkpoints",
            filename=checkpoint_filename,
            monitor=checkpoint_monitor,
            mode=checkpoint_mode,
            save_top_k=int(cfg.train.save_top_k),
            save_last=True,
            auto_insert_metric_name=False,
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    logger = TensorBoardLogger(save_dir=str(out_dir), name="tb")
    return pl.Trainer(
        accelerator=str(cfg.trainer.accelerator),
        devices=cfg.trainer.devices,
        strategy=str(cfg.trainer.strategy),
        precision=str(cfg.trainer.precision),
        max_epochs=int(cfg.train.num_epochs),
        max_steps=int(getattr(cfg.train, "max_steps", -1)),
        logger=logger,
        callbacks=callbacks,
        log_every_n_steps=int(cfg.train.log_every),
        val_check_interval=int(cfg.train.val_steps),
        gradient_clip_val=float(cfg.train.grad_clip_norm),
        num_sanity_val_steps=int(cfg.trainer.num_sanity_val_steps),
        benchmark=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/edmunet/train_edmunet_seg_stage1.yaml")
    parser.add_argument("--ckpt_path", type=str, default="", help="Lightning checkpoint to resume from, e.g. output_dir/checkpoints/last.ckpt.")
    args = parser.parse_args()
    torch.set_float32_matmul_precision("high")
    cfg = OmegaConf.load(args.config)
    pl.seed_everything(int(cfg.seed), workers=True)
    trainer = build_trainer(cfg)
    task = str(getattr(getattr(cfg, "multitask", {}), "task", "depth_seg")).lower()
    if task in {"joint_demosaic_instance", "joint_demosaic_instseg", "joint_demosaic_instance_depth", "joint_demosaic_instseg_depth"}:
        datamodule = JointDemosaicInstanceDataModule(cfg)
    elif task in {"detection", "det", "yolo_world", "yoloworld", "instance_seg", "instance_segmentation", "sam_instance", "sam_seg"}:
        datamodule = YoloWorldRawDataModule(cfg)
    else:
        datamodule = RawLinearDataModule(cfg)
    ckpt_path = str(args.ckpt_path).strip() or None
    trainer.fit(CTMSRSceneHeadsLitModule(cfg), datamodule=datamodule, ckpt_path=ckpt_path)


if __name__ == "__main__":
    main()
