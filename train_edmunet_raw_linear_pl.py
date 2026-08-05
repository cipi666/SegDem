from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from omegaconf import ListConfig, OmegaConf
from PIL import Image, ImageDraw
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy
from safetensors.torch import load_file
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from transformers import AutoModel


REPO_ROOT = Path(__file__).resolve().parent
CTMSR_ROOT = REPO_ROOT / "pakages" / "CTMSR"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(CTMSR_ROOT))

from basicsr.archs.edm_unet_arch import EDMUNet  # noqa: E402
try:
    from datasets.raw_rggb_stage2_dataset import RawRGGBStage2Dataset  # type: ignore  # noqa: E402
except ImportError:
    class RawRGGBStage2Dataset(Dataset):  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError(
                "RawRGGBStage2Dataset is not bundled in SegDem. "
                "See datasets/README.md and provide a compatible local dataset loader."
            )
from pakages.unified_demosaicing_lsd import SimpleMultiHeadJD  # noqa: E402
from utils.isp import ptp_from_meta  # noqa: E402
from utils.raw import pack_bayer_pixel_binning, raw_to_bayer_preview  # noqa: E402


def _list_from_cfg(value: Any) -> list[int]:
    if isinstance(value, (list, tuple, ListConfig)):
        return [int(v) for v in value]
    text = str(value).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    return [int(v.strip()) for v in text.split(",") if v.strip()]


def calculate_psnr_pt(pred: torch.Tensor, target: torch.Tensor, crop_border: int = 0, eps: float = 1e-10) -> torch.Tensor:
    if crop_border > 0:
        pred = pred[..., crop_border:-crop_border, crop_border:-crop_border]
        target = target[..., crop_border:-crop_border, crop_border:-crop_border]
    mse = (pred.float().clamp(0, 1) - target.float().clamp(0, 1)).pow(2).flatten(1).mean(1)
    return -10.0 * torch.log10(mse + eps)


def build_swinir(cfg: Any) -> nn.Module:
    try:
        from diffbir.model.swinir import SwinIR  # type: ignore
    except ImportError as exc:
        raise RuntimeError("SegDem configs use JD3Net proxy by default; SwinIR proxy is not bundled.") from exc
    swinir_cfg = getattr(cfg, "swinir", {})
    config_path = str(getattr(swinir_cfg, "config", "") or "")
    if config_path:
        train_cfg = OmegaConf.load(config_path)
        params = train_cfg.model.params
        print(f"[build][swinir] using config={config_path}", flush=True)
        return SwinIR(
            img_size=int(params.img_size),
            patch_size=int(getattr(params, "patch_size", 1)),
            in_chans=int(getattr(params, "in_chans", 4)),
            out_chans=int(getattr(params, "out_chans", 3)),
            embed_dim=int(params.embed_dim),
            depths=_list_from_cfg(params.depths),
            num_heads=_list_from_cfg(params.num_heads),
            window_size=int(params.window_size),
            mlp_ratio=float(params.mlp_ratio),
            sf=int(params.sf),
            img_range=float(getattr(params, "img_range", 1.0)),
            upsampler=str(params.upsampler),
            resi_connection=str(params.resi_connection),
            unshuffle=bool(getattr(params, "unshuffle", False)),
            use_checkpoint=bool(getattr(params, "use_checkpoint", False)),
        )
    sf = int(cfg.swinir.sf) if int(cfg.swinir.sf) > 0 else max(1, int(cfg.data.crop_size) // int(cfg.swinir.input_size))
    return SwinIR(
        img_size=int(cfg.swinir.input_size),
        patch_size=1,
        in_chans=4,
        out_chans=3,
        embed_dim=int(cfg.swinir.embed_dim),
        depths=_list_from_cfg(cfg.swinir.depths),
        num_heads=_list_from_cfg(cfg.swinir.num_heads),
        window_size=int(cfg.swinir.window_size),
        mlp_ratio=float(cfg.swinir.mlp_ratio),
        sf=sf,
        img_range=1.0,
        upsampler=str(cfg.swinir.upsampler),
        resi_connection=str(cfg.swinir.resi_connection),
        unshuffle=False,
        use_checkpoint=bool(cfg.swinir.use_checkpoint),
    )


def build_unified_base(cfg: Any) -> SimpleMultiHeadJD:
    base_cfg = getattr(cfg, "unified_base", {})
    config_path = str(getattr(base_cfg, "config", "") or "")
    if config_path:
        train_cfg = OmegaConf.load(config_path)
        model_cfg = train_cfg.model
        print(f"[build][unified_base] using config={config_path}", flush=True)
        return SimpleMultiHeadJD(
            filters=int(model_cfg.filters),
            depth=int(model_cfg.depth),
            n_resblocks=int(model_cfg.n_resblocks),
            out_channels=3,
        )
    return SimpleMultiHeadJD(
        filters=int(getattr(base_cfg, "filters", 64)),
        depth=int(getattr(base_cfg, "depth", 2)),
        n_resblocks=int(getattr(base_cfg, "n_resblocks", 20)),
        out_channels=3,
    )


def infer_raw_cond_channels(cfg: Any, use_image_base: bool) -> int:
    scale = int(cfg.model.scale)
    input_cfg = getattr(cfg, "input", {})
    if str(getattr(input_cfg, "mode", "raw")).lower() in {"linear", "linear_gt", "lin_gt", "rgb_linear"}:
        channels = 0
        if bool(getattr(input_cfg, "use_pixel_unshuffle_condition", True)):
            channels += 3 * scale * scale
        dino_prior_cfg = getattr(cfg, "dino_prior", {})
        if bool(getattr(dino_prior_cfg, "enable", False)):
            channels += int(getattr(dino_prior_cfg, "prior_channels", getattr(dino_prior_cfg, "hidden_size", 768)))
        clip_cfg = getattr(cfg, "clip_prior", {})
        if bool(getattr(clip_cfg, "enable", False)):
            channels += int(getattr(clip_cfg, "prior_channels", 4))
        if channels <= 0:
            raise ValueError("Linear input mode requires at least one condition source.")
        return channels
    image_low_channels = 3 * scale * scale
    raw_packed_channels = 4
    channels = raw_packed_channels
    if use_image_base:
        channels += image_low_channels
    return channels


def single_bayer_fullres_planes(raw: torch.Tensor) -> torch.Tensor:
    """Full-resolution sparse RGGB planes, following unified demosaicing input."""
    if raw.ndim != 4 or raw.shape[1] != 1:
        raise ValueError(f"Expected raw [B,1,H,W], got {tuple(raw.shape)}")
    bsz, _, h, w = raw.shape
    h = h - h % 2
    w = w - w % 2
    raw = raw[..., :h, :w]
    planes = raw.new_zeros((bsz, 4, h, w))
    planes[:, 0:1, 0::2, 0::2] = raw[:, :, 0::2, 0::2]
    planes[:, 1:2, 0::2, 1::2] = raw[:, :, 0::2, 1::2]
    planes[:, 2:3, 1::2, 0::2] = raw[:, :, 1::2, 0::2]
    planes[:, 3:4, 1::2, 1::2] = raw[:, :, 1::2, 1::2]
    return planes


def quad_bayer_fullres_planes(raw: torch.Tensor) -> torch.Tensor:
    """Full-resolution sparse Quad Bayer planes.

    Layout:
        R R G G
        R R G G
        G G B B
        G G B B

    Unlike bilinear preview or pixel-binned RGGB-like packing, this keeps the
    original Quad Bayer sampling positions before the EDMUNet low-resolution
    condition projection.
    """
    if raw.ndim != 4 or raw.shape[1] != 1:
        raise ValueError(f"Expected raw [B,1,H,W], got {tuple(raw.shape)}")
    bsz, _, h, w = raw.shape
    h = h - h % 4
    w = w - w % 4
    raw = raw[..., :h, :w]
    planes = raw.new_zeros((bsz, 4, h, w))
    for dy in (0, 1):
        for dx in (0, 1):
            planes[:, 0:1, dy::4, dx::4] = raw[:, :, dy::4, dx::4]
    for dy in (0, 1):
        for dx in (2, 3):
            planes[:, 1:2, dy::4, dx::4] = raw[:, :, dy::4, dx::4]
    for dy in (2, 3):
        for dx in (0, 1):
            planes[:, 2:3, dy::4, dx::4] = raw[:, :, dy::4, dx::4]
    for dy in (2, 3):
        for dx in (2, 3):
            planes[:, 3:4, dy::4, dx::4] = raw[:, :, dy::4, dx::4]
    return planes


def unified_sparse_planes_from_raw(raw: torch.Tensor, patterns: list[str]) -> torch.Tensor:
    """Build unified 12-channel sparse input: single/quad/nona slots.

    The Samsung-style unified demosaicing baseline routes different CFA layouts
    into separate channel slots. Here we reuse that idea as an EDMUNet condition
    so Quad Bayer phase is not destroyed by an early bilinear preview.
    """
    single = single_bayer_fullres_planes(raw)
    quad = quad_bayer_fullres_planes(raw)
    x = raw.new_zeros((raw.shape[0], 12, single.shape[-2], single.shape[-1]))
    for idx, pattern in enumerate(patterns):
        if _normalize_pattern(pattern) == "QUAD_BAYER":
            x[idx, 4:8] = quad[idx]
        else:
            x[idx, 0:4] = single[idx]
    return x.clamp(0.0, 1.0)


class UnifiedSparseRawCondition(nn.Module):
    """Project unified sparse CFA planes into the existing 4-channel RAW condition.

    The final layer is zero-initialized and used as a residual over the old
    pixel-binned condition. That keeps old checkpoints stable while allowing the
    model to learn Quad Bayer phase corrections.
    """

    def __init__(self, scale: int, out_channels: int = 4, hidden_channels: int = 64, residual_scale: float = 0.25) -> None:
        super().__init__()
        self.scale = int(scale)
        self.residual_scale = float(residual_scale)
        in_channels = 12 * self.scale * self.scale
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, out_channels, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, raw: torch.Tensor, patterns: list[str], base_low: torch.Tensor) -> torch.Tensor:
        sparse = unified_sparse_planes_from_raw(raw, patterns)
        sparse_low = F.pixel_unshuffle(sparse, downscale_factor=self.scale)
        if sparse_low.shape[-2:] != base_low.shape[-2:]:
            sparse_low = F.interpolate(sparse_low, size=base_low.shape[-2:], mode="area")
        residual = torch.tanh(self.net(sparse_low))
        return (base_low + self.residual_scale * residual).clamp(0.0, 1.0)


def configure_model_cond_channels(cfg: Any, use_image_base: bool) -> None:
    proxy_router_cfg = getattr(cfg, "proxy_router", {})
    if bool(getattr(proxy_router_cfg, "enable", False)):
        # Proxy-routed joint training intentionally reserves channel slots for
        # multiple task-specific priors, e.g. RAW/unified demosaicing prior plus
        # DINO semantic prior. Do not collapse it back to the single-task
        # inferred channel count.
        return
    expected = infer_raw_cond_channels(cfg, use_image_base)
    configured = int(cfg.model.cond_channels)
    if configured != expected:
        print(f"[warning] model.cond_channels={configured} does not match packed-raw conditioning; using {expected}")
        cfg.model.cond_channels = expected


def build_ctmsr_unet(cfg: Any) -> EDMUNet:
    model_cfg = cfg.model
    scale = int(model_cfg.scale)
    img_resolution = int(getattr(model_cfg, "img_resolution", 0) or (int(cfg.data.crop_size) // scale))
    return EDMUNet(
        img_resolution=img_resolution,
        img_channels=3,
        use_fp16=bool(model_cfg.use_fp16),
        model_type="SongUNet",
        embedding_type=str(model_cfg.embedding_type),
        fourier_scale=float(model_cfg.fourier_scale),
        encoder_type=str(model_cfg.encoder_type),
        decoder_type=str(model_cfg.decoder_type),
        channel_mult_noise=int(model_cfg.channel_mult_noise),
        channel_mult_emb=int(model_cfg.channel_mult_emb),
        resample_filter=list(model_cfg.resample_filter),
        channel_mult=list(model_cfg.channel_mult),
        attn_resolutions=list(model_cfg.attn_resolutions),
        dropout=float(model_cfg.dropout),
        sigma_data=float(model_cfg.sigma_data),
        sigma_min=float(model_cfg.sigma_min),
        cond_lq=True,
        cond_channels=int(model_cfg.cond_channels),
        swin=bool(model_cfg.swin),
        scale=scale,
        use_enc=True,
        upsampler=str(model_cfg.upsampler),
        res_con=bool(model_cfg.res_con),
        model_channels=int(model_cfg.model_channels),
        swin_params={
            "embed_dim": int(model_cfg.swin_params.embed_dim),
            "use_conv": bool(model_cfg.swin_params.use_conv),
            "num_heads": int(model_cfg.swin_params.num_heads),
            "window_size": int(model_cfg.swin_params.window_size),
            "depth": int(model_cfg.swin_params.depth),
            "patch_size": int(model_cfg.swin_params.patch_size),
            "mlp_ratio": float(model_cfg.swin_params.mlp_ratio),
            "qkv_bias": bool(model_cfg.swin_params.qkv_bias),
            "qk_scale": None,
            "drop": float(model_cfg.swin_params.drop),
            "attn_drop": float(model_cfg.swin_params.attn_drop),
            "drop_path": float(model_cfg.swin_params.drop_path),
            "use_checkpoint": bool(model_cfg.swin_params.use_checkpoint),
            "patch_norm": bool(model_cfg.swin_params.patch_norm),
        },
    )


def resolve_checkpoint_path(path: str | Path) -> Path:
    path = Path(path)
    if path.name == "latest.txt":
        with open(path, "r", encoding="utf-8") as f:
            return Path(f.read().strip())
    return path


def load_state_dict_flexible(model: nn.Module, path: str | Path, strict: bool = False, label: str = "model") -> None:
    path = resolve_checkpoint_path(path)
    if path.is_dir():
        candidates = ["model.safetensors", "vae.safetensors", "last.ckpt"]
        for name in candidates:
            if (path / name).exists():
                path = path / name
                break
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix == ".safetensors":
        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu")
        state = state.get("state_dict", state)
    cleaned = {}
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("model."):
            key = key[len("model.") :]
        cleaned[key] = value
    skipped: list[str] = []
    partial: list[str] = []
    if not strict:
        current = model.state_dict()
        filtered = {}
        for key, value in cleaned.items():
            if key in current and tuple(current[key].shape) != tuple(value.shape):
                target = current[key]
                if (
                    value.ndim == 4
                    and target.ndim == 4
                    and int(value.shape[0]) == int(target.shape[0])
                    and tuple(value.shape[2:]) == tuple(target.shape[2:])
                ):
                    merged = target.clone()
                    in_ch = min(int(value.shape[1]), int(target.shape[1]))
                    merged[:, :in_ch].copy_(value[:, :in_ch])
                    filtered[key] = merged
                    partial.append(f"{key}: copied_in={in_ch} ckpt={tuple(value.shape)} model={tuple(target.shape)}")
                    continue
                skipped.append(f"{key}: ckpt={tuple(value.shape)} model={tuple(current[key].shape)}")
                continue
            filtered[key] = value
        cleaned = filtered
    missing, unexpected = model.load_state_dict(cleaned, strict=strict)
    print(f"[load][{label}] {path} missing={len(missing)} unexpected={len(unexpected)} skipped_shape={len(skipped)} partial_shape={len(partial)} strict={strict}")
    for item in partial[:20]:
        print(f"[load][{label}][partial-shape] {item}")
    for item in skipped[:20]:
        print(f"[load][{label}][skip-shape] {item}")


class RawLinearDataModule(pl.LightningDataModule):
    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.cfg = cfg

    @staticmethod
    def _normalize_roots(cfg: Any) -> list[str]:
        roots = getattr(cfg.data, "roots", None) or getattr(cfg.data, "data_roots", None)
        if isinstance(roots, str):
            roots = [item.strip() for item in roots.split(",") if item.strip()]
        if not roots:
            roots = [cfg.data.root]
        return [str(Path(root).expanduser()) for root in roots]

    @staticmethod
    def _pattern_counts(dataset: RawRGGBStage2Dataset) -> dict[str, int]:
        counts: dict[str, int] = {}
        for raw_path, _lin_path in dataset.pairs:
            record = dataset.meta.get(raw_path.stem, {})
            pattern = str(record.get("pattern", "RGGB")).upper()
            if pattern in {"QUADBAYER", "QBC"}:
                pattern = "QUAD_BAYER"
            counts[pattern] = counts.get(pattern, 0) + 1
        return counts

    @staticmethod
    def _print_dataset_summary(split: str, datasets: list[RawRGGBStage2Dataset]) -> None:
        if int(os.environ.get("LOCAL_RANK", "0")) != 0:
            return
        print(f"[data][{split}] roots={len(datasets)}")
        total = 0
        merged_counts: dict[str, int] = {}
        for dataset in datasets:
            counts = RawLinearDataModule._pattern_counts(dataset)
            total += len(dataset)
            for key, value in counts.items():
                merged_counts[key] = merged_counts.get(key, 0) + value
            print(f"  - {dataset.data_root}: samples={len(dataset)} patterns={counts}")
        print(f"[data][{split}] total={total} patterns={merged_counts}")

    def setup(self, stage: str | None = None) -> None:
        roots = self._normalize_roots(self.cfg)

        def build_split(split: str):
            datasets = [
                RawRGGBStage2Dataset(
                    data_root=root,
                    split=split,
                    crop_size=int(self.cfg.data.crop_size),
                    val_ratio=float(self.cfg.data.val_ratio),
                    augment=False,
                    max_images=int(self.cfg.data.max_train_images if split == "train" else self.cfg.data.max_val_images) or None,
                    seed=int(self.cfg.seed),
                    load_hypersim_geometry=bool(getattr(self.cfg.data, "load_hypersim_geometry", False)),
                    load_hypersim_depth=bool(getattr(self.cfg.data, "load_hypersim_depth", True)),
                    load_hypersim_normal=bool(getattr(self.cfg.data, "load_hypersim_normal", False)),
                    load_hypersim_semantic=bool(getattr(self.cfg.data, "load_hypersim_semantic", True)),
                )
                for root in roots
            ]
            self._print_dataset_summary(split, datasets)
            return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)

        self.train_dataset = build_split("train")
        self.val_dataset = build_split("val")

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


def charbonnier_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    return torch.sqrt((pred - target) ** 2 + eps**2).mean()


def edge_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Edge-preserving loss for RAW demosaicing.

    Combine local finite differences with Sobel magnitude. The finite
    difference term keeps pixel-level transitions sharp, while Sobel is a bit
    more tolerant to tiny shifts and discourages over-smoothed edges.
    """

    def finite_diff_loss(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        a_dx = a[..., :, 1:] - a[..., :, :-1]
        b_dx = b[..., :, 1:] - b[..., :, :-1]
        a_dy = a[..., 1:, :] - a[..., :-1, :]
        b_dy = b[..., 1:, :] - b[..., :-1, :]
        return F.l1_loss(a_dx, b_dx) + F.l1_loss(a_dy, b_dy)

    def sobel_mag(x: torch.Tensor) -> torch.Tensor:
        kernel_x = x.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        kernel_y = x.new_tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        channels = x.shape[1]
        gx = F.conv2d(x, kernel_x.repeat(channels, 1, 1, 1), padding=1, groups=channels)
        gy = F.conv2d(x, kernel_y.repeat(channels, 1, 1, 1), padding=1, groups=channels)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    loss = finite_diff_loss(pred, target)
    pred_sobel = sobel_mag(pred)
    target_sobel = sobel_mag(target)
    loss = loss + 0.5 * F.l1_loss(pred_sobel, target_sobel)

    # A small multi-scale term helps preserve thicker anatomical/texture edges
    # without forcing all supervision to happen at the finest grid.
    if pred.shape[-1] >= 128 and pred.shape[-2] >= 128:
        pred_half = F.avg_pool2d(pred, kernel_size=2, stride=2)
        target_half = F.avg_pool2d(target, kernel_size=2, stride=2)
        loss = loss + 0.25 * finite_diff_loss(pred_half, target_half)
    return loss


def normalize_depth_target(depth: torch.Tensor, eps: float = 1e-6) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-image log-depth robust normalization to [0,1]."""
    depth = depth.float()
    valid = torch.isfinite(depth) & (depth > 0)
    out = torch.zeros_like(depth)
    mask = valid.float()
    for idx in range(depth.shape[0]):
        d = depth[idx : idx + 1]
        v = valid[idx : idx + 1]
        if not bool(v.any()):
            continue
        log_d = torch.log(d[v].clamp_min(1e-3))
        q = torch.quantile(log_d.float(), torch.tensor([0.02, 0.98], device=log_d.device))
        lo, hi = q[0], q[1]
        log_full = torch.log(d.clamp_min(1e-3))
        norm = ((log_full - lo) / (hi - lo + eps)).clamp(0.0, 1.0)
        out[idx : idx + 1] = torch.where(v, norm, torch.zeros_like(norm))
    return out, mask


def depth_gradient_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    dx_mask = mask[..., :, 1:] * mask[..., :, :-1]
    dy_mask = mask[..., 1:, :] * mask[..., :-1, :]
    pred_dx = pred[..., :, 1:] - pred[..., :, :-1]
    target_dx = target[..., :, 1:] - target[..., :, :-1]
    pred_dy = pred[..., 1:, :] - pred[..., :-1, :]
    target_dy = target[..., 1:, :] - target[..., :-1, :]
    loss_x = ((pred_dx - target_dx).abs() * dx_mask).sum() / dx_mask.sum().clamp_min(1.0)
    loss_y = ((pred_dy - target_dy).abs() * dy_mask).sum() / dy_mask.sum().clamp_min(1.0)
    return loss_x + loss_y


def normal_cosine_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = F.normalize(pred.float(), dim=1, eps=1e-6)
    target = F.normalize(target.float(), dim=1, eps=1e-6)
    valid = torch.isfinite(target).all(dim=1, keepdim=True) & (target.norm(dim=1, keepdim=True) > 1e-4)
    loss = (1.0 - (pred * target).sum(dim=1, keepdim=True)).clamp_min(0.0)
    return (loss * valid.float()).sum() / valid.float().sum().clamp_min(1.0)


def segmentation_dice_loss(logits: torch.Tensor, target: torch.Tensor, ignore_index: int = 255) -> torch.Tensor:
    """Soft Dice loss for semantic segmentation, paired with cross entropy."""
    num_classes = logits.shape[1]
    target = target.long()
    valid = target != int(ignore_index)
    if not bool(valid.any()):
        return logits.new_zeros(())
    probs = torch.softmax(logits.float(), dim=1)
    target_safe = target.clamp(0, num_classes - 1)
    one_hot = F.one_hot(target_safe, num_classes=num_classes).permute(0, 3, 1, 2).float()
    valid_f = valid.unsqueeze(1).float()
    probs = probs * valid_f
    one_hot = one_hot * valid_f
    dims = (0, 2, 3)
    inter = (probs * one_hot).sum(dims)
    denom = probs.sum(dims) + one_hot.sum(dims)
    dice = (2.0 * inter + 1.0) / (denom + 1.0)
    return 1.0 - dice.mean()


def dino_patch_cosine_loss(
    pred_tokens: torch.Tensor,
    target_tokens: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    pred_tokens = F.normalize(pred_tokens.float(), dim=-1, eps=1e-6)
    target_tokens = F.normalize(target_tokens.float(), dim=-1, eps=1e-6)
    loss = 1.0 - (pred_tokens * target_tokens).sum(dim=-1)
    if mask is not None:
        loss = loss[mask]
    return loss.mean()


def dino_patch_jepa_loss(
    pred_tokens: torch.Tensor,
    target_tokens: torch.Tensor,
    mask: torch.Tensor | None = None,
    loss_type: str = "smooth_l1",
) -> torch.Tensor:
    """Predict frozen DINO targets from decoder tokens, JEPA-style."""
    pred_tokens = F.layer_norm(pred_tokens.float(), (pred_tokens.shape[-1],))
    target_tokens = F.layer_norm(target_tokens.float().detach(), (target_tokens.shape[-1],))
    if mask is not None:
        pred_tokens = pred_tokens[mask]
        target_tokens = target_tokens[mask]
    if pred_tokens.numel() == 0:
        return target_tokens.new_zeros(())
    loss_type = str(loss_type).lower()
    if loss_type == "cosine":
        return dino_patch_cosine_loss(pred_tokens, target_tokens)
    if loss_type in {"l1", "mae"}:
        return F.l1_loss(pred_tokens, target_tokens)
    return F.smooth_l1_loss(pred_tokens, target_tokens)


def random_token_mask(batch_size: int, num_tokens: int, mask_ratio: float, device: torch.device) -> torch.Tensor:
    mask_ratio = float(mask_ratio)
    if mask_ratio <= 0:
        return torch.ones(batch_size, num_tokens, device=device, dtype=torch.bool)
    count = max(1, min(num_tokens, int(round(num_tokens * mask_ratio))))
    noise = torch.rand(batch_size, num_tokens, device=device)
    ids = noise.argsort(dim=1)[:, :count]
    mask = torch.zeros(batch_size, num_tokens, device=device, dtype=torch.bool)
    mask.scatter_(1, ids, True)
    return mask


def _mean_pool_hidden(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    mask = attention_mask.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(-1)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)


def build_qwen_instruction_embedding(
    prompt: str,
    model_path: str | Path,
    cache_path: str | Path,
    max_length: int = 96,
) -> torch.Tensor:
    """Encode one task instruction with local Qwen2.5-VL and cache it."""
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    model_path = str(model_path)
    cache_path = Path(cache_path)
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
    with torch.no_grad():
        tokens = tokenizer(
            [prompt],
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
        embedding = F.normalize(_mean_pool_hidden(hidden.float(), tokens["attention_mask"]).cpu(), dim=1, eps=1e-6)
    torch.save({"prompt": prompt, "instruction_embedding": embedding}, cache_path)
    print(f"[qwen-instruction] saved {tuple(embedding.shape)} -> {cache_path}")
    return embedding.float()


def load_or_build_qwen_instruction_embedding(cfg: Any, default_task: str = "demosaic") -> torch.Tensor | None:
    inst_cfg = getattr(cfg, "instruction", {})
    if not bool(getattr(inst_cfg, "use_qwen", False)):
        return None
    task = str(getattr(inst_cfg, "task", default_task)).lower()
    prompt_map = {
        "demosaic": "Recover clean linear RGB from the noisy Bayer RAW observation.",
        "demosaicing": "Recover clean linear RGB from the noisy Bayer RAW observation.",
        "detection": "Detect all visible objects from the RAW Bayer scene state.",
        "depth": "Estimate scene depth from the RAW Bayer scene state.",
        "segmentation": "Segment semantic regions from the RAW Bayer scene state.",
    }
    prompt = str(getattr(inst_cfg, "prompt", prompt_map.get(task, f"Perform {task} from the RAW Bayer scene state.")))
    cache_path = Path(str(getattr(inst_cfg, "embedding_cache", "")))
    if not str(cache_path):
        cache_path = Path(str(cfg.output_dir)) / f"qwen_instruction_{task}.pt"
    if cache_path.exists():
        payload = torch.load(cache_path, map_location="cpu")
        tensor = payload.get("instruction_embedding", payload.get("text_embeddings", payload)) if isinstance(payload, dict) else payload
        print(f"[qwen-instruction] loaded {tuple(tensor.shape)} from {cache_path}")
        return tensor.float()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank != 0:
        for _ in range(1800):
            if cache_path.exists():
                payload = torch.load(cache_path, map_location="cpu")
                tensor = payload.get("instruction_embedding", payload.get("text_embeddings", payload)) if isinstance(payload, dict) else payload
                print(f"[qwen-instruction] loaded {tuple(tensor.shape)} from {cache_path}")
                return tensor.float()
            time.sleep(1.0)
        raise TimeoutError(f"Timed out waiting for Qwen instruction embedding cache: {cache_path}")

    return build_qwen_instruction_embedding(
        prompt=prompt,
        model_path=getattr(inst_cfg, "qwen_model_path", "/home/newdisk/pingc/new_8T/AgentIG/package/Qwen2.5-VL"),
        cache_path=cache_path,
        max_length=int(getattr(inst_cfg, "max_length", 96)),
    )


class InstructionFeatureAdapter(nn.Module):
    """Task-instruction adapter for EDMUNet decoder features."""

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


class FPNSceneHeads(nn.Module):
    """Lightweight decoder FPN heads for DINO/JEPA representation learning."""

    def __init__(
        self,
        in_channels: list[int],
        fpn_channels: int = 128,
        upsample_scale: int = 4,
        num_seg_classes: int = 0,
        use_repr_aux: bool = False,
        repr_token_dim: int = 0,
        repr_token_grid: int = 16,
    ) -> None:
        super().__init__()
        self.upsample_scale = int(upsample_scale)
        self.use_repr_aux = bool(use_repr_aux)
        self.repr_token_dim = int(repr_token_dim)
        self.repr_token_grid = int(repr_token_grid)
        self.lateral = nn.ModuleList([nn.Conv2d(ch, fpn_channels, 1) for ch in in_channels])
        self.smooth = nn.ModuleList([nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1) for _ in in_channels])
        self.repr_aux_head = None
        if self.use_repr_aux:
            self.repr_aux_head = nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(fpn_channels, 3, 3, padding=1),
            )
        self.repr_token_head = None
        if self.use_repr_aux and self.repr_token_dim > 0:
            self.repr_token_head = nn.Sequential(
                nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(fpn_channels, self.repr_token_dim, 1),
            )

    def forward(self, features: list[torch.Tensor], output_size: tuple[int, int]) -> dict[str, torch.Tensor]:
        if len(features) != len(self.lateral):
            raise RuntimeError(f"FPN expected {len(self.lateral)} features, got {len(features)}")
        laterals = [proj(feat.float()) for proj, feat in zip(self.lateral, features)]
        x = laterals[0]
        for idx in range(1, len(laterals)):
            x = F.interpolate(x, size=laterals[idx].shape[-2:], mode="nearest") + laterals[idx]
            x = self.smooth[idx](x)
        out = {}
        if self.repr_aux_head is not None:
            out["repr_aux"] = torch.sigmoid(self.repr_aux_head(x))
        if self.repr_token_head is not None:
            token_feat = F.adaptive_avg_pool2d(x, output_size=(self.repr_token_grid, self.repr_token_grid))
            out["repr_tokens"] = self.repr_token_head(token_feat).flatten(2).transpose(1, 2).contiguous()
        if "repr_aux" in out and out["repr_aux"].shape[-2:] != output_size:
            out["repr_aux"] = F.interpolate(out["repr_aux"], size=output_size, mode="bilinear", align_corners=False)
        return out


def tensor_to_uint8(x: torch.Tensor) -> np.ndarray:
    x = x.detach().float().clamp(0.0, 1.0).cpu()
    if x.ndim == 3:
        x = x.permute(1, 2, 0)
    arr = (x.numpy() * 255.0).round().astype(np.uint8)
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)
    return arr


def depth_to_preview(depth: torch.Tensor) -> torch.Tensor:
    depth = depth.detach().float()
    valid = torch.isfinite(depth) & (depth > 0)
    if not bool(valid.any()):
        return torch.zeros_like(depth).repeat(3, 1, 1) if depth.shape[0] == 1 else torch.zeros(3, *depth.shape[-2:], device=depth.device)
    log_depth = torch.log(depth.clamp_min(1e-3))
    lo = torch.quantile(log_depth[valid].float(), 0.02)
    hi = torch.quantile(log_depth[valid].float(), 0.98)
    vis = ((log_depth - lo) / (hi - lo + 1e-6)).clamp(0.0, 1.0)
    if vis.shape[0] == 1:
        vis = vis.repeat(3, 1, 1)
    return vis


def seg_to_preview(seg: torch.Tensor, num_classes: int = 40, ignore_index: int = 255) -> torch.Tensor:
    seg = seg.detach().long().cpu()
    if seg.ndim == 3:
        seg = seg.squeeze(0)
    palette = torch.tensor(
        [
            [0, 0, 0],
            [230, 25, 75],
            [60, 180, 75],
            [255, 225, 25],
            [0, 130, 200],
            [245, 130, 48],
            [145, 30, 180],
            [70, 240, 240],
            [240, 50, 230],
            [210, 245, 60],
            [250, 190, 190],
            [0, 128, 128],
            [230, 190, 255],
            [170, 110, 40],
            [255, 250, 200],
            [128, 0, 0],
            [170, 255, 195],
            [128, 128, 0],
            [255, 215, 180],
            [0, 0, 128],
        ],
        dtype=torch.float32,
    ) / 255.0
    cls = seg.clamp(0, max(0, int(num_classes) - 1))
    colors = palette[cls % palette.shape[0]].permute(2, 0, 1)
    colors[:, seg == int(ignore_index)] = 1.0
    return colors


def _normalize_pattern(pattern: Any) -> str:
    text = str(pattern).upper()
    if text in {"QUAD_BAYER", "QUADBAYER", "QUAD", "QBC"}:
        return "QUAD_BAYER"
    return "RGGB"


def patterns_from_batch(batch: dict[str, Any] | None, bsz: int) -> list[str]:
    if not batch or "meta" not in batch:
        return ["RGGB"] * bsz
    pattern = batch["meta"].get("pattern", "RGGB")
    if isinstance(pattern, str):
        return [_normalize_pattern(pattern)] * bsz
    if isinstance(pattern, (list, tuple)):
        values = [_normalize_pattern(item) for item in pattern]
        if len(values) == bsz:
            return values
        if len(values) == 1:
            return values * bsz
    return ["RGGB"] * bsz


def _apply_raw_by_pattern(raw: torch.Tensor, patterns: list[str], fn) -> torch.Tensor:
    if len(set(patterns)) == 1:
        return fn(raw, patterns[0])
    pieces = [fn(raw[i : i + 1], patterns[i]) for i in range(raw.shape[0])]
    return torch.cat(pieces, dim=0)


def raw_preview_from_patterns(raw: torch.Tensor, patterns: list[str]) -> torch.Tensor:
    return _apply_raw_by_pattern(raw, patterns, lambda x, pattern: raw_to_bayer_preview(x, pattern=pattern))


def save_preview(path: Path, batch: dict[str, Any], out: dict[str, torch.Tensor], losses: dict[str, torch.Tensor], step: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    idx = 0
    pattern = patterns_from_batch(batch, int(batch["raw"].shape[0]))[idx]
    panels = [
        ("raw preview", raw_to_bayer_preview(batch["raw"][idx : idx + 1], pattern=pattern).squeeze(0)),
        ("image base", out["image_base"][idx]),
        ("ctmsr pred linear", out["pred"][idx]),
        ("gt linear", batch["lin_gt"][idx]),
        ("pred PTP", losses["srgb_pred"][idx]),
        ("gt PTP", losses["srgb_gt"][idx]),
    ]
    if "repr_aux" in out:
        panels.append(("repr aux", out["repr_aux"][idx]))
    imgs = [(label, Image.fromarray(tensor_to_uint8(t)).convert("RGB")) for label, t in panels]
    w, h = imgs[0][1].size
    label_h = 28
    canvas = Image.new("RGB", (w * len(imgs), h + label_h), "white")
    draw = ImageDraw.Draw(canvas)
    for i, (label, image) in enumerate(imgs):
        x0 = i * w
        draw.text((x0 + 5, 6), label, fill=(0, 0, 0))
        canvas.paste(image, (x0, label_h))
    draw.text((6, h + 6), f"step={step} loss={float(losses['loss'].detach().cpu()):.5f}", fill=(0, 0, 0))
    canvas.save(path)


class CTMSRLucidFluxLitModule(pl.LightningModule):
    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.cfg = cfg
        self.use_swinir = bool(getattr(getattr(cfg, "swinir", {}), "use", False))
        self.use_unified_base = bool(getattr(getattr(cfg, "unified_base", {}), "use", True))
        if self.use_swinir and self.use_unified_base:
            raise ValueError("Only one image prior branch can be enabled: set either swinir.use or unified_base.use to false.")
        self.use_image_base = self.use_swinir or self.use_unified_base
        configure_model_cond_channels(self.cfg, self.use_image_base)
        self.save_hyperparameters(OmegaConf.to_container(cfg, resolve=True))
        self.swinir = build_swinir(cfg) if self.use_swinir else None
        self.unified_base = build_unified_base(cfg) if self.use_unified_base else None
        self.model = build_ctmsr_unet(cfg)
        raw_cond_cfg = getattr(cfg, "raw_condition", {})
        self.use_unified_sparse_raw_condition = bool(getattr(raw_cond_cfg, "use_unified_sparse", True))
        self.raw_condition_projector = (
            UnifiedSparseRawCondition(
                scale=int(cfg.model.scale),
                out_channels=4,
                hidden_channels=int(getattr(raw_cond_cfg, "hidden_channels", 64)),
                residual_scale=float(getattr(raw_cond_cfg, "residual_scale", 0.25)),
            )
            if self.use_unified_sparse_raw_condition
            else None
        )
        self.fpn_feature_names = [
            str(name)
            for name in getattr(
                getattr(cfg, "multitask", {}),
                "fpn_feature_names",
                ["16x16_in1", "32x32_block4", "64x64_block4", "128x128_block4"],
            )
        ]
        self._fpn_feature_cache: dict[str, torch.Tensor] = {}
        self.instruction_adapters = self.build_instruction_adapters()
        self.scene_heads = self.build_scene_heads()
        self._register_fpn_hooks()
        self.lpips_model: nn.Module | None = None
        self.dino_model: nn.Module | None = None
        self.load_weights()
        self.freeze_modules()
        self.build_lpips()
        self.build_dino()
        total, trainable = self.count_parameters()
        print(f"[params] trainable={trainable / 1e6:.3f}M total={total / 1e6:.3f}M")
        self.write_trainable_params()

    def load_weights(self) -> None:
        if self.swinir is not None:
            load_state_dict_flexible(self.swinir, self.cfg.swinir.ckpt, strict=False, label="swinir")
        if self.unified_base is not None:
            load_state_dict_flexible(self.unified_base, self.cfg.unified_base.ckpt, strict=False, label="unified_base")
        if str(getattr(self.cfg.model, "resume", "")):
            load_state_dict_flexible(self.model, self.cfg.model.resume, strict=False, label="ctmsr")

    def freeze_modules(self) -> None:
        if self.swinir is not None:
            self.swinir.eval().requires_grad_(False)
        if self.unified_base is not None:
            self.unified_base.eval().requires_grad_(False)

    def build_instruction_adapters(self) -> nn.ModuleDict:
        inst_cfg = getattr(self.cfg, "instruction", {})
        if not bool(getattr(inst_cfg, "inject_into_backbone", False)):
            return nn.ModuleDict()
        instruction_embedding = load_or_build_qwen_instruction_embedding(self.cfg, default_task="demosaic")
        if instruction_embedding is None:
            return nn.ModuleDict()
        dec = self.model.model.dec
        adapters = nn.ModuleDict()
        for name in self.fpn_feature_names:
            if name not in dec:
                raise ValueError(f"Instruction adapter feature block not found in EDMUNet decoder: {name}")
            channels = getattr(dec[name], "out_channels", None)
            if channels is None:
                raise ValueError(f"Instruction adapter block {name} has no out_channels attribute.")
            adapters[name] = InstructionFeatureAdapter(
                channels=int(channels),
                instruction_embedding=instruction_embedding,
                bottleneck_ratio=int(getattr(inst_cfg, "adapter_bottleneck_ratio", 4)),
                init_scale=float(getattr(inst_cfg, "adapter_init_scale", 1e-3)),
            )
        return adapters

    def build_scene_heads(self) -> FPNSceneHeads | None:
        mt_cfg = getattr(self.cfg, "multitask", None)
        dino_cfg = getattr(self.cfg, "dino", None)
        dino_aux = bool(getattr(dino_cfg, "use_decoder_aux", False)) if dino_cfg is not None else False
        dino_target_space = str(getattr(dino_cfg, "target_space", "dino_tokens")).lower() if dino_cfg is not None else ""
        dino_token_dim = int(getattr(dino_cfg, "hidden_size", 768)) if dino_aux and dino_target_space == "dino_tokens" else 0
        dino_token_grid = int(getattr(dino_cfg, "token_grid", 16)) if dino_cfg is not None else 16
        enabled = bool(getattr(mt_cfg, "enable", False)) if mt_cfg is not None else False
        enabled = enabled or dino_aux
        if not enabled:
            return None
        dec = self.model.model.dec
        in_channels: list[int] = []
        missing = []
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
        fpn_channels = int(getattr(mt_cfg, "fpn_channels", 128))
        num_seg_classes = int(getattr(mt_cfg, "num_seg_classes", 0))
        return FPNSceneHeads(
            in_channels=in_channels,
            fpn_channels=fpn_channels,
            upsample_scale=int(self.cfg.model.scale),
            num_seg_classes=num_seg_classes,
            use_repr_aux=dino_aux,
            repr_token_dim=dino_token_dim,
            repr_token_grid=dino_token_grid,
        )

    def _register_fpn_hooks(self) -> None:
        if self.scene_heads is None and len(self.instruction_adapters) == 0:
            return

        def make_hook(name: str):
            def hook(_module, _inputs, output):
                adapted = output
                if name in self.instruction_adapters:
                    adapted = self.instruction_adapters[name](output)
                self._fpn_feature_cache[name] = adapted
                return adapted
            return hook

        for name in self.fpn_feature_names:
            self.model.model.dec[name].register_forward_hook(make_hook(name))

    def build_lpips(self) -> None:
        if float(self.cfg.loss.lambda_lpips) <= 0:
            return
        try:
            import lpips  # type: ignore
        except Exception as exc:
            raise ImportError("lambda_lpips > 0 but lpips is not installed.") from exc
        self.lpips_model = lpips.LPIPS(net="vgg")
        self.lpips_model.eval().requires_grad_(False)

    def build_dino(self) -> None:
        dino_cfg = getattr(self.cfg, "dino", None)
        enabled = bool(getattr(dino_cfg, "enable", False)) if dino_cfg is not None else False
        if not enabled or float(getattr(self.cfg.loss, "lambda_dino", 0.0)) <= 0:
            return
        model_path = str(getattr(dino_cfg, "model_path", "/home/newdisk/pingc/new_8T/modelscope/dinov2-base"))
        self.dino_model = AutoModel.from_pretrained(model_path, local_files_only=True)
        self.dino_model.eval().requires_grad_(False)
        print(f"[load][dino] {model_path}")

    def count_parameters(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return total, trainable

    def write_trainable_params(self) -> None:
        out_dir = Path(self.cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / "trainable_params.txt", "w", encoding="utf-8") as f:
            for name, param in self.named_parameters():
                if param.requires_grad:
                    f.write(f"{name}\t{param.numel()}\n")

    def dino_preprocess(self, x: torch.Tensor) -> torch.Tensor:
        dino_cfg = getattr(self.cfg, "dino", {})
        size = int(getattr(dino_cfg, "input_size", 224))
        x = x.float().clamp(0.0, 1.0)
        if x.shape[-2:] != (size, size):
            x = F.interpolate(x, size=(size, size), mode="bicubic", align_corners=False).clamp(0.0, 1.0)
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        return (x - mean) / std

    def dino_patch_tokens(self, srgb: torch.Tensor) -> torch.Tensor:
        if self.dino_model is None:
            raise RuntimeError("DINO is enabled but dino_model is not initialized.")
        self.dino_model.eval()
        pixel_values = self.dino_preprocess(srgb)
        output = self.dino_model(pixel_values=pixel_values)
        tokens = output.last_hidden_state
        return tokens[:, 1:, :] if tokens.shape[1] > 1 else tokens

    def dino_repr_loss(self, srgb_pred: torch.Tensor, srgb_gt: torch.Tensor) -> torch.Tensor:
        pred_tokens = self.dino_patch_tokens(srgb_pred)
        with torch.no_grad():
            target_tokens = self.dino_patch_tokens(srgb_gt)
        return dino_patch_cosine_loss(pred_tokens, target_tokens)

    def on_train_epoch_start(self) -> None:
        if self.swinir is not None:
            self.swinir.eval()
        if self.unified_base is not None:
            self.unified_base.eval()

    def get_swinir_base(self, raw: torch.Tensor, patterns: list[str]) -> torch.Tensor:
        if self.swinir is None:
            return raw_preview_from_patterns(raw, patterns)
        packed = self.pack_raw_condition(raw, output_size=int(self.cfg.swinir.input_size), patterns=patterns)
        with torch.no_grad():
            base = self.swinir(packed).clamp(0.0, 1.0)
        if base.shape[-2:] != raw.shape[-2:]:
            base = F.interpolate(base, size=raw.shape[-2:], mode="bilinear", align_corners=False).clamp(0.0, 1.0)
        return base

    def get_unified_base(self, raw: torch.Tensor, patterns: list[str]) -> torch.Tensor:
        if self.unified_base is None:
            return raw_preview_from_patterns(raw, patterns)
        x = unified_sparse_planes_from_raw(raw, patterns)
        input_range = str(getattr(getattr(self.cfg, "unified_base", {}), "input_range", "0,1")).lower().replace(" ", "")
        if input_range in {"-1,1", "m11", "minus1,1"}:
            x = x * 2.0 - 1.0
        with torch.no_grad():
            single_pred, quad_pred, _nona_pred = self.unified_base(x)
        base = torch.empty_like(single_pred)
        is_quad = torch.tensor([_normalize_pattern(pattern) == "QUAD_BAYER" for pattern in patterns], device=raw.device, dtype=torch.bool)
        base[~is_quad] = single_pred[~is_quad]
        base[is_quad] = quad_pred[is_quad]
        if base.shape[-2:] != raw.shape[-2:]:
            base = F.interpolate(base, size=raw.shape[-2:], mode="bilinear", align_corners=False)
        return base.clamp(0.0, 1.0)

    def get_image_base(self, raw: torch.Tensor, patterns: list[str]) -> torch.Tensor:
        if self.swinir is not None:
            return self.get_swinir_base(raw, patterns)
        if self.unified_base is not None:
            return self.get_unified_base(raw, patterns)
        return raw_preview_from_patterns(raw, patterns)

    def pack_raw_condition(
        self,
        raw: torch.Tensor,
        output_size: int | tuple[int, int],
        patterns: list[str],
    ) -> torch.Tensor:
        return _apply_raw_by_pattern(
            raw,
            patterns,
            lambda x, pattern: pack_bayer_pixel_binning(x, output_size=output_size, pattern=pattern),
        )

    def build_raw_low_condition(
        self,
        raw: torch.Tensor,
        cond_size: tuple[int, int],
        patterns: list[str],
    ) -> torch.Tensor:
        base_low = self.pack_raw_condition(raw, cond_size, patterns)
        if self.raw_condition_projector is None:
            return base_low
        return self.raw_condition_projector(raw, patterns, base_low)

    def forward(self, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        raw = batch["raw"].float().clamp(0.0, 1.0)
        patterns = patterns_from_batch(batch, int(raw.shape[0]))
        raw_preview = raw_preview_from_patterns(raw, patterns)
        image_base = self.get_image_base(raw, patterns)
        scale = int(self.cfg.model.scale)
        if raw.shape[-2] % scale != 0 or raw.shape[-1] % scale != 0:
            raise RuntimeError(f"Input spatial size {tuple(raw.shape[-2:])} must be divisible by model.scale={scale}")
        cond_size = (raw.shape[-2] // scale, raw.shape[-1] // scale)
        raw_low = self.build_raw_low_condition(raw, cond_size, patterns)
        cond_parts = [raw_low]
        if self.use_image_base:
            image_base_low = F.pixel_unshuffle(image_base, downscale_factor=scale)
            cond_parts.append(image_base_low)
        # LucidFlux-style explicit conditions:
        #   1) pattern-aware pixel-binned RAW observation in CFA space,
        #   2) optional frozen image prior as low-frequency/color prior.
        # The main canvas remains the analytic bilinear Bayer preview, so the prior
        # guides the U-Net through conditioning instead of replacing the input.
        cond_low = torch.cat(cond_parts, dim=1).clamp(0.0, 1.0)
        expected_cond_channels = int(self.cfg.model.cond_channels)
        if cond_low.shape[1] != expected_cond_channels:
            raise RuntimeError(f"cond_low has {cond_low.shape[1]} channels, expected {expected_cond_channels}")
        x_m11 = raw_preview * 2.0 - 1.0
        lq_m11 = cond_low * 2.0 - 1.0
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
        if self.scene_heads is not None:
            missing = [name for name in self.fpn_feature_names if name not in self._fpn_feature_cache]
            if missing:
                raise RuntimeError(f"Missing FPN features from EDMUNet hooks: {missing}")
            features = [self._fpn_feature_cache[name] for name in self.fpn_feature_names]
            result.update(self.scene_heads(features, output_size=raw.shape[-2:]))
        return result

    def compute_losses(self, out: dict[str, torch.Tensor], batch: dict[str, Any], need_srgb: bool = False) -> dict[str, torch.Tensor]:
        pred = out["pred"].float().clamp(0.0, 1.0)
        gt = batch["lin_gt"].float().clamp(0.0, 1.0)
        lambda_dino = float(getattr(self.cfg.loss, "lambda_dino", 0.0))
        if str(self.cfg.loss.recon_type).lower() == "charbonnier":
            loss_lin = charbonnier_loss(pred, gt)
        else:
            loss_lin = F.l1_loss(pred, gt)
        loss_edge = edge_loss(pred, gt) if float(self.cfg.loss.lambda_edge) > 0 else pred.new_zeros(())
        if need_srgb or float(self.cfg.loss.lambda_srgb) > 0 or float(self.cfg.loss.lambda_lpips) > 0 or lambda_dino > 0:
            srgb_pred = ptp_from_meta(pred, batch["meta"], input_range="0,1", output_range="0,1")
            srgb_gt = ptp_from_meta(gt, batch["meta"], input_range="0,1", output_range="0,1")
        else:
            srgb_pred = pred.detach()
            srgb_gt = gt.detach()
        loss_srgb = F.l1_loss(srgb_pred, srgb_gt) if float(self.cfg.loss.lambda_srgb) > 0 else pred.new_zeros(())
        if float(self.cfg.loss.lambda_lpips) > 0:
            if self.lpips_model is None:
                raise RuntimeError("lambda_lpips > 0 but LPIPS model is not initialized.")
            loss_lpips = self.lpips_model(srgb_pred.float() * 2.0 - 1.0, srgb_gt.float() * 2.0 - 1.0).mean()
        else:
            loss_lpips = pred.new_zeros(())
        loss_dino = pred.new_zeros(())
        if lambda_dino > 0:
            if self.dino_model is None:
                raise RuntimeError("lambda_dino > 0 but DINO model is not initialized.")
            dino_cfg = getattr(self.cfg, "dino", {})
            target_space = str(getattr(dino_cfg, "target_space", "dino_tokens")).lower()
            if target_space == "dino_tokens" and "repr_tokens" in out:
                with torch.no_grad():
                    target_tokens = self.dino_patch_tokens(srgb_gt)
                pred_tokens = out["repr_tokens"].float()
                if pred_tokens.shape != target_tokens.shape:
                    raise RuntimeError(f"repr_tokens shape {tuple(pred_tokens.shape)} must match DINO target {tuple(target_tokens.shape)}")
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
                final_weight = float(getattr(dino_cfg, "final_weight", 1.0))
                aux_weight = float(getattr(dino_cfg, "aux_weight", 0.0))
                loss_dino = final_weight * self.dino_repr_loss(srgb_pred, srgb_gt)
                if aux_weight > 0 and "repr_aux" in out:
                    repr_aux = out["repr_aux"].float().clamp(0.0, 1.0)
                    srgb_aux = ptp_from_meta(repr_aux, batch["meta"], input_range="0,1", output_range="0,1")
                    loss_dino = loss_dino + aux_weight * self.dino_repr_loss(srgb_aux, srgb_gt)
        total = (
            float(self.cfg.loss.lambda_lin) * loss_lin
            + float(self.cfg.loss.lambda_srgb) * loss_srgb
            + float(self.cfg.loss.lambda_lpips) * loss_lpips
            + lambda_dino * loss_dino
            + float(self.cfg.loss.lambda_edge) * loss_edge
        )
        return {
            "loss": total,
            "lin": loss_lin.detach(),
            "srgb": loss_srgb.detach(),
            "lpips": loss_lpips.detach(),
            "dino": loss_dino.detach(),
            "edge": loss_edge.detach(),
            "srgb_pred": srgb_pred.detach(),
            "srgb_gt": srgb_gt.detach(),
        }

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        out = self(batch)
        losses = self.compute_losses(out, batch)
        batch_size = int(batch["raw"].shape[0])
        for key in ("loss", "lin", "srgb", "lpips", "dino", "edge"):
            self.log(f"train/{key}", losses[key], prog_bar=key in {"loss", "lin", "srgb", "lpips", "dino"}, on_step=True, on_epoch=True, sync_dist=True, batch_size=batch_size)
        step = int(self.global_step) + 1
        if self.trainer.is_global_zero and (step == 1 or step % int(self.cfg.train.preview_steps) == 0):
            with torch.no_grad():
                preview_out = self(batch)
                preview_losses = self.compute_losses(preview_out, batch, need_srgb=True)
            save_preview(Path(self.cfg.output_dir) / "previews" / f"train_step_{step:07d}.png", batch, preview_out, preview_losses, step)
        return losses["loss"]

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        out = self(batch)
        losses = self.compute_losses(out, batch, need_srgb=True)
        psnr_lin = calculate_psnr_pt(out["pred"].float(), batch["lin_gt"].float(), crop_border=0).mean()
        psnr_srgb = calculate_psnr_pt(losses["srgb_pred"].float(), losses["srgb_gt"].float(), crop_border=0).mean()
        batch_size = int(batch["raw"].shape[0])
        self.log("val/loss", losses["loss"], prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("val/psnr_lin", psnr_lin, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("val/psnr_srgb", psnr_srgb, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("val/dino", losses["dino"], prog_bar=False, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("val_psnr_lin", psnr_lin, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        self.log("val_psnr_srgb", psnr_srgb, on_step=False, on_epoch=True, sync_dist=True, batch_size=batch_size)
        if self.trainer.is_global_zero and batch_idx == 0:
            save_preview(Path(self.cfg.output_dir) / "previews" / f"val_epoch_{self.current_epoch:04d}.png", batch, out, losses, int(self.global_step))

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=float(self.cfg.train.lr), weight_decay=float(self.cfg.train.weight_decay))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(self.cfg.train.num_epochs)))
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}


def trainer_devices_arg(value: Any) -> Any:
    if isinstance(value, (list, tuple)):
        return [int(v) for v in value]
    if isinstance(value, str) and "," in value:
        return [int(v.strip()) for v in value.split(",") if v.strip()]
    return value


def build_trainer(cfg: Any) -> pl.Trainer:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = TensorBoardLogger(save_dir=str(out_dir.parent), name=out_dir.name)
    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(
            dirpath=str(out_dir / "checkpoints"),
            filename="epoch_{epoch:04d}-psnr_lin_{val_psnr_lin:.3f}-psnr_srgb_{val_psnr_srgb:.3f}",
            monitor="val_psnr_lin",
            mode="max",
            save_top_k=int(cfg.train.save_top_k),
            save_last=True,
            every_n_epochs=1,
            auto_insert_metric_name=False,
        ),
    ]
    strategy = cfg.trainer.strategy
    if str(strategy).startswith("ddp") and "find_unused_parameters_true" in str(strategy):
        strategy = DDPStrategy(find_unused_parameters=True)
    return pl.Trainer(
        accelerator=str(cfg.trainer.accelerator),
        devices=trainer_devices_arg(cfg.trainer.devices),
        strategy=strategy,
        precision=cfg.trainer.precision,
        max_epochs=int(cfg.train.num_epochs),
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
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model_resume", type=str, default="", help="Optional model-state initialization path.")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    if str(args.model_resume).strip():
        cfg.model.resume = str(args.model_resume).strip()
    pl.seed_everything(int(cfg.seed), workers=True)
    datamodule = RawLinearDataModule(cfg)
    model = CTMSRLucidFluxLitModule(cfg)
    trainer = build_trainer(cfg)
    trainer.fit(model=model, datamodule=datamodule)


if __name__ == "__main__":
    main()
