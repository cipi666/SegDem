from __future__ import annotations

import argparse
import os
import sys
import types
import importlib.util
from pathlib import Path
from typing import Any

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image, ImageDraw
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.strategies import DDPStrategy
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from transformers import AutoModel

REPO_ROOT = Path(__file__).resolve().parent
MAMBAIR_ROOT = REPO_ROOT / "pakages" / "MambaIR-main"
CTMSR_ROOT = REPO_ROOT / "pakages" / "CTMSR"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(CTMSR_ROOT))

try:
    from datasets.raw_rggb_stage2_dataset import RawRGGBStage2Dataset  # type: ignore  # noqa: E402
except ImportError:
    class RawRGGBStage2Dataset(Dataset):  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError(
                "RawRGGBStage2Dataset is not bundled in SegDem. "
                "See datasets/README.md and provide a compatible local dataset loader."
            )
from train_edmunet_raw_linear_pl import (  # noqa: E402
    UnifiedSparseRawCondition,
    charbonnier_loss,
    edge_loss,
    load_state_dict_flexible,
    patterns_from_batch,
    raw_preview_from_patterns,
)
from train_edmunet_seg_stage1_pl import (  # noqa: E402
    YoloWorldRawDetectionDataset,
    detection_collate,
    instance_rgb_code_loss,
    vision_banana_instance_masks_to_rgb,
)
from pakages.unified_demosaicing_lsd import SimpleMultiHeadJD  # noqa: E402
from utils.isp import ptp_from_meta  # noqa: E402
from utils.raw import pack_bayer_pixel_binning  # noqa: E402


def _load_mambair_arch():
    """Load the custom MambaIR architecture without colliding with other basicsr copies."""
    arch_dir = MAMBAIR_ROOT / "basicsr" / "archs"
    utils_dir = MAMBAIR_ROOT / "basicsr" / "utils"

    basicsr_pkg = sys.modules.get("basicsr")
    if basicsr_pkg is None:
        basicsr_pkg = types.ModuleType("basicsr")
        basicsr_pkg.__path__ = [str(MAMBAIR_ROOT / "basicsr")]
        sys.modules["basicsr"] = basicsr_pkg
    utils_pkg = sys.modules.get("basicsr.utils")
    if utils_pkg is None:
        utils_pkg = types.ModuleType("basicsr.utils")
        utils_pkg.__path__ = [str(utils_dir)]
        sys.modules["basicsr.utils"] = utils_pkg
    registry_name = "basicsr.utils.registry"
    if registry_name not in sys.modules:
        registry_spec = importlib.util.spec_from_file_location(registry_name, utils_dir / "registry.py")
        if registry_spec is None or registry_spec.loader is None:
            raise ImportError(f"Unable to load {utils_dir / 'registry.py'}")
        registry_module = importlib.util.module_from_spec(registry_spec)
        sys.modules[registry_name] = registry_module
        registry_spec.loader.exec_module(registry_module)

    package_name = "_segdem_mambair_arch_pkg"
    package = types.ModuleType(package_name)
    package.__path__ = [str(arch_dir)]
    sys.modules[package_name] = package

    base_name = f"{package_name}.mambair_arch"
    base_spec = importlib.util.spec_from_file_location(base_name, arch_dir / "mambair_arch.py")
    if base_spec is None or base_spec.loader is None:
        raise ImportError(f"Unable to load {arch_dir / 'mambair_arch.py'}")
    base_module = importlib.util.module_from_spec(base_spec)
    sys.modules[base_name] = base_module
    base_spec.loader.exec_module(base_module)

    custom_name = f"{package_name}.segdem_mambair_arch"
    custom_spec = importlib.util.spec_from_file_location(custom_name, arch_dir / "segdem_mambair_arch.py")
    if custom_spec is None or custom_spec.loader is None:
        raise ImportError(f"Unable to load {arch_dir / 'segdem_mambair_arch.py'}")
    custom_module = importlib.util.module_from_spec(custom_spec)
    sys.modules[custom_name] = custom_module
    custom_spec.loader.exec_module(custom_module)
    return custom_module.SegDemMambaIR


SegDemMambaIR = _load_mambair_arch()


def normalize_pattern(pattern: Any) -> str:
    text = str(pattern).upper().replace("-", "_").replace(" ", "_")
    return "QUAD_BAYER" if "QUAD" in text or text in {"QBC", "QBAYER"} else "RGGB"


def instruction_from_cache(path: str | Path) -> torch.Tensor:
    payload = torch.load(str(path), map_location="cpu")
    if not isinstance(payload, dict):
        return payload.float()
    value = payload.get("instruction_embedding", payload.get("text_embeddings"))
    if value is None:
        raise KeyError(f"No instruction_embedding/text_embeddings found in {path}")
    return value.float()


def load_model_checkpoint(model: nn.Module, path: str | Path, label: str) -> None:
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(path)
    payload = torch.load(str(path), map_location="cpu")
    state = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint format: {path}")

    current = model.state_dict()
    filtered: dict[str, torch.Tensor] = {}
    skipped = 0
    for key, value in state.items():
        original_key = str(key)
        candidates = [original_key]
        if original_key.startswith("module."):
            candidates.append(original_key[len("module.") :])
        if original_key.startswith("module.model."):
            candidates.append(original_key[len("module.") :])
        if original_key.startswith("model.") and original_key[len("model.") :] in current:
            candidates.append(original_key[len("model.") :])
        matched = False
        for cand in candidates:
            if cand in current and torch.is_tensor(value) and tuple(value.shape) == tuple(current[cand].shape):
                filtered[cand] = value
                matched = True
                break
        if not matched:
            skipped += 1
    missing, unexpected = model.load_state_dict(filtered, strict=False)
    print(
        f"[load][{label}] {path} loaded={len(filtered)} missing={len(missing)} "
        f"unexpected={len(unexpected)} skipped={skipped}",
        flush=True,
    )


class RawDataModule(pl.LightningDataModule):
    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.cfg = cfg

    def _roots(self) -> list[str]:
        roots = getattr(self.cfg.data, "roots", None)
        if isinstance(roots, str):
            roots = [item.strip() for item in roots.split(",") if item.strip()]
        if not roots:
            roots = [self.cfg.data.root]
        return [str(Path(root).expanduser()) for root in roots]

    def _build(self, split: str) -> Dataset:
        max_images = int(
            getattr(self.cfg.data, "max_train_images", 0)
            if split == "train"
            else getattr(self.cfg.data, "max_val_images", 64)
        )
        datasets = [
            RawRGGBStage2Dataset(
                data_root=root,
                split=split,
                crop_size=int(self.cfg.data.crop_size),
                val_ratio=float(self.cfg.data.val_ratio),
                augment=False,
                max_images=max_images if max_images > 0 else None,
                seed=int(self.cfg.seed),
                load_hypersim_geometry=False,
                load_hypersim_depth=False,
                load_hypersim_normal=False,
                load_hypersim_semantic=False,
            )
            for root in self._roots()
        ]
        return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)

    def setup(self, stage: str | None = None) -> None:
        self.train_dataset = self._build("train")
        self.val_dataset = self._build("val")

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


class InstanceDataModule(pl.LightningDataModule):
    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.cfg = cfg

    def _build(self, split: str) -> Dataset:
        inst_cfg = self.cfg.instance_data
        roots = list(inst_cfg.roots)
        datasets = []
        max_images = int(
            getattr(inst_cfg, "max_train_images", 0)
            if split == "train"
            else getattr(inst_cfg, "max_val_images", 64)
        )
        for item in roots:
            root = Path(str(item.root))
            datasets.append(
                YoloWorldRawDetectionDataset(
                    image_root=root / str(getattr(inst_cfg, "image_subdir", "raw_lq")),
                    annotation_file=str(item.annotation),
                    image_size=int(inst_cfg.image_size),
                    split=split,
                    val_ratio=float(inst_cfg.val_ratio),
                    seed=int(self.cfg.seed),
                    max_images=max_images,
                    pattern=str(getattr(inst_cfg, "pattern", "mixed")),
                    gaussian_sigma_range=tuple(getattr(inst_cfg, "gaussian_sigma_range", [0.0, 0.01])),
                )
            )
        return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)

    def setup(self, stage: str | None = None) -> None:
        self.train_dataset = self._build("train")
        self.val_dataset = self._build("val")

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=int(self.cfg.instance_data.batch_size),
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
            batch_size=int(self.cfg.instance_data.val_batch_size),
            shuffle=False,
            num_workers=int(self.cfg.train.num_workers),
            pin_memory=True,
            drop_last=False,
            persistent_workers=int(self.cfg.train.num_workers) > 0,
            collate_fn=detection_collate,
        )


def tensor_to_uint8(x: torch.Tensor) -> Any:
    x = x.detach().float().clamp(0.0, 1.0).cpu()
    if x.ndim == 3:
        x = x.permute(1, 2, 0)
    return (x.numpy() * 255.0).round().astype("uint8")


def save_grid(path: Path, panels: list[tuple[str, torch.Tensor]], title: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [(name, Image.fromarray(tensor_to_uint8(image)).convert("RGB")) for name, image in panels]
    width, height = images[0][1].size
    label_h, title_h = 26, 28
    canvas = Image.new("RGB", (width * len(images), height + label_h + title_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), title, fill="black")
    for idx, (name, image) in enumerate(images):
        x = idx * width
        draw.text((x + 5, title_h + 5), name, fill="black")
        canvas.paste(image, (x, title_h + label_h))
    canvas.save(path)


def psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    mse = (pred.float().clamp(0, 1) - target.float().clamp(0, 1)).pow(2).flatten(1).mean(1)
    return (-10.0 * torch.log10(mse + 1e-10)).mean()


class MambaIRRawLitModule(pl.LightningModule):
    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.cfg = cfg
        self.task = str(cfg.task).lower()
        self.save_hyperparameters(OmegaConf.to_container(cfg, resolve=True))

        input_cfg = getattr(cfg, "input", {})
        default_proxy = "jd3net" if bool(getattr(input_cfg, "use_unified_proxy", True)) else "preview"
        self.proxy_type = str(getattr(input_cfg, "proxy_type", default_proxy)).lower().strip()
        if self.proxy_type == "unified":
            self.proxy_type = "jd3net"
        if self.proxy_type not in {"jd3net", "bilinear", "preview"}:
            raise ValueError(f"Unsupported input.proxy_type={self.proxy_type!r}")
        self.unified_base: nn.Module | None = None
        if self.proxy_type == "jd3net":
            base_cfg = cfg.unified_base
            self.unified_base = SimpleMultiHeadJD(
                filters=int(base_cfg.filters),
                depth=int(base_cfg.depth),
                n_resblocks=int(base_cfg.n_resblocks),
                out_channels=3,
            )
            load_state_dict_flexible(self.unified_base, str(base_cfg.ckpt), strict=False, label="unified_base")
            self.unified_base.eval().requires_grad_(False)

        self.raw_projector = UnifiedSparseRawCondition(
            scale=int(cfg.raw_condition.scale),
            out_channels=int(cfg.raw_condition.channels),
            hidden_channels=int(cfg.raw_condition.hidden_channels),
            residual_scale=float(cfg.raw_condition.residual_scale),
        )
        instruction = instruction_from_cache(str(cfg.instruction.embedding_cache))
        self.instruction = instruction

        model_cfg = cfg.model
        self.model = SegDemMambaIR(
            state_channels=3,
            raw_condition_channels=int(cfg.raw_condition.channels),
            out_channels=3,
            img_size=int(model_cfg.img_size),
            patch_size=int(model_cfg.patch_size),
            embed_dim=int(model_cfg.embed_dim),
            depths=tuple(int(x) for x in model_cfg.depths),
            d_state=int(model_cfg.d_state),
            mlp_ratio=float(model_cfg.mlp_ratio),
            drop_rate=float(model_cfg.drop_rate),
            drop_path_rate=float(model_cfg.drop_path_rate),
            patch_norm=bool(model_cfg.patch_norm),
            use_checkpoint=bool(model_cfg.use_checkpoint),
            img_range=float(model_cfg.img_range),
            resi_connection=str(model_cfg.resi_connection),
            use_raw_correction=bool(model_cfg.use_raw_correction),
            raw_correction_hidden=int(model_cfg.raw_correction_hidden),
            raw_correction_scale=float(model_cfg.raw_correction_scale),
            use_instruction_adapter=bool(model_cfg.use_instruction_adapter),
            instruction_dim=int(instruction.shape[-1]),
            adapter_bottleneck_ratio=int(model_cfg.adapter_bottleneck_ratio),
            adapter_init_scale=float(model_cfg.adapter_init_scale),
            repr_token_dim=int(model_cfg.repr_token_dim),
            repr_token_grid=int(model_cfg.repr_token_grid),
            repr_fpn_channels=int(model_cfg.repr_fpn_channels),
            use_repr_aux=bool(model_cfg.use_repr_aux),
        )

        init_from = str(getattr(cfg, "init_from", "") or "").strip()
        if init_from:
            load_model_checkpoint(self, init_from, "segmentation_pretrained")

        self.lpips_model: nn.Module | None = None
        if float(cfg.loss.lambda_lpips) > 0:
            import lpips

            self.lpips_model = lpips.LPIPS(net=str(cfg.loss.lpips_net))
            self.lpips_model.eval().requires_grad_(False)

        self.dino_model: nn.Module | None = None
        if float(cfg.loss.lambda_dino) > 0:
            self.dino_model = AutoModel.from_pretrained(
                str(cfg.dino.model_path),
                local_files_only=True,
            )
            self.dino_model.eval().requires_grad_(False)

    def _patterns(self, batch: dict[str, Any]) -> list[str]:
        return [normalize_pattern(item) for item in patterns_from_batch(batch, int(batch["raw"].shape[0]))]

    def _proxy(self, raw: torch.Tensor, patterns: list[str]) -> torch.Tensor:
        if self.proxy_type in {"bilinear", "preview"}:
            return raw_preview_from_patterns(raw, patterns).clamp(0.0, 1.0)
        if self.unified_base is None:
            return raw_preview_from_patterns(raw, patterns).clamp(0.0, 1.0)
        sparse = []
        for idx, pattern in enumerate(patterns):
            name = pattern
            x = raw[idx : idx + 1]
            from train_edmunet_raw_linear_pl import unified_sparse_planes_from_raw

            sparse.append(unified_sparse_planes_from_raw(x, [name]))
        sparse = torch.cat(sparse, dim=0)
        input_range = str(getattr(getattr(self.cfg, "unified_base", {}), "input_range", "0,1")).lower().replace(" ", "")
        if input_range in {"-1,1", "m11", "minus1,1"}:
            sparse = sparse * 2.0 - 1.0
        with torch.no_grad():
            single, quad, _ = self.unified_base(sparse)
        is_quad = torch.tensor([p == "QUAD_BAYER" for p in patterns], device=raw.device, dtype=torch.bool)
        proxy = torch.empty_like(single)
        proxy[~is_quad] = single[~is_quad]
        proxy[is_quad] = quad[is_quad]
        if proxy.shape[-2:] != raw.shape[-2:]:
            proxy = F.interpolate(proxy, size=raw.shape[-2:], mode="bilinear", align_corners=False)
        return proxy.clamp(0.0, 1.0)

    def _condition(self, raw: torch.Tensor, patterns: list[str]) -> torch.Tensor:
        size = (raw.shape[-2] // int(self.cfg.raw_condition.scale), raw.shape[-1] // int(self.cfg.raw_condition.scale))
        base = torch.cat(
            [
                pack_bayer_pixel_binning(raw[i : i + 1], output_size=size, pattern=patterns[i])
                for i in range(raw.shape[0])
            ],
            dim=0,
        )
        return self.raw_projector(raw, patterns, base).clamp(0.0, 1.0)

    def _forward(self, batch: dict[str, Any], task: str) -> dict[str, torch.Tensor]:
        raw = batch["raw"].float().clamp(0.0, 1.0)
        patterns = self._patterns(batch)
        proxy = self._proxy(raw, patterns)
        use_gt_seg_state = (
            task in {"segmentation", "instance_seg", "instance_segmentation"}
            and bool(getattr(getattr(self.cfg, "segmentation", {}), "use_gt_linear_input", True))
        )
        if use_gt_seg_state:
            state = batch["lin_gt"].float().clamp(0.0, 1.0)
        else:
            state = proxy if bool(self.cfg.input.use_unified_proxy) else raw_preview_from_patterns(raw, patterns)
        condition = self._condition(raw, patterns)
        instruction = self.instruction.to(device=state.device, dtype=state.dtype)
        output = self.model(state, raw_condition=condition, instruction=instruction, return_dict=True)
        pred = output["pred"].float().clamp(0.0, 1.0)
        output.update({"pred": pred, "proxy": proxy, "state": state, "condition": condition})
        return output

    def _dino_tokens(self, image: torch.Tensor) -> torch.Tensor:
        size = int(self.cfg.dino.input_size)
        image = image.float().clamp(0.0, 1.0)
        image = F.interpolate(image, size=(size, size), mode="bicubic", align_corners=False)
        mean = image.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = image.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        tokens = self.dino_model(pixel_values=(image - mean) / std).last_hidden_state
        return F.normalize(tokens[:, 1:], dim=-1, eps=1e-6)

    def _dino_loss(self, pred_tokens: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.dino_model is None:
            return pred_tokens.new_zeros(())
        with torch.no_grad():
            target_tokens = self._dino_tokens(target)
        if pred_tokens.shape != target_tokens.shape:
            raise RuntimeError(f"DINO token mismatch: {tuple(pred_tokens.shape)} vs {tuple(target_tokens.shape)}")
        return F.smooth_l1_loss(
            F.layer_norm(pred_tokens.float(), (pred_tokens.shape[-1],)),
            F.layer_norm(target_tokens.float(), (target_tokens.shape[-1],)),
        )

    def _demosaic_losses(self, out: dict[str, torch.Tensor], batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        pred = out["pred"]
        gt = batch["lin_gt"].float().clamp(0.0, 1.0)
        srgb_pred = ptp_from_meta(pred, batch["meta"], input_range="0,1", output_range="0,1")
        srgb_gt = ptp_from_meta(gt, batch["meta"], input_range="0,1", output_range="0,1")
        zero = pred.new_zeros(())
        loss_lpips = zero
        if self.lpips_model is not None:
            loss_lpips = self.lpips_model(srgb_pred * 2.0 - 1.0, srgb_gt * 2.0 - 1.0).mean()
        loss_dino = zero
        if self.dino_model is not None and "repr_tokens" in out:
            loss_dino = self._dino_loss(out["repr_tokens"], srgb_gt)
        loss_lin = charbonnier_loss(pred, gt)
        loss_srgb = F.l1_loss(srgb_pred, srgb_gt)
        loss_edge = edge_loss(pred, gt)
        total = (
            float(self.cfg.loss.lambda_lin) * loss_lin
            + float(self.cfg.loss.lambda_srgb) * loss_srgb
            + float(self.cfg.loss.lambda_lpips) * loss_lpips
            + float(self.cfg.loss.lambda_dino) * loss_dino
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

    def _seg_losses(self, out: dict[str, torch.Tensor], batch: dict[str, Any]) -> dict[str, torch.Tensor]:
        if "repr_aux" not in out:
            raise RuntimeError("Segmentation training requires model.use_repr_aux=true.")
        pred_rgb = out["repr_aux"].float().clamp(0.0, 1.0)
        rgb_target, _ = vision_banana_instance_masks_to_rgb(
            batch["masks"],
            image_size=tuple(pred_rgb.shape[-2:]),
            device=pred_rgb.device,
            dtype=pred_rgb.dtype,
        )
        zero = pred_rgb.new_zeros(())
        code = instance_rgb_code_loss(pred_rgb, batch["masks"], self.cfg, zero)
        loss_dino = zero
        if self.dino_model is not None and "repr_tokens" in out:
            loss_dino = self._dino_loss(
                out["repr_tokens"],
                ptp_from_meta(batch["lin_gt"].float(), batch["meta"], input_range="0,1", output_range="0,1"),
            )
        total = float(self.cfg.loss.lambda_instance) * code["total"] + float(self.cfg.loss.lambda_dino) * loss_dino
        return {
            "loss": total,
            "instance": code["total"].detach(),
            "dice": code["dice_score"].detach(),
            "fg_iou": code["fg_iou"].detach(),
            "dino": loss_dino.detach(),
            "target_rgb": rgb_target.detach(),
        }

    def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:
        out = self._forward(batch, self.task)
        if self.task in {"segmentation", "instance_seg", "instance_segmentation"}:
            losses = self._seg_losses(out, batch)
            self.log("train/loss", losses["loss"], prog_bar=True, on_step=True, on_epoch=False, sync_dist=False)
            self.log("train/seg_dice", losses["dice"], prog_bar=True, on_step=True, on_epoch=False, sync_dist=False)
            self.log("train/seg_fg_iou", losses["fg_iou"], prog_bar=True, on_step=True, on_epoch=False, sync_dist=False)
            self._maybe_preview(batch, out, losses, "train_seg")
            return losses["loss"]
        losses = self._demosaic_losses(out, batch)
        for key, value in losses.items():
            if key not in {"srgb_pred", "srgb_gt"}:
                self.log(f"train/{key}", value, prog_bar=key in {"loss", "lin", "srgb", "lpips"}, on_step=True, on_epoch=False, sync_dist=False)
        self._maybe_preview(batch, out, losses, "train")
        return losses["loss"]

    def validation_step(self, batch: dict[str, Any], batch_idx: int) -> None:
        out = self._forward(batch, self.task)
        if self.task in {"segmentation", "instance_seg", "instance_segmentation"}:
            losses = self._seg_losses(out, batch)
            self.log("val/loss", losses["loss"], prog_bar=True, on_epoch=True, sync_dist=True)
            self.log("val/seg_dice", losses["dice"], prog_bar=True, on_epoch=True, sync_dist=True)
            self.log("val/seg_fg_iou", losses["fg_iou"], prog_bar=True, on_epoch=True, sync_dist=True)
            self.log("val_metric", losses["dice"], on_epoch=True, sync_dist=True)
            if batch_idx == 0 and self.trainer.is_global_zero:
                self._save_seg_preview(batch, out, losses, "val_seg")
            return
        losses = self._demosaic_losses(out, batch)
        psnr_lin = psnr(out["pred"], batch["lin_gt"])
        psnr_srgb = psnr(losses["srgb_pred"], losses["srgb_gt"])
        self.log("val/loss", losses["loss"], prog_bar=True, on_epoch=True, sync_dist=True)
        self.log("val/psnr_lin", psnr_lin, prog_bar=True, on_epoch=True, sync_dist=True)
        self.log("val/psnr_srgb", psnr_srgb, prog_bar=True, on_epoch=True, sync_dist=True)
        self.log("val_metric", psnr_lin, on_epoch=True, sync_dist=True)
        if batch_idx == 0 and self.trainer.is_global_zero:
            self._save_demo_preview(batch, out, losses, "val")

    def _maybe_preview(self, batch: dict[str, Any], out: dict[str, torch.Tensor], losses: dict[str, torch.Tensor], split: str) -> None:
        step = int(self.global_step) + 1
        if self.trainer.is_global_zero and step > 0 and step % int(self.cfg.train.preview_steps) == 0:
            if self.task in {"segmentation", "instance_seg", "instance_segmentation"}:
                self._save_seg_preview(batch, out, losses, split)
            else:
                self._save_demo_preview(batch, out, losses, split)

    def _save_demo_preview(self, batch: dict[str, Any], out: dict[str, torch.Tensor], losses: dict[str, torch.Tensor], split: str) -> None:
        idx = 0
        path = Path(self.cfg.output_dir) / "previews" / f"{split}_step_{int(self.global_step):07d}.png"
        save_grid(
            path,
            [
                ("raw preview", raw_preview_from_patterns(batch["raw"][idx : idx + 1], self._patterns(batch))[0]),
                ("proxy", out["proxy"][idx]),
                ("pred linear", out["pred"][idx]),
                ("gt linear", batch["lin_gt"][idx]),
                ("pred sRGB", losses["srgb_pred"][idx]),
                ("gt sRGB", losses["srgb_gt"][idx]),
            ],
            f"{split} step={int(self.global_step)}",
        )

    def _save_seg_preview(self, batch: dict[str, Any], out: dict[str, torch.Tensor], losses: dict[str, torch.Tensor], split: str) -> None:
        idx = 0
        path = Path(self.cfg.output_dir) / "previews" / f"{split}_step_{int(self.global_step):07d}.png"
        raw_preview = raw_preview_from_patterns(batch["raw"][idx : idx + 1], self._patterns(batch))[0]
        target = losses["target_rgb"][idx]
        pred = out["repr_aux"][idx].clamp(0.0, 1.0)
        save_grid(path, [("raw preview", raw_preview), ("proxy", out["proxy"][idx]), ("pred seg RGB", pred), ("gt seg RGB", target)], f"{split} step={int(self.global_step)}")

    def configure_optimizers(self):
        params = list(self.model.parameters()) + list(self.raw_projector.parameters())
        return torch.optim.AdamW(
            [p for p in params if p.requires_grad],
            lr=float(self.cfg.train.lr),
            weight_decay=float(self.cfg.train.weight_decay),
        )


class SaveNowCheckpoint(pl.Callback):
    def __init__(self, output_dir: str | Path) -> None:
        super().__init__()
        self.flag = Path(output_dir) / "SAVE_NOW"

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if trainer.is_global_zero and self.flag.exists():
            path = Path(pl_module.cfg.output_dir) / "checkpoints" / f"manual_step_{trainer.global_step:07d}.ckpt"
            path.parent.mkdir(parents=True, exist_ok=True)
            trainer.save_checkpoint(str(path))
            self.flag.unlink(missing_ok=True)
            print(f"[checkpoint] saved {path}", flush=True)


class ValidatedStepCheckpoint(pl.Callback):
    """Save checkpoints only after validation has produced val_metric."""

    def __init__(self, output_dir: str | Path, every_n_steps: int) -> None:
        super().__init__()
        self.output_dir = Path(output_dir)
        self.every_n_steps = int(every_n_steps)
        self._saved_steps: set[int] = set()

    def on_validation_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        step = int(trainer.global_step)
        if step <= 0 or self.every_n_steps <= 0 or step % self.every_n_steps != 0:
            return
        if step in self._saved_steps:
            return
        if trainer.is_global_zero:
            metrics = trainer.callback_metrics
            value = metrics.get("val_metric")
            metric = float(value.detach().cpu()) if torch.is_tensor(value) else float(value) if value is not None else float("nan")
            ckpt_dir = self.output_dir / "checkpoints"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            path = ckpt_dir / f"step_{step:07d}-val_metric_{metric:.4f}.ckpt"
            trainer.save_checkpoint(str(path))
            print(f"[checkpoint] saved validated step checkpoint: {path}", flush=True)
        trainer.strategy.barrier("validated_step_checkpoint")
        self._saved_steps.add(step)


def build_trainer(cfg: Any) -> pl.Trainer:
    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_steps = int(getattr(cfg.train, "checkpoint_steps", 0))
    callbacks = [SaveNowCheckpoint(out), LearningRateMonitor(logging_interval="step")]
    if checkpoint_steps <= 0:
        callbacks.insert(
            0,
            ModelCheckpoint(
                dirpath=str(out / "checkpoints"),
                filename="epoch_{epoch:04d}-metric_{val_metric:.4f}",
                monitor="val_metric",
                mode="max",
                save_top_k=int(cfg.train.save_top_k),
                save_last=True,
                auto_insert_metric_name=False,
            ),
        )
    if checkpoint_steps > 0:
        callbacks.insert(
            0,
            ValidatedStepCheckpoint(out, every_n_steps=checkpoint_steps),
        )
    strategy = str(cfg.trainer.strategy)
    if strategy == "ddp_find_unused_parameters_true":
        strategy = DDPStrategy(find_unused_parameters=True)
    return pl.Trainer(
        accelerator=str(cfg.trainer.accelerator),
        devices=cfg.trainer.devices,
        strategy=strategy,
        precision=str(cfg.trainer.precision),
        max_epochs=int(cfg.train.num_epochs),
        max_steps=int(getattr(cfg.train, "max_steps", -1)),
        logger=TensorBoardLogger(save_dir=str(out), name="tb"),
        callbacks=callbacks,
        log_every_n_steps=int(cfg.train.log_every),
        val_check_interval=int(cfg.train.val_steps),
        gradient_clip_val=float(cfg.train.grad_clip_norm),
        num_sanity_val_steps=int(cfg.trainer.num_sanity_val_steps),
        benchmark=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--init_from", default="")
    parser.add_argument("--ckpt_path", default="")
    parser.add_argument("--devices", default="", help="Optional Lightning devices override, e.g. 1 or 0,1.")
    parser.add_argument("--strategy", default="", help="Optional Lightning strategy override, e.g. auto.")
    parser.add_argument("--num_workers", type=int, default=-1, help="Optional dataloader worker override.")
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    cfg.init_from = args.init_from
    if str(args.devices).strip():
        devices = str(args.devices).strip()
        cfg.trainer.devices = int(devices) if devices.isdigit() else [int(item) for item in devices.split(",") if item.strip()]
    if str(args.strategy).strip():
        cfg.trainer.strategy = str(args.strategy).strip()
    if int(args.num_workers) >= 0:
        cfg.train.num_workers = int(args.num_workers)
    pl.seed_everything(int(cfg.seed), workers=True)
    task = str(cfg.task).lower()
    datamodule = InstanceDataModule(cfg) if task in {"segmentation", "instance_seg", "instance_segmentation"} else RawDataModule(cfg)
    model = MambaIRRawLitModule(cfg)
    build_trainer(cfg).fit(model, datamodule=datamodule, ckpt_path=args.ckpt_path or None)


if __name__ == "__main__":
    main()
