from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from PIL import Image, ImageDraw
from torch.utils.data import ConcatDataset, DataLoader, Dataset


REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

try:
    from datasets.raw_rggb_stage2_dataset import RawRGGBStage2Dataset  # type: ignore  # noqa: E402
except ImportError:
    class RawRGGBStage2Dataset(Dataset):  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError(
                "RawRGGBStage2Dataset is not bundled in SegDem. "
                "See datasets/README.md and provide a compatible local dataset loader."
            )
from train_edmunet_raw_linear_pl import CTMSRLucidFluxLitModule  # noqa: E402
from utils.isp import ptp_from_meta  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SegDem-EDMUNet RAW Bayer -> linear RGB.")
    parser.add_argument("--config", type=str, default="configs/edmunet/train_edmunet_demosaic.yaml")
    parser.add_argument("--checkpoint", type=str, default="", help="Checkpoint path. Empty selects best/last under --weight_dir.")
    parser.add_argument("--weight_dir", type=str, default="", help="Experiment dir containing checkpoints/. Empty uses config output_dir.")
    parser.add_argument("--output_dir", type=str, default="", help="Output dir. Empty uses weight_dir/eval_full.")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"])
    parser.add_argument("--roots", type=str, default="", help="Comma-separated eval root override.")
    parser.add_argument("--crop_size", type=int, default=0, help="Override cfg.data.crop_size when > 0.")
    parser.add_argument("--val_ratio", type=float, default=-1.0, help="Override cfg.data.val_ratio when >= 0.")
    parser.add_argument("--max_images", type=int, default=0, help="0 evaluates the full split; >0 limits each root.")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--save_vis", type=int, default=32)
    parser.add_argument("--lpips", action="store_true", help="Also compute LPIPS on PTP/sRGB images.")
    parser.add_argument(
        "--unified_base_ckpt",
        type=str,
        default="",
        help="Optional unified demosaicing base checkpoint. Empty uses config unified_base.ckpt.",
    )
    return parser.parse_args()


def normalize_roots(cfg: Any) -> list[str]:
    roots = getattr(cfg.data, "roots", None) or getattr(cfg.data, "data_roots", None)
    if isinstance(roots, str):
        roots = [item.strip() for item in roots.split(",") if item.strip()]
    if not roots:
        roots = [cfg.data.root]
    return [str(Path(root).expanduser()) for root in roots]


def find_checkpoint(weight_dir: Path) -> Path:
    ckpt_dir = weight_dir / "checkpoints"
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Checkpoint directory not found: {ckpt_dir}")
    candidates = sorted(ckpt_dir.glob("*.ckpt"))
    if not candidates:
        raise FileNotFoundError(f"No .ckpt files found in {ckpt_dir}")

    def psnr_score(path: Path) -> float:
        match = re.search(r"psnr_lin_([0-9.]+)", path.name)
        return float(match.group(1)) if match else float("-inf")

    scored = [(psnr_score(path), path) for path in candidates if path.name != "last.ckpt"]
    valid = [item for item in scored if item[0] != float("-inf")]
    if valid:
        return max(valid, key=lambda item: item[0])[1]
    last = ckpt_dir / "last.ckpt"
    return last if last.exists() else candidates[-1]


def build_dataset(cfg: Any, split: str, max_images: int) -> Dataset:
    datasets: list[RawRGGBStage2Dataset] = []
    for root in normalize_roots(cfg):
        datasets.append(
            RawRGGBStage2Dataset(
                data_root=root,
                split=split,
                crop_size=int(cfg.data.crop_size),
                val_ratio=float(cfg.data.val_ratio),
                augment=False,
                max_images=max_images if max_images > 0 else None,
                seed=int(cfg.seed),
                load_hypersim_geometry=False,
                load_hypersim_depth=False,
                load_hypersim_normal=False,
                load_hypersim_semantic=False,
            )
        )
    return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)


def psnr_pt(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    pred = pred.float().clamp(0.0, 1.0)
    target = target.float().clamp(0.0, 1.0)
    mse = (pred - target).pow(2).flatten(1).mean(1)
    return -10.0 * torch.log10(mse + eps)


def ssim_pt(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = pred.float().clamp(0.0, 1.0)
    target = target.float().clamp(0.0, 1.0)
    channels = pred.shape[1]
    kernel_1d = pred.new_tensor([1, 4, 6, 4, 1], dtype=torch.float32)
    kernel_2d = kernel_1d[:, None] @ kernel_1d[None, :]
    kernel_2d = kernel_2d / kernel_2d.sum()
    kernel = kernel_2d.view(1, 1, 5, 5).repeat(channels, 1, 1, 1)
    mu_x = F.conv2d(pred, kernel, padding=2, groups=channels)
    mu_y = F.conv2d(target, kernel, padding=2, groups=channels)
    sigma_x = F.conv2d(pred * pred, kernel, padding=2, groups=channels) - mu_x * mu_x
    sigma_y = F.conv2d(target * target, kernel, padding=2, groups=channels) - mu_y * mu_y
    sigma_xy = F.conv2d(pred * target, kernel, padding=2, groups=channels) - mu_x * mu_y
    c1 = 0.01**2
    c2 = 0.03**2
    score = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.pow(2) + mu_y.pow(2) + c1) * (sigma_x + sigma_y + c2)
    )
    return score.flatten(1).mean(1)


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
    label_h = 26
    title_h = 28
    canvas = Image.new("RGB", (width * len(images), height + label_h + title_h), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 6), title, fill=(0, 0, 0))
    for idx, (label, image) in enumerate(images):
        x0 = idx * width
        draw.text((x0 + 6, title_h + 6), label, fill=(0, 0, 0))
        canvas.paste(image, (x0, title_h + label_h))
    canvas.save(path)


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if torch.is_tensor(value):
            moved[key] = value.to(device, non_blocking=True)
        elif isinstance(value, dict):
            moved[key] = {
                sub_key: (sub_value.to(device, non_blocking=True) if torch.is_tensor(sub_value) else sub_value)
                for sub_key, sub_value in value.items()
            }
        else:
            moved[key] = value
    return moved


def build_lpips(device: torch.device):
    try:
        import lpips  # type: ignore
    except Exception as exc:
        print(f"[warning] LPIPS disabled: {exc}")
        return None
    metric = lpips.LPIPS(net="vgg").eval().requires_grad_(False).to(device)
    return metric


def normalize_pattern_name(pattern: Any) -> str:
    text = str(pattern).upper().replace("-", "_").replace(" ", "_")
    if text in {"QUADBAYER", "QBC", "QBAYER"}:
        return "QUAD_BAYER"
    if "QUAD" in text:
        return "QUAD_BAYER"
    return text or "RGGB"


def patterns_from_batch(batch: dict[str, Any], batch_size: int) -> list[str]:
    meta = batch.get("meta", {})
    pattern = meta.get("pattern", "RGGB") if isinstance(meta, dict) else "RGGB"
    if isinstance(pattern, str):
        return [normalize_pattern_name(pattern)] * batch_size
    if isinstance(pattern, (list, tuple)):
        values = [normalize_pattern_name(item) for item in pattern]
        if len(values) == batch_size:
            return values
        if len(values) == 1:
            return values * batch_size
    return ["RGGB"] * batch_size


def update_metric_bucket(
    bucket_sums: dict[str, float],
    bucket_counts: dict[str, int],
    metric_tensors: dict[str, torch.Tensor],
    sample_idx: int,
) -> None:
    for key, values in metric_tensors.items():
        scalar = float(values[sample_idx].detach().cpu())
        bucket_sums[key] = bucket_sums.get(key, 0.0) + scalar
        bucket_counts[key] = bucket_counts.get(key, 0) + 1


def summarize_bucket(bucket_sums: dict[str, float], bucket_counts: dict[str, int]) -> dict[str, float | int]:
    summary: dict[str, float | int] = {}
    for key, total in bucket_sums.items():
        count = bucket_counts.get(key, 0)
        if count > 0:
            summary[key] = total / count
    summary["num_samples"] = bucket_counts.get("psnr_lin", 0)
    return summary


@torch.no_grad()
def main() -> None:
    args = parse_args()
    cfg = OmegaConf.load(args.config)
    if str(args.roots).strip():
        cfg.data.roots = [item.strip() for item in str(args.roots).split(",") if item.strip()]
        cfg.data.root = cfg.data.roots[0]
    if int(args.crop_size) > 0:
        cfg.data.crop_size = int(args.crop_size)
    if float(args.val_ratio) >= 0:
        cfg.data.val_ratio = float(args.val_ratio)
    weight_dir = Path(args.weight_dir or str(cfg.output_dir))
    checkpoint = Path(args.checkpoint) if args.checkpoint else find_checkpoint(weight_dir)
    output_dir = Path(args.output_dir) if args.output_dir else weight_dir / f"eval_{args.split}_full"
    output_dir.mkdir(parents=True, exist_ok=True)

    cfg.model.resume = str(checkpoint)
    cfg.output_dir = "/tmp/ctmsr_lucidflux_eval_init"
    # Evaluation should follow the current unified-base CTMSR path, not the older
    # SwinIR prior path. This keeps the test script safe even when an old config
    # accidentally enables swinir.use.
    if "swinir" in cfg:
        cfg.swinir.use = False
    if "unified_base" in cfg:
        cfg.unified_base.use = True
        if args.unified_base_ckpt:
            cfg.unified_base.ckpt = str(Path(args.unified_base_ckpt).expanduser())
    # DINO-JEPA is a training-only auxiliary objective. It is not needed for
    # final image quality evaluation, so skip loading DINO to make testing fast.
    cfg.loss.lambda_dino = 0.0
    cfg.dino.enable = False
    cfg.dino.use_decoder_aux = False
    cfg.loss.lambda_lpips = 0.0

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    dataset = build_dataset(cfg, split=args.split, max_images=int(args.max_images))
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=device.type == "cuda",
        drop_last=False,
        persistent_workers=int(args.num_workers) > 0,
    )
    print(f"[eval] checkpoint={checkpoint}")
    print(f"[eval] roots={normalize_roots(cfg)}")
    print(f"[eval] split={args.split} samples={len(dataset)}")

    model = CTMSRLucidFluxLitModule(cfg).eval().to(device)
    lpips_model = build_lpips(device) if args.lpips else None

    sums: dict[str, float] = {
        "psnr_lin": 0.0,
        "ssim_lin": 0.0,
        "psnr_srgb": 0.0,
        "ssim_srgb": 0.0,
        "lpips_srgb": 0.0,
    }
    counts: dict[str, int] = {key: 0 for key in sums}
    pattern_sums: dict[str, dict[str, float]] = {}
    pattern_counts: dict[str, dict[str, int]] = {}
    vis_count = 0
    metrics_jsonl = output_dir / "metrics.jsonl"

    with metrics_jsonl.open("w", encoding="utf-8") as f:
        for batch_idx, batch in enumerate(loader):
            batch = move_batch_to_device(batch, device)
            out = model(batch)
            pred = out["pred"].float().clamp(0.0, 1.0)
            gt = batch["lin_gt"].float().clamp(0.0, 1.0)
            srgb_pred = ptp_from_meta(pred, batch["meta"], input_range="0,1", output_range="0,1").clamp(0.0, 1.0)
            srgb_gt = ptp_from_meta(gt, batch["meta"], input_range="0,1", output_range="0,1").clamp(0.0, 1.0)

            metric_tensors: dict[str, torch.Tensor] = {
                "psnr_lin": psnr_pt(pred, gt),
                "ssim_lin": ssim_pt(pred, gt),
                "psnr_srgb": psnr_pt(srgb_pred, srgb_gt),
                "ssim_srgb": ssim_pt(srgb_pred, srgb_gt),
            }
            if lpips_model is not None:
                metric_tensors["lpips_srgb"] = lpips_model(srgb_pred * 2.0 - 1.0, srgb_gt * 2.0 - 1.0).flatten()

            names = batch.get("name", None)
            if isinstance(names, str):
                names = [names]
            if not isinstance(names, list):
                names = [f"sample_{batch_idx * int(args.batch_size) + i:06d}" for i in range(pred.shape[0])]
            patterns = patterns_from_batch(batch, int(pred.shape[0]))

            for i, name in enumerate(names):
                pattern = patterns[i] if i < len(patterns) else "RGGB"
                row: dict[str, Any] = {"name": str(name), "pattern": pattern}
                for key, values in metric_tensors.items():
                    scalar = float(values[i].detach().cpu())
                    row[key] = scalar
                    sums[key] += scalar
                    counts[key] += 1
                pattern_sums.setdefault(pattern, {})
                pattern_counts.setdefault(pattern, {})
                update_metric_bucket(pattern_sums[pattern], pattern_counts[pattern], metric_tensors, i)
                f.write(json.dumps(row) + "\n")

                if vis_count < int(args.save_vis):
                    panels = [
                        ("raw preview", out["raw_preview"][i]),
                        ("unified base", out["image_base"][i]),
                        ("pred linear", pred[i]),
                        ("gt linear", gt[i]),
                        ("pred PTP", srgb_pred[i]),
                        ("gt PTP", srgb_gt[i]),
                    ]
                    save_grid(
                        output_dir / "vis" / f"{vis_count:04d}_{Path(str(name)).stem}.png",
                        panels,
                        title=f"{name} PSNR-L={row['psnr_lin']:.3f} SSIM-L={row['ssim_lin']:.4f}",
                    )
                    vis_count += 1

            if (batch_idx + 1) % 50 == 0:
                done = counts["psnr_lin"]
                psnr = sums["psnr_lin"] / max(done, 1)
                print(f"[eval] {done}/{len(dataset)} psnr_lin={psnr:.3f}")

    summary = {
        key: (sums[key] / counts[key] if counts[key] > 0 else None)
        for key in sums
        if counts[key] > 0
    }
    summary.update(
        {
            "num_samples": counts["psnr_lin"],
            "by_pattern": {
                pattern: summarize_bucket(pattern_sums[pattern], pattern_counts[pattern])
                for pattern in sorted(pattern_sums)
            },
            "checkpoint": str(checkpoint),
            "config": str(Path(args.config).resolve()),
            "split": args.split,
            "metrics_jsonl": str(metrics_jsonl),
            "output_dir": str(output_dir),
            "lpips_enabled": bool(lpips_model is not None),
        }
    )
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
