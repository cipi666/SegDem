from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from tqdm import tqdm

try:
    from datasets.raw_rggb_stage2_dataset import RawRGGBStage2Dataset  # type: ignore
except ImportError:
    class RawRGGBStage2Dataset(Dataset):  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError(
                "RawRGGBStage2Dataset is not bundled in SegDem. "
                "See datasets/README.md and provide a compatible local dataset loader."
            )
from train_edmunet_raw_linear_pl import patterns_from_batch, raw_preview_from_patterns
from train_restormer_raw_linear_pl import RestormerRawLitModule, load_model_checkpoint, save_grid
from utils.isp import ptp_from_meta


def psnr_each(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    mse = (pred.float().clamp(0, 1) - target.float().clamp(0, 1)).pow(2).flatten(1).mean(1)
    return -10.0 * torch.log10(mse + eps)


def _gaussian_window(channels: int, device: torch.device, dtype: torch.dtype, size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=dtype) - size // 2
    g = torch.exp(-(coords**2) / (2.0 * sigma * sigma))
    g = g / g.sum().clamp_min(1e-12)
    window = (g[:, None] @ g[None, :]).view(1, 1, size, size)
    return window.expand(channels, 1, size, size).contiguous()


def ssim_each(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    pred = pred.float().clamp(0, 1)
    target = target.float().clamp(0, 1)
    channels = int(pred.shape[1])
    window = _gaussian_window(channels, pred.device, pred.dtype)
    padding = int(window.shape[-1] // 2)
    pred_pad = F.pad(pred, (padding, padding, padding, padding), mode="reflect")
    target_pad = F.pad(target, (padding, padding, padding, padding), mode="reflect")
    mu_x = F.conv2d(pred_pad, window, groups=channels)
    mu_y = F.conv2d(target_pad, window, groups=channels)
    mu_x2 = mu_x.pow(2)
    mu_y2 = mu_y.pow(2)
    mu_xy = mu_x * mu_y
    sigma_x2 = (F.conv2d(F.pad(pred * pred, (padding, padding, padding, padding), mode="reflect"), window, groups=channels) - mu_x2).clamp_min(0.0)
    sigma_y2 = (F.conv2d(F.pad(target * target, (padding, padding, padding, padding), mode="reflect"), window, groups=channels) - mu_y2).clamp_min(0.0)
    sigma_xy = F.conv2d(F.pad(pred * target, (padding, padding, padding, padding), mode="reflect"), window, groups=channels) - mu_xy
    c1 = 0.01**2
    c2 = 0.03**2
    luminance = (2.0 * mu_xy + c1) / (mu_x2 + mu_y2 + c1).clamp_min(1e-12)
    contrast_structure = (2.0 * sigma_xy + c2) / (sigma_x2 + sigma_y2 + c2).clamp_min(1e-12)
    ssim_map = (luminance * contrast_structure).clamp(-1.0, 1.0)
    return ssim_map.flatten(1).mean(1)


def resolve_roots(cfg: Any, roots_arg: str) -> list[str]:
    if roots_arg.strip():
        return [item.strip() for item in roots_arg.split(",") if item.strip()]
    roots = getattr(cfg.data, "roots", None)
    if isinstance(roots, str):
        return [item.strip() for item in roots.split(",") if item.strip()]
    return [str(root) for root in roots]


def _candidate_meta_names(record: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for key in ("name", "filename", "image_id", "id"):
        value = record.get(key)
        if value is not None:
            names.append(Path(str(value)).stem)
    for key in ("raw_path", "lin_path", "gt_path", "target_path"):
        value = record.get(key)
        if value is not None:
            names.append(Path(str(value)).stem)
    return list(dict.fromkeys(names))


def _meta_split_names(data_root: Path, meta_split: str) -> set[str] | None:
    split_tokens = {part.strip().upper() for part in meta_split.split(",") if part.strip()}
    if not split_tokens:
        return None
    meta_path = data_root / "meta.jsonl"
    if not meta_path.exists():
        raise FileNotFoundError(f"--meta_split was set, but meta.jsonl was not found: {meta_path}")
    names: set[str] = set()
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            value = str(record.get("split", "")).strip().upper()
            if value in split_tokens:
                names.update(_candidate_meta_names(record))
    return names


def _override_eval_pairs(dataset: RawRGGBStage2Dataset, split: str, meta_split: str, max_images: int | None) -> RawRGGBStage2Dataset:
    if split != "all" and not meta_split.strip():
        return dataset
    allowed_names = _meta_split_names(dataset.data_root, meta_split)
    pairs = []
    for raw_path in sorted(dataset.raw_dir.glob("*.npy")):
        if allowed_names is not None and raw_path.stem not in allowed_names:
            continue
        lin_path = dataset.lin_dir / raw_path.name
        if lin_path.exists():
            pairs.append((raw_path, lin_path))
    if not pairs:
        raise ValueError(f"No evaluation pairs found in {dataset.data_root} for split={split}, meta_split={meta_split!r}")
    if max_images is not None and int(max_images) > 0:
        pairs = pairs[: int(max_images)]
    dataset.pairs = pairs
    dataset.split = "val"
    return dataset


def build_dataset(cfg: Any, roots: list[str], split: str, meta_split: str, max_images: int | None) -> Any:
    datasets = []
    for root in roots:
        dataset = RawRGGBStage2Dataset(
            data_root=root,
            split="val" if split == "all" or meta_split.strip() else split,
            crop_size=int(cfg.data.crop_size),
            val_ratio=float(cfg.data.val_ratio),
            augment=False,
            max_images=None if split == "all" or meta_split.strip() else max_images,
            seed=int(cfg.seed),
            load_hypersim_geometry=False,
            load_hypersim_depth=False,
            load_hypersim_normal=False,
            load_hypersim_semantic=False,
        )
        datasets.append(_override_eval_pairs(dataset, split, meta_split, max_images))
    return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)


def mean(values: list[float]) -> float:
    return float(sum(values) / max(1, len(values)))


def append_metric(store: dict[str, list[float]], key: str, value: torch.Tensor) -> None:
    store.setdefault(key, []).extend([float(v) for v in value.detach().cpu().flatten()])


def summarize(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    groups: dict[str, list[dict[str, Any]]] = {"all": rows}
    for row in rows:
        groups.setdefault(str(row["pattern"]), []).append(row)
    summary: dict[str, dict[str, float]] = {}
    for group, items in groups.items():
        summary[group] = {
            "count": float(len(items)),
            "psnr_lin": mean([float(item["psnr_lin"]) for item in items]),
            "ssim_lin": mean([float(item["ssim_lin"]) for item in items]),
            "psnr_srgb": mean([float(item["psnr_srgb"]) for item in items]),
            "ssim_srgb": mean([float(item["ssim_srgb"]) for item in items]),
            "lpips_srgb": mean([float(item["lpips_srgb"]) for item in items]),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split", default="val", choices=["train", "val", "all"])
    parser.add_argument("--meta_split", default="", help="Optional meta.jsonl split filter, e.g. TEST. Comma-separated values are allowed.")
    parser.add_argument("--roots", default="", help="Comma-separated override. Default uses config data.roots.")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_images", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--save_vis", type=int, default=16)
    args = parser.parse_args()

    cfg = OmegaConf.load(args.config)
    cfg.task = "demosaic"
    cfg.init_from = ""
    cfg.loss.lambda_dino = 0.0
    if not hasattr(cfg.loss, "lambda_lpips"):
        cfg.loss.lambda_lpips = 0.0

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    roots = resolve_roots(cfg, args.roots)
    dataset = build_dataset(cfg, roots, args.split, args.meta_split, args.max_images if args.max_images > 0 else None)
    print(f"[data] roots={roots} split={args.split} meta_split={args.meta_split or '<none>'} samples={len(dataset)}", flush=True)
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=True,
        drop_last=False,
    )

    device = torch.device(args.device if torch.cuda.is_available() or not str(args.device).startswith("cuda") else "cpu")
    model = RestormerRawLitModule(cfg)
    load_model_checkpoint(model, args.ckpt, label="restormer_eval")
    model.to(device).eval()
    if model.lpips_model is None:
        try:
            import lpips

            model.lpips_model = lpips.LPIPS(net="vgg").eval().requires_grad_(False).to(device)
        except Exception:
            model.lpips_model = None

    rows: list[dict[str, Any]] = []
    vis_count = 0
    for batch_idx, batch in enumerate(tqdm(loader, desc="eval")):
        batch = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()
        }
        if isinstance(batch.get("meta"), dict):
            batch["meta"] = {
                key: value.to(device) if torch.is_tensor(value) else value
                for key, value in batch["meta"].items()
            }
        with torch.no_grad():
            out = model._forward(batch, "demosaic")
            pred = out["pred"].float().clamp(0.0, 1.0)
            gt = batch["lin_gt"].float().clamp(0.0, 1.0)
            srgb_pred = ptp_from_meta(pred, batch["meta"], input_range="0,1", output_range="0,1").clamp(0.0, 1.0)
            srgb_gt = ptp_from_meta(gt, batch["meta"], input_range="0,1", output_range="0,1").clamp(0.0, 1.0)
            lpips_values = torch.full((pred.shape[0],), float("nan"), device=device)
            if model.lpips_model is not None:
                lpips_values = model.lpips_model(srgb_pred * 2.0 - 1.0, srgb_gt * 2.0 - 1.0).flatten()
            metrics = {
                "psnr_lin": psnr_each(pred, gt),
                "ssim_lin": ssim_each(pred, gt),
                "psnr_srgb": psnr_each(srgb_pred, srgb_gt),
                "ssim_srgb": ssim_each(srgb_pred, srgb_gt),
                "lpips_srgb": lpips_values,
            }
        patterns = patterns_from_batch(batch, int(pred.shape[0]))
        names = batch.get("name", [f"{batch_idx:06d}_{idx:02d}" for idx in range(pred.shape[0])])
        if isinstance(names, str):
            names = [names]
        for idx in range(pred.shape[0]):
            row = {
                "name": str(names[idx]) if idx < len(names) else f"{batch_idx:06d}_{idx:02d}",
                "pattern": str(patterns[idx]),
                "psnr_lin": float(metrics["psnr_lin"][idx].detach().cpu()),
                "ssim_lin": float(metrics["ssim_lin"][idx].detach().cpu()),
                "psnr_srgb": float(metrics["psnr_srgb"][idx].detach().cpu()),
                "ssim_srgb": float(metrics["ssim_srgb"][idx].detach().cpu()),
                "lpips_srgb": float(metrics["lpips_srgb"][idx].detach().cpu()),
            }
            rows.append(row)
            if vis_count < int(args.save_vis):
                raw_preview = raw_preview_from_patterns(batch["raw"][idx : idx + 1], [patterns[idx]])[0]
                save_grid(
                    output_dir / "vis" / f"{vis_count:04d}_{row['name']}.png",
                    [
                        ("raw preview", raw_preview),
                        ("proxy", out["proxy"][idx]),
                        ("pred linear", pred[idx]),
                        ("gt linear", gt[idx]),
                        ("pred sRGB", srgb_pred[idx]),
                        ("gt sRGB", srgb_gt[idx]),
                    ],
                    f"{row['name']} {row['pattern']}",
                )
                vis_count += 1

    summary = summarize(rows)
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=2)
    with open(output_dir / "metrics.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "pattern", "psnr_lin", "ssim_lin", "psnr_srgb", "ssim_srgb", "lpips_srgb"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
