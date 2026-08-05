from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from test_restormer_raw_linear import (
    build_dataset,
    psnr_each,
    resolve_roots,
    save_grid,
    ssim_each,
    summarize,
)
from train_edmunet_raw_linear_pl import patterns_from_batch, raw_preview_from_patterns
from train_mambair_raw_linear_pl import MambaIRRawLitModule, load_model_checkpoint
from utils.isp import ptp_from_meta


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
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


def _build_lpips(device: torch.device):
    try:
        import lpips  # type: ignore
    except Exception as exc:
        print(f"[warning] LPIPS disabled: {exc}", flush=True)
        return None
    return lpips.LPIPS(net="vgg").eval().requires_grad_(False).to(device)


def _lpips_each(metric: Any, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if metric is None:
        return torch.full((pred.shape[0],), float("nan"), device=pred.device)
    return metric(pred.float().clamp(0, 1) * 2.0 - 1.0, target.float().clamp(0, 1) * 2.0 - 1.0).flatten()


def _patch_eval_cfg(cfg: Any) -> Any:
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    cfg.task = "demosaic"
    cfg.init_from = ""
    cfg.loss.lambda_dino = 0.0
    cfg.loss.lambda_lpips = 0.0
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split", default="val", choices=["train", "val", "all"])
    parser.add_argument("--meta_split", default="", help="Optional meta.jsonl split filter, e.g. TEST.")
    parser.add_argument("--roots", default="", help="Comma-separated root override. Default uses config data.roots.")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--max_images", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--save_vis", type=int, default=16)
    args = parser.parse_args()

    cfg = _patch_eval_cfg(OmegaConf.load(args.config))
    roots = resolve_roots(cfg, args.roots)
    dataset = build_dataset(cfg, roots, args.split, args.meta_split, args.max_images if args.max_images > 0 else None)
    print(f"[data] roots={roots} split={args.split} meta_split={args.meta_split or '<none>'} samples={len(dataset)}", flush=True)

    device = torch.device(args.device if torch.cuda.is_available() or not str(args.device).startswith("cuda") else "cpu")
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=device.type == "cuda",
        drop_last=False,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = MambaIRRawLitModule(cfg)
    load_model_checkpoint(model, args.ckpt, label="mambair_eval")
    model.to(device).eval()
    lpips_metric = _build_lpips(device)

    rows: list[dict[str, Any]] = []
    vis_count = 0
    for batch_idx, batch_cpu in enumerate(tqdm(loader, desc="eval")):
        batch = _move_batch(batch_cpu, device)
        with torch.no_grad():
            out = model._forward(batch, "demosaic")
            pred = out["pred"].float().clamp(0.0, 1.0)
            gt = batch["lin_gt"].float().clamp(0.0, 1.0)
            srgb_pred = ptp_from_meta(pred, batch["meta"], input_range="0,1", output_range="0,1").clamp(0.0, 1.0)
            srgb_gt = ptp_from_meta(gt, batch["meta"], input_range="0,1", output_range="0,1").clamp(0.0, 1.0)
            metrics = {
                "psnr_lin": psnr_each(pred, gt),
                "ssim_lin": ssim_each(pred, gt),
                "psnr_srgb": psnr_each(srgb_pred, srgb_gt),
                "ssim_srgb": ssim_each(srgb_pred, srgb_gt),
                "lpips_srgb": _lpips_each(lpips_metric, srgb_pred, srgb_gt),
            }
        patterns = patterns_from_batch(batch, int(pred.shape[0]))
        names = batch_cpu.get("name", [f"{batch_idx:06d}_{idx:02d}" for idx in range(pred.shape[0])])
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
        json.dump({"checkpoint": str(Path(args.ckpt).resolve()), "summary": summary, "rows": rows}, f, indent=2)
    with open(output_dir / "metrics.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "pattern", "psnr_lin", "ssim_lin", "psnr_srgb", "ssim_srgb", "lpips_srgb"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
