"""Evaluate paired RAW data or reconstruct one normalized mosaic without labels."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from torch.utils.data import DataLoader

from net.restormer import SegDemRestormer
from utils.checkpoints import load_inference, load_proxy
from utils.dataset import PairedRawDataset, read_image, to_device
from utils.metrics import psnr_each, ssim_each
from utils.render import render


def evaluate(model, proxy, args, device):
    import lpips

    perceptual = lpips.LPIPS(net="vgg").eval().to(device)
    loader = DataLoader(PairedRawDataset(args.manifest), batch_size=1)
    by_pattern = defaultdict(lambda: defaultdict(list))
    for sample in loader:
        batch = to_device(sample, device)
        prediction = model(batch["raw"], batch["pattern"], proxy=proxy)["linear"]
        target = batch["linear"]
        srgb, ref = render(prediction, batch), render(target, batch)
        scores = {
            "linear_psnr": psnr_each(prediction, target),
            "linear_ssim": ssim_each(prediction, target),
            "srgb_psnr": psnr_each(srgb, ref),
            "srgb_ssim": ssim_each(srgb, ref),
            "lpips": perceptual(2 * srgb - 1, 2 * ref - 1),
        }
        for key, score in scores.items():
            by_pattern[batch["pattern"][0]][key].append(score.item())
    stats = {
        cfa: dict(images=len(values["lpips"]), **{k: fmean(v) for k, v in values.items()})
        for cfa, values in by_pattern.items()
    }
    report = json.dumps(stats, indent=2)
    print(report)
    (args.output / "metrics.json").write_text(report, encoding="utf-8")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="runs/demosaic/best.pt")
    parser.add_argument("--proxy", default="weights/jd3net.pt")
    parser.add_argument("--output", type=Path, default=Path("results"))
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest")
    source.add_argument("--raw", type=Path)
    parser.add_argument("--pattern", choices=("RGGB", "QUAD_BAYER"))
    args = parser.parse_args()
    if args.raw and not args.pattern:
        parser.error("--pattern is required with --raw")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_inference(SegDemRestormer("inference"), args.checkpoint).to(device)
    proxy = load_proxy(args.proxy).to(device)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.raw:
        raw = read_image(args.raw, 1).unsqueeze(0).to(device)
        linear = model(raw, [args.pattern], proxy=proxy)["linear"]
        path = args.output / f"{args.raw.stem}_linear.npy"
        np.save(path, linear[0].permute(1, 2, 0).cpu().numpy())
        print(path)
    else:
        evaluate(model, proxy, args, device)


if __name__ == "__main__":
    main()
