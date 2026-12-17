"""Pretrain instance codes or fine-tune the transferred decoder on RAW pairs."""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from losses.objectives import DemosaicingStep, PretrainingStep
from net.restormer import SegDemRestormer
from utils.checkpoints import load_embedding, load_proxy, read_run, save_run, transfer_decoder
from utils.dataset import PairedRawDataset, collate_samples, to_device


def build_loaders(cfg, device, rank, world):
    instances = cfg["stage"] == "pretrain"
    train = PairedRawDataset(cfg["train"], instances=instances)
    val = PairedRawDataset(cfg["val"], instances=instances)
    if train.sources & val.sources:
        raise ValueError("Training and validation share source images")
    if len(val) < world:
        raise ValueError("Validation needs at least one image per rank")
    sampler = DistributedSampler(train, num_replicas=world, rank=rank, seed=cfg["seed"])
    options = dict(
        num_workers=cfg["workers"], pin_memory=device.type == "cuda", collate_fn=collate_samples
    )
    train_loader = DataLoader(train, batch_size=cfg["batch_size"], sampler=sampler, **options)
    # Uneven validation shards avoid padding with repeated evaluation samples.
    val_loader = DataLoader(val, batch_size=1, sampler=range(rank, len(val), world), **options)
    return train_loader, val_loader


def build_objective(cfg, device):
    from transformers import AutoModel

    teacher = AutoModel.from_pretrained(cfg["teacher"], local_files_only=True).to(device)
    if cfg["stage"] == "pretrain":
        return PretrainingStep(teacher)

    import lpips

    return DemosaicingStep(
        teacher, load_proxy(cfg["proxy"]).to(device), lpips.LPIPS(net="vgg").to(device)
    )


def run_epoch(model, loader, objective, device, config, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = {}
    count = 0
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    for index, samples in enumerate(loader, 1):
        batch = to_device(samples, device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training), torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=use_bf16
        ):
            terms = objective(model, batch, config["drop_ratio"] if training else 0.0)
        if not torch.isfinite(terms["total"]):
            raise FloatingPointError(f"Invalid loss on {samples['source_id']}")
        if training:
            terms["total"].backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), config["clip_norm"], error_if_nonfinite=True
            )
            optimizer.step()

        size = len(samples["raw"])
        count += size
        for key, value in terms.items():
            totals[key] = totals.get(key, 0) + size * value.detach().double()
        if training and (index == 1 or index % 50 == 0):
            if not dist.is_initialized() or dist.get_rank() == 0:
                print(f"step {index}/{len(loader)}  loss {terms['total'].item():.5f}", flush=True)
    if not count:
        raise ValueError("No batches in this split")
    values = torch.stack(list(totals.values()) + [torch.tensor(count, device=device)])
    if dist.is_initialized():
        dist.all_reduce(values)
    return dict(zip(totals, (values[:-1] / values[-1]).tolist()))


def train(cfg, resume, device, rank, world):
    torch.manual_seed(cfg["seed"] + rank)
    stage = cfg["stage"]
    output = Path(cfg["output"])
    if not resume and any((output / name).exists() for name in ("last.pt", "best.pt")):
        raise FileExistsError(f"Use --resume or choose a new output directory for {output}")
    train_loader, val_loader = build_loaders(cfg, device, rank, world)
    model = SegDemRestormer(stage, load_embedding(cfg["embedding"], stage))
    if stage == "demosaic" and not resume:
        transfer_decoder(model, cfg["decoder"])
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"]
    )
    start, best = 0, float("-inf")
    if resume:
        state = read_run(resume, stage)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, best = state["epoch"], state["best"]
        del state
    objective = build_objective(cfg, device)
    training_model = (
        DistributedDataParallel(model, device_ids=[device.index]) if world > 1 else model
    )
    if rank == 0:
        output.mkdir(exist_ok=True, parents=True)
        (output / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    for epoch in range(start + 1, cfg["epochs"] + 1):
        train_loader.sampler.set_epoch(epoch - 1)
        train_stats = run_epoch(training_model, train_loader, objective, device, cfg, optimizer)
        val_stats = run_epoch(model, val_loader, objective, device, cfg)
        score = val_stats["inst_fg_iou"] if stage == "pretrain" else val_stats["psnr"]
        if rank == 0:
            record = dict(epoch=epoch, train=train_stats, val=val_stats)
            print(json.dumps(record), flush=True)
            with (output / "metrics.jsonl").open("a", encoding="utf-8") as log:
                log.write(json.dumps(record) + "\n")
            if score > best:
                best = score
                save_run(output / "best.pt", model, optimizer, epoch, best)
            save_run(output / "last.pt", model, optimizer, epoch, best)
        if world > 1:
            dist.barrier()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="Resume this stage at the next epoch")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        if device.type != "cuda":
            raise RuntimeError("Multi-process training requires CUDA")
        dist.init_process_group("nccl")
    try:
        train(config, args.resume, device, rank, world)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
