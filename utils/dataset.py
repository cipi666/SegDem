"""Paired RAW data. All paths in a split file are relative to that file."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, default_collate

from net.sensor import pattern_name


def read_image(path, channels):
    array = np.load(path, allow_pickle=False)
    if array.ndim == 2 and channels == 1:
        array = array[..., None]
    if array.ndim != 3 or array.shape[-1] != channels:
        raise ValueError(f"{path} must be H x W x {channels}")
    if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
        raise ValueError(f"{path} must contain normalized samples in [0, 1]")
    return torch.from_numpy(array.astype(np.float32)).permute(2, 0, 1).contiguous()


class PairedRawDataset(Dataset):
    def __init__(self, manifest, *, instances=False):
        path = Path(manifest)
        self.root = path.parent
        self.instances = instances
        with path.open(encoding="utf-8") as f:
            self.rows = [json.loads(line) for line in f if line.strip()]
        if not self.rows:
            raise ValueError(f"Empty manifest {path}")
        if instances and any(not r.get("masks") for r in self.rows):
            raise ValueError("Each Stage 1 row must specify its aligned masks file")

    @property
    def sources(self):
        return {str(row["source_id"]) for row in self.rows}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        raw = read_image(self.root / row["raw"], 1)
        linear = read_image(self.root / row["linear"], 3)
        if linear.shape[-2:] != raw.shape[-2:]:
            raise ValueError(f"Unaligned RAW and linear RGB at row {index}")
        sample = dict(
            raw=raw,
            linear=linear,
            pattern=pattern_name(row["pattern"]),
            source_id=str(row["source_id"]),
        )
        for key, shape in (("gain", (3,)), ("ccm", (3, 3)), ("gamma", ()), ("eps", ())):
            value = torch.tensor(
                row.get("eps", 1e-8) if key == "eps" else row[key], dtype=torch.float32
            )
            if value.shape != shape or not value.isfinite().all():
                raise ValueError(f"Invalid {key} at row {index}")
            sample[key] = value
        if sample["gamma"] <= 0 or sample["eps"] <= 0:
            raise ValueError("Gamma and epsilon must be positive")
        if self.instances:
            with np.load(self.root / row["masks"], allow_pickle=False) as file:
                masks = file["masks"]
            if "mask_indices" in row:
                masks = masks[np.asarray(row["mask_indices"], dtype=np.int64)]
            if masks.ndim != 3 or masks.shape[1:] != raw.shape[-2:]:
                raise ValueError(f"Expected N x H x W masks at row {index}")
            sample["masks"] = torch.from_numpy(masks > 0.5)
        return sample


def collate_samples(samples):
    # An image can contain any number of instances, including zero.
    return {
        key: (
            [s[key] for s in samples]
            if key == "masks"
            else default_collate([s[key] for s in samples])
        )
        for key in samples[0]
    }


def to_device(batch, device):
    def move(tensor):
        return tensor.to(device, non_blocking=True) if torch.is_tensor(tensor) else tensor

    return {
        key: [move(x) for x in value] if isinstance(value, list) else move(value)
        for key, value in batch.items()
    }
