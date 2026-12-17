"""Convert a normalized mosaic into the two representations used by SegDem."""

import torch
from torch import nn
from torch.nn import functional as F


def pattern_name(value: str) -> str:
    name = value.upper().replace("-", "_")
    if name == "RGGB":
        return name
    if name in ("QUAD_BAYER", "QUADBAYER", "QUAD"):
        return "QUAD_BAYER"
    raise ValueError(f"Unsupported CFA {value!r}. Expected RGGB or QUAD_BAYER.")


def pack_raw(raw: torch.Tensor, patterns: list[str]):
    """Return phase-preserving sparse planes and a compact R/G1/G2/B condition."""
    if raw.ndim != 4 or raw.shape[1] != 1 or len(raw) != len(patterns):
        raise ValueError("Expected B x 1 x H x W and one CFA per image")
    batch, _, height, width = raw.shape
    if height % 4 or width % 4:
        raise ValueError("Both RAW dimensions must be multiples of four")
    # The last four slots are reserved to keep the original projection layout.
    sparse = raw.new_zeros(batch, 12, height, width)
    compact = []
    for i, pattern in enumerate(patterns):
        quad = pattern_name(pattern) == "QUAD_BAYER"
        block = 2 if quad else 1
        for row in range(2 * block):
            for col in range(2 * block):
                phase = 2 * (row // block) + col // block
                ys, xs = slice(row, None, 2 * block), slice(col, None, 2 * block)
                sparse[i, 4 * int(quad) + phase, ys, xs] = raw[i, 0, ys, xs]

        x = raw[i : i + 1]
        # Only Quad Bayer has adjacent 2x2 samples of the same color.
        if quad:
            x = F.pixel_unshuffle(F.avg_pool2d(x, 2), 2)
        else:
            x = F.avg_pool2d(F.pixel_unshuffle(x, 2), 2)
        compact.append(x)
    return sparse, torch.cat(compact)


class RawConditioner(nn.Module):
    """Predict a bounded phase correction from the unbinned sensor samples."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(12 * 16, 64, 1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 4, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, sparse, compact):
        delta = self.net(F.pixel_unshuffle(sparse, 4))
        return (compact + 0.25 * delta.tanh()).clamp(0, 1)
