from __future__ import annotations

import torch
import torch.nn.functional as F


def pack_rggb(raw: torch.Tensor, output_size: int | tuple[int, int] | None = None) -> torch.Tensor:
    """Pack single-channel RGGB RAW into four Bayer planes.

    Args:
        raw: [B,1,H,W] in RGGB phase.
        output_size: optional spatial size for area downsampling after packing.
    """
    if raw.ndim != 4 or raw.shape[1] != 1:
        raise ValueError(f"pack_rggb expects [B,1,H,W], got {tuple(raw.shape)}")
    h, w = raw.shape[-2:]
    if h % 2 != 0 or w % 2 != 0:
        raw = raw[..., : h - h % 2, : w - w % 2]
    packed = torch.cat(
        [
            raw[:, :, 0::2, 0::2],
            raw[:, :, 0::2, 1::2],
            raw[:, :, 1::2, 0::2],
            raw[:, :, 1::2, 1::2],
        ],
        dim=1,
    )
    if output_size is not None:
        if isinstance(output_size, int):
            output_size = (output_size, output_size)
        if packed.shape[-2:] != tuple(output_size):
            packed = F.interpolate(packed, size=output_size, mode="area")
    return packed.clamp(0.0, 1.0)


def _bin_to_size(x: torch.Tensor, output_size: int | tuple[int, int] | None) -> torch.Tensor:
    """Integer-factor pixel binning to output_size when possible."""
    if output_size is None:
        return x
    if isinstance(output_size, int):
        output_size = (output_size, output_size)
    out_h, out_w = int(output_size[0]), int(output_size[1])
    h, w = x.shape[-2:]
    if (h, w) == (out_h, out_w):
        return x
    if h % out_h == 0 and w % out_w == 0:
        factor_h = h // out_h
        factor_w = w // out_w
        return F.avg_pool2d(x, kernel_size=(factor_h, factor_w), stride=(factor_h, factor_w))
    # Fallback for odd debug sizes. Main 512->128 path uses integer binning.
    return F.interpolate(x, size=(out_h, out_w), mode="area")


def pack_rggb_pixel_binning(raw: torch.Tensor, output_size: int | tuple[int, int] | None = None) -> torch.Tensor:
    """Pack RGGB then bin each color plane by integer averaging.

    For 512 RAW and output_size=128:
        [B,1,512,512] -> RGGB pack [B,4,256,256] -> pixel bin [B,4,128,128]

    This keeps the Bayer phase separated before binning, unlike resizing the
    single-channel mosaic or bilinear RGB preview.
    """
    return _bin_to_size(pack_rggb(raw), output_size).clamp(0.0, 1.0)


def pack_quad_bayer_pixel_binning(raw: torch.Tensor, output_size: int | tuple[int, int] | None = None) -> torch.Tensor:
    """Bin 2x2 Quad Bayer blocks into an RGGB-like four-plane tensor.

    Quad Bayer layout is:
        R R G G
        R R G G
        G G B B
        G G B B

    We first average each 2x2 same-color block into a half-resolution RGGB
    mosaic, then pack that RGGB mosaic into [R,G1,G2,B] planes.
    For 512 RAW this naturally produces [B,4,128,128].
    """
    if raw.ndim != 4 or raw.shape[1] != 1:
        raise ValueError(f"pack_quad_bayer_pixel_binning expects [B,1,H,W], got {tuple(raw.shape)}")
    h, w = raw.shape[-2:]
    h = h - (h % 4)
    w = w - (w % 4)
    raw = raw[..., :h, :w]
    quad = raw.view(raw.shape[0], 1, h // 2, 2, w // 2, 2).mean(dim=(3, 5))
    return _bin_to_size(pack_rggb(quad), output_size).clamp(0.0, 1.0)


def pack_bayer_pixel_binning(
    raw: torch.Tensor,
    output_size: int | tuple[int, int] | None = None,
    pattern: str = "RGGB",
) -> torch.Tensor:
    """Pattern-aware Bayer packing for low-resolution model inputs."""
    pattern = str(pattern).upper()
    if pattern in {"QUAD_BAYER", "QUADBAYER", "QUAD"}:
        return pack_quad_bayer_pixel_binning(raw, output_size=output_size)
    return pack_rggb_pixel_binning(raw, output_size=output_size)


def remosaic_rggb(lin_rgb: torch.Tensor) -> torch.Tensor:
    """Apply RGGB CFA sampling to linear RGB.

    Args:
        lin_rgb: [B,3,H,W] linear RGB in [0,1].
    Returns:
        [B,1,H,W] single-channel mosaicked RAW.
    """
    if lin_rgb.ndim != 4 or lin_rgb.shape[1] != 3:
        raise ValueError(f"remosaic_rggb expects [B,3,H,W], got {tuple(lin_rgb.shape)}")
    bsz, _, h, w = lin_rgb.shape
    if h % 2 != 0 or w % 2 != 0:
        lin_rgb = lin_rgb[..., : h - h % 2, : w - w % 2]
        h, w = lin_rgb.shape[-2:]
    raw = lin_rgb.new_zeros((bsz, 1, h, w))
    raw[:, :, 0::2, 0::2] = lin_rgb[:, 0:1, 0::2, 0::2]
    raw[:, :, 0::2, 1::2] = lin_rgb[:, 1:2, 0::2, 1::2]
    raw[:, :, 1::2, 0::2] = lin_rgb[:, 1:2, 1::2, 0::2]
    raw[:, :, 1::2, 1::2] = lin_rgb[:, 2:3, 1::2, 1::2]
    return raw.clamp(0.0, 1.0)


def remosaic_quad_bayer(lin_rgb: torch.Tensor) -> torch.Tensor:
    """Apply 4x4 Quad Bayer CFA sampling to linear RGB.

    Layout:
        R R G G
        R R G G
        G G B B
        G G B B
    """
    if lin_rgb.ndim != 4 or lin_rgb.shape[1] != 3:
        raise ValueError(f"remosaic_quad_bayer expects [B,3,H,W], got {tuple(lin_rgb.shape)}")
    bsz, _, h, w = lin_rgb.shape
    h = h - (h % 4)
    w = w - (w % 4)
    lin_rgb = lin_rgb[..., :h, :w]
    raw = lin_rgb.new_zeros((bsz, 1, h, w))
    for dy in (0, 1):
        for dx in (0, 1):
            raw[:, :, dy::4, dx::4] = lin_rgb[:, 0:1, dy::4, dx::4]
    for dy in (0, 1):
        for dx in (2, 3):
            raw[:, :, dy::4, dx::4] = lin_rgb[:, 1:2, dy::4, dx::4]
    for dy in (2, 3):
        for dx in (0, 1):
            raw[:, :, dy::4, dx::4] = lin_rgb[:, 1:2, dy::4, dx::4]
    for dy in (2, 3):
        for dx in (2, 3):
            raw[:, :, dy::4, dx::4] = lin_rgb[:, 2:3, dy::4, dx::4]
    return raw.clamp(0.0, 1.0)


def remosaic_bayer(lin_rgb: torch.Tensor, pattern: str = "RGGB") -> torch.Tensor:
    """Pattern-aware linear RGB -> single-channel Bayer mosaic."""
    pattern = str(pattern).upper()
    if pattern in {"QUAD_BAYER", "QUADBAYER", "QUAD"}:
        return remosaic_quad_bayer(lin_rgb)
    return remosaic_rggb(lin_rgb)


def raw_to_bilinear_preview(raw: torch.Tensor) -> torch.Tensor:
    """Small differentiable-free RAW visualization helper.

    This is only for previews. It creates sparse RGB and fills missing pixels
    with bilinear interpolation-like resizing of packed Bayer planes.
    """
    packed = pack_rggb(raw)
    r = F.interpolate(packed[:, 0:1], scale_factor=2, mode="bilinear", align_corners=False)
    g1 = F.interpolate(packed[:, 1:2], scale_factor=2, mode="bilinear", align_corners=False)
    g2 = F.interpolate(packed[:, 2:3], scale_factor=2, mode="bilinear", align_corners=False)
    b = F.interpolate(packed[:, 3:4], scale_factor=2, mode="bilinear", align_corners=False)
    return torch.cat([r, 0.5 * (g1 + g2), b], dim=1).clamp(0.0, 1.0)


def raw_to_quad_bayer_preview(raw: torch.Tensor) -> torch.Tensor:
    """Create a simple linear RGB preview from Quad Bayer RAW.

    Quad 2x2 same-color cells are first binned into an RGGB-like grid, then
    each plane is upsampled back to the original RAW size.
    """
    packed = pack_quad_bayer_pixel_binning(raw)
    h, w = raw.shape[-2:]
    r = F.interpolate(packed[:, 0:1], size=(h, w), mode="bilinear", align_corners=False)
    g1 = F.interpolate(packed[:, 1:2], size=(h, w), mode="bilinear", align_corners=False)
    g2 = F.interpolate(packed[:, 2:3], size=(h, w), mode="bilinear", align_corners=False)
    b = F.interpolate(packed[:, 3:4], size=(h, w), mode="bilinear", align_corners=False)
    return torch.cat([r, 0.5 * (g1 + g2), b], dim=1).clamp(0.0, 1.0)


def raw_to_bayer_preview(raw: torch.Tensor, pattern: str = "RGGB") -> torch.Tensor:
    """Pattern-aware RAW -> rough linear RGB preview."""
    pattern = str(pattern).upper()
    if pattern in {"QUAD_BAYER", "QUADBAYER", "QUAD"}:
        return raw_to_quad_bayer_preview(raw)
    return raw_to_bilinear_preview(raw)
