from __future__ import annotations

import torch


def _as_batch_vector(value, batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if torch.is_tensor(value):
        tensor = value.to(device=device, dtype=dtype)
    else:
        tensor = torch.tensor(value, device=device, dtype=dtype)
    if tensor.ndim == 0:
        tensor = tensor.repeat(batch)
    return tensor.reshape(batch)


def ptp(
    x_lin: torch.Tensor,
    ccm: torch.Tensor,
    gain: torch.Tensor,
    gamma: torch.Tensor | float = 2.2,
    eps: torch.Tensor | float = 1e-8,
    input_range: str = "-1,1",
    output_range: str = "0,1",
) -> torch.Tensor:
    """Forward processing transform: camera-linear RGB -> sRGB-like RGB."""
    if x_lin.ndim != 4 or x_lin.shape[1] != 3:
        raise ValueError(f"ptp expects [B,3,H,W], got {tuple(x_lin.shape)}")
    bsz = x_lin.shape[0]
    dtype = x_lin.dtype
    device = x_lin.device

    if input_range == "-1,1":
        x = (x_lin + 1.0) * 0.5
    elif input_range == "0,1":
        x = x_lin
    else:
        raise ValueError("input_range must be '-1,1' or '0,1'")
    x = x.clamp(0.0, 1.0)

    ccm = ccm.to(device=device, dtype=dtype)
    gain = gain.to(device=device, dtype=dtype)
    if ccm.ndim == 2:
        ccm = ccm.unsqueeze(0).expand(bsz, -1, -1)
    if gain.ndim == 1:
        gain = gain.unsqueeze(0).expand(bsz, -1)
    if ccm.shape != (bsz, 3, 3):
        raise ValueError(f"ccm must be [B,3,3] or [3,3], got {tuple(ccm.shape)}")
    if gain.shape != (bsz, 3):
        raise ValueError(f"gain must be [B,3] or [3], got {tuple(gain.shape)}")

    gamma = _as_batch_vector(gamma, bsz, device, dtype).clamp_min(1e-6)
    eps = _as_batch_vector(eps, bsz, device, dtype).clamp_min(1e-12)

    x_awb = x * gain[:, :, None, None]
    x_hwc = x_awb.permute(0, 2, 3, 1)
    x_ccm = torch.einsum("bhwc,bdc->bhwd", x_hwc, ccm).permute(0, 3, 1, 2)
    x_srgb = x_ccm.clamp_min(eps[:, None, None, None]).clamp_max(1.0)
    x_srgb = x_srgb ** (1.0 / gamma[:, None, None, None])
    x_srgb = x_srgb.clamp(0.0, 1.0)

    if output_range == "-1,1":
        return x_srgb * 2.0 - 1.0
    if output_range == "0,1":
        return x_srgb
    raise ValueError("output_range must be '-1,1' or '0,1'")


def batch_apply_gain(x: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f"batch_apply_gain expects [B,3,H,W], got {tuple(x.shape)}")
    bsz = x.shape[0]
    gain = gain.to(device=x.device, dtype=x.dtype)
    if gain.ndim == 1:
        gain = gain.unsqueeze(0).expand(bsz, -1)
    if gain.shape != (bsz, 3):
        raise ValueError(f"gain must be [B,3] or [3], got {tuple(gain.shape)}")
    return x * gain[:, :, None, None]


def batch_apply_ccm(x: torch.Tensor, ccm: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f"batch_apply_ccm expects [B,3,H,W], got {tuple(x.shape)}")
    bsz = x.shape[0]
    ccm = ccm.to(device=x.device, dtype=x.dtype)
    if ccm.ndim == 2:
        ccm = ccm.unsqueeze(0).expand(bsz, -1, -1)
    if ccm.shape != (bsz, 3, 3):
        raise ValueError(f"ccm must be [B,3,3] or [3,3], got {tuple(ccm.shape)}")
    flat = x.reshape(bsz, 3, -1)
    return torch.bmm(ccm, flat).reshape_as(x)


def ptp_from_meta(
    x_lin: torch.Tensor,
    meta: dict,
    input_range: str = "0,1",
    output_range: str = "0,1",
) -> torch.Tensor:
    """Apply the known PTP/ISP parameters carried by dataset metadata.

    This wrapper intentionally does not sample or alter ISP parameters. If a
    dataset item fell back to identity CCM/gain, the dataset prints a warning.
    """
    if "ccm" not in meta or "gain" not in meta or "gamma" not in meta or "eps" not in meta:
        missing = [k for k in ("ccm", "gain", "gamma", "eps") if k not in meta]
        print(f"[ISP][warning] Missing meta keys {missing}; falling back inside ptp if possible.")
    return ptp(
        x_lin,
        meta.get("ccm", torch.eye(3, device=x_lin.device, dtype=x_lin.dtype)),
        meta.get("gain", torch.ones(3, device=x_lin.device, dtype=x_lin.dtype)),
        meta.get("gamma", 2.2),
        meta.get("eps", 1e-8),
        input_range=input_range,
        output_range=output_range,
    )
