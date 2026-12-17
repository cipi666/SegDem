import torch
import torch.nn.functional as F


def psnr_each(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    mse = (pred.float().clamp(0, 1) - target.float().clamp(0, 1)).pow(2).flatten(1).mean(1)
    return -10.0 * torch.log10(mse + eps)


def _gaussian_window(
    channels: int, device: torch.device, dtype: torch.dtype, size: int = 11, sigma: float = 1.5
) -> torch.Tensor:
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
    sigma_x2 = (
        F.conv2d(
            F.pad(pred * pred, (padding, padding, padding, padding), mode="reflect"),
            window,
            groups=channels,
        )
        - mu_x2
    ).clamp_min(0.0)
    sigma_y2 = (
        F.conv2d(
            F.pad(target * target, (padding, padding, padding, padding), mode="reflect"),
            window,
            groups=channels,
        )
        - mu_y2
    ).clamp_min(0.0)
    sigma_xy = (
        F.conv2d(
            F.pad(pred * target, (padding, padding, padding, padding), mode="reflect"),
            window,
            groups=channels,
        )
        - mu_xy
    )
    c1 = 0.01**2
    c2 = 0.03**2
    luminance = (2.0 * mu_xy + c1) / (mu_x2 + mu_y2 + c1).clamp_min(1e-12)
    contrast_structure = (2.0 * sigma_xy + c2) / (sigma_x2 + sigma_y2 + c2).clamp_min(1e-12)
    ssim_map = (luminance * contrast_structure).clamp(-1.0, 1.0)
    return ssim_map.flatten(1).mean(1)
