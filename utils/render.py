"""Fixed camera transform shared by teacher inputs, losses and evaluation."""

import torch


def render(linear, batch):
    # Keep gain, CCM and gamma in float32 even under mixed precision.
    with torch.autocast(linear.device.type, enabled=False):
        balanced = linear.float().clamp(0, 1) * batch["gain"][:, :, None, None]
        rgb = torch.einsum("bchw,bdc->bdhw", balanced, batch["ccm"])
        rgb = rgb.clamp_min(batch["eps"].view(-1, 1, 1, 1)).clamp_max(1)
        return rgb.pow(1 / batch["gamma"].view(-1, 1, 1, 1))
