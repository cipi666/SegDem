"""Stage-specific objectives with no teacher or label access during inference."""

import torch
from torch.nn import functional as F

from losses.alignment import alignment_loss, reference_tokens
from losses.image import charbonnier_loss, edge_loss
from losses.instance import InstanceCodeLoss
from utils.render import render


class PretrainingStep:
    def __init__(self, teacher):
        self.teacher = teacher.eval().requires_grad_(False)
        self.instance = InstanceCodeLoss()

    def __call__(self, model, batch, drop_ratio):
        target = batch["linear"]
        tokens = reference_tokens(self.teacher, render(target, batch))
        outputs = model(batch["raw"], batch["pattern"], reference=target, teacher_tokens=tokens)
        terms = self.instance(outputs["codes"], batch["masks"])
        terms["alignment"] = alignment_loss(outputs["tokens"], tokens, drop_ratio)
        terms["total"] = terms["total"] + 0.1 * terms["alignment"]
        return terms


class DemosaicingStep:
    def __init__(self, teacher, proxy, perceptual):
        self.teacher = teacher.eval().requires_grad_(False)
        self.proxy = proxy.eval().requires_grad_(False)
        self.perceptual = perceptual.eval().requires_grad_(False)

    def __call__(self, model, batch, drop_ratio):
        outputs = model(batch["raw"], batch["pattern"], proxy=self.proxy)
        pred, target = outputs["linear"], batch["linear"]
        srgb, reference = render(pred, batch), render(target, batch)
        tokens = reference_tokens(self.teacher, reference)
        alignment = alignment_loss(outputs["tokens"], tokens, drop_ratio)
        linear = charbonnier_loss(pred, target)
        rendered = F.l1_loss(srgb, reference)
        # VGG is frozen, but LPIPS must still backpropagate to the reconstructed image.
        perceptual = self.perceptual(2 * srgb - 1, 2 * reference - 1).mean()
        edges = edge_loss(pred, target)
        total = linear + rendered + 0.2 * perceptual + 0.1 * edges + 0.1 * alignment
        mse = (pred.detach() - target).square().flatten(1).mean(1)
        psnr = -10 * torch.log10(mse.clamp_min(1e-12)).mean()
        return dict(
            total=total,
            linear=linear,
            srgb=rendered,
            lpips=perceptual,
            edge=edges,
            alignment=alignment,
            psnr=psnr,
        )
