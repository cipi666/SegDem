"""Restormer with two image inputs and a transferable decoder."""

import torch
from torch import nn
from torch.nn import functional as F

from .adapters import DecoderAlignmentHead, RawResidualCorrection, TaskAdapter
from .blocks import Downsample, OverlapPatchEmbed, TransformerBlock, Upsample
from .sensor import RawConditioner, pack_raw


def fuse_reference(linear, tokens):
    """Figure 2. Join 48 image channels and 768 teacher channels at H/4 x W/4."""
    if tokens.shape != (len(linear), 256, 768):
        raise ValueError("Expected DINOv2-B patch tokens [B, 256, 768] without CLS")
    image = F.pixel_unshuffle(linear, 4)
    grid = tokens.detach().transpose(1, 2).reshape(len(linear), 768, 16, 16)
    grid = F.interpolate(grid, size=image.shape[-2:], mode="bilinear", align_corners=False)
    return torch.cat((image, grid), dim=1)


class RestormerDecoder(nn.Module):
    """The only module copied from pretraining to demosaicing."""

    def __init__(self, dim, blocks):
        super().__init__()
        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=False)
        self.decoder_level3 = blocks(2)
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=False)
        self.decoder_level2 = blocks(1)
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = blocks(0, width=dim * 2)
        self.refinement = blocks(0, width=dim * 2, count=4)

    def forward(self, latent, enc3, enc2, enc1):
        x = torch.cat((self.up4_3(latent), enc3), dim=1)
        dec3 = self.decoder_level3(self.reduce_chan_level3(x))
        x = torch.cat((self.up3_2(dec3), enc2), dim=1)
        dec2 = self.decoder_level2(self.reduce_chan_level2(x))
        dec1 = self.decoder_level1(torch.cat((self.up2_1(dec2), enc1), dim=1))
        return dec3, dec2, dec1, self.refinement(dec1)


class SegDemRestormer(nn.Module):
    """Training uses an auxiliary pyramid. Inference constructs only the RAW path."""

    def __init__(self, stage, instruction=None, *, dim=48, depths=(4, 6, 6, 8)):
        super().__init__()
        if stage not in ("pretrain", "demosaic", "inference"):
            raise ValueError(f"Unknown stage {stage}")
        self.stage = stage
        self.raw_projector = RawConditioner()
        self.raw_correction = RawResidualCorrection()
        self.patch_embed = OverlapPatchEmbed(48 + 768 if stage == "pretrain" else 3, dim)
        self.condition_embed = nn.Sequential(
            nn.Conv2d(4, dim, 3, padding=1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
        )
        self.condition_scale = nn.Parameter(torch.ones(()))

        def blocks(level, width=None, count=None):
            width = width or dim * 2**level
            return nn.Sequential(
                *[
                    TransformerBlock(width, 2**level, 2.66, False)
                    for _ in range(count if count is not None else depths[level])
                ]
            )

        self.encoder_level1 = blocks(0)
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = blocks(1)
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = blocks(2)
        self.down3_4 = Downsample(dim * 4)
        self.latent = blocks(3)
        self.decoder = RestormerDecoder(dim, blocks)
        if stage != "pretrain":
            self.output = nn.Conv2d(dim * 2, 3, 3, padding=1, bias=False)
        if stage != "inference":
            if instruction is None or instruction.ndim != 2 or instruction.shape[0] != 1:
                raise ValueError("Training requires one cached task embedding [1, D]")
            self.register_buffer("instruction", instruction.detach().float(), persistent=False)
            self.adapters = nn.ModuleList(
                TaskAdapter(c, instruction.shape[-1]) for c in (4 * dim, 2 * dim, 2 * dim, 2 * dim)
            )
            self.alignment = DecoderAlignmentHead(
                [4 * dim, 2 * dim, 2 * dim], use_aux_rgb=stage == "pretrain"
            )

    def _features(self, state, condition):
        embedded = self.patch_embed(state)
        cond = self.raw_correction(condition)
        cond = F.interpolate(cond, size=state.shape[-2:], mode="bilinear", align_corners=False)
        x = embedded + self.condition_scale.to(embedded.dtype) * self.condition_embed(cond)
        enc1 = self.encoder_level1(x)
        enc2 = self.encoder_level2(self.down1_2(enc1))
        enc3 = self.encoder_level3(self.down2_3(enc2))
        latent = self.latent(self.down3_4(enc3))
        return self.decoder(latent, enc3, enc2, enc1)

    def _auxiliary(self, features, size):
        adapted = [layer(x, self.instruction) for layer, x in zip(self.adapters, features)]
        # The last two taps share a grid. Merge them only in the auxiliary path.
        fine = (adapted[2] + adapted[3]) * 0.5
        return self.alignment([adapted[0], adapted[1], fine], size)

    def forward(self, raw, patterns, *, reference=None, teacher_tokens=None, proxy=None):
        multiple = 32 if self.stage == "pretrain" else 8
        if any(s % multiple for s in raw.shape[-2:]):
            raise ValueError(f"Input dimensions must be divisible by {multiple}")
        sparse, compact = pack_raw(raw, patterns)
        condition = self.raw_projector(sparse, compact)
        if self.stage == "pretrain":
            if reference is None or teacher_tokens is None or proxy is not None:
                raise ValueError("Pretraining requires clean linear RGB and teacher tokens")
            state = fuse_reference(reference, teacher_tokens)
        else:
            if proxy is None or reference is not None or teacher_tokens is not None:
                raise ValueError("Demosaicing takes only RAW, its CFA and a frozen proxy")
            with torch.no_grad():
                state = proxy(sparse).float().clamp(0, 1)
        features = self._features(state, condition)
        outputs = {}
        if self.stage != "pretrain":
            outputs["linear"] = (state + self.output(features[-1])).float().clamp(0, 1)
        if self.stage != "inference":
            outputs.update(self._auxiliary(features, raw.shape[-2:]))
        return outputs
