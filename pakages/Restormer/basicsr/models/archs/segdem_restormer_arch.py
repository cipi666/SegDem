import torch
import torch.nn as nn
import torch.nn.functional as F

from .restormer_arch import Downsample, OverlapPatchEmbed, TransformerBlock, Upsample


class BoundedRawConditionCorrection(nn.Module):
    """Small residual corrector for packed RAW/CFA condition planes."""

    def __init__(self, channels=4, hidden_channels=64, residual_scale=0.25):
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.net = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden_channels, channels, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, raw_condition):
        residual = torch.tanh(self.net(raw_condition.float())) * self.residual_scale
        return (raw_condition.float() + residual).clamp(0.0, 1.0)


class InstructionFeatureAdapter(nn.Module):
    """FiLM-style task adapter for Restormer decoder features."""

    def __init__(self, channels, instruction_dim=4096, bottleneck_ratio=4, init_scale=1e-3):
        super().__init__()
        channels = int(channels)
        hidden = max(16, channels // max(1, int(bottleneck_ratio)))
        groups = min(32, channels)
        while channels % groups != 0 and groups > 1:
            groups -= 1
        self.norm = nn.GroupNorm(groups, channels)
        self.film = nn.Sequential(
            nn.LayerNorm(int(instruction_dim)),
            nn.Linear(int(instruction_dim), channels * 2),
        )
        self.adapter = nn.Sequential(
            nn.Conv2d(channels, hidden, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.SiLU(inplace=True),
            nn.Conv2d(hidden, channels, 1),
        )
        self.res_scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, x, instruction):
        if instruction is None:
            return x
        if instruction.ndim == 1:
            instruction = instruction.unsqueeze(0)
        if instruction.shape[0] == 1 and x.shape[0] > 1:
            instruction = instruction.expand(x.shape[0], -1)
        dtype = x.dtype
        gamma, beta = self.film(instruction.float()).to(device=x.device, dtype=dtype).chunk(2, dim=1)
        gamma = torch.tanh(gamma).view(x.shape[0], x.shape[1], 1, 1)
        beta = beta.view(x.shape[0], x.shape[1], 1, 1)
        y = self.norm(x.float()).to(dtype=dtype)
        y = y * (1.0 + 0.1 * gamma) + beta
        return x + self.res_scale.to(dtype=dtype) * self.adapter(y)


class DecoderRepresentationHead(nn.Module):
    """Project multi-scale decoder features to DINO-style token targets."""

    def __init__(self, in_channels, fpn_channels=128, token_dim=0, token_grid=16, use_aux_rgb=False):
        super().__init__()
        self.token_dim = int(token_dim)
        self.token_grid = int(token_grid)
        self.lateral = nn.ModuleList([nn.Conv2d(int(ch), int(fpn_channels), 1) for ch in in_channels])
        self.smooth = nn.ModuleList([nn.Conv2d(int(fpn_channels), int(fpn_channels), 3, padding=1) for _ in in_channels])
        self.token_head = None
        if self.token_dim > 0:
            self.token_head = nn.Sequential(
                nn.Conv2d(int(fpn_channels), int(fpn_channels), 3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(int(fpn_channels), self.token_dim, 1),
            )
        self.aux_rgb_head = None
        if bool(use_aux_rgb):
            self.aux_rgb_head = nn.Sequential(
                nn.Conv2d(int(fpn_channels), int(fpn_channels), 3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(int(fpn_channels), 3, 3, padding=1),
            )

    def forward(self, features, output_size):
        if len(features) != len(self.lateral):
            raise RuntimeError(f"Expected {len(self.lateral)} decoder features, got {len(features)}")
        laterals = [proj(feat.float()) for proj, feat in zip(self.lateral, features)]
        x = laterals[0]
        for idx in range(1, len(laterals)):
            x = F.interpolate(x, size=laterals[idx].shape[-2:], mode="nearest") + laterals[idx]
            x = self.smooth[idx](x)
        out = {}
        if self.token_head is not None:
            token_feat = F.adaptive_avg_pool2d(x, output_size=(self.token_grid, self.token_grid))
            out["repr_tokens"] = self.token_head(token_feat).flatten(2).transpose(1, 2).contiguous()
        if self.aux_rgb_head is not None:
            aux = torch.sigmoid(self.aux_rgb_head(x))
            if aux.shape[-2:] != output_size:
                aux = F.interpolate(aux, size=output_size, mode="bilinear", align_corners=False)
            out["repr_aux"] = aux
        return out


class SegDemRestormer(nn.Module):
    """RAW-conditioned Restormer instantiation for segmentation-prior demosaicing.

    The image branch receives a reconstruction state, such as a bilinear RAW
    preview or a frozen demosaicing proxy. The condition branch receives packed
    CFA/RAW planes, applies a bounded correction, and injects them at the
    Restormer patch embedding. Optional instruction adapters modulate decoder
    features, and an optional representation head exposes decoder tokens for
    DINO/segmentation-prior alignment.
    """

    def __init__(
        self,
        state_channels=3,
        raw_condition_channels=4,
        out_channels=3,
        dim=48,
        num_blocks=(4, 6, 6, 8),
        num_refinement_blocks=4,
        heads=(1, 2, 4, 8),
        ffn_expansion_factor=2.66,
        bias=False,
        LayerNorm_type="WithBias",
        use_raw_correction=True,
        raw_correction_hidden=64,
        raw_correction_scale=0.25,
        use_instruction_adapter=True,
        instruction_dim=4096,
        adapter_bottleneck_ratio=4,
        adapter_init_scale=1e-3,
        repr_token_dim=0,
        repr_token_grid=16,
        repr_fpn_channels=128,
        use_repr_aux=False,
    ):
        super().__init__()
        self.state_channels = int(state_channels)
        self.raw_condition_channels = int(raw_condition_channels)
        self.out_channels = int(out_channels)

        self.raw_correction = (
            BoundedRawConditionCorrection(
                channels=self.raw_condition_channels,
                hidden_channels=int(raw_correction_hidden),
                residual_scale=float(raw_correction_scale),
            )
            if bool(use_raw_correction) and self.raw_condition_channels > 0
            else None
        )
        self.patch_embed = OverlapPatchEmbed(self.state_channels, dim)
        self.condition_embed = (
            nn.Sequential(
                nn.Conv2d(self.raw_condition_channels, dim, 3, padding=1, bias=bias),
                nn.SiLU(inplace=True),
                nn.Conv2d(dim, dim, 3, padding=1, bias=bias),
            )
            if self.raw_condition_channels > 0
            else None
        )
        self.condition_scale = nn.Parameter(torch.tensor(1.0))

        self.encoder_level1 = nn.Sequential(
            *[
                TransformerBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
                for _ in range(num_blocks[0])
            ]
        )
        self.down1_2 = Downsample(dim)
        self.encoder_level2 = nn.Sequential(
            *[
                TransformerBlock(dim=dim * 2, num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
                for _ in range(num_blocks[1])
            ]
        )
        self.down2_3 = Downsample(dim * 2)
        self.encoder_level3 = nn.Sequential(
            *[
                TransformerBlock(dim=dim * 4, num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
                for _ in range(num_blocks[2])
            ]
        )
        self.down3_4 = Downsample(dim * 4)
        self.latent = nn.Sequential(
            *[
                TransformerBlock(dim=dim * 8, num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
                for _ in range(num_blocks[3])
            ]
        )

        self.up4_3 = Upsample(dim * 8)
        self.reduce_chan_level3 = nn.Conv2d(dim * 8, dim * 4, kernel_size=1, bias=bias)
        self.decoder_level3 = nn.Sequential(
            *[
                TransformerBlock(dim=dim * 4, num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
                for _ in range(num_blocks[2])
            ]
        )
        self.up3_2 = Upsample(dim * 4)
        self.reduce_chan_level2 = nn.Conv2d(dim * 4, dim * 2, kernel_size=1, bias=bias)
        self.decoder_level2 = nn.Sequential(
            *[
                TransformerBlock(dim=dim * 2, num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
                for _ in range(num_blocks[1])
            ]
        )
        self.up2_1 = Upsample(dim * 2)
        self.decoder_level1 = nn.Sequential(
            *[
                TransformerBlock(dim=dim * 2, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
                for _ in range(num_blocks[0])
            ]
        )
        self.refinement = nn.Sequential(
            *[
                TransformerBlock(dim=dim * 2, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
                for _ in range(num_refinement_blocks)
            ]
        )
        self.output = nn.Conv2d(dim * 2, self.out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

        self.instruction_adapters = nn.ModuleDict()
        if bool(use_instruction_adapter):
            self.instruction_adapters["decoder_level3"] = InstructionFeatureAdapter(
                dim * 4, instruction_dim, adapter_bottleneck_ratio, adapter_init_scale
            )
            self.instruction_adapters["decoder_level2"] = InstructionFeatureAdapter(
                dim * 2, instruction_dim, adapter_bottleneck_ratio, adapter_init_scale
            )
            self.instruction_adapters["decoder_level1"] = InstructionFeatureAdapter(
                dim * 2, instruction_dim, adapter_bottleneck_ratio, adapter_init_scale
            )
            self.instruction_adapters["refinement"] = InstructionFeatureAdapter(
                dim * 2, instruction_dim, adapter_bottleneck_ratio, adapter_init_scale
            )

        self.representation_head = None
        if int(repr_token_dim) > 0 or bool(use_repr_aux):
            self.representation_head = DecoderRepresentationHead(
                in_channels=[dim * 4, dim * 2, dim * 2],
                fpn_channels=int(repr_fpn_channels),
                token_dim=int(repr_token_dim),
                token_grid=int(repr_token_grid),
                use_aux_rgb=bool(use_repr_aux),
            )

    def _adapt(self, name, x, instruction):
        if name not in self.instruction_adapters:
            return x
        return self.instruction_adapters[name](x, instruction)

    def _condition_features(self, raw_condition, output_size, dtype):
        if self.condition_embed is None:
            return None
        if raw_condition is None:
            raise ValueError("raw_condition is required when raw_condition_channels > 0")
        cond = raw_condition.float().clamp(0.0, 1.0)
        if self.raw_correction is not None:
            cond = self.raw_correction(cond)
        if cond.shape[-2:] != output_size:
            cond = F.interpolate(cond, size=output_size, mode="bilinear", align_corners=False)
        return self.condition_embed(cond).to(dtype=dtype)

    def forward(self, image_state, raw_condition=None, instruction=None, return_dict=True):
        image_state = image_state.float()
        output_size = tuple(image_state.shape[-2:])

        inp_enc_level1 = self.patch_embed(image_state)
        cond_feat = self._condition_features(raw_condition, output_size, inp_enc_level1.dtype)
        if cond_feat is not None:
            inp_enc_level1 = inp_enc_level1 + self.condition_scale.to(dtype=inp_enc_level1.dtype) * cond_feat
        out_enc_level1 = self.encoder_level1(inp_enc_level1)

        inp_enc_level2 = self.down1_2(out_enc_level1)
        out_enc_level2 = self.encoder_level2(inp_enc_level2)

        inp_enc_level3 = self.down2_3(out_enc_level2)
        out_enc_level3 = self.encoder_level3(inp_enc_level3)

        inp_enc_level4 = self.down3_4(out_enc_level3)
        latent = self.latent(inp_enc_level4)

        inp_dec_level3 = self.up4_3(latent)
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)
        out_dec_level3 = self.decoder_level3(inp_dec_level3)
        out_dec_level3 = self._adapt("decoder_level3", out_dec_level3, instruction)

        inp_dec_level2 = self.up3_2(out_dec_level3)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)
        out_dec_level2 = self.decoder_level2(inp_dec_level2)
        out_dec_level2 = self._adapt("decoder_level2", out_dec_level2, instruction)

        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        out_dec_level1 = self.decoder_level1(inp_dec_level1)
        out_dec_level1 = self._adapt("decoder_level1", out_dec_level1, instruction)

        refined = self.refinement(out_dec_level1)
        refined = self._adapt("refinement", refined, instruction)

        pred = self.output(refined)
        if self.out_channels == self.state_channels:
            pred = pred + image_state

        if not return_dict:
            return pred

        features = {
            "latent": latent,
            "decoder_level3": out_dec_level3,
            "decoder_level2": out_dec_level2,
            "decoder_level1": out_dec_level1,
            "refinement": refined,
        }
        out = {"pred": pred, "features": features}
        if self.representation_head is not None:
            out.update(self.representation_head([out_dec_level3, out_dec_level2, refined], output_size=output_size))
        return out
