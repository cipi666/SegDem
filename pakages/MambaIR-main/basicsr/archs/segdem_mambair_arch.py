import torch
import torch.nn as nn
import torch.nn.functional as F

from .mambair_arch import MambaIR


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
    """FiLM-style task adapter for MambaIR spatial features."""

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
    """Project MambaIR restoration features to DINO-style tokens and auxiliary RGB maps."""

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


class SegDemMambaIR(nn.Module):
    """RAW-conditioned MambaIR instantiation for segmentation-prior demosaicing."""

    def __init__(
        self,
        state_channels=3,
        raw_condition_channels=4,
        out_channels=3,
        img_size=512,
        patch_size=1,
        embed_dim=48,
        depths=(4, 4, 4, 4),
        d_state=16,
        mlp_ratio=2.0,
        drop_rate=0.0,
        drop_path_rate=0.0,
        patch_norm=True,
        use_checkpoint=False,
        img_range=1.0,
        resi_connection="1conv",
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
        if int(out_channels) != int(state_channels):
            raise ValueError("SegDemMambaIR currently expects out_channels == state_channels for residual restoration.")
        self.state_channels = int(state_channels)
        self.raw_condition_channels = int(raw_condition_channels)
        self.out_channels = int(out_channels)
        self.backbone = MambaIR(
            img_size=int(img_size),
            patch_size=int(patch_size),
            in_chans=int(state_channels),
            embed_dim=int(embed_dim),
            depths=tuple(int(x) for x in depths),
            d_state=int(d_state),
            mlp_ratio=float(mlp_ratio),
            drop_rate=float(drop_rate),
            drop_path_rate=float(drop_path_rate),
            patch_norm=bool(patch_norm),
            use_checkpoint=bool(use_checkpoint),
            upscale=1,
            img_range=float(img_range),
            upsampler="",
            resi_connection=str(resi_connection),
        )
        self.raw_correction = (
            BoundedRawConditionCorrection(
                channels=self.raw_condition_channels,
                hidden_channels=int(raw_correction_hidden),
                residual_scale=float(raw_correction_scale),
            )
            if bool(use_raw_correction) and self.raw_condition_channels > 0
            else None
        )
        self.condition_embed = (
            nn.Sequential(
                nn.Conv2d(self.raw_condition_channels, int(embed_dim), 3, padding=1),
                nn.SiLU(inplace=True),
                nn.Conv2d(int(embed_dim), int(embed_dim), 3, padding=1),
            )
            if self.raw_condition_channels > 0
            else None
        )
        self.condition_scale = nn.Parameter(torch.tensor(1.0))
        self.instruction_adapters = nn.ModuleList()
        if bool(use_instruction_adapter):
            self.instruction_adapters = nn.ModuleList(
                [
                    InstructionFeatureAdapter(
                        int(embed_dim),
                        instruction_dim=instruction_dim,
                        bottleneck_ratio=adapter_bottleneck_ratio,
                        init_scale=adapter_init_scale,
                    )
                    for _ in range(len(self.backbone.layers))
                ]
            )
        self.representation_head = None
        if int(repr_token_dim) > 0 or bool(use_repr_aux):
            in_channels = [int(embed_dim)] * min(3, max(1, len(self.backbone.layers)))
            self.representation_head = DecoderRepresentationHead(
                in_channels=in_channels,
                fpn_channels=int(repr_fpn_channels),
                token_dim=int(repr_token_dim),
                token_grid=int(repr_token_grid),
                use_aux_rgb=bool(use_repr_aux),
            )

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

    def forward_features(self, x, instruction=None):
        x_size = (x.shape[2], x.shape[3])
        tokens = self.backbone.patch_embed(x)
        tokens = self.backbone.pos_drop(tokens)
        features = []
        for idx, layer in enumerate(self.backbone.layers):
            tokens = layer(tokens, x_size)
            feat = self.backbone.patch_unembed(tokens, x_size)
            if idx < len(self.instruction_adapters):
                feat = self.instruction_adapters[idx](feat, instruction)
                tokens = self.backbone.patch_embed(feat)
            features.append(feat)
        tokens = self.backbone.norm(tokens)
        body = self.backbone.patch_unembed(tokens, x_size)
        return body, features

    def forward(self, image_state, raw_condition=None, instruction=None, return_dict=True):
        image_state = image_state.float()
        output_size = tuple(image_state.shape[-2:])
        self.backbone.mean = self.backbone.mean.type_as(image_state)
        x = (image_state - self.backbone.mean) * self.backbone.img_range
        x_first = self.backbone.conv_first(x)
        cond_feat = self._condition_features(raw_condition, output_size, x_first.dtype)
        if cond_feat is not None:
            x_first = x_first + self.condition_scale.to(dtype=x_first.dtype) * cond_feat
        body, features = self.forward_features(x_first, instruction=instruction)
        res = self.backbone.conv_after_body(body) + x_first
        pred = x + self.backbone.conv_last(res)
        pred = pred / self.backbone.img_range + self.backbone.mean
        if not return_dict:
            return pred
        feature_dict = {f"group_{idx + 1}": feat for idx, feat in enumerate(features)}
        feature_dict["body"] = body
        feature_dict["residual"] = res
        out = {"pred": pred, "features": feature_dict}
        if self.representation_head is not None:
            selected = (features[-3:] if len(features) >= 3 else features) or [body]
            out.update(self.representation_head(selected, output_size=output_size))
        return out
