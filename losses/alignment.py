import torch
from torch.nn import functional as F


@torch.no_grad()
def reference_tokens(teacher, srgb):
    """Use one frozen forward for Stage 1 conditioning and alignment targets."""
    x = F.interpolate(srgb.float(), size=(224, 224), mode="bicubic", align_corners=False)
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    tokens = teacher.eval()(pixel_values=(x - mean) / std).last_hidden_state[:, 1:]
    if tokens.shape[1:] != (256, 768):
        raise ValueError("Expected DINOv2-Base with 16 x 16 patch tokens and no registers")
    return F.normalize(tokens.float(), dim=-1, eps=1e-6)


def alignment_loss(predicted, target, drop_ratio):
    """Sample spatial locations independently for each image, ignoring masked tokens."""
    if predicted.shape != target.shape or not 0 <= drop_ratio < 1:
        raise ValueError("Token grids must match and drop_ratio must be in [0, 1)")
    b, n, c = predicted.shape
    pred = F.layer_norm(predicted.float(), (c,))
    ref = F.layer_norm(target.detach().float(), (c,))
    if drop_ratio:
        count = max(1, round(n * (1 - drop_ratio)))
        ids = torch.rand(b, n, device=pred.device).topk(count, dim=1).indices
        batch = torch.arange(b, device=pred.device)[:, None]
        pred, ref = pred[batch, ids], ref[batch, ids]
    return F.smooth_l1_loss(pred, ref)
