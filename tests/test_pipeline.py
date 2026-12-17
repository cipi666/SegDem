"""Small CPU checks. No external models, images or network access are required."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from losses.objectives import DemosaicingStep, PretrainingStep
from losses.alignment import alignment_loss
from losses.instance import InstanceCodeLoss, encode_instance_masks
from net.restormer import SegDemRestormer, fuse_reference
from net.sensor import pack_raw
from utils.checkpoints import load_inference, save_run, transfer_decoder


class TinyTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.grid = nn.Parameter(torch.rand(1, 257, 768))

    def forward(self, pixel_values):
        assert pixel_values.shape[1:] == (3, 224, 224)
        return SimpleNamespace(last_hidden_state=self.grid.expand(len(pixel_values), -1, -1))


def tiny_model(stage):
    return SegDemRestormer(
        stage, None if stage == "inference" else torch.randn(1, 12), dim=8, depths=(1, 1, 1, 1)
    )


class PipelineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.raw = torch.rand(2, 1, 64, 64)
        self.patterns = ["RGGB", "QUAD_BAYER"]

    def test_packing(self):
        raw = torch.arange(16).reshape(1, 1, 4, 4).float().expand(2, -1, -1, -1)
        sparse, compact = pack_raw(raw, self.patterns)
        torch.testing.assert_close(sparse.sum(1, keepdim=True), raw)
        torch.testing.assert_close(
            compact.flatten(1), torch.tensor([[5.0, 6.0, 9.0, 10.0], [2.5, 4.5, 10.5, 12.5]])
        )
        self.assertFalse(sparse[0, 4:].any() or sparse[1, :4].any() or sparse[:, 8:].any())
        with self.assertRaises(ValueError):
            pack_raw(raw, ["RGGB", "unknown"])

    def test_fusion(self):
        linear = torch.rand(2, 3, 64, 128)
        tokens = torch.rand(2, 256, 768, requires_grad=True)
        fused = fuse_reference(linear, tokens)
        self.assertEqual(fused.shape, (2, 816, 16, 32))
        torch.testing.assert_close(torch.pixel_shuffle(fused[:, :48], 4), linear)
        self.assertFalse(fused.requires_grad)
        self.assertGreater(
            (fused[:, 48:] - fuse_reference(linear, tokens * 0)[:, 48:]).abs().sum(), 0
        )

    def test_masked_tokens(self):
        pred = torch.randn(2, 256, 8, requires_grad=True)
        ref = torch.randn_like(pred, requires_grad=True)
        alignment_loss(pred, ref, 0.4).backward()
        active = pred.grad.abs().sum(-1) > 0
        self.assertEqual(active.sum(1).tolist(), [154, 154])
        self.assertIsNone(ref.grad)

    def test_overlap_and_background(self):
        masks = torch.zeros(2, 64, 64, dtype=torch.bool)
        masks[0, 4:55, 4:55] = True
        masks[1, 10:30, 10:30] = True
        bank = [masks, masks[:0]]
        codes, union = encode_instance_masks(bank, (64, 64), "cpu", torch.float32)
        self.assertFalse(torch.equal(codes[0, :, 6, 6], codes[0, :, 12, 12]))
        self.assertEqual(union.sum(), 51 * 51)
        self.assertFalse(codes[1].any())
        losses = InstanceCodeLoss()(codes, bank)
        expected = (
            losses["rgb"]
            + losses["embedding"]
            + losses["dice"]
            + losses["focal"]
            + 0.25 * (losses["edge"] + losses["boundary"])
        )
        torch.testing.assert_close(losses["total"], expected)
        self.assertTrue(torch.isfinite(expected))

    def test_transfer_and_inference(self):
        batch = dict(
            raw=self.raw,
            pattern=self.patterns,
            linear=torch.rand(2, 3, 64, 64),
            masks=[torch.rand(1, 64, 64) > 0.4, torch.zeros(0, 64, 64, dtype=torch.bool)],
            ccm=torch.eye(3).repeat(2, 1, 1),
            gain=torch.ones(2, 3),
            gamma=torch.full((2,), 2.2),
            eps=torch.full((2,), 1e-8),
        )
        teacher = TinyTeacher()
        first = tiny_model("pretrain")
        opt = torch.optim.AdamW(first.parameters())
        PretrainingStep(teacher)(first, batch, 0.4)["total"].backward()
        self.assertTrue(
            all(p.grad is not None and torch.isfinite(p.grad).all() for p in first.parameters())
        )
        self.assertIsNone(teacher.grid.grad)
        opt.step()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stage.pt"
            save_run(path, first, opt, 1, 0)
            second = tiny_model("demosaic")
            before = {
                k: v.clone() for k, v in second.state_dict().items() if not k.startswith("decoder.")
            }
            transfer_decoder(second, path)
            for key, value in second.state_dict().items():
                expected = before[key] if key in before else first.state_dict()[key]
                torch.testing.assert_close(value, expected)
            proxy = nn.Sequential(nn.Conv2d(12, 3, 1), nn.Sigmoid())
            step = DemosaicingStep(teacher, proxy, nn.L1Loss())
            batch.pop("masks")
            step(second, batch, 0.4)["total"].backward()
            self.assertIsNone(proxy[0].weight.grad)
            self.assertTrue(all(p.grad is not None for p in second.parameters()))
            save_run(path, second, torch.optim.AdamW(second.parameters()), 1, 0)
            with self.assertRaises(ValueError):
                transfer_decoder(second, path)
            inference = load_inference(tiny_model("inference"), path)
            predicted = inference(self.raw, self.patterns, proxy=proxy)
            self.assertEqual(set(predicted), {"linear"})
            torch.testing.assert_close(
                predicted["linear"], second(self.raw, self.patterns, proxy=proxy)["linear"]
            )
            with self.assertRaises(ValueError):
                inference(self.raw, self.patterns, proxy=proxy, reference=batch["linear"])
