"""Exercise the input contract with prepared arrays and no external assets."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from utils.dataset import PairedRawDataset, collate_samples


class DataTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.manifest = self.root / "train.jsonl"
        np.save(self.root / "raw.npy", np.zeros((32, 32), dtype=np.float32))
        np.save(self.root / "rgb.npy", np.zeros((32, 32, 3), dtype=np.float32))
        np.savez(self.root / "mask.npz", masks=np.ones((2, 32, 32), dtype=np.uint8))
        self.row = dict(
            source_id="9",
            pattern="RGGB",
            raw="raw.npy",
            linear="rgb.npy",
            masks="mask.npz",
            gain=[2.15, 1.0, 1.65],
            ccm=np.eye(3).tolist(),
            gamma=2.2,
        )

    def test_two_patterns_and_variable_mask_counts(self):
        quad = dict(self.row, pattern="QUAD_BAYER", mask_indices=[1])
        self.manifest.write_text(json.dumps(self.row) + "\n" + json.dumps(quad))
        data = PairedRawDataset(self.manifest, instances=True)
        batch = collate_samples([data[0], data[1]])
        self.assertEqual(data.sources, {"9"})
        self.assertEqual(batch["raw"].shape, (2, 1, 32, 32))
        self.assertEqual(batch["linear"].shape, (2, 3, 32, 32))
        self.assertEqual(batch["pattern"], ["RGGB", "QUAD_BAYER"])
        self.assertEqual([len(m) for m in batch["masks"]], [2, 1])
        self.assertEqual(batch["masks"][0].dtype, torch.bool)

    def test_only_pretraining_requires_masks(self):
        self.row.pop("masks")
        self.manifest.write_text(json.dumps(self.row))
        with self.assertRaisesRegex(ValueError, "Stage 1"):
            PairedRawDataset(self.manifest, instances=True)
        self.assertNotIn("masks", PairedRawDataset(self.manifest)[0])

    def test_reject_misaligned_instances(self):
        self.manifest.write_text(json.dumps(self.row))
        np.savez(self.root / "mask.npz", masks=np.ones((1, 16, 16), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "masks"):
            PairedRawDataset(self.manifest, instances=True)[0]
