# Data Generation

This directory intentionally does not include generated datasets or dataset conversion code.

Prepare the demosaicing pairs before training:

1. Start from clean linear RGB images.
2. Generate RGGB and Quad-Bayer mosaicked RAW observations.
3. Store each dataset root with the expected structure:

```text
DATASET_ROOT/
  raw_lq/
  lin_gt/
  meta.jsonl
```

Each `meta.jsonl` entry should include the sample name, CFA pattern, and ISP metadata used by the training scripts.

For segmentation pretraining, prepare COCO-derived RGB-coded instance supervision under the corresponding dataset root:

```text
DATASET_ROOT/
  annotations/instances_raw512_instseg.json
```

The config files point to local paths and should be edited to match your generated dataset locations.

