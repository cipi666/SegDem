# SegDem

Clean research code for **SegDem**, a segmentation-supervised decoder representation transfer framework for RAW demosaicing.

## Abstract

RAW demosaicing is usually optimized as a low-level pixel reconstruction problem, but many difficult errors occur around object regions and boundaries where color ambiguity is structurally organized. SegDem treats demosaicing as a cross-task representation transfer problem. It first learns region- and boundary-aware decoder states from category-free instance-structure supervision, then transfers the decoder parameters to RAW demosaicing and preserves the learned spatial organization with training-only representation alignment. At inference time, SegDem only uses the RAW-conditioned demosaicing network; the segmentation head, instance masks, and DINO target branch are removed.

## Framework

SegDem follows a two-stage design:

1. **Instance-aware structural pretraining**: the decoder is trained with RGB-coded instance supervision so that its features become sensitive to object regions and boundaries.
2. **RAW demosaicing transfer**: the segmentation-pretrained decoder is reused for demosaicing. A frozen JD3Net-style proxy provides the coarse linear-RGB state, packed RAW measurements provide the sensor condition, and a task-conditioned adapter modulates decoder features.
3. **Training-only representation alignment**: DINO-style dense token supervision is used during training to reduce representation drift after transfer. This branch is not used during inference.

This directory keeps only the three backbone instantiations used in the paper:

- `EDMUNet`: CNN/UNet-style backbone.
- `Restormer`: transformer backbone.
- `MambaIR`: state-space backbone.

Weights, generated datasets, baseline methods, temporary visualization scripts, and comparison-only code are intentionally omitted.

## Backbone Sources

The bundled backbone files are minimal, edited copies of the following original repositories:

- `EDMUNet`: CTMSR, https://github.com/CVL-UESTC/CTMSR
- `Restormer`: https://github.com/swz30/Restormer
- `MambaIR`: https://github.com/csguoh/MambaIR, with the original MambaIR code referenced from `https://github.com/csguoh/MambaIR/tree/mambair`

## Layout

```text
SegDem/
  configs/
    edmunet/
    restormer/
    mambair/
  scripts/
  pakages/
    CTMSR/                 # minimal EDMUNet source
    Restormer/             # minimal Restormer source
    MambaIR-main/          # minimal MambaIR source
    unified_demosaicing_lsd/ # frozen JD3Net-style proxy model definition
  data/README.md
  datasets/README.md
  utils/
```

## Training Entry Points

Demosaicing-only:

```bash
bash scripts/train_edmunet_demosaic_only.sh
bash scripts/train_restormer_demosaic_only.sh
bash scripts/train_mambair_demosaic_only.sh
```

Stage-1 segmentation pretraining followed by demosaicing:

```bash
bash scripts/train_edmunet_seg_then_demosaic.sh
bash scripts/train_restormer_seg_then_demosaic.sh
bash scripts/train_mambair_seg_then_demosaic.sh
```

Demosaicing from an existing segmentation-pretrained checkpoint:

```bash
EDMUNET_SEG_CKPT=/path/to/stage1.ckpt bash scripts/train_edmunet_from_seg.sh
RESTORMER_SEG_CKPT=/path/to/stage1.ckpt bash scripts/train_restormer_from_seg.sh
MAMBAIR_SEG_CKPT=/path/to/stage1.ckpt bash scripts/train_mambair_from_seg.sh
```

Before running, edit the dataset roots, proxy checkpoint path, DINOv2 path, and cached instruction embedding path in `configs/`.

## Data

Generated datasets are not included. See:

- `data/README.md` for how to prepare RAW/linear-RGB pairs.
- `datasets/README.md` for the expected PyTorch dataset interface.
