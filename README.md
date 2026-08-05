# SegDem

Clean research code for **SegDem**, a segmentation-supervised decoder representation transfer framework for RAW demosaicing.

## Abstract

Image demosaicing reconstructs a full-color image from incomplete color measurements produced by a sensor covered with a color filter array (CFA). Most existing methods formulate demosaicing as pixel-level reconstruction and mainly rely on local textures, cross-channel correlations, and low-level image statistics. Recent large-scale generative models show that high-level priors can benefit restoration, but direct generative synthesis is risky for demosaicing because hallucinated textures or color shifts may conflict with observed RAW measurements. We formulate demosaicing as a cross-task decoder representation transfer problem. SegDem first learns region- and boundary-aware decoder representations through instance-aware structural pretraining and then initializes a RAW-conditioned demosaicing decoder with the pretrained parameters. During downstream optimization, training-only dense token alignment anchors task-conditioned auxiliary features, while packed CFA measurements and a frozen coarse demosaicing proxy condition the final reconstruction. SegDem is instantiated with convolutional, Transformer-based, and state-space backbones for unified Single- and Quad-Bayer demosaicing. At inference, the segmentation head and DINOv2 encoder are removed. Experiments on various datasets show consistent improvements in both linear RGB and rendered sRGB.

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
