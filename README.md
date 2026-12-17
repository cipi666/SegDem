# SegDem: Segmentation helps Demosaicing

[![Paper](https://img.shields.io/badge/Paper-OpenReview-89334a)](https://openreview.net/forum?id=3Kt188v0Yl)
![Python](https://img.shields.io/badge/Python-3.10-3979ad)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6-e85634)
![Backbone](https://img.shields.io/badge/Backbone-Restormer-147d6a)

Ping Chen, Xiangming Wang, Yongyong Chen, Jiezhang Cao, Kai Zhang, Jingyong Su, Jie Liu, Haijin Zeng

Contact [Ping Chen](mailto:pingchen2004@gmail.com) or [Haijin Zeng](mailto:haijin.zeng2018@gmail.com).

---

**SegDem(R)** transfers a decoder trained on instance masks to RAW demosaicing. The masks tell the decoder which pixels belong to an object across changes in color and texture. During fine-tuning, the decoder learns to use measured CFA samples to recover the missing colors. Frozen DINOv2 features give both tasks a common spatial reference during training.

<p align="center"><img src="figures/overview.png" width="100%" alt="SegDem learns instance codes in Stage 1 and transfers decoder weights for RAW reconstruction in Stage 2."></p>

**Release scope.** This repository contains the Restormer implementation for Single Bayer (RGGB) and Quad Bayer. Stage 1 was reconstructed from the paper. All weights and datasets are external.

[Installation](#installation) · [Data](#data) · [Training](#training) · [Testing](#testing) · [Results](#results) · [Citation](#citation)

## Installation

Use Python 3.10 and install a PyTorch build suitable for your hardware. Run the following from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests use small CPU tensors and require no downloaded weights.

| Directory | Role |
| --- | --- |
| [net](net) | Restormer, RAW packing and correction, auxiliary adapters, frozen proxy |
| [losses](losses) | Instance codes, token alignment, image losses and stage objectives |
| [utils](utils) | Paired data, rendering, checkpoints and image metrics |
| [configs](configs) | Separate COCO pretraining and LSDIR fine-tuning recipes |

## Data

Provide prepared COCO pairs with instance masks for pretraining and LSDIR pairs for demosaicing. The configs read `train.jsonl` and `val.jsonl` in each dataset directory. Keep both CFA variants of each source in the same split. Paths in each record are relative to its manifest.

~~~json
{"source_id":"9","pattern":"RGGB","raw":"raw/9.npy","linear":"linear/9.npy","masks":"masks/9.npz","gain":[2.15,1.0,1.65],"ccm":[[1.72,-0.42,-0.30],[-0.18,1.36,-0.18],[0.02,-0.46,1.44]],"gamma":2.2,"eps":1e-8}
~~~

Use normalized arrays in [0, 1] with shape H × W or H × W × 1 for RAW and H × W × 3 for camera-linear RGB. In Stage 1 the NPZ file holds a binary N × H × W array named `masks`. Omit the mask field in Stage 2. The paper uses 512 × 512 pairs. Dimensions must be divisible by 32 in Stage 1 and by 8 in Stage 2.

## Training

| Local asset | When needed |
| --- | --- |
| `weights/dinov2-base/` | Frozen [DINOv2-Base](https://huggingface.co/facebook/dinov2-base) in Transformers format, both training stages |
| `weights/pretrain.pt`, `weights/demosaic.pt` | One cached Qwen2.5-VL task vector per stage |
| `weights/jd3net.pt` | Frozen [JD3Net proxy](net/proxy.py) for Stage 2 and inference. Supply a matching state dictionary |
| VGG16 | LPIPS in Stage 2 and paired evaluation. Torchvision may download it on first use |

Provide precomputed task vectors as PyTorch dictionaries. Each cache must have an `instruction_embedding` tensor of shape [1, D]. The paper uses a 3,584-dimensional vector for each task. The training code loads the two vectors separately and never runs a language model.

**Stage 1 · Instance-aware pretraining.** Train on COCO for five epochs. PixelUnshuffle packs the clean reference into 48 channels. The resized DINOv2 grid adds 768 channels at the same resolution. A separate sensor branch supplies RAW samples. [Instance supervision](losses/instance.py) and [token alignment](losses/alignment.py) train the decoder together.

```bash
python train.py --config configs/pretrain.json
```

**Stage 2 · RAW demosaicing.** Initialize only the decoder from `runs/pretrain/best.pt`. Fine-tune for ten epochs on LSDIR with a frozen proxy. See [the two training objectives](losses/objectives.py) for the loss weights.

```bash
python train.py --config configs/demosaic.json
```

Both stages save `best.pt`, `last.pt`, a configuration copy and epoch metrics. The selection metrics are validation foreground IoU and linear-RGB PSNR, respectively. For distributed training, replace `python train.py` with `torchrun --standalone --nproc_per_node=2 train.py`. Batch size is per process.

```bash
python train.py --config configs/demosaic.json --resume runs/demosaic/last.pt
```

## Testing

Reconstruct one normalized RAW mosaic, or evaluate a paired manifest. The single-image command writes an H × W × 3 camera-linear RGB array. Inference needs a trained Stage 2 model and the matching frozen proxy. It has no dependency on reference images, masks, DINOv2 or task embeddings.

```bash
python test.py --raw sample.npy --pattern RGGB --checkpoint runs/demosaic/best.pt
python test.py --manifest data/lsdir/test.jsonl --checkpoint runs/demosaic/best.pt
```

Use `QUAD_BAYER` for Quad Bayer. The evaluator writes `results/metrics.json` with separate metrics for each layout.

## Results

The following values are from Tables 1 and 4 of the paper. They have not been remeasured with this reimplementation.

| CFA | Linear PSNR ↑ | Linear SSIM ↑ | sRGB PSNR ↑ | sRGB SSIM ↑ | LPIPS ↓ | Linear PSNR gain from pretraining |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single Bayer | 45.5654 | 0.9908 | 35.1883 | 0.9312 | 0.0891 | +0.2510 dB |
| Quad Bayer | 43.9275 | 0.9884 | 34.0871 | 0.9249 | 0.1061 | +0.1956 dB |

<p align="center"><img src="figures/analysis.png" width="100%" alt="Missing-channel reconstruction gains in object regions and decoder feature separation before and after transfer."></p>

On held-out COCO images, the missing-channel PSNR gain inside objects is **0.137 dB** for Single Bayer and **0.097 dB** for Quad Bayer. The overall points use whole-image linear RGB on LSDIR. The lower plots compare scratch training, pretraining and fine-tuning from left to right. Region separation persists after transfer even though local boundary contrast is lower than in the scratch model.

## Citation

```bibtex
@misc{chen2027segdem,
  title  = {{SegDem}: Segmentation helps Demosaicing},
  author = {Chen, Ping and Wang, Xiangming and Chen, Yongyong and Cao, Jiezhang and
            Zhang, Kai and Su, Jingyong and Liu, Jie and Zeng, Haijin},
  year   = {2027},
  url    = {https://openreview.net/forum?id=3Kt188v0Yl}
}
```

The Transformer blocks are adapted from [Restormer](https://github.com/swz30/Restormer) under its [MIT license](licenses/Restormer.txt). The frozen proxy follows the unified demosaicing architecture of Tedla et al. The instance-code formulation draws on Gen2Seg.
