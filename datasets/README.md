# Dataset Interface

Dataset source files are omitted from this cleaned release.

The training scripts expect a PyTorch dataset named `RawRGGBStage2Dataset` that returns:

```python
{
    "raw": Tensor,        # [1,H,W] mosaicked RAW in [0,1]
    "lin_gt": Tensor,     # [3,H,W] clean linear RGB in [0,1]
    "meta": dict,         # includes CFA pattern and ISP parameters
    "name": str,
}
```

For segmentation stage-1 training, the dataset should additionally provide instance masks or RGB-coded instance targets according to the Gen2Seg-style supervision used by the configs.

Use the `data/README.md` instructions to generate dataset roots, then provide a compatible dataset implementation or adapt the imports in the training scripts to your local dataset loader.

