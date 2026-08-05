#!/usr/bin/env bash
set -euo pipefail

cd /home/newdisk/pingc/SegDem

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER}}"
mkdir -p "${MPLCONFIGDIR}"

PYTHON="${PYTHON:-/home/newdisk/pingc/miniconda3/envs/agent/bin/python3.10}"
CUDA_DEVICES="${CUDA_VISIBLE_DEVICES_SEG:-2,3}"

CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${PYTHON}" train_restormer_raw_linear_pl.py \
  --config configs/restormer/train_restormer_seg_stage1.yaml

STAGE1_CKPT="/home/newdisk/pingc/new_8T/restormer_raw_seg_stage1_coco/checkpoints/last.ckpt"

CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${PYTHON}" train_restormer_raw_linear_pl.py \
  --config configs/restormer/train_restormer_from_seg.yaml \
  --init_from "${STAGE1_CKPT}"
