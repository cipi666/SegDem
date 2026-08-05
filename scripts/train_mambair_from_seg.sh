#!/usr/bin/env bash
set -euo pipefail

cd /home/newdisk/pingc/SegDem

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER}}"
mkdir -p "${MPLCONFIGDIR}"

PYTHON="${PYTHON:-/home/newdisk/pingc/miniconda3/envs/agent/bin/python3.10}"
DEFAULT_CKPT="/home/newdisk/pingc/new_8T/mambair_raw_seg_stage1_coco/checkpoints/step_0020000-val_metric_0.2824.ckpt"
CKPT="${MAMBAIR_SEG_CKPT:-${DEFAULT_CKPT}}"

echo "[init_from] ${CKPT}"

"${PYTHON}" train_mambair_raw_linear_pl.py \
  --config configs/mambair/train_mambair_from_seg.yaml \
  --init_from "${CKPT}" \
  --devices 1 \
  --strategy auto
