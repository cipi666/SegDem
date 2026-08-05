#!/usr/bin/env bash
set -euo pipefail

cd /home/newdisk/pingc/SegDem

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER}}"
mkdir -p "${MPLCONFIGDIR}"

PYTHON="${PYTHON:-/home/newdisk/pingc/miniconda3/envs/agent/bin/python3.10}"
STAGE1_DIR="/home/newdisk/pingc/new_8T/edmunet_seg_stage1_coco/checkpoints"

"${PYTHON}" train_edmunet_seg_stage1_pl.py \
  --config configs/edmunet/train_edmunet_seg_stage1.yaml

STAGE1_CKPT="${EDMUNET_SEG_CKPT:-}"
if [[ -z "${STAGE1_CKPT}" ]]; then
  STAGE1_CKPT="$(ls -t "${STAGE1_DIR}"/*.ckpt | head -n 1)"
fi

echo "[stage-2 model_resume] ${STAGE1_CKPT}"

"${PYTHON}" train_edmunet_raw_linear_pl.py \
  --config configs/edmunet/train_edmunet_demosaic.yaml \
  --model_resume "${STAGE1_CKPT}"

