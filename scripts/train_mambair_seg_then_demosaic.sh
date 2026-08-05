#!/usr/bin/env bash
set -euo pipefail

cd /home/newdisk/pingc/SegDem

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER}}"
mkdir -p "${MPLCONFIGDIR}"

PYTHON="${PYTHON:-/home/newdisk/pingc/miniconda3/envs/agent/bin/python3.10}"
CUDA_DEVICES="${CUDA_VISIBLE_DEVICES_SEG:-3}"
STAGE1_DIR="/home/newdisk/pingc/new_8T/mambair_raw_seg_stage1_coco/checkpoints"

CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${PYTHON}" train_mambair_raw_linear_pl.py \
  --config configs/mambair/train_mambair_seg_stage1.yaml \
  --devices 1 \
  --strategy auto

STAGE1_CKPT="${MAMBAIR_SEG_CKPT:-}"
if [[ -z "${STAGE1_CKPT}" ]]; then
  STAGE1_CKPT="$(ls -t "${STAGE1_DIR}"/*.ckpt | head -n 1)"
fi

echo "[stage-2 init] ${STAGE1_CKPT}"

CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" "${PYTHON}" train_mambair_raw_linear_pl.py \
  --config configs/mambair/train_mambair_from_seg.yaml \
  --init_from "${STAGE1_CKPT}" \
  --devices 1 \
  --strategy auto
