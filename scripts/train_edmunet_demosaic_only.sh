#!/usr/bin/env bash
set -euo pipefail

cd /home/newdisk/pingc/SegDem

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-${USER}}"
mkdir -p "${MPLCONFIGDIR}"

PYTHON="${PYTHON:-/home/newdisk/pingc/miniconda3/envs/agent/bin/python3.10}"

"${PYTHON}" train_edmunet_raw_linear_pl.py \
  --config configs/edmunet/train_edmunet_demosaic.yaml

