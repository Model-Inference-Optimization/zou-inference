#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SOURCE_ROOT=${DEEPINFER_SOURCE:-$TASK_ROOT/src/DeepInfer}
MODEL_ROOT=${DEEPINFER_HF_MODEL_DIR:?set model directory}
export VIRTUAL_ENV=${VIRTUAL_ENV:-$TASK_ROOT/.venv}
export PATH=$VIRTUAL_ENV/bin:/usr/local/cuda/bin:$PATH
export CUDA_HOME=/usr/local/cuda
export DEEPINFER_ACCELERATOR=nvidia
export DEEPINFER_NVIDIA_ARCH=sm120
export DEEPINFER_HF_MODEL_DIR=$MODEL_ROOT
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export WORLD_SIZE=1
export RANK=0
export DEEPINFER_SM120_EP_BACKEND=auto
export DEEPINFER_ENABLE_MTP_VARLEN=0
cd "$SOURCE_ROOT"
printf 'source=%s model=%s\n' "$(git rev-parse HEAD)" "$MODEL_ROOT"
python -u examples/offline_inference.py --model_name "$MODEL_ROOT" --ep 8 --dp 8 --cp 1
