#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export VIRTUAL_ENV=${VIRTUAL_ENV:-$TASK_ROOT/.venv}
export PATH=$VIRTUAL_ENV/bin:${CUDA_HOME:-/usr/local/cuda}/bin:$PATH
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export DEEPINFER_ACCELERATOR=nvidia
export DEEPINFER_NVIDIA_ARCH=sm120
export DEEPINFER_HF_MODEL_DIR=${DEEPINFER_HF_MODEL_DIR:?set the read-only model directory}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export WORLD_SIZE=1
export RANK=0
export DEEPINFER_SM120_EP_BACKEND=nccl
export DEEPINFER_ENABLE_MTP_VARLEN=0
export DEEPINFER_USE_NEXTN_DECODE=0
export DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact
export DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140
export DEEPINFER_MAX_BACKTRACKING_TOKENS=1
export DEEPINFER_PREFILL_STORE_EXTRA_STATE=1
export TASK8_API_KEY=${MODEL_API_KEY:?set MODEL_API_KEY privately}
export DEEPINFER_SOURCE=${DEEPINFER_SOURCE:-$TASK_ROOT/src/DeepInfer}
exec python -u -m uvicorn online_server:app --app-dir "$TASK_ROOT/src" --host 127.0.0.1 --port 18081 --workers 1 --log-level info
