#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SOURCE_ROOT=${DEEPINFER_SOURCE:-$TASK_ROOT/src/DeepInfer}
export VIRTUAL_ENV=${VIRTUAL_ENV:-$TASK_ROOT/.venv}
export PATH=$VIRTUAL_ENV/bin:/usr/local/cuda/bin:$PATH
export CUDA_HOME=/usr/local/cuda
export DEEPINFER_ACCELERATOR=nvidia
export DEEPINFER_NVIDIA_ARCH=sm120
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
export MAX_JOBS=12
cd "$SOURCE_ROOT"
printf 'source=%s\n' "$(git rev-parse HEAD)"
printf 'cuda=%s\n' "$(nvcc --version | tail -1)"
printf 'python=%s\n' "$(python --version)"
bash ./build.sh
