#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=4,5,6,7
export CUDA_HOME=/usr/local/cuda
export PATH="$PWD/runtime/vllm-0.34.0-managed/bin:$CUDA_HOME/bin:$PATH"
export VLLM_API_KEY="$(cat runtime/bench-model-key)"
port="${TASK7_PORT:-18007}"
exec runtime/vllm-0.34.0-managed/bin/vllm serve ../models/DeepSeek-V4-Flash-0731 \
  --tensor-parallel-size 4 \
  --host 127.0.0.1 --port "$port" --served-model-name deepseek-v4-flash \
  --profiler-config '{"profiler":"torch","torch_profiler_dir":"results/baseline-v034/traces","ignore_frontend":true,"torch_profiler_use_gzip":true,"torch_profiler_with_stack":false,"capture_torch_profiler":false,"max_iterations":8}' "$@"
