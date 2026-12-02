#!/usr/bin/env bash
set -euo pipefail
cd /home/zoujiarui/aiinfra/task7
exec 9>work/.task7-gpu-0-3.lock
flock -n 9 || { echo "task7 GPU lock occupied" >&2; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-4999a43b-76ae-f9dd-a4c5-beb59c73ed85,GPU-13b8329c-f202-f858-89cd-98c45b7a0fb7,GPU-90c256c7-017e-4b11-e7fc-cb7ef3426c72,GPU-ea6d22e5-3f7d-47f0-93bc-293adb57afc7
export CUDA_HOME=/usr/local/cuda
export PATH="$PWD/runtime/vllm-0.34.0-managed/bin:$CUDA_HOME/bin:$PATH"
export VLLM_API_KEY="$(cat runtime/bench-model-key)"
if [[ -n ${PROSE_PATCH_PATH:-} ]]; then
 export PYTHONPATH=$PROSE_PATCH_PATH
else
 unset PYTHONPATH
fi
exec runtime/vllm-0.34.0-managed/bin/vllm serve ../models/DeepSeek-V4-Flash-0731 \
 --tensor-parallel-size 4 --host 127.0.0.1 --port 18007 --served-model-name deepseek-v4-flash \
 --moe-backend b12x --speculative-config '{"method":"dspark","num_speculative_tokens":2}' \
 --enable-batch-sharded-sampling \
 --profiler-config '{"profiler":"torch","torch_profiler_dir":"results/prose-c64-20261202/traces","ignore_frontend":true,"torch_profiler_use_gzip":true,"torch_profiler_with_stack":false,"capture_torch_profiler":false,"max_iterations":8}' "$@"
