#!/usr/bin/env bash
set -euo pipefail
cd /home/zoujiarui/aiinfra/task7
exec 9>work/.task7-gpu-4-7.lock
flock -n 9 || { echo "task7 GPU lock occupied" >&2; exit 2; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=GPU-0f37f094-5084-e460-7fa1-38e707fa1067,GPU-466799b5-c9d6-a39a-9821-5fa475036494,GPU-30393759-2abb-77c2-02ae-c024d426f127,GPU-0aebcf55-b616-1ecb-594e-8edd4c69e7f1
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
 --profiler-config '{"profiler":"torch","torch_profiler_dir":"results/prose-c64-20261130/traces","ignore_frontend":true,"torch_profiler_use_gzip":true,"torch_profiler_with_stack":false,"capture_torch_profiler":false,"max_iterations":8}' "$@"
