#!/usr/bin/env bash
set -o pipefail

# 用法：bash scripts/start-b12x-final.sh
# n128pad：在 mhcpdl 基础上注入 patch_n128（weights_proj N=64 -> N=128 零填充）
# 最终版：163840 上下文 + cg1536（max-model-len 131072）。单变量：--moe-backend b12x + --no-enable-flashinfer-autotune（其余同 start-dspark.sh，DSpark k=3；因首启 autotune 卡死而关掉）

# ---- 环境 ----
export CUDA_VISIBLE_DEVICES=4,5,6,7
export CPATH="$HOME/.local/pydev/usr/include/python3.12:$HOME/.local/pydev/usr/include"
export C_INCLUDE_PATH="$CPATH"
export B12X_MHC_PDL=1
export PYTHONPATH="$HOME/aiinfra/task1-agent/patch_n128"

# ---- 路径 ----
PROJ="$HOME/aiinfra"
MODEL="$PROJ/models/DeepSeek-V4-Flash-0731"
LOG="$PROJ/task1-agent/outputs/vllm-serve.log"
PROFDIR="$PROJ/task1-agent/outputs/prof"

source "$PROJ/.venv/bin/activate"
mkdir -p "$(dirname "$LOG")" "$PROFDIR"

vllm serve "$MODEL" \
  --served-model-name deepseek-v4-flash \
  --trust-remote-code \
  --tensor-parallel-size 4 \
  --moe-backend b12x \
  --no-enable-flashinfer-autotune \
  --compilation-config '{"max_cudagraph_capture_size": 1536}' \
  --attention_config.indexer_kv_dtype fp8 \
  --kv-cache-dtype fp8 \
  --max-model-len 163840 \
  --gpu-memory-utilization 0.90 \
  --speculative-config "{\"method\":\"dspark\",\"num_speculative_tokens\":5}" \
  --profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"${PROFDIR}\"}" \
  --host 0.0.0.0 --port 8001 \
  2>&1 | tee "$LOG"
