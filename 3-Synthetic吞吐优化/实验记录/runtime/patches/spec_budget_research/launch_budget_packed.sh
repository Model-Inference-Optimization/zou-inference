#!/usr/bin/env bash
set -euo pipefail

root=/home/zoujiarui/aiinfra/task4
action=${1:---dry-run}
case "$action" in
  --dry-run|--execute) ;;
  *) echo 'Choose --dry-run or --execute' >&2; exit 2 ;;
esac

export TASK3_COMBO_ID=adaptive-budget-packed-fp8-nodbo
export TASK3_VLLM_BIN="$root/runtime/venvs/vllm-nightly-be47189f3/bin/vllm"
export TASK3_WORKER_EXTENSION_DIR="$root/runtime/patches/baseline_observability_research"
export TASK3_WORKER_EXTENSION_CLS=combined_inference_extension.Task3CombinedInferenceWorkerExtension
export TASK3_RUNTIME_SITE_PACKAGES=''
export TASK3_GPU_MEMORY_UTILIZATION=0.88
export TASK3_MAX_BATCHED_TOKENS=8192
export TASK3_MAX_SEQS=32
export TASK3_KV_OFFLOAD_GIB=96
export TASK3_MOE_BACKEND=b12x
export TASK3_ENABLE_EP=1
export TASK3_TP_SIZE=1
export TASK3_DP_SIZE=4
export TASK3_BLOCK_SIZE=256
export TASK3_COMPILATION_CONFIG='{"cudagraph_mode":"FULL_DECODE_ONLY","prefill_cudagraph_capture_token_sizes":[],"decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32],"max_decode_cudagraph_capture_tokens":128}'
export TASK3_NO_FLASHINFER_AUTOTUNE=1
export TASK3_SPARSE_INDEXER_MAX_LOGITS_MB=512
export TASK3_ENABLE_DBO=0
export TASK3_SPEC_METHOD=dspark
export TASK3_SPEC_TOKENS=3
export TASK3_SPEC_SAMPLE=greedy
export TASK3_SPEC_ADAPTIVE_VERIFICATION=1
export TASK3_ADAPTIVE_SM120=0
export TASK3_NATIVE_ADAPTIVE=0
export TASK3_ENABLE_B12X_EP_RESEARCH=1
export TASK3_B12X_EP_ADAPTER=v2
export TASK3_B12X_EP_PLANNER=ownership
export TASK3_B12X_EP_FUSED_MAP=1
export TASK3_B12X_EP_WARMUP_GLOBAL=1
export TASK3_AGRS_FP8_RESEARCH=1
export TASK3_AGRS_ASYNC_NIGHTLY=0
export TASK3_AGRS_FP8_ASYNC_BRIDGE=0
export TASK3_ENABLE_AGRS_ASYNC=0
export TASK3_AGRS_GRAPH_OVERLAP=0
export TASK3_AGRS_ALLOW_CUDA_GRAPH=0
export TASK3_PACKED_FP8_FUSED=1
export TASK3_PACKED_FP8_FUSED_ROWS=128,512
export TASK3_SM120_C4_FULLTILE=0
export TASK3_BF16_A2A_FINALIZE=0
export TASK3_ENABLE_PROFILER=0
export TASK3_CUDA_MODULE_LOADING=EAGER
export TASK3_DEEP_GEMM_WARMUP=full
export TASK3_ENFORCE_EAGER=0
export TASK3_API_SERVER_COUNT=1
export TASK3_ENABLE_DEV_RPC=1
export TASK3_C128_QUERYGROUP=0
export TASK3_NCCL_PROTO=Simple
export TASK3_NCCL_MIN_NCHANNELS=16
export TASK3_NCCL_MAX_NCHANNELS=16
export TASK3_SPARSE_ZERO_QUERY=0
export TASK3_SPARSE_ZERO_QUERY_NIGHTLY=1
export TASK3_PHASE_COORD=0
export TASK3_RAGGED_PIPELINE=0
export TASK3_MIXED_PACKET=0
export TASK3_PACKET_GRAPH_OVERLAP=0
export TASK3_PACKET_GRAPH_WHOLE_DECODE=0
export TASK3_MIXED_DBO_CONSENSUS=0
export TASK3_DBO_PREFILL_PRELOAD=0
export TASK3_DBO_ALIGN_INPUTS=0
export TASK3_DBO_ALIGN_TOKEN_MAPS=0
export TASK3_DBO_IMMEDIATE_EXCEPTIONS=0
export TASK3_ALLOW_UNSUPPORTED_DBO_SPEC=0
export TASK3_DBO_RECURSIVE_MERGE=0
export TASK3_DBO_COMM_SMS=0
unset TASK3_SPEC_TARGET_DEPTH TASK3_SPEC_DEPTH_CAP

if [[ "$action" == --execute ]]; then
  export TASK3_LAUNCH_DRY_RUN=0
else
  export TASK3_LAUNCH_DRY_RUN=1
fi

exec bash "$root/runtime/patches/tail_headroom_20261114/launch_headroom.sh"
