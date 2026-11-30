#!/usr/bin/env bash
set -euo pipefail
root=/home/zoujiarui/aiinfra/task4
source "$root/runtime/patches/reuse_fusion_20261114/candidate.env.sh"
export TASK3_MAX_BATCHED_TOKENS=8576
export TASK3_PHASE_MAX_WAIT_MS=5000
export TASK3_PHASE_TIMEOUT_MS=25
export TASK3_COMBO_ID=balanced-prefill-fc1-k4-packet640-ep4
export TASK3_PACKED_FP8_FUSED_ROWS=128,140,160,180,192,200,220,224,240,256,260,280,300,320,340,360,380,384,400,420,440,448,460,480,500,512,520,540,560,580,600,620,640
export TASK3_VLLM_BIN="$root/runtime/patches/balanced_k4_20261115/vllm-wrapper.sh"
export TASK3_WORKER_EXTENSION_CLS=balanced_k4_packet_20261115.extension.BalancedK4PacketWorkerExtension
export TASK3_SPEC_TOKENS=4
export TASK3_RAGGED_PIPELINE=1
export TASK3_COMPILATION_CONFIG='{"cudagraph_mode":"FULL_DECODE_ONLY","prefill_cudagraph_capture_token_sizes":[],"decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32],"max_decode_cudagraph_capture_requests":32,"max_decode_cudagraph_capture_tokens":160}'
if [[ "${1:---dry-run}" == --execute ]]; then export TASK3_LAUNCH_DRY_RUN=0; fi
exec bash "$root/runtime/patches/tail_headroom_20261114/launch_headroom.sh"
