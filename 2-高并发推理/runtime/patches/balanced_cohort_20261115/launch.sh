#!/usr/bin/env bash
set -euo pipefail
root=/home/zoujiarui/aiinfra/task3
source "$root/runtime/patches/reuse_fusion_20261114/candidate.env.sh"
export TASK3_MAX_BATCHED_TOKENS=8448
export TASK3_PHASE_MAX_WAIT_MS=5000
export TASK3_PHASE_TIMEOUT_MS=25
export TASK3_COMBO_ID=balanced-prefill-fc1-packet-k3-ep4
export TASK3_PACKED_FP8_FUSED_ROWS=128,160,192,224,256,320,384,448,512
export TASK3_VLLM_BIN="$root/runtime/patches/balanced_cohort_20261115/vllm-wrapper.sh"
export TASK3_WORKER_EXTENSION_CLS=fc1_packet_combo_20261115.extension.FC1PacketWorkerExtension
if [[ "${1:---dry-run}" == --execute ]]; then export TASK3_LAUNCH_DRY_RUN=0; fi
exec bash "$root/runtime/patches/tail_headroom_20261114/launch_headroom.sh"
