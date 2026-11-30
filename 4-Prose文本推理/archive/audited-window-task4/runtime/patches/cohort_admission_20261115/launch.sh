#!/usr/bin/env bash
set -euo pipefail
root=/home/zoujiarui/aiinfra/task4
source "$root/runtime/patches/reuse_fusion_20261114/candidate.env.sh"
export TASK3_MAX_BATCHED_TOKENS=8448
export TASK3_PHASE_MAX_WAIT_MS=5000
export TASK3_COMBO_ID=token-cohort-prefill8448-k3-ep4
export TASK3_VLLM_BIN="$root/runtime/patches/cohort_admission_20261115/vllm-wrapper.sh"
export TASK3_WORKER_EXTENSION_CLS=whole_prefill_20261115.extension.WholePrefillWorkerExtension
if [[ "${1:---dry-run}" == --execute ]]; then export TASK3_LAUNCH_DRY_RUN=0; fi
exec bash "$root/runtime/patches/tail_headroom_20261114/launch_headroom.sh"
