#!/usr/bin/env bash
set -euo pipefail
task3_root=/home/zoujiarui/aiinfra/task3
task3_action=${1:---dry-run}
case "$task3_action" in --dry-run|--execute) ;; *) echo 'Choose --dry-run or --execute' >&2; exit 2;; esac
source "$task3_root/runtime/patches/nonadaptive_varlen_k4_20261115/candidate.env.sh"
cd "$task3_root"
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 "$task3_root/runtime/venvs/vllm-nightly-be47189f3/bin/python" -I "$task3_root/runtime/patches/nonadaptive_varlen_k4_20261115/verify_cpu.py"
if [[ "$task3_action" == --execute ]]; then export TASK3_LAUNCH_DRY_RUN=0; else export TASK3_LAUNCH_DRY_RUN=1; fi
exec bash "$task3_root/runtime/patches/tail_headroom_20261114/launch_headroom.sh"
