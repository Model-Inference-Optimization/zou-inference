#!/usr/bin/env bash
set -euo pipefail
root=/home/zoujiarui/aiinfra/task3
source "$root/runtime/patches/execution_pipeline_20261114/candidate.env.sh"
if [[ "${1:---dry-run}" == --execute ]]; then export TASK3_LAUNCH_DRY_RUN=0; fi
exec bash "$root/runtime/patches/tail_headroom_20261114/launch_headroom.sh"
