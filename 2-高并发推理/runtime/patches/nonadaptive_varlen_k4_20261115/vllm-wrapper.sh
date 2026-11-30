#!/usr/bin/env bash
set -euo pipefail
real=/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/vllm
scheduler=nonadaptive_varlen_k4_20261115.scheduler.PhaseCoordinatedK4Scheduler
if [[ "${1:-}" == "--task3-print-command-json" ]]; then
  /usr/bin/python3 -S -c 'import json,sys; args=json.loads(sys.argv[1]); print(json.dumps([sys.argv[2],*args,"--scheduler-cls",sys.argv[3]]))' "$2" "$real" "$scheduler"
  exit 0
fi
if [[ "${1:-}" == "--version" ]]; then
  exec "$real" "$@"
fi
export TASK3_PHASE_COORD=1
if [[ -z "${TASK3_PHASE_RUN_DIR:-}" ]]; then
  TASK3_PHASE_RUN_DIR=$(mktemp -d /home/zoujiarui/aiinfra/task3/runtime/cache/phase-coord-k4-XXXXXXXX)
  export TASK3_PHASE_RUN_DIR
fi
exec "$real" "$@" --scheduler-cls "$scheduler"
