#!/usr/bin/env bash
set -euo pipefail
real=/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin/vllm
scheduler=composition_prefill_20261114.scheduler.CompositionPrefillScheduler
if [[ "${1:-}" == "--task3-print-command-json" ]]; then
  /usr/bin/python3 -S -c 'import json,sys; args=json.loads(sys.argv[1]); print(json.dumps([sys.argv[2],*args,"--scheduler-cls",sys.argv[3]]))' "$2" "$real" "$scheduler"
  exit 0
fi
if [[ "${1:-}" == "--version" ]]; then
  exec "$real" "$@"
fi
exec "$real" "$@" --scheduler-cls "$scheduler"
