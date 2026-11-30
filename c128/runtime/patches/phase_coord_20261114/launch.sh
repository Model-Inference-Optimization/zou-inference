#!/usr/bin/env bash
set -euo pipefail
source /home/zoujiarui/aiinfra/task3/runtime/patches/phase_coord_20261114/candidate.env.sh
case "${1:---dry-run}" in
  --dry-run) export TASK3_LAUNCH_DRY_RUN=1 ;;
  --execute) export TASK3_LAUNCH_DRY_RUN=0 ;;
  *) printf 'Use --dry-run or --execute\n' >&2; exit 2 ;;
esac
base=/home/zoujiarui/aiinfra/task3/runtime/patches/tail_headroom_20261114/launch_headroom.sh
if [[ "$TASK3_LAUNCH_DRY_RUN" == 1 ]]; then
  output=$(bash "$base")
  base_args=$(/usr/bin/python3 -S -c 'import json,sys; print(json.dumps(json.loads(sys.argv[1])["command"][1:]))' "$output")
  resolved=$("$TASK3_VLLM_BIN" --task3-print-command-json "$base_args")
  /usr/bin/python3 -S -c 'import json,sys; data=json.loads(sys.argv[1]); command=json.loads(sys.argv[2]); assert data["dry_run"] and not data["service_started"] and not data["gpu_probe"]; assert command[-2:] == ["--scheduler-cls","phase_coord_20261114.scheduler.PhaseCoordinatedScheduler"]; data["resolved_command"]=command; data["scheduler_cls"]=command[-1]; data["phase_coord"]={"max_delay_steps":2,"timeout_ms":3,"extra_GPU_collectives":0}; print(json.dumps(data))' "$output" "$resolved"
else
  exec bash "$base"
fi
