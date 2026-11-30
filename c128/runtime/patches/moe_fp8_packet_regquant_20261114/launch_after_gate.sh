#!/usr/bin/env bash
set -euo pipefail
task3_root=/home/zoujiarui/aiinfra/task3
task3_mode=${1:-regquant}
task3_action=${2:---dry-run}
case "$task3_mode" in
  regquant) task3_config="$task3_root/configs/candidates/packet-phase-fulltile-regquant-k3.env.sh" ;;
  packet384_control) task3_config="$task3_root/configs/candidates/packet-phase-fulltile-packet384-k3.env.sh" ;;
  *) echo "Choose regquant or packet384_control" >&2; exit 2 ;;
esac
case "$task3_action" in --dry-run|--execute) ;; *) echo "Choose --dry-run or --execute" >&2; exit 2;; esac
source "$task3_config"
cd "$task3_root"
# The preflight is CPU-only and runs before the launch script checks/uses GPUs.
CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$task3_root/runtime/patches:${PYTHONPATH:-}" \
  "$task3_root/runtime/venvs/vllm-nightly-be47189f3/bin/python" \
  -m moe_fp8_packet_regquant_20261114.integration --check-only --mode "$task3_mode"
if [[ "$task3_action" == --execute ]]; then
  export TASK3_LAUNCH_DRY_RUN=0
else
  export TASK3_LAUNCH_DRY_RUN=1
fi
exec bash "$task3_root/runtime/patches/tail_headroom_20261114/launch_headroom.sh"
