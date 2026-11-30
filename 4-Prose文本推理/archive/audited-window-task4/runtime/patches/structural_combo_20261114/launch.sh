#!/usr/bin/env bash
set -euo pipefail
source /home/zoujiarui/aiinfra/task4/runtime/patches/structural_combo_20261114/candidate.env.sh
case "${1:---dry-run}" in
  --dry-run) export TASK3_LAUNCH_DRY_RUN=1 ;;
  --execute) export TASK3_LAUNCH_DRY_RUN=0 ;;
  *) exit 2 ;;
esac
exec bash /home/zoujiarui/aiinfra/task4/runtime/patches/tail_headroom_20261114/launch_headroom.sh
