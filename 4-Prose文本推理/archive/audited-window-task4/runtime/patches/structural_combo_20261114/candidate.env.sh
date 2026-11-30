# Source only. Original packet + FullTileStreams with K3, EP and native DBO.
source /home/zoujiarui/aiinfra/task4/runtime/patches/tail_headroom_20261114/candidate.env.sh
export TASK3_COMBO_ID=packet-fulltile-k3-varlen-mixed-structural
export TASK3_WORKER_EXTENSION_CLS=structural_combo_20261114.extension.Task3StructuralComboWorkerExtension
export TASK3_MIXED_DBO_CONSENSUS=1
export TASK3_C128_QUERYGROUP=${TASK3_C128_QUERYGROUP:-0}
export TASK3_C128_QUERYGROUP_GATE=${TASK3_C128_QUERYGROUP_GATE:-/home/zoujiarui/aiinfra/task4/results/c128-querygroup-gate-20261114-retry.json}
export TASK3_LAUNCH_DRY_RUN=1
