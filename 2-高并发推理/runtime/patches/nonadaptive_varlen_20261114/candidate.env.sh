# Isolated candidate: current fulltile + register quant combo, nonadaptive varlen target.
export TASK3_MOE_PACKET_REGQUANT_GATE=${TASK3_MOE_PACKET_REGQUANT_GATE:-/home/zoujiarui/aiinfra/task3/results/controllers/moe-packet-regquant-gpu5-20261114-retry/summary.json}
source /home/zoujiarui/aiinfra/task3/configs/candidates/packet-phase-fulltile-regquant-k3.env.sh
export TASK3_COMBO_ID=packet-phase-fulltile-regquant-k3-headroom3-varlen
export TASK3_WORKER_EXTENSION_CLS=nonadaptive_varlen_20261114.extension.Task3NonadaptiveVarlenWorkerExtension
export TASK3_LAUNCH_DRY_RUN=1
