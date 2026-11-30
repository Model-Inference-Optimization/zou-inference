# Source only. The harness and worker extension remain the current structural candidate.
source /home/zoujiarui/aiinfra/task4/runtime/patches/structural_combo_20261114/candidate.env.sh
export TASK3_COMBO_ID=packet-fulltile-k3-varlen-mixed-phase-coord
export TASK3_VLLM_BIN=/home/zoujiarui/aiinfra/task4/runtime/patches/phase_coord_20261114/vllm-wrapper.sh
export TASK3_WORKER_EXTENSION_DIR=/home/zoujiarui/aiinfra/task4/runtime/patches
export TASK3_PHASE_COORD=1
export TASK3_PHASE_MAX_DELAY_STEPS=${TASK3_PHASE_MAX_DELAY_STEPS:-2}
export TASK3_PHASE_TIMEOUT_MS=${TASK3_PHASE_TIMEOUT_MS:-3}
export TASK3_LAUNCH_DRY_RUN=1
