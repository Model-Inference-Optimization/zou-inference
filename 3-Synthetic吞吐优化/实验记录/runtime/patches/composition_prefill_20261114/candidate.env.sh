# Keeps the successful structural worker; changes only scheduler admission.
source /home/zoujiarui/aiinfra/task4/runtime/patches/structural_combo_20261114/candidate.env.sh
export TASK3_COMBO_ID=structural-varlen-mixed-composition-prefill
export TASK3_VLLM_BIN=/home/zoujiarui/aiinfra/task4/runtime/patches/composition_prefill_20261114/vllm-wrapper.sh
export TASK3_WORKER_EXTENSION_DIR=/home/zoujiarui/aiinfra/task4/runtime/patches
export TASK3_LAUNCH_DRY_RUN=1
