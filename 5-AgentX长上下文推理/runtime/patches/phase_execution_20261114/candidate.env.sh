# Source composition only; no service or GPU actions while preparing this file.
source /home/zoujiarui/aiinfra/task4/runtime/patches/execution_pipeline_20261114/candidate.env.sh
export TASK3_COMBO_ID=phase-coord-ragged-gather-reuse-draft-kv-only
export TASK3_VLLM_BIN=/home/zoujiarui/aiinfra/task4/runtime/patches/phase_coord_20261114/vllm-wrapper.sh
export TASK3_WORKER_EXTENSION_CLS=phase_execution_20261114.extension.Task3PhaseExecutionWorkerExtension
export TASK3_PHASE_COORD=1
export TASK3_PHASE_MAX_DELAY_STEPS=2
export TASK3_PHASE_TIMEOUT_MS=3
export TASK3_LAUNCH_DRY_RUN=1
export TASK3_PHASE_POLICY=wall_cohort
export TASK3_PHASE_MAX_WAIT_MS=500
export TASK3_MIXED_PACKET=1
export PATH=/home/zoujiarui/aiinfra/task3/runtime/venvs/vllm-nightly-be47189f3/bin:$PATH
