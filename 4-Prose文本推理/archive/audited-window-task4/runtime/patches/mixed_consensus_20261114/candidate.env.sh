# Source only. Parent chooses the next new service; never mutate a running one.
source /home/zoujiarui/aiinfra/task4/configs/candidates/packet-phase-fulltile-streams-k3.env.sh
export TASK3_COMBO_ID=packet-phase-fulltile-mixed-consensus-k3
export TASK3_MIXED_DBO_CONSENSUS=1
export TASK3_WORKER_EXTENSION_CLS=mixed_consensus_20261114.extension.Task3MixedConsensusWorkerExtension
export TASK3_LAUNCH_DRY_RUN=1
